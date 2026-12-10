//! Zero-copy `.p64` v4 weight-vault parser and `MLTensor` / `MLOperand` bridge.

use crate::builder::{MlGraphBuilder, MlOperandHandle};
use crate::context::{ContextError, MlContext, MlTensor};
use crate::shape::ValidationError;
use crate::types::{
    MlOperandDataType, MlOperandDescriptor, MlTensorDescriptor, P64ByteSource, P64GgmlDType,
    P64TensorSliceRef,
};
use etalon_model::p64::{IntegrityMode, P64Error, P64TensorView, P64View};
use std::sync::Arc;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum P64VaultError {
    #[error("P64 container validation failed: {0}")]
    P64(#[from] P64Error),
    #[error("tensor '{0}' not found in P64 vault")]
    TensorNotFound(String),
    #[error("tensor '{0}' has invalid UTF-8 name")]
    InvalidName(usize),
    #[error("tensor '{0}' GGML dtype {1:?} has no direct WebNN operand dtype")]
    UnsupportedWebNnDType(String, P64GgmlDType),
    #[error("tensor '{0}' shape/rank mismatch with P64 entry")]
    ShapeMismatch(String),
}

/// Zero-copy borrowed `.p64` tensor slice backed by `Arc<B>` (mmap lease or mapped buffer).
#[derive(Clone)]
pub struct P64MappedSlice<B> {
    backing: Arc<B>,
    slice_ref: P64TensorSliceRef,
}

impl<B: AsRef<[u8]> + core::fmt::Debug> core::fmt::Debug for P64MappedSlice<B> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("P64MappedSlice")
            .field("slice_ref", &self.slice_ref)
            .finish()
    }
}

impl<B: AsRef<[u8]> + Send + Sync + core::fmt::Debug> P64ByteSource for P64MappedSlice<B> {
    fn as_bytes(&self) -> &[u8] {
        let all = self.backing.as_ref().as_ref();
        let start = self.slice_ref.byte_offset;
        let end = start + self.slice_ref.byte_len;
        &all[start..end]
    }

    fn slice_ref(&self) -> &P64TensorSliceRef {
        &self.slice_ref
    }
}

/// Validated `.p64` v4 weight vault retaining zero-copy `Arc<B>` backing.
pub struct P64WeightVault<B> {
    backing: Arc<B>,
    integrity: IntegrityMode,
    slices: Vec<P64TensorSliceRef>,
}

impl<B: AsRef<[u8]> + Send + Sync + core::fmt::Debug + 'static> P64WeightVault<B> {
    /// Parse and verify a `.p64` v4 container with `IntegrityMode::Full` (CRC32C metadata + all blobs)
    /// without allocating any copy of the underlying weight bytes.
    pub fn open(backing: Arc<B>) -> Result<Self, P64VaultError> {
        Self::open_with_integrity(backing, IntegrityMode::Full)
    }

    pub fn open_with_integrity(
        backing: Arc<B>,
        integrity: IntegrityMode,
    ) -> Result<Self, P64VaultError> {
        let bytes = backing.as_ref().as_ref();
        let view = P64View::parse(bytes, integrity)?;
        let count = view.tensor_count();
        let mut slices = Vec::with_capacity(count);
        for index in 0..count {
            let tv = view.tensor(index)?;
            slices.push(slice_ref_from_view(index, &tv)?);
        }
        Ok(Self {
            backing,
            integrity,
            slices,
        })
    }

    pub fn integrity(&self) -> IntegrityMode {
        self.integrity
    }

    pub fn backing(&self) -> &Arc<B> {
        &self.backing
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.backing.as_ref().as_ref()
    }

    pub fn view(&self) -> Result<P64View<'_>, P64VaultError> {
        Ok(P64View::parse(self.raw_bytes(), IntegrityMode::Structure)?)
    }

    pub fn tensors(&self) -> &[P64TensorSliceRef] {
        &self.slices
    }

    pub fn find(&self, name: &str) -> Option<&P64TensorSliceRef> {
        self.slices.iter().find(|s| s.name == name)
    }

    pub fn tensor_slice(&self, name: &str) -> Result<P64MappedSlice<B>, P64VaultError> {
        let slice_ref = self
            .find(name)
            .ok_or_else(|| P64VaultError::TensorNotFound(name.to_string()))?
            .clone();
        Ok(P64MappedSlice {
            backing: Arc::clone(&self.backing),
            slice_ref,
        })
    }

    pub fn tensor_slice_by_index(&self, index: usize) -> Result<P64MappedSlice<B>, P64VaultError> {
        let slice_ref = self
            .slices
            .get(index)
            .ok_or(P64VaultError::P64(P64Error::IndexOutOfBounds))?
            .clone();
        Ok(P64MappedSlice {
            backing: Arc::clone(&self.backing),
            slice_ref,
        })
    }

    /// Infer the WebNN [`MlOperandDescriptor`] for a named `.p64` tensor (for direct FP32/FP16/BF16/I8/U8/FP8 blobs).
    pub fn webnn_descriptor(&self, name: &str) -> Result<MlOperandDescriptor, P64VaultError> {
        let slice_ref = self
            .find(name)
            .ok_or_else(|| P64VaultError::TensorNotFound(name.to_string()))?;
        let data_type = slice_ref.ggml_dtype.to_operand_data_type().ok_or_else(|| {
            P64VaultError::UnsupportedWebNnDType(name.to_string(), slice_ref.ggml_dtype)
        })?;
        let shape = slice_ref.dimensions[..slice_ref.rank as usize].to_vec();
        Ok(MlOperandDescriptor::new(data_type, shape))
    }

    /// Bind a `.p64` tensor directly as a zero-copy constant `MLOperand` in `builder`.
    pub fn bind_constant(
        &self,
        builder: &mut MlGraphBuilder,
        name: &str,
        override_data_type: Option<MlOperandDataType>,
    ) -> Result<MlOperandHandle, P64VaultError> {
        let mapped = self.tensor_slice(name)?;
        let data_type = match override_data_type {
            Some(dt) => dt,
            None => mapped
                .slice_ref
                .ggml_dtype
                .to_operand_data_type()
                .ok_or_else(|| {
                    P64VaultError::UnsupportedWebNnDType(
                        name.to_string(),
                        mapped.slice_ref.ggml_dtype,
                    )
                })?,
        };
        let shape = mapped.slice_ref.dimensions[..mapped.slice_ref.rank as usize].to_vec();
        let desc = MlOperandDescriptor::new(data_type, shape);
        builder
            .constant_p64(desc, Arc::new(mapped))
            .map_err(|_: ValidationError| P64VaultError::ShapeMismatch(name.to_string()))
    }

    /// Create a read-only constant `MLTensor` in `context` backed directly by mapped `.p64` pages.
    pub fn create_constant_tensor(
        &self,
        context: &MlContext,
        name: &str,
    ) -> Result<MlTensor, P64VaultError> {
        let mapped = self.tensor_slice(name)?;
        let desc = self.webnn_descriptor(name)?;
        let tdesc = MlTensorDescriptor {
            data_type: desc.data_type,
            shape: desc.shape,
            readable: false,
            writable: false,
            constant: true,
        };
        context
            .create_p64_constant_tensor(tdesc, &mapped)
            .map_err(|_: ContextError| P64VaultError::ShapeMismatch(name.to_string()))
    }
}

fn slice_ref_from_view(
    tensor_index: usize,
    tv: &P64TensorView<'_>,
) -> Result<P64TensorSliceRef, P64VaultError> {
    let entry = tv.entry();
    let name = core::str::from_utf8(tv.name_bytes())
        .map_err(|_| P64VaultError::InvalidName(tensor_index))?
        .to_string();
    Ok(P64TensorSliceRef {
        name,
        tensor_index,
        byte_offset: entry.blob_offset as usize,
        byte_len: entry.blob_size as usize,
        ggml_dtype: P64GgmlDType::from_raw(entry.dtype),
        role_id: entry.role_id,
        manifold_idx: entry.manifold_idx,
        rank: entry.rank,
        dimensions: entry.dimensions,
    })
}

/// Helper to build a valid synthetic `.p64` v4 container in memory (used in tests & fixtures).
pub fn build_synthetic_p64_v4(
    tensors: &[(&str, P64GgmlDType, &[u32], &[u8])],
    page_size: u32,
) -> Vec<u8> {
    use etalon_model::p64::{
        P64_FLAG_LITTLE_ENDIAN, P64_MAGIC, P64_MANIFOLD_ENTRY_BYTES, P64_TENSOR_ENTRY_BYTES,
        P64_VERSION, P64_WEIGHT_HEADER_BYTES, P64HParams, P64ManifoldRecord, P64TensorEntry,
        P64WeightHeader, align_up, integrity::crc32c,
    };

    let n_tensors = tensors.len();
    let hp_offset = P64_WEIGHT_HEADER_BYTES;
    let tensor_table_offset = hp_offset + 64;
    let string_table_offset = tensor_table_offset + n_tensors * P64_TENSOR_ENTRY_BYTES;

    let mut string_pool = Vec::new();
    let mut name_offsets = Vec::with_capacity(n_tensors);
    for (name, _, _, _) in tensors {
        name_offsets.push(string_pool.len() as u32);
        string_pool.extend_from_slice(name.as_bytes());
        string_pool.push(0);
    }

    let manifold_table_offset = align_up(string_table_offset + string_pool.len(), 64);
    let tokenizer_offset = manifold_table_offset + P64_MANIFOLD_ENTRY_BYTES;
    let checksum_offset = tokenizer_offset;
    let checksum_end = checksum_offset + (n_tensors + 1) * 4;
    let first_blob_offset = align_up(checksum_end, page_size as usize);

    let mut cursor = first_blob_offset;
    let mut blob_offsets = Vec::with_capacity(n_tensors);
    for (_, _, _, blob) in tensors {
        let start = align_up(cursor, page_size as usize);
        blob_offsets.push(start);
        cursor = start + blob.len();
    }
    let total_len = cursor.max(first_blob_offset);
    let mut out = vec![0u8; total_len];

    let header = P64WeightHeader {
        magic: P64_MAGIC,
        version: P64_VERSION,
        flags: P64_FLAG_LITTLE_ENDIAN,
        role_table_offset: 0,
        tensor_table_offset: tensor_table_offset as u32,
        tokenizer_offset: tokenizer_offset as u32,
        hparams_offset: hp_offset as u32,
        string_table_offset: string_table_offset as u32,
        checksum_offset: checksum_offset as u32,
        manifold_table_offset: manifold_table_offset as u32,
        tensor_count: n_tensors as u32,
        page_size,
        reserved: [0; 20],
    };
    header.write_le(&mut out[..P64_WEIGHT_HEADER_BYTES]);

    let hparams = P64HParams {
        n_layer: 0,
        n_embd: 0,
        n_head: 0,
        n_kv_head: 0,
        vocab_size: 0,
        rope_freq_base: 0.0,
        rope_scale: 0.0,
        head_dim: 0,
        head_dim_swa: 0,
        sliding_window: 0,
        shared_kv_layers: 0,
        logit_softcap: 0.0,
        architecture: 0,
        arch_flags: 0,
        reserved: [0; 8],
    };
    hparams.write_le(&mut out[hp_offset..hp_offset + 64]);

    for (idx, ((_, dtype, shape, blob), (&name_off, &blob_off))) in tensors
        .iter()
        .zip(name_offsets.iter().zip(blob_offsets.iter()))
        .enumerate()
    {
        let mut dims = [1u32; 4];
        for (d_idx, &d) in shape.iter().take(4).enumerate() {
            dims[d_idx] = d;
        }
        let entry = P64TensorEntry {
            name_offset: name_off,
            role_id: 0,
            dtype: dtype.to_raw(),
            manifold_idx: 0,
            rank: shape.len() as u32,
            dimensions: dims,
            blob_offset: blob_off as u32,
            blob_size: blob.len() as u32,
            source_offset: 0,
            source_name_hash: 0,
            alt_dtype: 0,
            precision_views_mask: 0,
            alt_blob_offset: 0,
        };
        let off = tensor_table_offset + idx * P64_TENSOR_ENTRY_BYTES;
        entry.write_le(&mut out[off..off + P64_TENSOR_ENTRY_BYTES]);
        out[blob_off..blob_off + blob.len()].copy_from_slice(blob);
        let blob_crc = crc32c(blob);
        let crc_off = checksum_offset + 4 + idx * 4;
        out[crc_off..crc_off + 4].copy_from_slice(&blob_crc.to_le_bytes());
    }

    out[string_table_offset..string_table_offset + string_pool.len()].copy_from_slice(&string_pool);
    P64ManifoldRecord::write_values_le(
        &[0.0; 10],
        &mut out[manifold_table_offset..manifold_table_offset + P64_MANIFOLD_ENTRY_BYTES],
    );

    let meta_crc = crc32c(&out[..checksum_offset]);
    out[checksum_offset..checksum_offset + 4].copy_from_slice(&meta_crc.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{
        BackendError, CompiledGraph, TensorBacking, TensorBackingMut, WebNnBackend,
    };
    use crate::types::{GpuExportedTensorHandle, MlGraphIr, MlOpSupportLimits};
    use host_capabilities::net_storage::{MlDeviceType, MlPowerPreference};

    struct DummyBackend {
        limits: MlOpSupportLimits,
    }
    struct DummyGraph;
    impl CompiledGraph for DummyGraph {
        fn input_names(&self) -> &[String] {
            &[]
        }
        fn output_names(&self) -> &[String] {
            &[]
        }
        fn dispatch(
            &self,
            _: &[(&str, TensorBacking<'_>)],
            _: &mut [(&str, TensorBackingMut<'_>)],
        ) -> Result<(), BackendError> {
            Ok(())
        }
        fn compute(
            &self,
            _: &[(&str, TensorBacking<'_>)],
        ) -> Result<Vec<(String, Vec<u8>)>, BackendError> {
            Ok(vec![])
        }
    }
    impl WebNnBackend for DummyBackend {
        fn device_type(&self) -> MlDeviceType {
            MlDeviceType::Cpu
        }
        fn supports_device(&self, d: MlDeviceType) -> bool {
            d == MlDeviceType::Cpu
        }
        fn op_support_limits(&self) -> &MlOpSupportLimits {
            &self.limits
        }
        fn compile(&self, _: &MlGraphIr) -> Result<Box<dyn CompiledGraph>, BackendError> {
            Ok(Box::new(DummyGraph))
        }
        fn create_tensor(&self, _: &MlTensorDescriptor) -> Result<u64, BackendError> {
            Ok(1)
        }
        fn create_constant_tensor(
            &self,
            _: &MlTensorDescriptor,
            backing: TensorBacking<'_>,
        ) -> Result<u64, BackendError> {
            assert!(matches!(backing, TensorBacking::P64Slice { .. }));
            Ok(2)
        }
        fn write_tensor(&self, _: u64, _: &[u8]) -> Result<(), BackendError> {
            Ok(())
        }
        fn read_tensor(&self, _: u64) -> Result<Vec<u8>, BackendError> {
            Ok(vec![])
        }
        fn read_tensor_into(&self, _: u64, _: &mut [u8]) -> Result<(), BackendError> {
            Ok(())
        }
        fn export_to_gpu(&self, _: u64) -> Result<GpuExportedTensorHandle, BackendError> {
            unreachable!()
        }
        fn destroy_tensor(&self, _: u64) -> Result<(), BackendError> {
            Ok(())
        }
    }

    #[test]
    fn p64_v4_zero_copy_parse_corruption_and_bind() {
        let weights: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let container = build_synthetic_p64_v4(
            &[("layer0.weight", P64GgmlDType::F32, &[2, 2], &weights)],
            4096,
        );

        // Corrupted magic fails closed
        let mut bad_magic = container.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            P64WeightVault::open(Arc::new(bad_magic)),
            Err(P64VaultError::P64(P64Error::InvalidMagic))
        ));

        // Corrupted blob byte fails closed under IntegrityMode::Full
        let mut bad_blob = container.clone();
        let last = bad_blob.len() - 1;
        bad_blob[last] ^= 0xFF;
        assert!(matches!(
            P64WeightVault::open(Arc::new(bad_blob)),
            Err(P64VaultError::P64(P64Error::TensorChecksum(0)))
        ));

        // Valid open yields exact zero-copy pointer into Arc buffer
        let arc = Arc::new(container);
        let vault = P64WeightVault::open(Arc::clone(&arc)).unwrap();
        let slice = vault.tensor_slice("layer0.weight").unwrap();
        assert_eq!(slice.as_bytes(), weights.as_slice());
        assert_eq!(
            slice.as_bytes().as_ptr(),
            arc[slice.slice_ref().byte_offset..].as_ptr()
        );

        let ctx = Arc::new(MlContext::from_backend(
            Arc::new(DummyBackend {
                limits: MlOpSupportLimits::standard_all(),
            }),
            MlPowerPreference::Default,
            "https://example.org",
        ));
        let _tensor = vault.create_constant_tensor(&ctx, "layer0.weight").unwrap();

        let mut builder = MlGraphBuilder::new(ctx);
        let inp = builder
            .input(
                "x",
                MlOperandDescriptor::new(MlOperandDataType::Float32, vec![1, 2]),
            )
            .unwrap();
        let w = vault
            .bind_constant(&mut builder, "layer0.weight", None)
            .unwrap();
        let y = builder.matmul(&inp, &w, "mm").unwrap();
        let graph = builder.build(&[("y", &y)]).unwrap();
        assert!(
            graph
                .ir()
                .constant_payload(w.id)
                .unwrap()
                .p64_slice_ref()
                .is_some()
        );
    }
}
