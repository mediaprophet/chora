//! Zero-copy `.p64` v4 tensor slice staging upload to `etalon` VRAM (`Queue::write_buffer`),
//! `P64GpuWords64` descriptor packing, and WGSL dequantization-on-the-fly kernels.

use bytemuck::{Pod, Zeroable};
use etalon::{Buffer, BufferUsages, COPY_BUFFER_ALIGNMENT};
use etalon_wgsl_forge::P64GpuWords64;
use webnn_core::{BackendError, P64GgmlDType, P64TensorSliceRef};

use crate::device::EtalonWebNnDevice;

/// Uniform parameter block for `.p64` WGSL dequantization kernels.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct P64DequantParams {
    pub element_count: u32,
    pub ggml_dtype: u32,
    pub _pad0: u32,
    pub _pad1: u32,
}

/// Receipt returned after uploading a `.p64` slice into a GPU buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct P64UploadReceipt {
    pub tensor_name: String,
    pub uploaded_bytes: usize,
    pub aligned_bytes: usize,
    pub ggml_dtype: P64GgmlDType,
    pub descriptor_words: P64GpuWords64,
}

/// Builds a 64-byte [`P64GpuWords64`] descriptor from a [`P64TensorSliceRef`].
pub fn build_p64_gpu_words(slice_ref: &P64TensorSliceRef) -> P64GpuWords64 {
    let f0 = slice_ref.byte_offset as u64;
    let f1 = slice_ref.byte_len as u64;
    let f2 = (slice_ref.ggml_dtype.to_raw() as u64)
        | ((slice_ref.role_id as u64) << 16)
        | ((slice_ref.manifold_idx as u64) << 32);
    let f3 = (slice_ref.tensor_index as u64) | ((slice_ref.rank as u64) << 32);
    let f4 = (slice_ref.dimensions[0] as u64) | ((slice_ref.dimensions[1] as u64) << 32);
    let f5 = (slice_ref.dimensions[2] as u64) | ((slice_ref.dimensions[3] as u64) << 32);
    let f6 = 0u64;
    let f7 = 0u64;
    P64GpuWords64::from_u64_fields([f0, f1, f2, f3, f4, f5, f6, f7])
}

/// Streams a mapped `.p64` byte slice directly into an existing `etalon::Buffer`
/// via `Queue::write_buffer`, respecting `COPY_BUFFER_ALIGNMENT` (4 bytes).
pub fn upload_p64_slice_to_buffer(
    device: &EtalonWebNnDevice,
    buffer: &Buffer,
    bytes: &[u8],
    slice_ref: &P64TensorSliceRef,
) -> Result<P64UploadReceipt, BackendError> {
    if bytes.len() != slice_ref.byte_len {
        return Err(BackendError::Tensor(format!(
            "p64 upload length mismatch for '{}': slice_ref={}, actual={}",
            slice_ref.name,
            slice_ref.byte_len,
            bytes.len()
        )));
    }
    let align = COPY_BUFFER_ALIGNMENT as usize;
    let aligned_bytes = if bytes.is_empty() {
        align
    } else {
        bytes.len().div_ceil(align) * align
    };
    if (buffer.size() as usize) < aligned_bytes {
        return Err(BackendError::Tensor(format!(
            "target GPU buffer ({} bytes) smaller than aligned p64 slice ({aligned_bytes} bytes)",
            buffer.size()
        )));
    }
    device.write_buffer_padded(buffer, 0, bytes);
    Ok(P64UploadReceipt {
        tensor_name: slice_ref.name.clone(),
        uploaded_bytes: bytes.len(),
        aligned_bytes,
        ggml_dtype: slice_ref.ggml_dtype,
        descriptor_words: build_p64_gpu_words(slice_ref),
    })
}

/// Allocates a GPU buffer and streams a `.p64` slice + 64-byte descriptor words into VRAM.
pub fn upload_p64_slice_with_descriptor(
    device: &EtalonWebNnDevice,
    bytes: &[u8],
    slice_ref: &P64TensorSliceRef,
) -> Result<(Buffer, Buffer, P64UploadReceipt), BackendError> {
    if bytes.len() != slice_ref.byte_len {
        return Err(BackendError::Tensor(format!(
            "p64 upload length mismatch for '{}': slice_ref={}, actual={}",
            slice_ref.name,
            slice_ref.byte_len,
            bytes.len()
        )));
    }
    let data_buf =
        device.create_storage_buffer_init(&slice_ref.name, bytes, BufferUsages::empty())?;
    let words = build_p64_gpu_words(slice_ref);
    let desc_buf = device.create_storage_buffer_init(
        "p64_descriptor_words64",
        bytemuck::bytes_of(&words),
        BufferUsages::empty(),
    )?;
    let _ = device.queue().submit([]);
    let align = COPY_BUFFER_ALIGNMENT as usize;
    let aligned_bytes = bytes.len().max(align).div_ceil(align) * align;
    Ok((
        data_buf,
        desc_buf,
        P64UploadReceipt {
            tensor_name: slice_ref.name.clone(),
            uploaded_bytes: bytes.len(),
            aligned_bytes,
            ggml_dtype: slice_ref.ggml_dtype,
            descriptor_words: words,
        },
    ))
}

/// Emits a WGSL compute kernel that dequantizes `.p64` `F16` / `BF16` / `Q8_0` / `Q4_K` bytes
/// stored in `src_words: array<u32>` into `dst: array<f32>`.
pub fn emit_p64_dequant_wgsl(dtype: P64GgmlDType) -> Result<(&'static str, String), BackendError> {
    let header = r#"struct P64DequantParams {
    element_count: u32,
    ggml_dtype: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> src_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: P64DequantParams;

fn read_u8(byte_idx: u32) -> u32 {
    let word = src_words[byte_idx >> 2u];
    return (word >> ((byte_idx & 3u) * 8u)) & 0xFFu;
}

fn read_u16(byte_idx: u32) -> u32 {
    let lo = read_u8(byte_idx);
    let hi = read_u8(byte_idx + 1u);
    return lo | (hi << 8u);
}

fn f16_bits_to_f32(bits16: u32) -> f32 {
    let v = unpack2x16float(bits16 & 0xFFFFu);
    return v.x;
}

fn bf16_bits_to_f32(bits16: u32) -> f32 {
    return bitcast<f32>((bits16 & 0xFFFFu) << 16u);
}
"#;

    let (entry, body) = match dtype {
        P64GgmlDType::F32 => (
            "p64_copy_f32",
            r#"@compute @workgroup_size(64)
fn p64_copy_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.element_count) { return; }
    dst[idx] = bitcast<f32>(src_words[idx]);
}"#,
        ),
        P64GgmlDType::F16 => (
            "p64_dequant_f16",
            r#"@compute @workgroup_size(64)
fn p64_dequant_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.element_count) { return; }
    let bits = read_u16(idx * 2u);
    dst[idx] = f16_bits_to_f32(bits);
}"#,
        ),
        P64GgmlDType::BF16 => (
            "p64_dequant_bf16",
            r#"@compute @workgroup_size(64)
fn p64_dequant_bf16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.element_count) { return; }
    let bits = read_u16(idx * 2u);
    dst[idx] = bf16_bits_to_f32(bits);
}"#,
        ),
        P64GgmlDType::Q80 => (
            "p64_dequant_q8_0",
            r#"@compute @workgroup_size(64)
fn p64_dequant_q8_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.element_count) { return; }
    let block = idx / 32u;
    let lane = idx % 32u;
    let base = block * 34u;
    let d = f16_bits_to_f32(read_u16(base));
    let q_u = read_u8(base + 2u + lane);
    let q_i = select(i32(q_u), i32(q_u) - 256, q_u >= 128u);
    dst[idx] = f32(q_i) * d;
}"#,
        ),
        P64GgmlDType::Q4K | P64GgmlDType::Q4KSoa => (
            "p64_dequant_q4_k",
            r#"fn get_scale_min_k4(j: u32, block_base: u32) -> vec2<u32> {
    if (j < 4u) {
        let sc = read_u8(block_base + 4u + j) & 63u;
        let m = read_u8(block_base + 4u + j + 4u) & 63u;
        return vec2<u32>(sc, m);
    } else {
        let s_hi = read_u8(block_base + 4u + j + 4u);
        let s_lo = read_u8(block_base + 4u + j - 4u);
        let s_m_lo = read_u8(block_base + 4u + j);
        let sc = (s_hi & 0xFu) | ((s_lo >> 6u) << 4u);
        let m = (s_hi >> 4u) | ((s_m_lo >> 6u) << 4u);
        return vec2<u32>(sc, m);
    }
}

@compute @workgroup_size(64)
fn p64_dequant_q4_k(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.element_count) { return; }
    let block = idx / 256u;
    let lane = idx % 256u;
    let block_base = block * 144u;
    let d = f16_bits_to_f32(read_u16(block_base));
    let dmin = f16_bits_to_f32(read_u16(block_base + 2u));
    let chunk = lane / 64u;
    let sub = lane % 64u;
    let is_hi = sub >= 32u;
    let l = sub % 32u;
    let is_idx = chunk * 2u + select(0u, 1u, is_hi);
    let sm = get_scale_min_k4(is_idx, block_base);
    let scale = d * f32(sm.x);
    let min_v = dmin * f32(sm.y);
    let q_byte = read_u8(block_base + 16u + chunk * 32u + l);
    let nib = select(q_byte & 0xFu, q_byte >> 4u, is_hi);
    dst[idx] = scale * f32(nib) - min_v;
}"#,
        ),
        other => {
            return Err(BackendError::Tensor(format!(
                "unsupported p64 dequant dtype: {other:?}"
            )));
        }
    };

    Ok((entry, format!("{header}\n{body}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use etalon_wgsl_forge::{validate_wgsl, verify_wgsl_struct_layout};

    #[test]
    fn p64_dequant_wgsl_kernels_and_struct_layout_validate() {
        for dtype in [
            P64GgmlDType::F32,
            P64GgmlDType::F16,
            P64GgmlDType::BF16,
            P64GgmlDType::Q80,
            P64GgmlDType::Q4K,
        ] {
            let (entry, wgsl) = emit_p64_dequant_wgsl(dtype).expect("emit p64 dequant wgsl");
            let report = validate_wgsl(&wgsl).expect("Prism validate p64 dequant");
            assert!(report.prism_validated);
            assert_eq!(report.entry_points, vec![entry.to_string()]);

            verify_wgsl_struct_layout(
                &wgsl,
                "P64DequantParams",
                core::mem::size_of::<P64DequantParams>(),
                core::mem::align_of::<P64DequantParams>(),
                &[
                    (
                        "element_count",
                        core::mem::offset_of!(P64DequantParams, element_count),
                    ),
                    (
                        "ggml_dtype",
                        core::mem::offset_of!(P64DequantParams, ggml_dtype),
                    ),
                ],
            )
            .expect("P64DequantParams layout matches WGSL");
        }
    }

    #[test]
    fn p64_slice_upload_with_descriptor_and_readback() {
        let dev = EtalonWebNnDevice::new_noop();
        let floats = [1.25f32, -2.5, 3.75, 4.0];
        let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
        let slice_ref = P64TensorSliceRef {
            name: "blk.0.attn_q.weight".to_string(),
            tensor_index: 0,
            byte_offset: 64,
            byte_len: bytes.len(),
            ggml_dtype: P64GgmlDType::F32,
            role_id: 2,
            manifold_idx: 0,
            rank: 2,
            dimensions: [2, 2, 1, 1],
        };
        let (data_buf, desc_buf, receipt) =
            upload_p64_slice_with_descriptor(&dev, &bytes, &slice_ref)
                .expect("p64 upload with descriptor");
        assert_eq!(receipt.uploaded_bytes, 16);
        assert_eq!(receipt.aligned_bytes, 16);
        assert_eq!(receipt.descriptor_words.u64_field(0), Some(64));
        assert_eq!(receipt.descriptor_words.u64_field(1), Some(16));

        let read_data = dev.read_buffer_bytes(&data_buf, 16).expect("read data buf");
        assert_eq!(read_data, bytes);

        let read_desc = dev.read_buffer_bytes(&desc_buf, 64).expect("read desc buf");
        assert_eq!(read_desc, bytemuck::bytes_of(&receipt.descriptor_words));
    }
}
