// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Keep successful maps only after their response has reached the content side.

use std::ops::Range;
use std::sync::Arc;
use etalon_core::resource::{Buffer, BufferAccessError};

pub(crate) struct MapDelivery(Option<Arc<Buffer>>);

impl MapDelivery {
    /// Construct only after Etalon reports a successful map. A failed map must
    /// never unmap another request's existing mapping.
    pub(crate) fn new(buffer: Arc<Buffer>) -> Self {
        Self(Some(buffer))
    }

    pub(crate) fn delivered(mut self) {
        self.0.take();
    }
}

impl Drop for MapDelivery {
    fn drop(&mut self) {
        if let Some(buffer) = &self.0 {
            buffer.unmap();
        }
    }
}

/// Validate IPC sizes against the actual resource before allocation or slicing.
pub(crate) fn mapping_range(
    actual_size: u64,
    claimed_size: u64,
    offset: u64,
    size: Option<u64>,
) -> Result<Range<usize>, BufferAccessError> {
    if actual_size != claimed_size {
        return Err(BufferAccessError::Failed);
    }
    let end = match size {
        Some(size) => offset.checked_add(size).ok_or(BufferAccessError::Failed)?,
        None => actual_size,
    };
    if offset > end || end > actual_size {
        return Err(BufferAccessError::Failed);
    }
    let start = usize::try_from(offset).map_err(|_| BufferAccessError::Failed)?;
    let end = usize::try_from(end).map_err(|_| BufferAccessError::Failed)?;
    Ok(start..end)
}

/// Copy an IPC write while the canonical mapping guard keeps its storage live.
pub(crate) fn write_mapped_bytes(
    buffer: &Arc<Buffer>,
    bytes: &[u8],
    range: Range<u64>,
) -> Result<(), BufferAccessError> {
    let size = range
        .end
        .checked_sub(range.start)
        .ok_or(BufferAccessError::Failed)?;
    let byte_range = mapping_range(buffer.size(), bytes.len() as u64, range.start, Some(size))?;
    let source = bytes.get(byte_range).ok_or(BufferAccessError::Failed)?;
    let mapping = buffer.get_mapped_range(range.start, Some(size))?;
    if mapping.len() != source.len() as u64 {
        return Err(BufferAccessError::Failed);
    }
    // SAFETY: the live canonical mapping pins this validated write-only range
    // until the copy completes. No pointer or slice outlives the guard.
    let mut target = unsafe {
        etalon_types::WriteOnly::new(std::ptr::NonNull::slice_from_raw_parts(
            mapping.ptr(),
            source.len(),
        ))
    };
    target.copy_from_slice(source);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::mapping_range;

    #[test]
    fn ipc_sizes_cannot_expand_truncate_or_overflow_the_actual_mapping() {
        assert_eq!(mapping_range(16, 16, 8, Some(8)).unwrap(), 8..16);
        assert_eq!(mapping_range(16, 16, 8, None).unwrap(), 8..16);
        assert!(mapping_range(16, 8, 0, Some(8)).is_err());
        assert!(mapping_range(16, 32, 0, Some(8)).is_err());
        assert!(mapping_range(16, 16, 17, None).is_err());
        assert!(mapping_range(16, 16, 8, Some(12)).is_err());
        assert!(mapping_range(u64::MAX, u64::MAX, u64::MAX - 3, Some(8)).is_err());
    }
}
