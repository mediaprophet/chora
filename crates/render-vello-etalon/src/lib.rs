#![cfg_attr(not(feature = "native-shared-handles"), forbid(unsafe_code))]
#![cfg_attr(feature = "native-shared-handles", deny(unsafe_code))]
//! Clean-room zero-copy GPU compositor, Etalon WebGPU lifecycle owner, `VelloDrawTarget`,
//! bounded raster decoders, and headless PNG pixel-diff harness.

pub mod canvas_context;
pub mod compositor;
pub mod images;
pub mod lifecycle;
pub mod pixel_diff;
pub mod scene;
pub mod vello_target;

pub use canvas_context::{
    CanvasConfigError, CanvasConfiguration, GpuCanvasContext, PRESENTATION_BUFFER_COUNT,
    PresentationResult, StagingRingSlot,
};
#[cfg(feature = "native-shared-handles")]
pub use compositor::shared_handle_ffi;
pub use compositor::{EtalonSurfacePresenter, SurfaceSlot};
pub use images::{
    DecodedImage, ImageDecodeError, RasterImageFormat, decode_gif_first_frame, decode_image_auto,
    decode_jpeg, decode_png, decode_webp,
};
pub use lifecycle::{
    ClosedDeviceFactory, ContentIdentityHub, DeviceScope, GpuOwnerLoop, MapDeliveryGuard,
    MapValidationError, OwnerQueue, OwnerQueueSignal, PipelineAsyncOutcome, WebGpuOwnerMsg,
    classify_error_type, classify_etalon_error, from_remote_id,
    materialize_invalid_bind_group_layout, materialize_invalid_external_texture,
    materialize_invalid_texture_view, to_remote_id, validate_mapping_range, write_mapped_bytes,
};
pub use pixel_diff::{
    PixelDiffReport, compare_rgba_against_golden_png, diff_rgba8, encode_rgba8_png,
};
pub use scene::{
    ActiveRenderBackend, CompositorRenderer, GlyphRunShaper, RenderBackendPolicy, RenderError,
    RenderedFrame, ShapedFontRun, composite_rgba8_blend, display_list_to_vello_scene,
    paint_display_list, rgba8_to_image_data, to_kurbo_rect, to_peniko_blend_mode, to_peniko_color,
    unpremultiply_rgba8,
};
pub use vello_target::{VelloDrawTarget, aligned_bytes_per_row};
