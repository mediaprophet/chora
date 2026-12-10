// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Canonical Etalon types shared by the GPU owner and browser IPC.

pub mod markers {
    pub use etalon_core_remote_types::id::markers::{
        Adapter, BindGroup, BindGroupLayout, Buffer, CommandBuffer, CommandEncoder,
        ComputePassEncoder, ComputePipeline, Device, ExternalTexture, PipelineLayout, QuerySet,
        Queue, RenderBundle, RenderBundleEncoder, RenderPassEncoder, RenderPipeline, Sampler,
        ShaderModule, Texture, TextureView,
    };
}
pub mod id {
    pub use etalon_core_remote_types::id::{
        AdapterId, BindGroupId, BindGroupLayoutId, BufferId, CommandBufferId, CommandEncoderId,
        ComputePassEncoderId, ComputePipelineId, DeviceId, ExternalTextureId, PipelineLayoutId,
        QuerySetId, QueueId, RenderBundleEncoderId, RenderBundleId, RenderPassEncoderId,
        RenderPipelineId, SamplerId, ShaderModuleId, TextureId, TextureViewId,
    };
}
pub use etalon_core_remote_types::Label;
pub use etalon_core_remote_types::binding_model::{
    BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor, BindGroupLayoutEntry,
    BindingResource, BufferBinding, BufferBindingLayout, SamplerBindingLayout,
    StorageTextureBindingLayout, TextureBindingLayout,
};
pub use etalon_core_remote_types::encoders::{
    ComputePassDescriptor, LoadOp, PassChannel, PassTimestampWrites, RenderBundleDescriptor,
    RenderBundleEncoderDescriptor, RenderPassColorAttachment, RenderPassDepthStencilAttachment,
    RenderPassDescriptor, TexelCopyBufferInfo, TexelCopyTextureInfo,
};
pub use etalon_core_remote_types::ffi::FfiOption;
pub use etalon_types::MapMode as HostMap;

pub fn ffi_option<T>(value: Option<T>) -> FfiOption<T> {
    match value {
        Some(value) => FfiOption::Some(value),
        None => FfiOption::None,
    }
}
pub use etalon_core_remote_types::BufferMapError as BufferAccessError;
pub use etalon_core_remote_types::ImplementedLanguageExtension;
pub use etalon_core_remote_types::RequestAdapterOptions;
pub use etalon_core_remote_types::identity::IdentityManager;
pub use etalon_core_remote_types::pipelines::{
    ComputePipelineDescriptor, FragmentState, ProgrammableStageDescriptor,
    RenderPipelineDescriptor, VertexBufferLayout, VertexState,
};
pub use etalon_core_remote_types::{
    BufferDescriptor, PipelineLayoutDescriptor, QuerySetDescriptor, SamplerDescriptor,
    ShaderModuleDescriptor, TextureDescriptor, TextureViewDescriptor,
};
pub use etalon_types::{
    AdapterInfo, AddressMode, AstcBlock, AstcChannel, BindingType, BlendComponent, BlendFactor,
    BlendOperation, BlendState, BufferAddress, BufferBindingType, BufferSize,
    BufferUsagesWebGPU as BufferUsages, COPY_BUFFER_ALIGNMENT, Color, ColorTargetState,
    ColorWrites, CommandBufferDescriptor, CommandEncoderDescriptor, CompareFunction,
    DepthBiasState, DepthStencilState, DeviceDescriptor, DeviceType, ExperimentalFeatures,
    Extent3d, Face, Features, FilterMode, FrontFace, ImageSubresourceRange, IndexFormat, Limits,
    MAP_ALIGNMENT, MemoryHints, MipmapFilterMode, MultisampleState, Origin2d, Origin3d,
    PowerPreference, PredefinedColorSpace, PrimitiveState, PrimitiveTopology, QueryType,
    RenderBundleDepthStencil, SamplerBindingType, ShaderStagesWebGPU as ShaderStages,
    StencilFaceState, StencilOperation, StencilState, StorageTextureAccess, StoreOp,
    TexelCopyBufferLayout, TextureAspect, TextureDimension, TextureFormat, TextureSampleType,
    TextureUsages, TextureViewDimension, Trace, VertexAttribute, VertexFormat, VertexStepMode,
};
