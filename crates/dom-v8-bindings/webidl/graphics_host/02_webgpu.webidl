// W3C WebGPU WebIDL slice for Worker 9C (graphics_host bundle, Etalon lifecycle).

typedef unsigned long GPUBufferUsageFlags;
typedef unsigned long GPUTextureUsageFlags;
typedef unsigned long GPUMapModeFlags;
typedef unsigned long GPUShaderStageFlags;
typedef unsigned long GPUColorWriteFlags;
typedef unsigned long long GPUSize64;
typedef unsigned long GPUFlagsConstant;

enum GPUPowerPreference {
  "low-power",
  "high-performance"
};

enum GPUFeatureName {
  "depth-clip-control",
  "depth32float-stencil8",
  "texture-compression-bc",
  "texture-compression-etc2",
  "texture-compression-astc",
  "timestamp-query",
  "indirect-first-instance",
  "shader-f16",
  "rg11b10ufloat-renderable",
  "bgra8unorm-storage",
  "float32-filterable",
  "dual-source-blending"
};

enum GPUTextureFormat {
  "r8unorm",
  "r8snorm",
  "r8uint",
  "r8sint",
  "r16uint",
  "r16sint",
  "r16float",
  "rg8unorm",
  "rg8snorm",
  "rg8uint",
  "rg8sint",
  "r32uint",
  "r32sint",
  "r32float",
  "rg16uint",
  "rg16sint",
  "rg16float",
  "rgba8unorm",
  "rgba8unorm-srgb",
  "rgba8snorm",
  "rgba8uint",
  "rgba8sint",
  "bgra8unorm",
  "bgra8unorm-srgb",
  "rgb10a2unorm",
  "rg32uint",
  "rg32sint",
  "rg32float",
  "rgba16uint",
  "rgba16sint",
  "rgba16float",
  "rgba32uint",
  "rgba32sint",
  "rgba32float",
  "depth16unorm",
  "depth24plus",
  "depth24plus-stencil8",
  "depth32float"
};

enum GPUTextureDimension {
  "1d",
  "2d",
  "3d"
};

enum GPUTextureViewDimension {
  "1d",
  "2d",
  "2d-array",
  "cube",
  "cube-array",
  "3d"
};

enum GPUTextureAspect {
  "all",
  "stencil-only",
  "depth-only"
};

enum GPUCanvasAlphaMode {
  "opaque",
  "premultiplied"
};

enum GPUErrorFilter {
  "validation",
  "out-of-memory",
  "internal"
};

enum GPUDeviceLostReason {
  "unknown",
  "destroyed"
};

enum GPUBufferMapState {
  "unmapped",
  "pending",
  "mapped"
};

enum GPUCompilationMessageType {
  "error",
  "warning",
  "info"
};

enum GPULoadOp {
  "load",
  "clear"
};

enum GPUStoreOp {
  "store",
  "discard"
};

enum GPUQueryType {
  "occlusion",
  "timestamp"
};

enum GPUPipelineErrorReason {
  "validation",
  "internal"
};

dictionary GPURequestAdapterOptions {
  GPUPowerPreference powerPreference;
  boolean forceFallbackAdapter = false;
  DOMString featureLevel = "core";
};

dictionary GPUDeviceDescriptor {
  DOMString label = "";
  sequence<GPUFeatureName> requiredFeatures = [];
  record<DOMString, GPUSize64> requiredLimits = {};
};

dictionary GPUBufferDescriptor {
  DOMString label = "";
  required GPUSize64 size;
  required GPUBufferUsageFlags usage;
  boolean mappedAtCreation = false;
};

dictionary GPUTextureDescriptor {
  DOMString label = "";
  required any size;
  unsigned long mipLevelCount = 1;
  unsigned long sampleCount = 1;
  GPUTextureDimension dimension = "2d";
  required GPUTextureFormat format;
  required GPUTextureUsageFlags usage;
  sequence<GPUTextureFormat> viewFormats = [];
};

dictionary GPUTextureViewDescriptor {
  DOMString label = "";
  GPUTextureFormat format;
  GPUTextureViewDimension dimension;
  GPUTextureUsageFlags usage = 0;
  GPUTextureAspect aspect = "all";
  unsigned long baseMipLevel = 0;
  unsigned long mipLevelCount;
  unsigned long baseArrayLayer = 0;
  unsigned long arrayLayerCount;
};

dictionary GPUShaderModuleDescriptor {
  DOMString label = "";
  required DOMString code;
};

dictionary GPUCanvasConfiguration {
  required GPUDevice device;
  required GPUTextureFormat format;
  GPUTextureUsageFlags usage = 16;
  sequence<GPUTextureFormat> viewFormats = [];
  PredefinedColorSpace colorSpace = "srgb";
  GPUCanvasAlphaMode alphaMode = "opaque";
};

interface GPUSupportedFeatures {
  readonly attribute unsigned long size;
  boolean has(DOMString value);
};

interface GPUSupportedLimits {
  readonly attribute unsigned long maxTextureDimension1D;
  readonly attribute unsigned long maxTextureDimension2D;
  readonly attribute unsigned long maxTextureDimension3D;
  readonly attribute unsigned long maxTextureArrayLayers;
  readonly attribute unsigned long maxBindGroups;
  readonly attribute unsigned long maxDynamicUniformBuffersPerPipelineLayout;
  readonly attribute unsigned long maxDynamicStorageBuffersPerPipelineLayout;
  readonly attribute unsigned long maxSampledTexturesPerShaderStage;
  readonly attribute unsigned long maxSamplersPerShaderStage;
  readonly attribute unsigned long maxStorageBuffersPerShaderStage;
  readonly attribute unsigned long maxStorageTexturesPerShaderStage;
  readonly attribute unsigned long maxUniformBuffersPerShaderStage;
  readonly attribute unsigned long long maxUniformBufferBindingSize;
  readonly attribute unsigned long long maxStorageBufferBindingSize;
  readonly attribute unsigned long maxVertexBuffers;
  readonly attribute unsigned long long maxBufferSize;
  readonly attribute unsigned long maxVertexAttributes;
  readonly attribute unsigned long maxVertexBufferArrayStride;
  readonly attribute unsigned long maxComputeWorkgroupStorageSize;
  readonly attribute unsigned long maxComputeInvocationsPerWorkgroup;
  readonly attribute unsigned long maxComputeWorkgroupSizeX;
  readonly attribute unsigned long maxComputeWorkgroupSizeY;
  readonly attribute unsigned long maxComputeWorkgroupSizeZ;
  readonly attribute unsigned long maxComputeWorkgroupsPerDimension;
};

interface GPUAdapterInfo {
  readonly attribute DOMString vendor;
  readonly attribute DOMString architecture;
  readonly attribute DOMString device;
  readonly attribute DOMString description;
};

interface WGSLLanguageFeatures {
  readonly attribute unsigned long size;
  boolean has(DOMString value);
};

interface GPUError {
  readonly attribute DOMString message;
};

interface GPUValidationError : GPUError {
  constructor(DOMString message);
};

interface GPUOutOfMemoryError : GPUError {
  constructor(DOMString message);
};

interface GPUInternalError : GPUError {
  constructor(DOMString message);
};

interface GPUPipelineError {
  constructor(optional DOMString message = "", object options);
  readonly attribute GPUPipelineErrorReason reason;
  readonly attribute DOMString message;
};

interface GPUUncapturedErrorEvent {
  constructor(DOMString type, object eventInitDict);
  readonly attribute GPUError error;
};

interface GPUDeviceLostInfo {
  readonly attribute GPUDeviceLostReason reason;
  readonly attribute DOMString message;
};

interface GPU {
  Promise<GPUAdapter?> requestAdapter(optional GPURequestAdapterOptions options = {});
  GPUTextureFormat getPreferredCanvasFormat();
  [SameObject] readonly attribute WGSLLanguageFeatures wgslLanguageFeatures;
};

interface GPUAdapter {
  [SameObject] readonly attribute GPUSupportedFeatures features;
  [SameObject] readonly attribute GPUSupportedLimits limits;
  [SameObject] readonly attribute GPUAdapterInfo info;
  readonly attribute boolean isFallbackAdapter;
  Promise<GPUDevice> requestDevice(optional GPUDeviceDescriptor descriptor = {});
};

interface GPUBuffer {
  attribute USVString label;
  readonly attribute GPUSize64 size;
  readonly attribute GPUBufferUsageFlags usage;
  readonly attribute GPUBufferMapState mapState;
  Promise<undefined> mapAsync(GPUMapModeFlags mode, optional GPUSize64 offset = 0, optional GPUSize64 size);
  ArrayBuffer getMappedRange(optional GPUSize64 offset = 0, optional GPUSize64 size);
  undefined unmap();
  undefined destroy();
};

interface GPUTextureView {
  attribute USVString label;
};

interface GPUTexture {
  attribute USVString label;
  readonly attribute unsigned long width;
  readonly attribute unsigned long height;
  readonly attribute unsigned long depthOrArrayLayers;
  readonly attribute unsigned long mipLevelCount;
  readonly attribute unsigned long sampleCount;
  readonly attribute GPUTextureDimension dimension;
  readonly attribute GPUTextureFormat format;
  readonly attribute GPUTextureUsageFlags usage;
  GPUTextureView createView(optional GPUTextureViewDescriptor descriptor = {});
  undefined destroy();
};

interface GPUExternalTexture {
  attribute USVString label;
};

interface GPUSampler {
  attribute USVString label;
};

interface GPUBindGroupLayout {
  attribute USVString label;
};

interface GPUPipelineLayout {
  attribute USVString label;
};

interface GPUBindGroup {
  attribute USVString label;
};

interface GPUCompilationMessage {
  readonly attribute DOMString message;
  readonly attribute GPUCompilationMessageType type;
  readonly attribute unsigned long long lineNum;
  readonly attribute unsigned long long linePos;
  readonly attribute unsigned long long offset;
  readonly attribute unsigned long long length;
};

interface GPUCompilationInfo {
  readonly attribute FrozenArray<GPUCompilationMessage> messages;
};

interface GPUShaderModule {
  attribute USVString label;
  Promise<GPUCompilationInfo> getCompilationInfo();
};

interface GPUComputePipeline {
  attribute USVString label;
  GPUBindGroupLayout getBindGroupLayout(unsigned long index);
};

interface GPURenderPipeline {
  attribute USVString label;
  GPUBindGroupLayout getBindGroupLayout(unsigned long index);
};

interface GPUCommandBuffer {
  attribute USVString label;
};

interface GPURenderPassEncoder {
  attribute USVString label;
  undefined setPipeline(GPURenderPipeline pipeline);
  undefined setBindGroup(unsigned long index, GPUBindGroup? bindGroup, optional sequence<unsigned long> dynamicOffsets = []);
  undefined setVertexBuffer(unsigned long slot, GPUBuffer? buffer, optional GPUSize64 offset = 0, optional GPUSize64 size);
  undefined setIndexBuffer(GPUBuffer buffer, DOMString indexFormat, optional GPUSize64 offset = 0, optional GPUSize64 size);
  undefined draw(unsigned long vertexCount, optional unsigned long instanceCount = 1, optional unsigned long firstVertex = 0, optional unsigned long firstInstance = 0);
  undefined drawIndexed(unsigned long indexCount, optional unsigned long instanceCount = 1, optional unsigned long firstIndex = 0, optional long baseVertex = 0, optional unsigned long firstInstance = 0);
  undefined drawIndirect(GPUBuffer indirectBuffer, GPUSize64 indirectOffset);
  undefined drawIndexedIndirect(GPUBuffer indirectBuffer, GPUSize64 indirectOffset);
  undefined setViewport(float x, float y, float width, float height, float minDepth, float maxDepth);
  undefined setScissorRect(unsigned long x, unsigned long y, unsigned long width, unsigned long height);
  undefined setBlendConstant(any color);
  undefined setStencilReference(unsigned long reference);
  undefined pushDebugGroup(USVString groupLabel);
  undefined popDebugGroup();
  undefined insertDebugMarker(USVString markerLabel);
  undefined end();
};

interface GPUComputePassEncoder {
  attribute USVString label;
  undefined setPipeline(GPUComputePipeline pipeline);
  undefined setBindGroup(unsigned long index, GPUBindGroup? bindGroup, optional sequence<unsigned long> dynamicOffsets = []);
  undefined dispatchWorkgroups(unsigned long workgroupCountX, optional unsigned long workgroupCountY = 1, optional unsigned long workgroupCountZ = 1);
  undefined dispatchWorkgroupsIndirect(GPUBuffer indirectBuffer, GPUSize64 indirectOffset);
  undefined pushDebugGroup(USVString groupLabel);
  undefined popDebugGroup();
  undefined insertDebugMarker(USVString markerLabel);
  undefined end();
};

interface GPURenderBundle {
  attribute USVString label;
};

interface GPURenderBundleEncoder {
  attribute USVString label;
  undefined setPipeline(GPURenderPipeline pipeline);
  undefined setBindGroup(unsigned long index, GPUBindGroup? bindGroup, optional sequence<unsigned long> dynamicOffsets = []);
  undefined setVertexBuffer(unsigned long slot, GPUBuffer? buffer, optional GPUSize64 offset = 0, optional GPUSize64 size);
  undefined setIndexBuffer(GPUBuffer buffer, DOMString indexFormat, optional GPUSize64 offset = 0, optional GPUSize64 size);
  undefined draw(unsigned long vertexCount, optional unsigned long instanceCount = 1, optional unsigned long firstVertex = 0, optional unsigned long firstInstance = 0);
  undefined drawIndexed(unsigned long indexCount, optional unsigned long instanceCount = 1, optional unsigned long firstIndex = 0, optional long baseVertex = 0, optional unsigned long firstInstance = 0);
  GPURenderBundle finish(optional object descriptor = {});
};

interface GPUCommandEncoder {
  attribute USVString label;
  GPURenderPassEncoder beginRenderPass(object descriptor);
  GPUComputePassEncoder beginComputePass(optional object descriptor = {});
  undefined copyBufferToBuffer(GPUBuffer source, GPUSize64 sourceOffset, GPUBuffer destination, GPUSize64 destinationOffset, GPUSize64 size);
  undefined copyBufferToTexture(object source, object destination, any copySize);
  undefined copyTextureToBuffer(object source, object destination, any copySize);
  undefined copyTextureToTexture(object source, object destination, any copySize);
  undefined clearBuffer(GPUBuffer buffer, optional GPUSize64 offset = 0, optional GPUSize64 size);
  undefined resolveQuerySet(GPUQuerySet querySet, unsigned long firstQuery, unsigned long queryCount, GPUBuffer destination, GPUSize64 destinationOffset);
  undefined pushDebugGroup(USVString groupLabel);
  undefined popDebugGroup();
  undefined insertDebugMarker(USVString markerLabel);
  GPUCommandBuffer finish(optional object descriptor = {});
};

interface GPUQuerySet {
  attribute USVString label;
  readonly attribute GPUQueryType type;
  readonly attribute unsigned long count;
  undefined destroy();
};

interface GPUQueue {
  attribute USVString label;
  undefined submit(sequence<GPUCommandBuffer> commandBuffers);
  Promise<undefined> onSubmittedWorkDone();
  undefined writeBuffer(GPUBuffer buffer, GPUSize64 bufferOffset, BufferSource data, optional GPUSize64 dataOffset = 0, optional GPUSize64 size);
  undefined writeTexture(object destination, BufferSource data, object dataLayout, any size);
};

interface GPUDevice {
  attribute USVString label;
  [SameObject] readonly attribute GPUSupportedFeatures features;
  [SameObject] readonly attribute GPUSupportedLimits limits;
  [SameObject] readonly attribute GPUQueue queue;
  readonly attribute Promise<GPUDeviceLostInfo> lost;
  readonly attribute any onuncapturederror;
  undefined destroy();
  GPUBuffer createBuffer(GPUBufferDescriptor descriptor);
  GPUTexture createTexture(GPUTextureDescriptor descriptor);
  GPUSampler createSampler(optional object descriptor = {});
  GPUExternalTexture importExternalTexture(object descriptor);
  GPUBindGroupLayout createBindGroupLayout(object descriptor);
  GPUPipelineLayout createPipelineLayout(object descriptor);
  GPUBindGroup createBindGroup(object descriptor);
  GPUShaderModule createShaderModule(GPUShaderModuleDescriptor descriptor);
  GPUComputePipeline createComputePipeline(object descriptor);
  GPURenderPipeline createRenderPipeline(object descriptor);
  Promise<GPUComputePipeline> createComputePipelineAsync(object descriptor);
  Promise<GPURenderPipeline> createRenderPipelineAsync(object descriptor);
  GPUCommandEncoder createCommandEncoder(optional object descriptor = {});
  GPURenderBundleEncoder createRenderBundleEncoder(object descriptor);
  GPUQuerySet createQuerySet(object descriptor);
  undefined pushErrorScope(GPUErrorFilter filter);
  Promise<GPUError?> popErrorScope();
};

interface GPUCanvasContext {
  readonly attribute object canvas;
  undefined configure(GPUCanvasConfiguration configuration);
  undefined unconfigure();
  GPUCanvasConfiguration? getConfiguration();
  GPUTexture getCurrentTexture();
};

interface GPUBufferUsage {
  const unsigned long MAP_READ = 1;
  const unsigned long MAP_WRITE = 2;
  const unsigned long COPY_SRC = 4;
  const unsigned long COPY_DST = 8;
  const unsigned long INDEX = 16;
  const unsigned long VERTEX = 32;
  const unsigned long UNIFORM = 64;
  const unsigned long STORAGE = 128;
  const unsigned long INDIRECT = 256;
  const unsigned long QUERY_RESOLVE = 512;
};

interface GPUMapMode {
  const unsigned long READ = 1;
  const unsigned long WRITE = 2;
};

interface GPUTextureUsage {
  const unsigned long COPY_SRC = 1;
  const unsigned long COPY_DST = 2;
  const unsigned long TEXTURE_BINDING = 4;
  const unsigned long STORAGE_BINDING = 8;
  const unsigned long RENDER_ATTACHMENT = 16;
  const unsigned long TRANSIENT_ATTACHMENT = 32;
};

interface GPUShaderStage {
  const unsigned long VERTEX = 1;
  const unsigned long FRAGMENT = 2;
  const unsigned long COMPUTE = 4;
};

interface GPUColorWrite {
  const unsigned long RED = 1;
  const unsigned long GREEN = 2;
  const unsigned long BLUE = 4;
  const unsigned long ALPHA = 8;
  const unsigned long ALL = 15;
};
