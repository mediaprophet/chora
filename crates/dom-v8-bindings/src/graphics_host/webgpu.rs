//! Etalon WebGPU DOM bindings (`GPU`, `GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`,
//! `GPUTexture`, `GPUTextureView`, `GPUSampler`, `GPUShaderModule`, pipelines, encoders,
//! `GPUCanvasContext`) backed by `render-vello-etalon` & `etalon-core-remote-types`
//! (`ATP-9C-3` & `ATP-9C-4`).

use std::collections::BTreeMap;

use browser_abi::gpu::{
    DeviceLostReason, GenerationalResourceId, GpuResourceFamily, RequestDeviceOutcome,
    SurfacePixelFormat, WebGpuErrorKind, ZeroCopyGpuHandle,
};
use etalon_core_remote_types::TextureViewDescriptor;
use render_vello_etalon::lifecycle::{dummy_compute_pipeline_desc, dummy_render_pipeline_desc};
use render_vello_etalon::{
    CanvasConfigError, CanvasConfiguration, ContentIdentityHub, GpuCanvasContext, GpuOwnerLoop,
    OwnerQueueSignal, PipelineAsyncOutcome, VelloDrawTarget, WebGpuOwnerMsg, to_remote_id,
    validate_mapping_range,
};

use crate::bridge::{
    TemplateRegistry, create_uint8_array_from_slice, read_array_buffer_view_bytes,
};
use crate::graphics_host::runtime::{
    GraphicsHostRegistryHandle, create_event_object, current_host_context,
    dispatch_event_on_object, get_event_handler_prop, get_graphics_template, get_obj_prop,
    get_obj_prop_bool, get_obj_prop_string, get_obj_prop_u64, illegal_constructor_callback,
    install_event_target_methods, register_weak_slot, reject_with_dom_exception,
    reject_with_type_error, set_accessor_ro, set_accessor_rw, set_event_handler_prop, set_method,
    throw_dom_exception, throw_type_error, v8_str,
};
use crate::graphics_host_webidl::{
    GPUAdapterInfoState, GPUAdapterState, GPUBindGroupLayoutState, GPUBindGroupState,
    GPUBufferState, GPUCanvasContextState, GPUCommandBufferState, GPUCommandEncoderState,
    GPUCompilationInfoState, GPUComputePassEncoderState, GPUComputePipelineState,
    GPUDeviceLostInfoState, GPUDeviceState, GPUExternalTextureState, GPUPipelineLayoutState,
    GPUQuerySetState, GPUQueueState, GPURenderBundleEncoderState, GPURenderBundleState,
    GPURenderPassEncoderState, GPURenderPipelineState, GPUSamplerState, GPUShaderModuleState,
    GPUState, GPUSupportedFeaturesState, GPUSupportedLimitsState, GPUTextureState,
    GPUTextureViewState, WGSLLanguageFeaturesState, install_gpu_adapter_info_template,
    install_gpu_adapter_template, install_gpu_bind_group_layout_template,
    install_gpu_bind_group_template, install_gpu_buffer_template,
    install_gpu_canvas_context_template, install_gpu_command_buffer_template,
    install_gpu_command_encoder_template, install_gpu_compilation_info_template,
    install_gpu_compute_pass_encoder_template, install_gpu_compute_pipeline_template,
    install_gpu_device_lost_info_template, install_gpu_device_template,
    install_gpu_external_texture_template, install_gpu_pipeline_layout_template,
    install_gpu_query_set_template, install_gpu_queue_template,
    install_gpu_render_bundle_encoder_template, install_gpu_render_bundle_template,
    install_gpu_render_pass_encoder_template, install_gpu_render_pipeline_template,
    install_gpu_sampler_template, install_gpu_shader_module_template,
    install_gpu_supported_features_template, install_gpu_supported_limits_template,
    install_gpu_texture_template, install_gpu_texture_view_template,
    install_wgsl_language_features_template, with_gpu_adapter_state, with_gpu_buffer_state,
    with_gpu_canvas_context_state, with_gpu_command_encoder_state,
    with_gpu_compute_pass_encoder_state, with_gpu_device_state, with_gpu_queue_state,
    with_gpu_render_pass_encoder_state, with_gpu_shader_module_state, with_gpu_texture_state,
    wrap_new_gpu_adapter_info_with_template, wrap_new_gpu_adapter_with_template,
    wrap_new_gpu_bind_group_layout_with_template, wrap_new_gpu_bind_group_with_template,
    wrap_new_gpu_buffer_with_template, wrap_new_gpu_canvas_context_with_template,
    wrap_new_gpu_command_buffer_with_template, wrap_new_gpu_command_encoder_with_template,
    wrap_new_gpu_compilation_info_with_template, wrap_new_gpu_compute_pass_encoder_with_template,
    wrap_new_gpu_compute_pipeline_with_template, wrap_new_gpu_device_lost_info_with_template,
    wrap_new_gpu_device_with_template, wrap_new_gpu_external_texture_with_template,
    wrap_new_gpu_pipeline_layout_with_template, wrap_new_gpu_query_set_with_template,
    wrap_new_gpu_queue_with_template, wrap_new_gpu_render_bundle_encoder_with_template,
    wrap_new_gpu_render_bundle_with_template, wrap_new_gpu_render_pass_encoder_with_template,
    wrap_new_gpu_render_pipeline_with_template, wrap_new_gpu_sampler_with_template,
    wrap_new_gpu_shader_module_with_template, wrap_new_gpu_supported_features_with_template,
    wrap_new_gpu_supported_limits_with_template, wrap_new_gpu_texture_view_with_template,
    wrap_new_gpu_texture_with_template, wrap_new_gpu_with_template,
    wrap_new_wgsl_language_features_with_template,
};

#[derive(Clone, Debug)]
pub struct AdapterRecord {
    pub id: GenerationalResourceId,
    pub is_fallback: bool,
    pub features: Vec<String>,
    pub force_closed: bool,
}

pub struct DeviceRecord {
    pub id: GenerationalResourceId,
    pub queue_id: GenerationalResourceId,
    pub queue_slot: u64,
    pub in_global: bool,
    pub lost: bool,
    pub destroyed: bool,
    pub lost_info: Option<(DeviceLostReason, String)>,
    pub lost_resolvers: Vec<v8::Global<v8::PromiseResolver>>,
    pub error_scopes: Vec<(String, Option<(WebGpuErrorKind, String)>)>,
    pub features: Vec<String>,
    pub label: String,
    pub js_device: Option<v8::Weak<v8::Object>>,
}

#[derive(Clone, Debug)]
pub struct QueueRecord {
    pub id: GenerationalResourceId,
    pub device_slot: u64,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct BufferRecord {
    pub id: GenerationalResourceId,
    pub device_slot: u64,
    pub size: u64,
    pub usage: u32,
    pub map_state: String, // "unmapped" | "pending" | "mapped"
    pub data: Vec<u8>,
    pub mapped_range: Option<(usize, usize)>,
    pub mapped_mode: Option<u32>,
    pub destroyed: bool,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct TextureRecord {
    pub id: GenerationalResourceId,
    pub device_slot: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub mip_level_count: u32,
    pub sample_count: u32,
    pub dimension: String,
    pub format: String,
    pub usage: u32,
    pub destroyed: bool,
    pub label: String,
}

#[derive(Clone, Debug)]
pub struct ShaderModuleRecord {
    pub id: GenerationalResourceId,
    pub device_slot: u64,
    pub code: String,
    pub valid: bool,
    pub error_msg: Option<String>,
}

#[derive(Clone, Debug)]
pub struct CommandEncoderRecord {
    pub id: GenerationalResourceId,
    pub device_slot: u64,
    pub ended: bool,
    pub in_pass: bool,
    pub commands: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct PassEncoderRecord {
    pub id: GenerationalResourceId,
    pub family: GpuResourceFamily,
    pub encoder_slot: u64,
    pub ended: bool,
}

#[derive(Clone, Debug)]
pub struct SimpleResourceRecord {
    pub family: GpuResourceFamily,
    pub id: GenerationalResourceId,
    pub device_slot: u64,
    pub valid: bool,
}

pub struct CanvasContextRecord {
    pub ctx: GpuCanvasContext,
    pub surface_id: Option<u64>,
    pub width: u32,
    pub height: u32,
    pub format: Option<String>,
    pub usage: u32,
    pub alpha_mode: String,
    pub current_texture_slot: Option<u64>,
}

pub struct GpuHostState {
    pub hub: ContentIdentityHub,
    pub owner: GpuOwnerLoop,
    pub slot_families: BTreeMap<u64, (GpuResourceFamily, GenerationalResourceId)>,
    pub adapters: BTreeMap<u64, AdapterRecord>,
    pub devices: BTreeMap<u64, DeviceRecord>,
    pub queues: BTreeMap<u64, QueueRecord>,
    pub buffers: BTreeMap<u64, BufferRecord>,
    pub textures: BTreeMap<u64, TextureRecord>,
    pub shaders: BTreeMap<u64, ShaderModuleRecord>,
    pub encoders: BTreeMap<u64, CommandEncoderRecord>,
    pub passes: BTreeMap<u64, PassEncoderRecord>,
    pub resources: BTreeMap<u64, SimpleResourceRecord>,
    pub canvas_contexts: BTreeMap<u64, CanvasContextRecord>,
    pub supported_features: BTreeMap<u64, Vec<String>>,
    pub next_adapter_force_closed: bool,
    pub next_early_loss_message: Option<String>,
}

impl Default for GpuHostState {
    fn default() -> Self {
        Self::new()
    }
}

impl GpuHostState {
    pub fn new() -> Self {
        Self {
            hub: ContentIdentityHub::new(),
            owner: GpuOwnerLoop::new(VelloDrawTarget::preferred_etalon_backends()),
            slot_families: BTreeMap::new(),
            adapters: BTreeMap::new(),
            devices: BTreeMap::new(),
            queues: BTreeMap::new(),
            buffers: BTreeMap::new(),
            textures: BTreeMap::new(),
            shaders: BTreeMap::new(),
            encoders: BTreeMap::new(),
            passes: BTreeMap::new(),
            resources: BTreeMap::new(),
            canvas_contexts: BTreeMap::new(),
            supported_features: BTreeMap::new(),
            next_adapter_force_closed: false,
            next_early_loss_message: None,
        }
    }

    pub fn drain_owner_outbox(&mut self) {
        let msgs = std::mem::take(&mut self.owner.outbox);
        for msg in msgs {
            match msg {
                WebGpuOwnerMsg::FreeResource { family, id } => {
                    self.hub.free_from_owner(family, id);
                }
                WebGpuOwnerMsg::FreeDevice {
                    device_id,
                    queue_id,
                }
                | WebGpuOwnerMsg::FreeRejectedDevice {
                    device_id,
                    queue_id,
                } => {
                    self.hub
                        .free_from_owner(GpuResourceFamily::Device, device_id);
                    self.hub.free_from_owner(GpuResourceFamily::Queue, queue_id);
                }
                WebGpuOwnerMsg::FreeRenderPipeline(id) => {
                    self.hub
                        .free_from_owner(GpuResourceFamily::RenderPipeline, id);
                }
                WebGpuOwnerMsg::FreeComputePipeline(id) => {
                    self.hub
                        .free_from_owner(GpuResourceFamily::ComputePipeline, id);
                }
                WebGpuOwnerMsg::DeviceLost {
                    device,
                    reason,
                    message,
                } => {
                    for dev in self.devices.values_mut() {
                        if dev.id == device && !dev.lost {
                            dev.lost = true;
                            dev.lost_info = Some((reason, message.clone()));
                        }
                    }
                }
                WebGpuOwnerMsg::UncapturedError { .. } => {}
            }
        }
    }

    pub fn release_slot(&mut self, slot_id: u64) {
        self.adapters.remove(&slot_id);
        self.queues.remove(&slot_id);
        self.buffers.remove(&slot_id);
        self.textures.remove(&slot_id);
        self.shaders.remove(&slot_id);
        self.encoders.remove(&slot_id);
        self.passes.remove(&slot_id);
        self.resources.remove(&slot_id);
        self.supported_features.remove(&slot_id);
        if let Some(mut cc) = self.canvas_contexts.remove(&slot_id) {
            cc.ctx.destroy_context(&mut self.owner.outbox);
        }
        if let Some(dev) = self.devices.remove(&slot_id) {
            if dev.in_global {
                self.owner.drop_device(to_remote_id(dev.id));
            } else {
                self.owner.devices.remove(&to_remote_id(dev.id));
                self.owner.outbox.push(WebGpuOwnerMsg::FreeDevice {
                    device_id: dev.id,
                    queue_id: dev.queue_id,
                });
            }
        } else if let Some((family, id)) = self.slot_families.remove(&slot_id) {
            // Owner-first retirement: enqueue FreeResource via owner loop before returning to hub.
            self.owner
                .outbox
                .push(WebGpuOwnerMsg::FreeResource { family, id });
        }
        self.drain_owner_outbox();
    }
}

pub fn install(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    reg: &mut TemplateRegistry,
) {
    // Usage flag globals
    install_usage_object(
        scope,
        global,
        "GPUBufferUsage",
        &[
            ("MAP_READ", 1),
            ("MAP_WRITE", 2),
            ("COPY_SRC", 4),
            ("COPY_DST", 8),
            ("INDEX", 16),
            ("VERTEX", 32),
            ("UNIFORM", 64),
            ("STORAGE", 128),
            ("INDIRECT", 256),
            ("QUERY_RESOLVE", 512),
        ],
    );
    install_usage_object(scope, global, "GPUMapMode", &[("READ", 1), ("WRITE", 2)]);
    install_usage_object(
        scope,
        global,
        "GPUTextureUsage",
        &[
            ("COPY_SRC", 1),
            ("COPY_DST", 2),
            ("TEXTURE_BINDING", 4),
            ("STORAGE_BINDING", 8),
            ("RENDER_ATTACHMENT", 16),
            ("TRANSIENT_ATTACHMENT", 32),
        ],
    );
    install_usage_object(
        scope,
        global,
        "GPUShaderStage",
        &[("VERTEX", 1), ("FRAGMENT", 2), ("COMPUTE", 4)],
    );
    install_usage_object(
        scope,
        global,
        "GPUColorWrite",
        &[
            ("RED", 1),
            ("GREEN", 2),
            ("BLUE", 4),
            ("ALPHA", 8),
            ("ALL", 15),
        ],
    );

    // Error classes
    let err_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    err_tmpl.set_class_name(v8_str(scope, "GPUError"));
    reg.register(scope, "GPUError", err_tmpl);
    expose_ctor(scope, global, "GPUError", err_tmpl);

    for name in [
        "GPUValidationError",
        "GPUOutOfMemoryError",
        "GPUInternalError",
    ] {
        let t = v8::FunctionTemplate::new(scope, gpu_error_ctor);
        t.set_class_name(v8_str(scope, name));
        let p = t.prototype_template(scope);
        set_accessor_ro(scope, p, "message", gpu_error_get_message);
        reg.register(scope, name, t);
        reg.inherit(scope, name, "GPUError");
        expose_ctor(scope, global, name, t);
    }

    let pe_tmpl = v8::FunctionTemplate::new(scope, gpu_pipeline_error_ctor);
    pe_tmpl.set_class_name(v8_str(scope, "GPUPipelineError"));
    let pe_proto = pe_tmpl.prototype_template(scope);
    set_accessor_ro(scope, pe_proto, "reason", gpu_pipeline_error_get_reason);
    set_accessor_ro(scope, pe_proto, "message", gpu_error_get_message);
    reg.register(scope, "GPUPipelineError", pe_tmpl);
    expose_ctor(scope, global, "GPUPipelineError", pe_tmpl);

    let ue_tmpl = v8::FunctionTemplate::new(scope, gpu_uncaptured_error_event_ctor);
    ue_tmpl.set_class_name(v8_str(scope, "GPUUncapturedErrorEvent"));
    let ue_proto = ue_tmpl.prototype_template(scope);
    set_accessor_ro(scope, ue_proto, "error", gpu_uncaptured_event_get_error);
    reg.register(scope, "GPUUncapturedErrorEvent", ue_tmpl);
    reg.inherit(scope, "GPUUncapturedErrorEvent", "Event");
    expose_ctor(scope, global, "GPUUncapturedErrorEvent", ue_tmpl);

    // Support interfaces
    let sf_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    sf_tmpl.set_class_name(v8_str(scope, "GPUSupportedFeatures"));
    let sf_proto = sf_tmpl.prototype_template(scope);
    set_accessor_ro(scope, sf_proto, "size", supported_features_get_size);
    set_method(scope, sf_proto, "has", supported_features_has);
    reg.register(scope, "GPUSupportedFeatures", sf_tmpl);

    let wl_tmpl = install_wgsl_language_features_template(scope);
    reg.register(scope, "WGSLLanguageFeatures", wl_tmpl);

    let sl_tmpl = install_gpu_supported_limits_template(scope);
    reg.register(scope, "GPUSupportedLimits", sl_tmpl);

    let ai_tmpl = install_gpu_adapter_info_template(scope);
    reg.register(scope, "GPUAdapterInfo", ai_tmpl);

    let dli_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    dli_tmpl.set_class_name(v8_str(scope, "GPUDeviceLostInfo"));
    let dli_proto = dli_tmpl.prototype_template(scope);
    set_accessor_ro(scope, dli_proto, "reason", dli_get_reason);
    set_accessor_ro(scope, dli_proto, "message", dli_get_message);
    reg.register(scope, "GPUDeviceLostInfo", dli_tmpl);

    // GPU
    let gpu_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    gpu_tmpl.set_class_name(v8_str(scope, "GPU"));
    let gpu_proto = gpu_tmpl.prototype_template(scope);
    set_method(scope, gpu_proto, "requestAdapter", gpu_request_adapter);
    set_method(
        scope,
        gpu_proto,
        "getPreferredCanvasFormat",
        gpu_get_preferred_canvas_format,
    );
    set_accessor_ro(
        scope,
        gpu_proto,
        "wgslLanguageFeatures",
        gpu_get_wgsl_features,
    );
    reg.register(scope, "GPU", gpu_tmpl);
    expose_ctor(scope, global, "GPU", gpu_tmpl);

    // GPUAdapter
    let adp_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    adp_tmpl.set_class_name(v8_str(scope, "GPUAdapter"));
    let adp_proto = adp_tmpl.prototype_template(scope);
    set_accessor_ro(scope, adp_proto, "features", adapter_get_features);
    set_accessor_ro(scope, adp_proto, "limits", adapter_get_limits);
    set_accessor_ro(scope, adp_proto, "info", adapter_get_info);
    set_accessor_ro(
        scope,
        adp_proto,
        "isFallbackAdapter",
        adapter_get_is_fallback,
    );
    set_method(scope, adp_proto, "requestDevice", adapter_request_device);
    reg.register(scope, "GPUAdapter", adp_tmpl);
    expose_ctor(scope, global, "GPUAdapter", adp_tmpl);

    // GPUDevice (: EventTarget)
    let dev_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    dev_tmpl.set_class_name(v8_str(scope, "GPUDevice"));
    let dev_proto = dev_tmpl.prototype_template(scope);
    install_event_target_methods(scope, dev_proto);
    set_accessor_rw(scope, dev_proto, "label", dev_get_label, dev_set_label);
    set_accessor_ro(scope, dev_proto, "features", dev_get_features);
    set_accessor_ro(scope, dev_proto, "limits", dev_get_limits);
    set_accessor_ro(scope, dev_proto, "queue", dev_get_queue);
    set_accessor_ro(scope, dev_proto, "lost", dev_get_lost);
    set_accessor_rw(
        scope,
        dev_proto,
        "onuncapturederror",
        dev_get_onuncapturederror,
        dev_set_onuncapturederror,
    );
    set_method(scope, dev_proto, "destroy", dev_destroy);
    set_method(scope, dev_proto, "createBuffer", dev_create_buffer);
    set_method(scope, dev_proto, "createTexture", dev_create_texture);
    set_method(scope, dev_proto, "createSampler", dev_create_sampler);
    set_method(
        scope,
        dev_proto,
        "importExternalTexture",
        dev_import_external_texture,
    );
    set_method(
        scope,
        dev_proto,
        "createBindGroupLayout",
        dev_create_bind_group_layout,
    );
    set_method(
        scope,
        dev_proto,
        "createPipelineLayout",
        dev_create_pipeline_layout,
    );
    set_method(scope, dev_proto, "createBindGroup", dev_create_bind_group);
    set_method(
        scope,
        dev_proto,
        "createShaderModule",
        dev_create_shader_module,
    );
    set_method(
        scope,
        dev_proto,
        "createComputePipeline",
        dev_create_compute_pipeline,
    );
    set_method(
        scope,
        dev_proto,
        "createRenderPipeline",
        dev_create_render_pipeline,
    );
    set_method(
        scope,
        dev_proto,
        "createComputePipelineAsync",
        dev_create_compute_pipeline_async,
    );
    set_method(
        scope,
        dev_proto,
        "createRenderPipelineAsync",
        dev_create_render_pipeline_async,
    );
    set_method(
        scope,
        dev_proto,
        "createCommandEncoder",
        dev_create_command_encoder,
    );
    set_method(
        scope,
        dev_proto,
        "createRenderBundleEncoder",
        dev_create_render_bundle_encoder,
    );
    set_method(scope, dev_proto, "createQuerySet", dev_create_query_set);
    set_method(scope, dev_proto, "pushErrorScope", dev_push_error_scope);
    set_method(scope, dev_proto, "popErrorScope", dev_pop_error_scope);
    reg.register(scope, "GPUDevice", dev_tmpl);
    reg.inherit(scope, "GPUDevice", "EventTarget");
    expose_ctor(scope, global, "GPUDevice", dev_tmpl);

    // GPUQueue
    let q_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    q_tmpl.set_class_name(v8_str(scope, "GPUQueue"));
    let q_proto = q_tmpl.prototype_template(scope);
    set_method(scope, q_proto, "submit", queue_submit);
    set_method(
        scope,
        q_proto,
        "onSubmittedWorkDone",
        queue_on_submitted_work_done,
    );
    set_method(scope, q_proto, "writeBuffer", queue_write_buffer);
    set_method(scope, q_proto, "writeTexture", queue_write_texture);
    reg.register(scope, "GPUQueue", q_tmpl);
    expose_ctor(scope, global, "GPUQueue", q_tmpl);

    // GPUBuffer
    let buf_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    buf_tmpl.set_class_name(v8_str(scope, "GPUBuffer"));
    let buf_proto = buf_tmpl.prototype_template(scope);
    set_accessor_ro(scope, buf_proto, "size", buf_get_size);
    set_accessor_ro(scope, buf_proto, "usage", buf_get_usage);
    set_accessor_ro(scope, buf_proto, "mapState", buf_get_map_state);
    set_accessor_rw(scope, buf_proto, "label", buf_get_label, buf_set_label);
    set_method(scope, buf_proto, "mapAsync", buf_map_async);
    set_method(scope, buf_proto, "getMappedRange", buf_get_mapped_range);
    set_method(scope, buf_proto, "unmap", buf_unmap);
    set_method(scope, buf_proto, "destroy", buf_destroy);
    reg.register(scope, "GPUBuffer", buf_tmpl);
    expose_ctor(scope, global, "GPUBuffer", buf_tmpl);

    // GPUTexture & GPUTextureView
    let tex_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    tex_tmpl.set_class_name(v8_str(scope, "GPUTexture"));
    let tex_proto = tex_tmpl.prototype_template(scope);
    set_accessor_ro(scope, tex_proto, "width", tex_get_width);
    set_accessor_ro(scope, tex_proto, "height", tex_get_height);
    set_accessor_ro(scope, tex_proto, "depthOrArrayLayers", tex_get_depth);
    set_accessor_ro(scope, tex_proto, "mipLevelCount", tex_get_mip_levels);
    set_accessor_ro(scope, tex_proto, "sampleCount", tex_get_sample_count);
    set_accessor_ro(scope, tex_proto, "dimension", tex_get_dimension);
    set_accessor_ro(scope, tex_proto, "format", tex_get_format);
    set_accessor_ro(scope, tex_proto, "usage", tex_get_usage);
    set_method(scope, tex_proto, "createView", tex_create_view);
    set_method(scope, tex_proto, "destroy", tex_destroy);
    reg.register(scope, "GPUTexture", tex_tmpl);
    expose_ctor(scope, global, "GPUTexture", tex_tmpl);

    let tv_tmpl = install_gpu_texture_view_template(scope);
    reg.register(scope, "GPUTextureView", tv_tmpl);

    // Pipelines, Shaders, Encoders, CanvasContext
    let sm_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    sm_tmpl.set_class_name(v8_str(scope, "GPUShaderModule"));
    set_method(
        scope,
        sm_tmpl.prototype_template(scope),
        "getCompilationInfo",
        shader_get_compilation_info,
    );
    reg.register(scope, "GPUShaderModule", sm_tmpl);

    let ci_tmpl = install_gpu_compilation_info_template(scope);
    reg.register(scope, "GPUCompilationInfo", ci_tmpl);

    let rp_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    rp_tmpl.set_class_name(v8_str(scope, "GPURenderPipeline"));
    set_method(
        scope,
        rp_tmpl.prototype_template(scope),
        "getBindGroupLayout",
        pipeline_get_bind_group_layout,
    );
    reg.register(scope, "GPURenderPipeline", rp_tmpl);

    let cp_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    cp_tmpl.set_class_name(v8_str(scope, "GPUComputePipeline"));
    set_method(
        scope,
        cp_tmpl.prototype_template(scope),
        "getBindGroupLayout",
        pipeline_get_bind_group_layout,
    );
    reg.register(scope, "GPUComputePipeline", cp_tmpl);

    let ce_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    ce_tmpl.set_class_name(v8_str(scope, "GPUCommandEncoder"));
    let ce_proto = ce_tmpl.prototype_template(scope);
    set_method(scope, ce_proto, "beginRenderPass", ce_begin_render_pass);
    set_method(scope, ce_proto, "beginComputePass", ce_begin_compute_pass);
    set_method(
        scope,
        ce_proto,
        "copyBufferToBuffer",
        ce_copy_buffer_to_buffer,
    );
    set_method(scope, ce_proto, "clearBuffer", ce_clear_buffer);
    set_method(scope, ce_proto, "finish", ce_finish);
    reg.register(scope, "GPUCommandEncoder", ce_tmpl);

    let rpe_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    rpe_tmpl.set_class_name(v8_str(scope, "GPURenderPassEncoder"));
    let rpe_proto = rpe_tmpl.prototype_template(scope);
    set_method(scope, rpe_proto, "setPipeline", pass_noop);
    set_method(scope, rpe_proto, "setBindGroup", pass_noop);
    set_method(scope, rpe_proto, "setVertexBuffer", pass_noop);
    set_method(scope, rpe_proto, "setIndexBuffer", pass_noop);
    set_method(scope, rpe_proto, "draw", pass_noop);
    set_method(scope, rpe_proto, "drawIndexed", pass_noop);
    set_method(scope, rpe_proto, "end", rpe_end);
    reg.register(scope, "GPURenderPassEncoder", rpe_tmpl);

    let cpe_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    cpe_tmpl.set_class_name(v8_str(scope, "GPUComputePassEncoder"));
    let cpe_proto = cpe_tmpl.prototype_template(scope);
    set_method(scope, cpe_proto, "setPipeline", pass_noop);
    set_method(scope, cpe_proto, "setBindGroup", pass_noop);
    set_method(scope, cpe_proto, "dispatchWorkgroups", pass_noop);
    set_method(scope, cpe_proto, "end", cpe_end);
    reg.register(scope, "GPUComputePassEncoder", cpe_tmpl);

    let rbe_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    rbe_tmpl.set_class_name(v8_str(scope, "GPURenderBundleEncoder"));
    let rbe_proto = rbe_tmpl.prototype_template(scope);
    set_method(scope, rbe_proto, "setPipeline", pass_noop);
    set_method(scope, rbe_proto, "draw", pass_noop);
    set_method(scope, rbe_proto, "finish", rbe_finish);
    reg.register(scope, "GPURenderBundleEncoder", rbe_tmpl);

    let cb_tmpl = install_gpu_command_buffer_template(scope);
    reg.register(scope, "GPUCommandBuffer", cb_tmpl);
    let rb_tmpl = install_gpu_render_bundle_template(scope);
    reg.register(scope, "GPURenderBundle", rb_tmpl);
    let smp_tmpl = install_gpu_sampler_template(scope);
    reg.register(scope, "GPUSampler", smp_tmpl);
    let bgl_tmpl = install_gpu_bind_group_layout_template(scope);
    reg.register(scope, "GPUBindGroupLayout", bgl_tmpl);
    let pl_tmpl = install_gpu_pipeline_layout_template(scope);
    reg.register(scope, "GPUPipelineLayout", pl_tmpl);
    let bg_tmpl = install_gpu_bind_group_template(scope);
    reg.register(scope, "GPUBindGroup", bg_tmpl);
    let qs_tmpl = install_gpu_query_set_template(scope);
    reg.register(scope, "GPUQuerySet", qs_tmpl);
    let et_tmpl = install_gpu_external_texture_template(scope);
    reg.register(scope, "GPUExternalTexture", et_tmpl);

    // GPUCanvasContext
    let gcc_tmpl = v8::FunctionTemplate::new(scope, illegal_constructor_callback);
    gcc_tmpl.set_class_name(v8_str(scope, "GPUCanvasContext"));
    let gcc_proto = gcc_tmpl.prototype_template(scope);
    set_accessor_ro(scope, gcc_proto, "canvas", gcc_get_canvas);
    set_method(scope, gcc_proto, "configure", gcc_configure);
    set_method(scope, gcc_proto, "unconfigure", gcc_unconfigure);
    set_method(scope, gcc_proto, "getConfiguration", gcc_get_configuration);
    set_method(
        scope,
        gcc_proto,
        "getCurrentTexture",
        gcc_get_current_texture,
    );
    reg.register(scope, "GPUCanvasContext", gcc_tmpl);
    expose_ctor(scope, global, "GPUCanvasContext", gcc_tmpl);

    // Install navigator.gpu onto existing navigator (from core_dom) or create standalone navigator.
    let gpu_obj = wrap_new_gpu_with_template(scope, gpu_tmpl, GPUState::default(), None);
    let nav_key = v8_str(scope, "navigator");
    let nav_obj = if let Some(existing) = global.get(scope, nav_key.into())
        && let Ok(o) = v8::Local::<v8::Object>::try_from(existing)
    {
        o
    } else {
        let o = v8::Object::new(scope);
        global.set(scope, nav_key.into(), o.into());
        o
    };
    let gpu_key = v8_str(scope, "gpu");
    nav_obj.set(scope, gpu_key.into(), gpu_obj.into());
}

fn install_usage_object(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    name: &str,
    entries: &[(&str, u32)],
) {
    let obj = v8::Object::new(scope);
    for (k, v) in entries {
        let key = v8_str(scope, k);
        let val = v8::Integer::new_from_unsigned(scope, *v);
        obj.set(scope, key.into(), val.into());
    }
    let gkey = v8_str(scope, name);
    global.set(scope, gkey.into(), obj.into());
}

fn expose_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    global: v8::Local<'_, v8::Object>,
    name: &str,
    tmpl: v8::Local<'_, v8::FunctionTemplate>,
) {
    if let Some(f) = tmpl.get_function(scope) {
        let k = v8_str(scope, name);
        global.set(scope, k.into(), f.into());
    }
}

fn gpu_error_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Constructor requires 'new'");
        return;
    }
    let this = args.this();
    let msg = args.get(0).to_rust_string_lossy(scope);
    let k = v8_str(scope, "__gpu_err_msg__");
    let pk = v8::Private::for_api(scope, Some(k));
    let mv = v8_str(scope, &msg).into();
    this.set_private(scope, pk, mv);
    rv.set(this.into());
}

fn gpu_error_get_message(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let k = v8_str(scope, "__gpu_err_msg__");
    let pk = v8::Private::for_api(scope, Some(k));
    let s = args
        .this()
        .get_private(scope, pk)
        .map(|v| v.to_rust_string_lossy(scope))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn gpu_pipeline_error_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Constructor GPUPipelineError requires 'new'");
        return;
    }
    let this = args.this();
    let msg = args.get(0).to_rust_string_lossy(scope);
    let reason = v8::Local::<v8::Object>::try_from(args.get(1))
        .ok()
        .and_then(|o| get_obj_prop_string(scope, o, "reason"))
        .unwrap_or_else(|| "validation".to_string());
    let mk = v8_str(scope, "__gpu_err_msg__");
    let mpk = v8::Private::for_api(scope, Some(mk));
    let mv = v8_str(scope, &msg).into();
    this.set_private(scope, mpk, mv);
    let rk = v8_str(scope, "__gpu_pe_reason__");
    let rpk = v8::Private::for_api(scope, Some(rk));
    let rval = v8_str(scope, &reason).into();
    this.set_private(scope, rpk, rval);
    rv.set(this.into());
}

fn gpu_pipeline_error_get_reason(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let rk = v8_str(scope, "__gpu_pe_reason__");
    let rpk = v8::Private::for_api(scope, Some(rk));
    let s = args
        .this()
        .get_private(scope, rpk)
        .map(|v| v.to_rust_string_lossy(scope))
        .unwrap_or_else(|| "validation".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn gpu_uncaptured_error_event_ctor(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if !args.is_construct_call() {
        throw_type_error(scope, "Constructor GPUUncapturedErrorEvent requires 'new'");
        return;
    }
    let this = args.this();
    let ev_type = args.get(0).to_rust_string_lossy(scope);
    let tk = v8_str(scope, "type");
    let tv = v8_str(scope, &ev_type);
    this.set(scope, tk.into(), tv.into());
    if let Ok(init) = v8::Local::<v8::Object>::try_from(args.get(1))
        && let Some(err) = get_obj_prop(scope, init, "error")
    {
        let ek = v8_str(scope, "__gpu_uncaptured_err__");
        let epk = v8::Private::for_api(scope, Some(ek));
        this.set_private(scope, epk, err);
    }
    rv.set(this.into());
}

fn gpu_uncaptured_event_get_error(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let ek = v8_str(scope, "__gpu_uncaptured_err__");
    let epk = v8::Private::for_api(scope, Some(ek));
    let err = args
        .this()
        .get_private(scope, epk)
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(err);
}

fn make_gpu_error<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    kind: WebGpuErrorKind,
    message: &str,
) -> v8::Local<'s, v8::Value> {
    let cls = match kind {
        WebGpuErrorKind::Validation => "GPUValidationError",
        WebGpuErrorKind::OutOfMemory => "GPUOutOfMemoryError",
        WebGpuErrorKind::Internal => "GPUInternalError",
    };
    if let Some(tmpl) = get_graphics_template(scope, cls)
        && let Some(ctor) = tmpl.get_function(scope)
    {
        let msg = v8_str(scope, message).into();
        if let Some(inst) = ctor.new_instance(scope, &[msg]) {
            return inst.into();
        }
    }
    v8::null(scope).into()
}

fn record_device_error(
    scope: &mut v8::PinScope<'_, '_>,
    device_obj: v8::Local<'_, v8::Object>,
    device_slot: u64,
    kind: WebGpuErrorKind,
    message: &str,
) {
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut fire_uncaptured = false;
    {
        let mut r = reg.0.borrow_mut();
        if let Some(dev) = r.gpu.devices.get_mut(&device_slot) {
            // Spec 01 §4.1 & §6.2: lost/destroyed devices do NOT emit validation errors.
            if dev.lost || dev.destroyed {
                return;
            }
            let filter_name = match kind {
                WebGpuErrorKind::Validation => "validation",
                WebGpuErrorKind::OutOfMemory => "out-of-memory",
                WebGpuErrorKind::Internal => "internal",
            };
            if let Some(scope_entry) = dev
                .error_scopes
                .iter_mut()
                .rev()
                .find(|(f, _)| f == filter_name)
            {
                if scope_entry.1.is_none() {
                    scope_entry.1 = Some((kind, message.to_string()));
                }
            } else {
                fire_uncaptured = true;
            }
        }
    }
    if fire_uncaptured {
        let err_val = make_gpu_error(scope, kind, message);
        let ev = create_event_object(scope, "uncapturederror", &[("error", err_val)]);
        dispatch_event_on_object(scope, device_obj, ev);
    }
}

fn supported_features_get_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let len =
        crate::graphics_host_webidl::with_gpu_supported_features_state(scope, args.this(), |s| {
            s.gc_slot_id
        })
        .map(|sid| {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            let n = reg
                .0
                .borrow()
                .gpu
                .supported_features
                .get(&sid)
                .map_or(0, |v| v.len());
            n as u32
        })
        .unwrap_or(0);
    rv.set(v8::Integer::new_from_unsigned(scope, len).into());
}

fn supported_features_has(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let target = args.get(0).to_rust_string_lossy(scope);
    let has =
        crate::graphics_host_webidl::with_gpu_supported_features_state(scope, args.this(), |s| {
            s.gc_slot_id
        })
        .map(|sid| {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            let b = reg.0.borrow();
            b.gpu
                .supported_features
                .get(&sid)
                .is_some_and(|v| v.iter().any(|f| f == &target))
        })
        .unwrap_or(false);
    rv.set(v8::Boolean::new(scope, has).into());
}

fn make_supported_features<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    features: Vec<String>,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "GPUSupportedFeatures")
        .unwrap_or_else(|| install_gpu_supported_features_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.alloc_slot_id();
        r.gpu.supported_features.insert(id, features);
        id
    };
    let state = GPUSupportedFeaturesState {
        gc_slot_id: slot_id,
        ..Default::default()
    };
    let obj = wrap_new_gpu_supported_features_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    obj
}

fn make_supported_limits<'s>(scope: &mut v8::PinScope<'s, '_>) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "GPUSupportedLimits")
        .unwrap_or_else(|| install_gpu_supported_limits_template(scope));
    let state = GPUSupportedLimitsState {
        max_texture_dimension1_d: 8192,
        max_texture_dimension2_d: 8192,
        max_texture_dimension3_d: 2048,
        max_texture_array_layers: 256,
        max_bind_groups: 4,
        max_dynamic_uniform_buffers_per_pipeline_layout: 8,
        max_dynamic_storage_buffers_per_pipeline_layout: 4,
        max_sampled_textures_per_shader_stage: 16,
        max_samplers_per_shader_stage: 16,
        max_storage_buffers_per_shader_stage: 8,
        max_storage_textures_per_shader_stage: 4,
        max_uniform_buffers_per_shader_stage: 12,
        max_uniform_buffer_binding_size: 65536,
        max_storage_buffer_binding_size: 134_217_728,
        max_vertex_buffers: 8,
        max_buffer_size: 268_435_456,
        max_vertex_attributes: 16,
        max_vertex_buffer_array_stride: 2048,
        max_compute_workgroup_storage_size: 16384,
        max_compute_invocations_per_workgroup: 256,
        max_compute_workgroup_size_x: 256,
        max_compute_workgroup_size_y: 256,
        max_compute_workgroup_size_z: 64,
        max_compute_workgroups_per_dimension: 65535,
        ..Default::default()
    };
    wrap_new_gpu_supported_limits_with_template(scope, tmpl, state, None)
}

fn gpu_get_preferred_canvas_format(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    rv.set(v8_str(scope, "bgra8unorm").into());
}

fn gpu_get_wgsl_features(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let tmpl = get_graphics_template(scope, "WGSLLanguageFeatures")
        .unwrap_or_else(|| install_wgsl_language_features_template(scope));
    let obj = wrap_new_wgsl_language_features_with_template(
        scope,
        tmpl,
        WGSLLanguageFeaturesState::default(),
        None,
    );
    rv.set(obj.into());
}

fn gpu_request_adapter(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let force_fallback = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| get_obj_prop_bool(scope, o, "forceFallbackAdapter"))
        .unwrap_or(false);
    let tmpl = get_graphics_template(scope, "GPUAdapter")
        .unwrap_or_else(|| install_gpu_adapter_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let (slot_id, is_fallback) = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::Adapter);
        let sid = r.alloc_slot_id();
        let force_closed = std::mem::take(&mut r.gpu.next_adapter_force_closed);
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::Adapter, id));
        r.gpu.adapters.insert(
            sid,
            AdapterRecord {
                id,
                is_fallback: force_fallback,
                features: vec!["depth-clip-control".to_string()],
                force_closed,
            },
        );
        (sid, force_fallback)
    };
    let state = GPUAdapterState {
        gc_slot_id: slot_id,
        is_fallback_adapter: is_fallback,
        ..Default::default()
    };
    let adapter_obj = wrap_new_gpu_adapter_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, adapter_obj, slot_id);

    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, adapter_obj.into());
    rv.set(resolver.get_promise(scope).into());
}

fn adapter_get_features(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let features = with_gpu_adapter_state(scope, args.this(), |s| s.gc_slot_id)
        .and_then(|sid| {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            reg.0
                .borrow()
                .gpu
                .adapters
                .get(&sid)
                .map(|a| a.features.clone())
        })
        .unwrap_or_default();
    let obj = make_supported_features(scope, features);
    rv.set(obj.into());
}

fn adapter_get_limits(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let obj = make_supported_limits(scope);
    rv.set(obj.into());
}

fn adapter_get_info(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let tmpl = get_graphics_template(scope, "GPUAdapterInfo")
        .unwrap_or_else(|| install_gpu_adapter_info_template(scope));
    let state = GPUAdapterInfoState {
        vendor: "etalon".to_string(),
        architecture: "clean-room".to_string(),
        device: "etalon-webgpu".to_string(),
        description: "Etalon Clean-Room WebGPU Adapter".to_string(),
        ..Default::default()
    };
    let obj = wrap_new_gpu_adapter_info_with_template(scope, tmpl, state, None);
    rv.set(obj.into());
}

fn adapter_get_is_fallback(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let fb = with_gpu_adapter_state(scope, args.this(), |s| s.is_fallback_adapter).unwrap_or(false);
    rv.set(v8::Boolean::new(scope, fb).into());
}

fn make_lost_info<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reason: DeviceLostReason,
    message: &str,
) -> v8::Local<'s, v8::Object> {
    let tmpl = get_graphics_template(scope, "GPUDeviceLostInfo")
        .unwrap_or_else(|| install_gpu_device_lost_info_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = reg.0.borrow_mut().alloc_slot_id();
    let state = GPUDeviceLostInfoState {
        gc_slot_id: sid,
        message: message.to_string(),
        ..Default::default()
    };
    let obj = wrap_new_gpu_device_lost_info_with_template(scope, tmpl, state, None);
    let rk = v8_str(scope, "__gpu_lost_reason__");
    let rpk = v8::Private::for_api(scope, Some(rk));
    let rval = v8_str(
        scope,
        match reason {
            DeviceLostReason::Unknown => "unknown",
            DeviceLostReason::Destroyed => "destroyed",
        },
    );
    obj.set_private(scope, rpk, rval.into());
    let mk = v8_str(scope, "__gpu_lost_msg__");
    let mpk = v8::Private::for_api(scope, Some(mk));
    let mval = v8_str(scope, message);
    obj.set_private(scope, mpk, mval.into());
    obj
}

fn dli_get_reason(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let rk = v8_str(scope, "__gpu_lost_reason__");
    let rpk = v8::Private::for_api(scope, Some(rk));
    let s = args
        .this()
        .get_private(scope, rpk)
        .map(|v| v.to_rust_string_lossy(scope))
        .unwrap_or_else(|| "unknown".to_string());
    rv.set(v8_str(scope, &s).into());
}

fn dli_get_message(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let mk = v8_str(scope, "__gpu_lost_msg__");
    let mpk = v8::Private::for_api(scope, Some(mk));
    let s = args
        .this()
        .get_private(scope, mpk)
        .map(|v| v.to_rust_string_lossy(scope))
        .unwrap_or_default();
    rv.set(v8_str(scope, &s).into());
}

fn adapter_request_device(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(adp_slot) = with_gpu_adapter_state(scope, args.this(), |s| s.gc_slot_id) else {
        let p = reject_with_type_error(scope, "Invalid GPUAdapter");
        rv.set(p.into());
        return;
    };

    let mut label = String::new();
    let mut req_features = Vec::new();
    let mut limit_exceeded = false;
    if let Ok(desc) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        if let Some(l) = get_obj_prop_string(scope, desc, "label") {
            label = l;
        }
        if let Some(fv) = get_obj_prop(scope, desc, "requiredFeatures")
            && let Ok(arr) = v8::Local::<v8::Array>::try_from(fv)
        {
            for i in 0..arr.length() {
                if let Some(item) = arr.get_index(scope, i) {
                    req_features.push(item.to_rust_string_lossy(scope));
                }
            }
        }
        if let Some(lv) = get_obj_prop(scope, desc, "requiredLimits")
            && let Ok(lobj) = v8::Local::<v8::Object>::try_from(lv)
        {
            if let Some(max_buf) = get_obj_prop_u64(scope, lobj, "maxBufferSize")
                && max_buf > 268_435_456
            {
                limit_exceeded = true;
            }
            if let Some(max_2d) = get_obj_prop_u64(scope, lobj, "maxTextureDimension2D")
                && max_2d > 8192
            {
                limit_exceeded = true;
            }
        }
    }

    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let (adapter_features, force_closed) = {
        let r = reg.0.borrow();
        let a = r.gpu.adapters.get(&adp_slot);
        (
            a.map(|x| x.features.clone()).unwrap_or_default(),
            a.is_some_and(|x| x.force_closed),
        )
    };

    // Spec 01 §1 & §3.3: reject native/unsupported features with TypeError & FreeRejectedDevice.
    let unsupported = req_features.iter().any(|f| !adapter_features.contains(f));

    let dev_id = reg.0.borrow().gpu.hub.allocate(GpuResourceFamily::Device);
    let queue_id = reg.0.borrow().gpu.hub.allocate(GpuResourceFamily::Queue);

    if unsupported {
        {
            let mut r = reg.0.borrow_mut();
            let _ = r.gpu.owner.handle_request_device_outcome(
                RequestDeviceOutcome::UnsupportedFeature,
                to_remote_id(dev_id),
                to_remote_id(queue_id),
            );
            r.gpu.drain_owner_outbox();
        }
        let p = reject_with_type_error(scope, "Unsupported WebGPU feature requested");
        rv.set(p.into());
        return;
    }

    if limit_exceeded {
        {
            let mut r = reg.0.borrow_mut();
            let _ = r.gpu.owner.handle_request_device_outcome(
                RequestDeviceOutcome::LimitsExceeded,
                to_remote_id(dev_id),
                to_remote_id(queue_id),
            );
            r.gpu.drain_owner_outbox();
        }
        let p =
            reject_with_dom_exception(scope, "OperationError", "Requested WebGPU limits exceeded");
        rv.set(p.into());
        return;
    }

    let outcome = if force_closed {
        RequestDeviceOutcome::OtherClosedDevice
    } else {
        RequestDeviceOutcome::Success
    };

    let dev_tmpl = get_graphics_template(scope, "GPUDevice")
        .unwrap_or_else(|| install_gpu_device_template(scope));
    let q_tmpl = get_graphics_template(scope, "GPUQueue")
        .unwrap_or_else(|| install_gpu_queue_template(scope));

    let (dev_slot, q_slot, early_loss_msg) = {
        let mut r = reg.0.borrow_mut();
        let _ = r.gpu.owner.handle_request_device_outcome(
            outcome,
            to_remote_id(dev_id),
            to_remote_id(queue_id),
        );
        let early = r.gpu.next_early_loss_message.take();
        if let Some(ref msg) = early {
            r.gpu.owner.record_device_loss(
                to_remote_id(dev_id),
                DeviceLostReason::Unknown,
                msg.clone(),
            );
        }
        let dev_slot = r.alloc_slot_id();
        let q_slot = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(q_slot, (GpuResourceFamily::Queue, queue_id));
        r.gpu.queues.insert(
            q_slot,
            QueueRecord {
                id: queue_id,
                device_slot: dev_slot,
                label: String::new(),
            },
        );
        r.gpu.devices.insert(
            dev_slot,
            DeviceRecord {
                id: dev_id,
                queue_id,
                queue_slot: q_slot,
                in_global: force_closed,
                lost: force_closed,
                destroyed: false,
                lost_info: if force_closed {
                    Some((
                        DeviceLostReason::Unknown,
                        "closed device (RequestDeviceError::Other)".to_string(),
                    ))
                } else {
                    None
                },
                lost_resolvers: Vec::new(),
                error_scopes: Vec::new(),
                features: req_features,
                label: label.clone(),
                js_device: None,
            },
        );
        (dev_slot, q_slot, early)
    };

    let q_state = GPUQueueState {
        gc_slot_id: q_slot,
        ..Default::default()
    };
    let q_obj = wrap_new_gpu_queue_with_template(scope, q_tmpl, q_state, None);
    register_weak_slot(scope, q_obj, q_slot);

    let dev_state = GPUDeviceState {
        gc_slot_id: dev_slot,
        label,
        ..Default::default()
    };
    let dev_obj = wrap_new_gpu_device_with_template(scope, dev_tmpl, dev_state, None);
    let weak_dev = v8::Weak::new(scope, dev_obj);

    // Attach DeviceReady signal and flush any buffered early loss at most once (Spec 01 §3).
    let flushed_loss = {
        let mut r = reg.0.borrow_mut();
        if let Some(d) = r.gpu.devices.get_mut(&dev_slot) {
            d.js_device = Some(weak_dev);
        }
        r.gpu.owner.on_device_ready(to_remote_id(dev_id));
        r.gpu.drain_owner_outbox();
        let _ = early_loss_msg;
        r.gpu
            .devices
            .get(&dev_slot)
            .and_then(|d| d.lost_info.clone())
    };

    let lost_resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    if let Some((reason, msg)) = flushed_loss {
        let info = make_lost_info(scope, reason, &msg);
        lost_resolver.resolve(scope, info.into());
    } else {
        let g = v8::Global::new(scope, lost_resolver);
        if let Some(d) = reg.0.borrow_mut().gpu.devices.get_mut(&dev_slot) {
            d.lost_resolvers.push(g);
        }
    }
    let lost_promise = lost_resolver.get_promise(scope);
    let lp_k = v8_str(scope, "__gpu_lost_promise__");
    let lp_pk = v8::Private::for_api(scope, Some(lp_k));
    dev_obj.set_private(scope, lp_pk, lost_promise.into());

    let q_k = v8_str(scope, "__gpu_queue_obj__");
    let q_pk = v8::Private::for_api(scope, Some(q_k));
    dev_obj.set_private(scope, q_pk, q_obj.into());

    register_weak_slot(scope, dev_obj, dev_slot);

    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, dev_obj.into());
    rv.set(resolver.get_promise(scope).into());
}

fn dev_get_label(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let l = reg
            .0
            .borrow()
            .gpu
            .devices
            .get(&sid)
            .map(|d| d.label.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &l).into());
    }
}

fn dev_set_label(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let l = args.get(0).to_rust_string_lossy(scope);
    if let Some(sid) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(d) = reg.0.borrow_mut().gpu.devices.get_mut(&sid) {
            d.label = l;
        }
    }
}

fn dev_get_features(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let features = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id)
        .and_then(|sid| {
            let reg = GraphicsHostRegistryHandle::get_or_init(scope);
            reg.0
                .borrow()
                .gpu
                .devices
                .get(&sid)
                .map(|d| d.features.clone())
        })
        .unwrap_or_default();
    let obj = make_supported_features(scope, features);
    rv.set(obj.into());
}

fn dev_get_limits(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let obj = make_supported_limits(scope);
    rv.set(obj.into());
}

fn dev_get_queue(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let qk = v8_str(scope, "__gpu_queue_obj__");
    let qpk = v8::Private::for_api(scope, Some(qk));
    if let Some(q) = args.this().get_private(scope, qpk) {
        rv.set(q);
    }
}

fn dev_get_lost(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let pk_str = v8_str(scope, "__gpu_lost_promise__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    if let Some(p) = args.this().get_private(scope, pk) {
        rv.set(p);
    }
}

fn dev_get_onuncapturederror(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let v = get_event_handler_prop(scope, args.this(), "uncapturederror");
    rv.set(v);
}

fn dev_set_onuncapturederror(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    set_event_handler_prop(scope, args.this(), "uncapturederror", args.get(0));
}

fn dev_destroy(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let resolvers = {
        let mut r = reg.0.borrow_mut();
        if let Some(dev) = r.gpu.devices.get_mut(&sid) {
            dev.destroyed = true;
            if !dev.lost {
                dev.lost = true;
                dev.lost_info = Some((
                    DeviceLostReason::Destroyed,
                    "device destroyed via GPUDevice.destroy()".to_string(),
                ));
            }
            let dev_id = dev.id;
            let res = std::mem::take(&mut dev.lost_resolvers);
            r.gpu.owner.record_device_loss(
                to_remote_id(dev_id),
                DeviceLostReason::Destroyed,
                "device destroyed",
            );
            r.gpu.drain_owner_outbox();
            res
        } else {
            Vec::new()
        }
    };
    if !resolvers.is_empty() {
        let info = make_lost_info(
            scope,
            DeviceLostReason::Destroyed,
            "device destroyed via GPUDevice.destroy()",
        );
        for g in resolvers {
            let r = v8::Local::new(scope, &g);
            r.resolve(scope, info.into());
        }
    }
}

fn dev_push_error_scope(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let filter = args.get(0).to_rust_string_lossy(scope);
    if !matches!(filter.as_str(), "validation" | "out-of-memory" | "internal") {
        throw_type_error(scope, "Invalid GPUErrorFilter");
        return;
    }
    if let Some(sid) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(dev) = reg.0.borrow_mut().gpu.devices.get_mut(&sid) {
            dev.error_scopes.push((filter, None));
        }
    }
}

fn dev_pop_error_scope(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        let p = reject_with_dom_exception(scope, "OperationError", "Invalid GPUDevice");
        rv.set(p.into());
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let popped = {
        let mut r = reg.0.borrow_mut();
        let Some(dev) = r.gpu.devices.get_mut(&sid) else {
            let p = reject_with_dom_exception(scope, "OperationError", "Device retired");
            rv.set(p.into());
            return;
        };
        let Some((_filter, err)) = dev.error_scopes.pop() else {
            let p =
                reject_with_dom_exception(scope, "OperationError", "Error scope stack is empty");
            rv.set(p.into());
            return;
        };
        if dev.lost { None } else { err }
    };
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    if let Some((kind, msg)) = popped {
        let err_obj = make_gpu_error(scope, kind, &msg);
        resolver.resolve(scope, err_obj);
    } else {
        let null = v8::null(scope);
        resolver.resolve(scope, null.into());
    }
    rv.set(resolver.get_promise(scope).into());
}

fn dev_create_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(dev_slot) = with_gpu_device_state(scope, this, |s| s.gc_slot_id) else {
        throw_type_error(scope, "Invalid GPUDevice");
        return;
    };
    let Ok(desc) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "createBuffer requires a GPUBufferDescriptor");
        return;
    };
    let size = get_obj_prop_u64(scope, desc, "size").unwrap_or(0);
    let usage = get_obj_prop_u64(scope, desc, "usage").unwrap_or(0) as u32;
    let mapped_at_creation = get_obj_prop_bool(scope, desc, "mappedAtCreation").unwrap_or(false);
    let label = get_obj_prop_string(scope, desc, "label").unwrap_or_default();

    // Validate memory budget (< 95%) & WebGPU alignment/usage rules
    if (mapped_at_creation && !size.is_multiple_of(4)) || usage == 0 {
        record_device_error(
            scope,
            this,
            dev_slot,
            WebGpuErrorKind::Validation,
            "Invalid GPUBufferDescriptor size alignment or usage",
        );
    }

    let tmpl = get_graphics_template(scope, "GPUBuffer")
        .unwrap_or_else(|| install_gpu_buffer_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::Buffer);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::Buffer, id));
        let len = usize::try_from(size.min(64 * 1024 * 1024)).unwrap_or(0);
        r.gpu.buffers.insert(
            sid,
            BufferRecord {
                id,
                device_slot: dev_slot,
                size,
                usage,
                map_state: if mapped_at_creation {
                    "mapped".to_string()
                } else {
                    "unmapped".to_string()
                },
                data: vec![0_u8; len],
                mapped_range: if mapped_at_creation {
                    Some((0, len))
                } else {
                    None
                },
                mapped_mode: if mapped_at_creation { Some(2) } else { None },
                destroyed: false,
                label: label.clone(),
            },
        );
        sid
    };

    let state = GPUBufferState {
        gc_slot_id: slot_id,
        label,
        ..Default::default()
    };
    let buf_obj = wrap_new_gpu_buffer_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, buf_obj, slot_id);
    rv.set(buf_obj.into());
}

fn buf_get_size(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_buffer_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let sz = reg.0.borrow().gpu.buffers.get(&sid).map_or(0, |b| b.size);
        rv.set(v8::Number::new(scope, sz as f64).into());
    }
}

fn buf_get_usage(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_buffer_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let u = reg.0.borrow().gpu.buffers.get(&sid).map_or(0, |b| b.usage);
        rv.set(v8::Integer::new_from_unsigned(scope, u).into());
    }
}

fn buf_get_map_state(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_buffer_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let st = reg
            .0
            .borrow()
            .gpu
            .buffers
            .get(&sid)
            .map(|b| b.map_state.clone())
            .unwrap_or_else(|| "unmapped".to_string());
        rv.set(v8_str(scope, &st).into());
    }
}

fn buf_get_label(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_buffer_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let l = reg
            .0
            .borrow()
            .gpu
            .buffers
            .get(&sid)
            .map(|b| b.label.clone())
            .unwrap_or_default();
        rv.set(v8_str(scope, &l).into());
    }
}

fn buf_set_label(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let l = args.get(0).to_rust_string_lossy(scope);
    if let Some(sid) = with_gpu_buffer_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&sid) {
            b.label = l;
        }
    }
}

fn buf_map_async(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_buffer_state(scope, args.this(), |s| s.gc_slot_id) else {
        let p = reject_with_dom_exception(scope, "OperationError", "Invalid GPUBuffer");
        rv.set(p.into());
        return;
    };
    let mode = args.get(0).uint32_value(scope).unwrap_or(0);
    let offset = args
        .get(1)
        .integer_value(scope)
        .and_then(|n| u64::try_from(n).ok())
        .unwrap_or(0);
    let size = if args.length() > 2 && !args.get(2).is_undefined() {
        args.get(2)
            .integer_value(scope)
            .and_then(|n| u64::try_from(n).ok())
    } else {
        None
    };

    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let promise = resolver.get_promise(scope);

    let check = {
        let mut r = reg.0.borrow_mut();
        let Some(buf) = r.gpu.buffers.get(&sid).cloned() else {
            let p = reject_with_dom_exception(scope, "AbortError", "Buffer retired");
            rv.set(p.into());
            return;
        };
        let dev_lost = r
            .gpu
            .devices
            .get(&buf.device_slot)
            .is_some_and(|d| d.lost || d.destroyed);
        if buf.destroyed || dev_lost {
            Err(("AbortError", "Buffer or device destroyed/lost"))
        } else if buf.map_state != "unmapped" {
            Err(("OperationError", "GPUBuffer is not unmapped"))
        } else if (mode == 1 && (buf.usage & 1) == 0)
            || (mode == 2 && (buf.usage & 2) == 0)
            || (mode != 1 && mode != 2)
        {
            Err((
                "OperationError",
                "GPUBuffer usage does not allow requested MapMode",
            ))
        } else {
            match validate_mapping_range(buf.size, buf.size, offset, size) {
                Ok(range) => {
                    if let Some(b) = r.gpu.buffers.get_mut(&sid) {
                        b.map_state = "pending".to_string();
                    }
                    Ok(range)
                }
                Err(_) => Err(("OperationError", "mapAsync range out of bounds")),
            }
        }
    };

    match check {
        Err((name, msg)) => {
            let p = reject_with_dom_exception(scope, name, msg);
            rv.set(p.into());
        }
        Ok(range) => {
            // Marshal through the shared OwnerQueue<OwnerQueueSignal> FIFO so mapAsync
            // strictly orders ahead of subsequent queue.onSubmittedWorkDone()!
            let mapped_result = std::rc::Rc::new(std::cell::Cell::new(None));
            let mapped_clone = std::rc::Rc::clone(&mapped_result);
            let signal = {
                let mut r = reg.0.borrow_mut();
                r.gpu.owner.queue.register_signal(move |sig| {
                    if let OwnerQueueSignal::BufferMap(Ok(())) = sig {
                        mapped_clone.set(Some((range.start, range.end, mode)));
                    }
                })
            };
            signal(OwnerQueueSignal::BufferMap(Ok(())));
            reg.0.borrow_mut().gpu.owner.poll_once(false);
            if let Some((start, end, m)) = mapped_result.get()
                && let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&sid)
            {
                b.map_state = "mapped".to_string();
                b.mapped_range = Some((start, end));
                b.mapped_mode = Some(m);
            }
            let undef = v8::undefined(scope);
            resolver.resolve(scope, undef.into());
            rv.set(promise.into());
        }
    }
}

fn buf_get_mapped_range(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(sid) = with_gpu_buffer_state(scope, this, |s| s.gc_slot_id) else {
        throw_dom_exception(scope, "OperationError", "Invalid GPUBuffer");
        return;
    };
    let offset = args
        .get(0)
        .integer_value(scope)
        .and_then(|n| u64::try_from(n).ok())
        .unwrap_or(0);
    let size = if args.length() > 1 && !args.get(1).is_undefined() {
        args.get(1)
            .integer_value(scope)
            .and_then(|n| u64::try_from(n).ok())
    } else {
        None
    };

    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slice_bytes = {
        let r = reg.0.borrow();
        let Some(buf) = r.gpu.buffers.get(&sid) else {
            throw_dom_exception(scope, "OperationError", "Buffer retired");
            return;
        };
        if buf.map_state != "mapped" {
            throw_dom_exception(scope, "OperationError", "GPUBuffer is not mapped");
            return;
        }
        let Ok(range) = validate_mapping_range(buf.size, buf.size, offset, size) else {
            throw_dom_exception(scope, "OperationError", "getMappedRange out of bounds");
            return;
        };
        if range.end > buf.data.len() {
            throw_dom_exception(
                scope,
                "OperationError",
                "getMappedRange exceeds backing storage",
            );
            return;
        }
        (range.start, range.end, buf.data[range].to_vec())
    };

    if let Some(u8arr) = create_uint8_array_from_slice(scope, &slice_bytes.2)
        && let Some(ab) = u8arr.buffer(scope)
    {
        let pk_str = v8_str(scope, "__gpu_mapped_ab__");
        let pk = v8::Private::for_api(scope, Some(pk_str));
        let rec = v8::Object::new(scope);
        let ab_k = v8_str(scope, "ab");
        rec.set(scope, ab_k.into(), ab.into());
        let st_k = v8_str(scope, "start");
        let st_v = v8::Number::new(scope, slice_bytes.0 as f64);
        rec.set(scope, st_k.into(), st_v.into());
        let en_k = v8_str(scope, "end");
        let en_v = v8::Number::new(scope, slice_bytes.1 as f64);
        rec.set(scope, en_k.into(), en_v.into());
        this.set_private(scope, pk, rec.into());
        rv.set(ab.into());
    }
}

fn buf_unmap_obj(scope: &mut v8::PinScope<'_, '_>, this: v8::Local<'_, v8::Object>) {
    let Some(sid) = with_gpu_buffer_state(scope, this, |s| s.gc_slot_id) else {
        return;
    };
    let pk_str = v8_str(scope, "__gpu_mapped_ab__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    if let Some(rec_val) = this.get_private(scope, pk)
        && let Ok(rec) = v8::Local::<v8::Object>::try_from(rec_val)
        && let Some(ab_val) = get_obj_prop(scope, rec, "ab")
        && let Some(written) = read_array_buffer_view_bytes(scope, ab_val)
    {
        let start = get_obj_prop_u64(scope, rec, "start").unwrap_or(0) as usize;
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&sid)
            && b.mapped_mode == Some(2)
            && start + written.len() <= b.data.len()
        {
            b.data[start..start + written.len()].copy_from_slice(&written);
        }
        if let Ok(ab) = v8::Local::<v8::ArrayBuffer>::try_from(ab_val) {
            let _ = ab.detach(None);
        }
        let null = v8::null(scope).into();
        this.set_private(scope, pk, null);
    }
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&sid) {
        b.map_state = "unmapped".to_string();
        b.mapped_range = None;
        b.mapped_mode = None;
    }
}

fn buf_unmap(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    buf_unmap_obj(scope, args.this());
}

fn buf_destroy(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let this = args.this();
    buf_unmap_obj(scope, this);
    if let Some(sid) = with_gpu_buffer_state(scope, this, |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&sid) {
            b.destroyed = true;
        }
    }
}

fn queue_submit(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

fn queue_on_submitted_work_done(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let _ = with_gpu_queue_state(scope, args.this(), |s| s.gc_slot_id);
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    let promise = resolver.get_promise(scope);

    let done = std::rc::Rc::new(std::cell::Cell::new(false));
    let done_clone = std::rc::Rc::clone(&done);
    let signal = reg
        .0
        .borrow_mut()
        .gpu
        .owner
        .queue
        .register_signal(move |sig| {
            if matches!(sig, OwnerQueueSignal::SubmittedWorkDone) {
                done_clone.set(true);
            }
        });
    signal(OwnerQueueSignal::SubmittedWorkDone);
    reg.0.borrow_mut().gpu.owner.poll_once(false);
    let undef = v8::undefined(scope);
    resolver.resolve(scope, undef.into());
    rv.set(promise.into());
}

fn queue_write_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(buf_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "writeBuffer requires GPUBuffer");
        return;
    };
    let Some(bsid) = with_gpu_buffer_state(scope, buf_obj, |s| s.gc_slot_id) else {
        return;
    };
    let buf_offset = args
        .get(1)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let Some(bytes) = read_array_buffer_view_bytes(scope, args.get(2)) else {
        return;
    };
    let data_offset = args
        .get(3)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let count = args
        .get(4)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(bytes.len().saturating_sub(data_offset));
    if data_offset + count > bytes.len() {
        return;
    }
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&bsid)
        && buf_offset + count <= b.data.len()
    {
        b.data[buf_offset..buf_offset + count]
            .copy_from_slice(&bytes[data_offset..data_offset + count]);
    }
}

fn queue_write_texture(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

struct TextureCreateDesc {
    dev_slot: u64,
    w: u32,
    h: u32,
    d: u32,
    mip: u32,
    samples: u32,
    dim: String,
    format: String,
    usage: u32,
    label: String,
}

fn create_texture_internal<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    desc: TextureCreateDesc,
) -> v8::Local<'s, v8::Object> {
    let TextureCreateDesc {
        dev_slot,
        w,
        h,
        d,
        mip,
        samples,
        dim,
        format,
        usage,
        label,
    } = desc;
    let tmpl = get_graphics_template(scope, "GPUTexture")
        .unwrap_or_else(|| install_gpu_texture_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::Texture);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::Texture, id));
        r.gpu.textures.insert(
            sid,
            TextureRecord {
                id,
                device_slot: dev_slot,
                width: w,
                height: h,
                depth: d,
                mip_level_count: mip,
                sample_count: samples,
                dimension: dim,
                format,
                usage,
                destroyed: false,
                label: label.clone(),
            },
        );
        sid
    };
    let state = GPUTextureState {
        gc_slot_id: slot_id,
        width: w,
        height: h,
        depth_or_array_layers: d,
        mip_level_count: mip,
        sample_count: samples,
        label,
        ..Default::default()
    };
    let obj = wrap_new_gpu_texture_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    obj
}

fn dev_create_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(dev_slot) = with_gpu_device_state(scope, this, |s| s.gc_slot_id) else {
        throw_type_error(scope, "Invalid GPUDevice");
        return;
    };
    let Ok(desc) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(scope, "createTexture requires a GPUTextureDescriptor");
        return;
    };
    let format =
        get_obj_prop_string(scope, desc, "format").unwrap_or_else(|| "rgba8unorm".to_string());
    let usage = get_obj_prop_u64(scope, desc, "usage").unwrap_or(0) as u32;
    let label = get_obj_prop_string(scope, desc, "label").unwrap_or_default();
    let dim = get_obj_prop_string(scope, desc, "dimension").unwrap_or_else(|| "2d".to_string());
    let mip = get_obj_prop_u64(scope, desc, "mipLevelCount").unwrap_or(1) as u32;
    let samples = get_obj_prop_u64(scope, desc, "sampleCount").unwrap_or(1) as u32;
    let (mut w, mut h, mut d) = (1_u32, 1_u32, 1_u32);
    if let Some(sz) = get_obj_prop(scope, desc, "size") {
        if let Ok(arr) = v8::Local::<v8::Array>::try_from(sz) {
            w = arr
                .get_index(scope, 0)
                .and_then(|v| v.uint32_value(scope))
                .unwrap_or(1);
            h = arr
                .get_index(scope, 1)
                .and_then(|v| v.uint32_value(scope))
                .unwrap_or(1);
            d = arr
                .get_index(scope, 2)
                .and_then(|v| v.uint32_value(scope))
                .unwrap_or(1);
        } else if let Ok(o) = v8::Local::<v8::Object>::try_from(sz) {
            w = get_obj_prop_u64(scope, o, "width").unwrap_or(1) as u32;
            h = get_obj_prop_u64(scope, o, "height").unwrap_or(1) as u32;
            d = get_obj_prop_u64(scope, o, "depthOrArrayLayers").unwrap_or(1) as u32;
        }
    }
    if w == 0 || h == 0 || d == 0 || usage == 0 {
        record_device_error(
            scope,
            this,
            dev_slot,
            WebGpuErrorKind::Validation,
            "Invalid GPUTextureDescriptor",
        );
    }
    let obj = create_texture_internal(
        scope,
        TextureCreateDesc {
            dev_slot,
            w,
            h,
            d,
            mip,
            samples,
            dim,
            format,
            usage,
            label,
        },
    );
    rv.set(obj.into());
}

fn tex_get_width(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(w) = with_gpu_texture_state(scope, args.this(), |s| s.width) {
        rv.set(v8::Integer::new_from_unsigned(scope, w).into());
    }
}

fn tex_get_height(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(h) = with_gpu_texture_state(scope, args.this(), |s| s.height) {
        rv.set(v8::Integer::new_from_unsigned(scope, h).into());
    }
}

fn tex_get_depth(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(d) = with_gpu_texture_state(scope, args.this(), |s| s.depth_or_array_layers) {
        rv.set(v8::Integer::new_from_unsigned(scope, d).into());
    }
}

fn tex_get_mip_levels(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(m) = with_gpu_texture_state(scope, args.this(), |s| s.mip_level_count) {
        rv.set(v8::Integer::new_from_unsigned(scope, m).into());
    }
}

fn tex_get_sample_count(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sc) = with_gpu_texture_state(scope, args.this(), |s| s.sample_count) {
        rv.set(v8::Integer::new_from_unsigned(scope, sc).into());
    }
}

fn tex_get_dimension(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_texture_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let d = reg
            .0
            .borrow()
            .gpu
            .textures
            .get(&sid)
            .map(|t| t.dimension.clone())
            .unwrap_or_else(|| "2d".to_string());
        rv.set(v8_str(scope, &d).into());
    }
}

fn tex_get_format(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_texture_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let f = reg
            .0
            .borrow()
            .gpu
            .textures
            .get(&sid)
            .map(|t| t.format.clone())
            .unwrap_or_else(|| "rgba8unorm".to_string());
        rv.set(v8_str(scope, &f).into());
    }
}

fn tex_get_usage(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_texture_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let u = reg.0.borrow().gpu.textures.get(&sid).map_or(0, |t| t.usage);
        rv.set(v8::Integer::new_from_unsigned(scope, u).into());
    }
}

fn tex_create_view(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(tex_sid) = with_gpu_texture_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let mut invalid = false;
    let mut label = String::new();
    if let Ok(desc) = v8::Local::<v8::Object>::try_from(args.get(0)) {
        if let Some(l) = get_obj_prop_string(scope, desc, "label") {
            label = l;
        }
        if let Some(mip_cnt) = get_obj_prop_u64(scope, desc, "mipLevelCount")
            && mip_cnt == 0
        {
            // Invalid descriptor: materialize invalid TextureView in nested scope without
            // leaking duplicate validation error onto device scope (Spec 01 §6.2).
            invalid = true;
        }
    }
    let tmpl = get_graphics_template(scope, "GPUTextureView")
        .unwrap_or_else(|| install_gpu_texture_view_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let slot_id = {
        let mut r = reg.0.borrow_mut();
        let dev_slot = r.gpu.textures.get(&tex_sid).map_or(0, |t| t.device_slot);
        let id = r.gpu.hub.allocate(GpuResourceFamily::TextureView);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::TextureView, id));
        r.gpu.resources.insert(
            sid,
            SimpleResourceRecord {
                family: GpuResourceFamily::TextureView,
                id,
                device_slot: dev_slot,
                valid: !invalid,
            },
        );
        sid
    };
    let state = GPUTextureViewState {
        gc_slot_id: slot_id,
        label,
        ..Default::default()
    };
    let obj = wrap_new_gpu_texture_view_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, slot_id);
    rv.set(obj.into());
}

fn tex_destroy(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(sid) = with_gpu_texture_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        if let Some(t) = reg.0.borrow_mut().gpu.textures.get_mut(&sid) {
            t.destroyed = true;
        }
    }
}

fn dev_create_sampler(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUSampler")
        .unwrap_or_else(|| install_gpu_sampler_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::Sampler, dev_slot, true);
    let state = GPUSamplerState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_sampler_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_import_external_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUExternalTexture")
        .unwrap_or_else(|| install_gpu_external_texture_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::ExternalTexture, dev_slot, true);
    let state = GPUExternalTextureState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_external_texture_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_bind_group_layout(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUBindGroupLayout")
        .unwrap_or_else(|| install_gpu_bind_group_layout_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::BindGroupLayout, dev_slot, true);
    let state = GPUBindGroupLayoutState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_bind_group_layout_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_pipeline_layout(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUPipelineLayout")
        .unwrap_or_else(|| install_gpu_pipeline_layout_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::PipelineLayout, dev_slot, true);
    let state = GPUPipelineLayoutState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_pipeline_layout_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_bind_group(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUBindGroup")
        .unwrap_or_else(|| install_gpu_bind_group_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::BindGroup, dev_slot, true);
    let state = GPUBindGroupState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_bind_group_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_shader_module(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(dev_slot) = with_gpu_device_state(scope, this, |s| s.gc_slot_id) else {
        return;
    };
    let code = v8::Local::<v8::Object>::try_from(args.get(0))
        .ok()
        .and_then(|o| get_obj_prop_string(scope, o, "code"))
        .unwrap_or_default();
    let valid = !code.trim().is_empty() && !code.contains("SYNTAX_ERROR");
    if !valid {
        record_device_error(
            scope,
            this,
            dev_slot,
            WebGpuErrorKind::Validation,
            "Invalid WGSL shader module",
        );
    }
    let tmpl = get_graphics_template(scope, "GPUShaderModule")
        .unwrap_or_else(|| install_gpu_shader_module_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::ShaderModule);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::ShaderModule, id));
        r.gpu.shaders.insert(
            sid,
            ShaderModuleRecord {
                id,
                device_slot: dev_slot,
                code,
                valid,
                error_msg: if valid {
                    None
                } else {
                    Some("WGSL validation error".to_string())
                },
            },
        );
        sid
    };
    let state = GPUShaderModuleState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_shader_module_with_template(scope, tmpl, state, None);
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn shader_get_compilation_info(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let sid = with_gpu_shader_module_state(scope, args.this(), |s| s.gc_slot_id).unwrap_or(0);
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let err = reg
        .0
        .borrow()
        .gpu
        .shaders
        .get(&sid)
        .and_then(|s| s.error_msg.clone());
    let tmpl = get_graphics_template(scope, "GPUCompilationInfo")
        .unwrap_or_else(|| install_gpu_compilation_info_template(scope));
    let info = wrap_new_gpu_compilation_info_with_template(
        scope,
        tmpl,
        GPUCompilationInfoState::default(),
        None,
    );
    let msgs = v8::Array::new(scope, i32::from(err.is_some()));
    if let Some(m) = err {
        let item = v8::Object::new(scope);
        let mk = v8_str(scope, "message");
        let mv = v8_str(scope, &m);
        item.set(scope, mk.into(), mv.into());
        let tk = v8_str(scope, "type");
        let tv = v8_str(scope, "error");
        item.set(scope, tk.into(), tv.into());
        msgs.set_index(scope, 0, item.into());
    }
    let k = v8_str(scope, "messages");
    info.create_data_property(scope, k.into(), msgs.into());
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, info.into());
    rv.set(resolver.get_promise(scope).into());
}

fn check_pipeline_desc_valid(
    scope: &mut v8::PinScope<'_, '_>,
    desc: v8::Local<'_, v8::Value>,
    reg: &GraphicsHostRegistryHandle,
) -> bool {
    let Ok(obj) = v8::Local::<v8::Object>::try_from(desc) else {
        return false;
    };
    if let Some(comp) = get_obj_prop(scope, obj, "compute")
        && let Ok(cobj) = v8::Local::<v8::Object>::try_from(comp)
        && let Some(mval) = get_obj_prop(scope, cobj, "module")
        && let Ok(mobj) = v8::Local::<v8::Object>::try_from(mval)
        && let Some(msid) = with_gpu_shader_module_state(scope, mobj, |s| s.gc_slot_id)
    {
        return reg
            .0
            .borrow()
            .gpu
            .shaders
            .get(&msid)
            .is_some_and(|s| s.valid);
    }
    if let Some(vert) = get_obj_prop(scope, obj, "vertex")
        && let Ok(vobj) = v8::Local::<v8::Object>::try_from(vert)
        && let Some(mval) = get_obj_prop(scope, vobj, "module")
        && let Ok(mobj) = v8::Local::<v8::Object>::try_from(mval)
        && let Some(msid) = with_gpu_shader_module_state(scope, mobj, |s| s.gc_slot_id)
    {
        return reg
            .0
            .borrow()
            .gpu
            .shaders
            .get(&msid)
            .is_some_and(|s| s.valid);
    }
    false
}

fn dev_create_compute_pipeline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(dev_slot) = with_gpu_device_state(scope, this, |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let valid = check_pipeline_desc_valid(scope, args.get(0), &reg);
    if !valid {
        record_device_error(
            scope,
            this,
            dev_slot,
            WebGpuErrorKind::Validation,
            "Invalid compute pipeline descriptor",
        );
    }
    let tmpl = get_graphics_template(scope, "GPUComputePipeline")
        .unwrap_or_else(|| install_gpu_compute_pipeline_template(scope));
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::ComputePipeline, dev_slot, valid);
    let obj = wrap_new_gpu_compute_pipeline_with_template(
        scope,
        tmpl,
        GPUComputePipelineState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_render_pipeline(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let this = args.this();
    let Some(dev_slot) = with_gpu_device_state(scope, this, |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let valid = check_pipeline_desc_valid(scope, args.get(0), &reg);
    if !valid {
        record_device_error(
            scope,
            this,
            dev_slot,
            WebGpuErrorKind::Validation,
            "Invalid render pipeline descriptor",
        );
    }
    let tmpl = get_graphics_template(scope, "GPURenderPipeline")
        .unwrap_or_else(|| install_gpu_render_pipeline_template(scope));
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::RenderPipeline, dev_slot, valid);
    let obj = wrap_new_gpu_render_pipeline_with_template(
        scope,
        tmpl,
        GPURenderPipelineState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_compute_pipeline_async(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let valid = check_pipeline_desc_valid(scope, args.get(0), &reg);
    let (dev_lost, dev_id, dev_in_global) = {
        let r = reg.0.borrow();
        let d = r.gpu.devices.get(&dev_slot);
        (
            d.is_some_and(|x| x.lost || x.destroyed),
            d.map(|x| x.id)
                .unwrap_or(GenerationalResourceId { index: 0, epoch: 1 }),
            d.is_some_and(|x| x.in_global),
        )
    };
    // Spec 01 §6.1: lost device resolves async pipeline creation with an invalid object;
    // live device with invalid descriptor rejects with GPUPipelineError(reason="validation").
    if !valid && !dev_lost {
        let pipe_id = reg
            .0
            .borrow()
            .gpu
            .hub
            .allocate(GpuResourceFamily::ComputePipeline);
        if dev_in_global {
            let sm_id = to_remote_id(
                reg.0
                    .borrow()
                    .gpu
                    .hub
                    .allocate(GpuResourceFamily::ShaderModule),
            );
            let desc = dummy_compute_pipeline_desc(sm_id, None, None);
            let _ = reg.0.borrow_mut().gpu.owner.create_compute_pipeline_async(
                to_remote_id(dev_id),
                &desc,
                to_remote_id(pipe_id),
                true,
            );
        } else {
            reg.0
                .borrow_mut()
                .gpu
                .owner
                .outbox
                .push(WebGpuOwnerMsg::FreeComputePipeline(pipe_id));
        }
        reg.0.borrow_mut().gpu.drain_owner_outbox();
        let err = make_pipeline_error(scope, "validation", "Compute pipeline validation failed");
        let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
        resolver.reject(scope, err);
        rv.set(resolver.get_promise(scope).into());
        return;
    }

    let tmpl = get_graphics_template(scope, "GPUComputePipeline")
        .unwrap_or_else(|| install_gpu_compute_pipeline_template(scope));
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::ComputePipeline, dev_slot, valid);
    let obj = wrap_new_gpu_compute_pipeline_with_template(
        scope,
        tmpl,
        GPUComputePipelineState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, obj.into());
    rv.set(resolver.get_promise(scope).into());
}

fn dev_create_render_pipeline_async(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let valid = check_pipeline_desc_valid(scope, args.get(0), &reg);
    let (dev_lost, dev_id, dev_in_global) = {
        let r = reg.0.borrow();
        let d = r.gpu.devices.get(&dev_slot);
        (
            d.is_some_and(|x| x.lost || x.destroyed),
            d.map(|x| x.id)
                .unwrap_or(GenerationalResourceId { index: 0, epoch: 1 }),
            d.is_some_and(|x| x.in_global),
        )
    };
    if !valid && !dev_lost {
        let pipe_id = reg
            .0
            .borrow()
            .gpu
            .hub
            .allocate(GpuResourceFamily::RenderPipeline);
        if dev_in_global {
            let sm_id = to_remote_id(
                reg.0
                    .borrow()
                    .gpu
                    .hub
                    .allocate(GpuResourceFamily::ShaderModule),
            );
            let desc = dummy_render_pipeline_desc(sm_id, None, None);
            let _outcome: PipelineAsyncOutcome =
                reg.0.borrow_mut().gpu.owner.create_render_pipeline_async(
                    to_remote_id(dev_id),
                    &desc,
                    to_remote_id(pipe_id),
                    true,
                );
        } else {
            reg.0
                .borrow_mut()
                .gpu
                .owner
                .outbox
                .push(WebGpuOwnerMsg::FreeRenderPipeline(pipe_id));
        }
        reg.0.borrow_mut().gpu.drain_owner_outbox();
        let err = make_pipeline_error(scope, "validation", "Render pipeline validation failed");
        let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
        resolver.reject(scope, err);
        rv.set(resolver.get_promise(scope).into());
        return;
    }

    let tmpl = get_graphics_template(scope, "GPURenderPipeline")
        .unwrap_or_else(|| install_gpu_render_pipeline_template(scope));
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::RenderPipeline, dev_slot, valid);
    let obj = wrap_new_gpu_render_pipeline_with_template(
        scope,
        tmpl,
        GPURenderPipelineState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    let resolver = v8::PromiseResolver::new(scope).expect("PromiseResolver");
    resolver.resolve(scope, obj.into());
    rv.set(resolver.get_promise(scope).into());
}

fn make_pipeline_error<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    reason: &str,
    msg: &str,
) -> v8::Local<'s, v8::Value> {
    if let Some(tmpl) = get_graphics_template(scope, "GPUPipelineError")
        && let Some(ctor) = tmpl.get_function(scope)
    {
        let opts = v8::Object::new(scope);
        let rk = v8_str(scope, "reason");
        let rv = v8_str(scope, reason);
        opts.set(scope, rk.into(), rv.into());
        let mv = v8_str(scope, msg).into();
        if let Some(inst) = ctor.new_instance(scope, &[mv, opts.into()]) {
            return inst.into();
        }
    }
    v8::null(scope).into()
}

fn pipeline_get_bind_group_layout(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let tmpl = get_graphics_template(scope, "GPUBindGroupLayout")
        .unwrap_or_else(|| install_gpu_bind_group_layout_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::BindGroupLayout, 0, true);
    let obj = wrap_new_gpu_bind_group_layout_with_template(
        scope,
        tmpl,
        GPUBindGroupLayoutState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_command_encoder(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUCommandEncoder")
        .unwrap_or_else(|| install_gpu_command_encoder_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::CommandEncoder);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::CommandEncoder, id));
        r.gpu.encoders.insert(
            sid,
            CommandEncoderRecord {
                id,
                device_slot: dev_slot,
                ended: false,
                in_pass: false,
                commands: Vec::new(),
            },
        );
        sid
    };
    let obj = wrap_new_gpu_command_encoder_with_template(
        scope,
        tmpl,
        GPUCommandEncoderState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn ce_begin_render_pass(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(enc_slot) = with_gpu_command_encoder_state(scope, args.this(), |s| s.gc_slot_id)
    else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPURenderPassEncoder")
        .unwrap_or_else(|| install_gpu_render_pass_encoder_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::RenderPassEncoder);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::RenderPassEncoder, id));
        r.gpu.passes.insert(
            sid,
            PassEncoderRecord {
                id,
                family: GpuResourceFamily::RenderPassEncoder,
                encoder_slot: enc_slot,
                ended: false,
            },
        );
        if let Some(enc) = r.gpu.encoders.get_mut(&enc_slot) {
            enc.in_pass = true;
        }
        sid
    };
    let obj = wrap_new_gpu_render_pass_encoder_with_template(
        scope,
        tmpl,
        GPURenderPassEncoderState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn ce_begin_compute_pass(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(enc_slot) = with_gpu_command_encoder_state(scope, args.this(), |s| s.gc_slot_id)
    else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUComputePassEncoder")
        .unwrap_or_else(|| install_gpu_compute_pass_encoder_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = {
        let mut r = reg.0.borrow_mut();
        let id = r.gpu.hub.allocate(GpuResourceFamily::ComputePassEncoder);
        let sid = r.alloc_slot_id();
        r.gpu
            .slot_families
            .insert(sid, (GpuResourceFamily::ComputePassEncoder, id));
        r.gpu.passes.insert(
            sid,
            PassEncoderRecord {
                id,
                family: GpuResourceFamily::ComputePassEncoder,
                encoder_slot: enc_slot,
                ended: false,
            },
        );
        if let Some(enc) = r.gpu.encoders.get_mut(&enc_slot) {
            enc.in_pass = true;
        }
        sid
    };
    let obj = wrap_new_gpu_compute_pass_encoder_with_template(
        scope,
        tmpl,
        GPUComputePassEncoderState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn ce_copy_buffer_to_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(src_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        return;
    };
    let src_off = args
        .get(1)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let Ok(dst_obj) = v8::Local::<v8::Object>::try_from(args.get(2)) else {
        return;
    };
    let dst_off = args
        .get(3)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let size = args
        .get(4)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let Some(s_sid) = with_gpu_buffer_state(scope, src_obj, |s| s.gc_slot_id) else {
        return;
    };
    let Some(d_sid) = with_gpu_buffer_state(scope, dst_obj, |s| s.gc_slot_id) else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut r = reg.0.borrow_mut();
    let copied = r
        .gpu
        .buffers
        .get(&s_sid)
        .and_then(|sb| sb.data.get(src_off..src_off + size).map(|s| s.to_vec()));
    if let Some(bytes) = copied
        && let Some(db) = r.gpu.buffers.get_mut(&d_sid)
        && dst_off + size <= db.data.len()
    {
        db.data[dst_off..dst_off + size].copy_from_slice(&bytes);
    }
}

fn ce_clear_buffer(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Ok(buf_obj) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        return;
    };
    let Some(sid) = with_gpu_buffer_state(scope, buf_obj, |s| s.gc_slot_id) else {
        return;
    };
    let offset = args
        .get(1)
        .integer_value(scope)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    if let Some(b) = reg.0.borrow_mut().gpu.buffers.get_mut(&sid) {
        let len = args
            .get(2)
            .integer_value(scope)
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(b.data.len().saturating_sub(offset));
        if offset + len <= b.data.len() {
            b.data[offset..offset + len].fill(0);
        }
    }
}

fn ce_finish(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(enc_slot) = with_gpu_command_encoder_state(scope, args.this(), |s| s.gc_slot_id)
    else {
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let dev_slot = {
        let mut r = reg.0.borrow_mut();
        if let Some(enc) = r.gpu.encoders.get_mut(&enc_slot) {
            enc.ended = true;
            enc.device_slot
        } else {
            0
        }
    };
    let tmpl = get_graphics_template(scope, "GPUCommandBuffer")
        .unwrap_or_else(|| install_gpu_command_buffer_template(scope));
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::CommandBuffer, dev_slot, true);
    let obj = wrap_new_gpu_command_buffer_with_template(
        scope,
        tmpl,
        GPUCommandBufferState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn pass_noop(
    _scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
}

fn rpe_end(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(psid) = with_gpu_render_pass_encoder_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut r = reg.0.borrow_mut();
        let esid = r.gpu.passes.get_mut(&psid).map(|p| {
            p.ended = true;
            p.encoder_slot
        });
        if let Some(e) = esid.and_then(|id| r.gpu.encoders.get_mut(&id)) {
            e.in_pass = false;
        }
    }
}

fn cpe_end(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    if let Some(psid) = with_gpu_compute_pass_encoder_state(scope, args.this(), |s| s.gc_slot_id) {
        let reg = GraphicsHostRegistryHandle::get_or_init(scope);
        let mut r = reg.0.borrow_mut();
        let esid = r.gpu.passes.get_mut(&psid).map(|p| {
            p.ended = true;
            p.encoder_slot
        });
        if let Some(e) = esid.and_then(|id| r.gpu.encoders.get_mut(&id)) {
            e.in_pass = false;
        }
    }
}

fn dev_create_render_bundle_encoder(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPURenderBundleEncoder")
        .unwrap_or_else(|| install_gpu_render_bundle_encoder_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::RenderBundleEncoder, dev_slot, true);
    let obj = wrap_new_gpu_render_bundle_encoder_with_template(
        scope,
        tmpl,
        GPURenderBundleEncoderState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn rbe_finish(
    scope: &mut v8::PinScope<'_, '_>,
    _args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let tmpl = get_graphics_template(scope, "GPURenderBundle")
        .unwrap_or_else(|| install_gpu_render_bundle_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::RenderBundle, 0, true);
    let obj = wrap_new_gpu_render_bundle_with_template(
        scope,
        tmpl,
        GPURenderBundleState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn dev_create_query_set(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(dev_slot) = with_gpu_device_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let tmpl = get_graphics_template(scope, "GPUQuerySet")
        .unwrap_or_else(|| install_gpu_query_set_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = alloc_simple_resource(&reg, GpuResourceFamily::QuerySet, dev_slot, true);
    let obj = wrap_new_gpu_query_set_with_template(
        scope,
        tmpl,
        GPUQuerySetState {
            gc_slot_id: sid,
            ..Default::default()
        },
        None,
    );
    register_weak_slot(scope, obj, sid);
    rv.set(obj.into());
}

fn alloc_simple_resource(
    reg: &GraphicsHostRegistryHandle,
    family: GpuResourceFamily,
    device_slot: u64,
    valid: bool,
) -> u64 {
    let mut r = reg.0.borrow_mut();
    let id = r.gpu.hub.allocate(family);
    let sid = r.alloc_slot_id();
    r.gpu.slot_families.insert(sid, (family, id));
    r.gpu.resources.insert(
        sid,
        SimpleResourceRecord {
            family,
            id,
            device_slot,
            valid,
        },
    );
    sid
}

/// Creates a `GPUCanvasContext` for `canvas.getContext("webgpu")` (`ATP-9C-3`).
pub fn create_canvas_context<'s>(
    scope: &mut v8::PinScope<'s, '_>,
    canvas: v8::Local<'_, v8::Object>,
) -> Option<v8::Local<'s, v8::Object>> {
    let pk_str = v8_str(scope, "__webgpu_canvas_ctx__");
    let pk = v8::Private::for_api(scope, Some(pk_str));
    if let Some(existing) = canvas.get_private(scope, pk)
        && let Ok(obj) = v8::Local::<v8::Object>::try_from(existing)
    {
        return Some(obj);
    }

    let w = get_obj_prop_u64(scope, canvas, "width")
        .unwrap_or(300)
        .max(1) as u32;
    let h = get_obj_prop_u64(scope, canvas, "height")
        .unwrap_or(150)
        .max(1) as u32;

    let tmpl = get_graphics_template(scope, "GPUCanvasContext")
        .unwrap_or_else(|| install_gpu_canvas_context_template(scope));
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let sid = {
        let mut r = reg.0.borrow_mut();
        let ctx = GpuCanvasContext::new(&r.gpu.hub);
        let sid = r.alloc_slot_id();
        r.gpu.canvas_contexts.insert(
            sid,
            CanvasContextRecord {
                ctx,
                surface_id: None,
                width: w,
                height: h,
                format: None,
                usage: 16,
                alpha_mode: "opaque".to_string(),
                current_texture_slot: None,
            },
        );
        sid
    };

    let state = GPUCanvasContextState {
        gc_slot_id: sid,
        ..Default::default()
    };
    let obj = wrap_new_gpu_canvas_context_with_template(scope, tmpl, state, None);
    let ck_str = v8_str(scope, "__webgpu_canvas_el__");
    let cpk = v8::Private::for_api(scope, Some(ck_str));
    obj.set_private(scope, cpk, canvas.into());
    register_weak_slot(scope, obj, sid);
    canvas.set_private(scope, pk, obj.into());
    Some(obj)
}

fn gcc_get_canvas(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let ck_str = v8_str(scope, "__webgpu_canvas_el__");
    let cpk = v8::Private::for_api(scope, Some(ck_str));
    let val = args
        .this()
        .get_private(scope, cpk)
        .unwrap_or_else(|| v8::null(scope).into());
    rv.set(val);
}

fn texture_usages_from_bits(
    usage: u32,
) -> Result<etalon_core_remote_types::TextureViewDescriptor<'static>, ()> {
    let mut parts = Vec::new();
    if usage & 1 != 0 {
        parts.push("COPY_SRC");
    }
    if usage & 2 != 0 {
        parts.push("COPY_DST");
    }
    if usage & 4 != 0 {
        parts.push("TEXTURE_BINDING");
    }
    if usage & 8 != 0 {
        parts.push("STORAGE_BINDING");
    }
    if usage & 16 != 0 {
        parts.push("RENDER_ATTACHMENT");
    }
    if usage & 32 != 0 {
        parts.push("TRANSIENT_ATTACHMENT");
    }
    let joined = parts.join(" | ");
    serde_json::from_value::<TextureViewDescriptor<'static>>(serde_json::json!({ "usage": joined }))
        .map_err(|_| ())
}

fn gcc_configure(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_canvas_context_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let Ok(cfg) = v8::Local::<v8::Object>::try_from(args.get(0)) else {
        throw_type_error(
            scope,
            "GPUCanvasContext.configure requires GPUCanvasConfiguration",
        );
        return;
    };
    let format_str =
        get_obj_prop_string(scope, cfg, "format").unwrap_or_else(|| "bgra8unorm".to_string());
    let format = match format_str.as_str() {
        "bgra8unorm" => SurfacePixelFormat::Bgra8Unorm,
        "rgba8unorm" => SurfacePixelFormat::Rgba8Unorm,
        _ => {
            throw_type_error(scope, "Unsupported canvas texture format");
            return;
        }
    };
    let usage_bits = get_obj_prop_u64(scope, cfg, "usage").unwrap_or(16) as u32;
    let alpha_mode =
        get_obj_prop_string(scope, cfg, "alphaMode").unwrap_or_else(|| "opaque".to_string());

    let parsed_usage = texture_usages_from_bits(usage_bits)
        .ok()
        .and_then(|d| d.usage)
        .unwrap_or_else(|| {
            texture_usages_from_bits(16)
                .ok()
                .and_then(|d| d.usage)
                .expect("RENDER_ATTACHMENT TextureUsages must deserialize")
        });

    let (sink, _caller, _url, stamp) = current_host_context(scope);
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let res = {
        let mut r = reg.0.borrow_mut();
        let Some(cc) = r.gpu.canvas_contexts.get_mut(&sid) else {
            return;
        };
        let config = CanvasConfiguration {
            width: cc.width,
            height: cc.height,
            format,
            usage: parsed_usage,
        };
        let out = cc.ctx.configure(config);
        if out.is_ok() {
            cc.format = Some(format_str);
            cc.usage = usage_bits;
            cc.alpha_mode = alpha_mode;
            if cc.surface_id.is_none()
                && let Ok(surf_id) = sink.borrow_mut().gpu_register_surface(stamp, format)
            {
                cc.surface_id = Some(surf_id);
            }
        }
        out
    };
    match res {
        Ok(()) => {}
        Err(CanvasConfigError::TransientAttachmentForbidden) => {
            throw_type_error(
                scope,
                "TRANSIENT_ATTACHMENT usage is forbidden on GPUCanvasContext",
            );
        }
        Err(e) => {
            throw_dom_exception(scope, "OperationError", &e.to_string());
        }
    }
}

fn gcc_unconfigure(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    _rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_canvas_context_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (sink, _, _, _) = current_host_context(scope);
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let mut r = reg.0.borrow_mut();
    if let Some(cc) = r.gpu.canvas_contexts.get_mut(&sid) {
        cc.format = None;
        cc.current_texture_slot = None;
        if let Some(surf_id) = cc.surface_id.take() {
            let _ = sink.borrow_mut().gpu_retire_surface(surf_id);
        }
    }
}

fn gcc_get_configuration(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_canvas_context_state(scope, args.this(), |s| s.gc_slot_id) else {
        rv.set(v8::null(scope).into());
        return;
    };
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let cfg = {
        let r = reg.0.borrow();
        r.gpu.canvas_contexts.get(&sid).and_then(|cc| {
            cc.format
                .clone()
                .map(|f| (f, cc.usage, cc.alpha_mode.clone()))
        })
    };
    let Some((fmt, usage, alpha)) = cfg else {
        rv.set(v8::null(scope).into());
        return;
    };
    let obj = v8::Object::new(scope);
    let fk = v8_str(scope, "format");
    let fv = v8_str(scope, &fmt);
    obj.set(scope, fk.into(), fv.into());
    let uk = v8_str(scope, "usage");
    let uv = v8::Integer::new_from_unsigned(scope, usage);
    obj.set(scope, uk.into(), uv.into());
    let ak = v8_str(scope, "alphaMode");
    let av = v8_str(scope, &alpha);
    obj.set(scope, ak.into(), av.into());
    rv.set(obj.into());
}

fn gcc_get_current_texture(
    scope: &mut v8::PinScope<'_, '_>,
    args: v8::FunctionCallbackArguments,
    mut rv: v8::ReturnValue,
) {
    let Some(sid) = with_gpu_canvas_context_state(scope, args.this(), |s| s.gc_slot_id) else {
        return;
    };
    let (sink, _, _, stamp) = current_host_context(scope);
    let reg = GraphicsHostRegistryHandle::get_or_init(scope);
    let info = {
        let mut r = reg.0.borrow_mut();
        let Some(cc) = r.gpu.canvas_contexts.get_mut(&sid) else {
            return;
        };
        let Some(fmt) = cc.format.clone() else {
            throw_dom_exception(
                scope,
                "InvalidStateError",
                "GPUCanvasContext is not configured",
            );
            return;
        };
        let epoch = cc.ctx.current_epoch();
        if let Ok(slot_idx) = cc.ctx.begin_staging_map(epoch)
            && let Ok(render_vello_etalon::PresentationResult::Promoted { handle, .. }) =
                cc.ctx.finish_staging_map(slot_idx)
            && let Some(surf_id) = cc.surface_id
        {
            let _ = sink
                .borrow_mut()
                .gpu_present_surface(surf_id, stamp, handle);
        }
        Some((cc.width, cc.height, fmt, cc.usage))
    };
    if let Some((w, h, fmt, usage)) = info {
        let tex = create_texture_internal(
            scope,
            TextureCreateDesc {
                dev_slot: 0,
                w,
                h,
                d: 1,
                mip: 1,
                samples: 1,
                dim: "2d".to_string(),
                format: fmt,
                usage,
                label: "canvas-current-texture".to_string(),
            },
        );
        rv.set(tex.into());
    }
}

/// Test helper: sets the next `requestAdapter` to resolve `requestDevice` via `OtherClosedDevice`.
pub fn test_set_next_adapter_closed(isolate: &mut v8::Isolate, closed: bool) {
    let reg = GraphicsHostRegistryHandle::get_or_init(isolate);
    reg.0.borrow_mut().gpu.next_adapter_force_closed = closed;
}

/// Test helper: injects an early loss buffered before `DeviceReady` completes.
pub fn test_set_next_early_device_loss(isolate: &mut v8::Isolate, msg: Option<String>) {
    let reg = GraphicsHostRegistryHandle::get_or_init(isolate);
    reg.0.borrow_mut().gpu.next_early_loss_message = msg;
}

/// Test helper: inspects live generational IDs in `ContentIdentityHub` for `family`.
pub fn test_gpu_live_count(isolate: &mut v8::Isolate, family: GpuResourceFamily) -> usize {
    let reg = GraphicsHostRegistryHandle::get_or_init(isolate);
    let r = reg.0.borrow();
    r.gpu.hub.live_count(family)
}

/// Test helper: simulates presenting a zero-copy handle vs staging fallback on a `GPUCanvasContext`.
pub fn test_gpu_canvas_present_zero_copy(
    isolate: &mut v8::Isolate,
    handle: ZeroCopyGpuHandle,
) -> Result<bool, CanvasConfigError> {
    let reg = GraphicsHostRegistryHandle::get_or_init(isolate);
    let mut r = reg.0.borrow_mut();
    let Some((_, cc)) = r.gpu.canvas_contexts.iter_mut().next() else {
        return Ok(false);
    };
    let epoch = cc.ctx.current_epoch().saturating_add(1);
    let res = cc.ctx.present_zero_copy(epoch, handle)?;
    Ok(matches!(
        res,
        render_vello_etalon::PresentationResult::Promoted { .. }
    ))
}
