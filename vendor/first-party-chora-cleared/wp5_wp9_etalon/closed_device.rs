// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Genuine, already-closed Etalon resources for unfulfillable WebGPU requests.
//!
//! This private instance is never involved in browser adapter selection. A
//! device is destroyed before its reserved IDs are published in the main hub.
//! Canonical Etalon invalid-resource propagation then handles resource creation,
//! cross-device validation, mapping and teardown without absent or invented IDs.

use etalon_core_remote::global::Global;
use etalon_core_remote_types::id::{DeviceId, QueueId};
use std::sync::Arc;
use etalon_core::instance::{Adapter, Instance};

pub(crate) struct ClosedDeviceFactory {
    instance: Arc<Instance>,
    adapter: Arc<Adapter>,
}

impl ClosedDeviceFactory {
    pub(crate) fn new() -> Result<Self, String> {
        let instance = Instance::new(
            "Chora private closed resources",
            etalon_types::InstanceDescriptor {
                backends: etalon_types::Backends::NOOP,
                backend_options: etalon_types::BackendOptions {
                    noop: etalon_types::NoopBackendOptions {
                        enable: true,
                        features: Some(etalon_types::Features::empty()),
                        limits: Some(etalon_types::Limits::downlevel_defaults()),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                flags: etalon_types::InstanceFlags::empty(),
                memory_budget_thresholds: Default::default(),
                display: None,
            },
            None,
        );
        let adapter = instance
            .request_adapter(
                &etalon_types::RequestAdapterOptions::default(),
                etalon_types::Backends::NOOP,
            )
            .map_err(|error| error.to_string())?;
        Ok(Self { instance, adapter })
    }

    pub(crate) fn import_closed(
        &self,
        global: &Global,
        device_id: DeviceId,
        queue_id: QueueId,
    ) -> Result<(), String> {
        // The application's descriptor has already been checked against its
        // real adapter. It must never be reinterpreted as Noop capabilities.
        let (device, queue) = self
            .adapter
            .request_device(&etalon_types::DeviceDescriptor {
                label: Some("Chora closed WebGPU device".into()),
                required_limits: etalon_types::Limits::downlevel_defaults(),
                ..Default::default()
            })
            .map_err(|error| error.to_string())?;
        device.destroy();
        assert!(
            !device.is_valid(),
            "A closed device must never be published as live"
        );
        global.import_device(device, device_id);
        global.import_queue(queue, queue_id);
        Ok(())
    }

    pub(crate) fn poll(&self) -> Result<bool, etalon_core::device::WaitIdleError> {
        self.instance.poll_all_devices(false)
    }
}

#[cfg(test)]
mod tests {
    use super::ClosedDeviceFactory;
    use etalon_core_remote::global::Global;
    use etalon_core_remote_types::{
        BufferDescriptor, binding_model::*, ffi::FfiOption, identity::IdentityHub,
    };
    use std::{borrow::Cow, sync::mpsc, time::Duration};

    fn target() -> Global {
        Global::new(
            "closed-resource target",
            etalon_types::InstanceDescriptor {
                backends: etalon_types::Backends::empty(),
                flags: etalon_types::InstanceFlags::empty(),
                backend_options: Default::default(),
                memory_budget_thresholds: Default::default(),
                display: None,
            },
            None,
        )
    }

    #[test]
    fn closed_resources_are_private_and_complete_without_execution() {
        let factory = ClosedDeviceFactory::new().unwrap();
        let global = target();
        let ids = IdentityHub::default();
        let device = ids.devices.process();
        let queue = ids.queues.process();
        factory.import_closed(&global, device, queue).unwrap();
        assert!(!global.resolve_device_id(device).is_valid());
        let adapter = ids.adapters.process();
        assert!(
            global
                .request_adapter(
                    &etalon_core_remote_types::RequestAdapterOptions {
                        power_preference: etalon_types::PowerPreference::None,
                        force_fallback_adapter: false
                    },
                    false,
                    etalon_types::Backends::all(),
                    adapter
                )
                .is_err(),
            "The private Noop adapter must not appear in the browser Global"
        );
        global.device_push_error_scope(device, etalon_types::error::ErrorFilter::Validation);
        let buffer = ids.buffers.process();
        global.device_create_buffer(
            device,
            &BufferDescriptor {
                label: None,
                size: 16,
                usage: etalon_types::BufferUsagesWebGPU::MAP_READ
                    | etalon_types::BufferUsagesWebGPU::COPY_DST,
                mapped_at_creation: false,
            },
            buffer,
        );
        let (map_sender, map_receiver) = mpsc::channel();
        global.buffer_map_async(
            buffer,
            0,
            Some(16),
            etalon_core::resource::BufferMapOperation {
                mode: etalon_types::MapMode::Read,
                callback: Some(Box::new(move |result| {
                    map_sender.send(result).unwrap();
                })),
            },
        );
        factory.poll().unwrap();
        assert!(
            map_receiver
                .recv_timeout(Duration::from_secs(1))
                .unwrap()
                .is_err()
        );
        let encoder = ids.command_encoders.process();
        let commands = ids.command_buffers.process();
        global.device_create_command_encoder(device, &Default::default(), encoder);
        global.command_encoder_clear_buffer(encoder, buffer, 0, None);
        global.command_encoder_finish(encoder, &Default::default(), commands);
        assert_eq!(global.queue_submit(queue, &[commands]), None);
        let (done_sender, done_receiver) = mpsc::channel();
        global.queue_on_submitted_work_done(
            queue,
            Box::new(move || {
                done_sender.send(()).unwrap();
            }),
        );
        factory.poll().unwrap();
        done_receiver.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(
            global.device_pop_error_scope(device).unwrap().is_none(),
            "Lost devices do not generate validation errors"
        );
        drop(global.command_buffer_remove(commands));
        drop(global.command_encoder_remove(encoder));
        drop(global.buffer_remove(buffer));
        drop(global.queue_remove(queue));
        drop(global.device_remove(device));
        ids.devices.free(device);
        ids.queues.free(queue);
        assert_ne!(ids.devices.process(), device);
        assert_ne!(ids.queues.process(), queue);
    }

    #[test]
    fn cross_device_reference_to_closed_resource_is_validation_error() {
        let factory = ClosedDeviceFactory::new().unwrap();
        let global = target();
        let ids = IdentityHub::default();
        let closed = ids.devices.process();
        let closed_queue = ids.queues.process();
        factory
            .import_closed(&global, closed, closed_queue)
            .unwrap();
        let invalid_buffer = ids.buffers.process();
        global.device_create_buffer(
            closed,
            &BufferDescriptor {
                label: None,
                size: 16,
                usage: etalon_types::BufferUsagesWebGPU::UNIFORM,
                mapped_at_creation: false,
            },
            invalid_buffer,
        );
        let (live_device, live_queue) = factory
            .adapter
            .request_device(&etalon_types::DeviceDescriptor {
                label: None,
                required_limits: etalon_types::Limits::downlevel_defaults(),
                ..Default::default()
            })
            .unwrap();
        let live = ids.devices.process();
        let queue = ids.queues.process();
        global.import_device(live_device, live);
        global.import_queue(live_queue, queue);
        global.device_push_error_scope(live, etalon_types::error::ErrorFilter::Validation);
        let layout = ids.bind_group_layouts.process();
        global.device_create_bind_group_layout(
            live,
            &BindGroupLayoutDescriptor {
                label: None,
                entries: Cow::Owned(vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: etalon_types::ShaderStagesWebGPU::COMPUTE,
                    buffer: FfiOption::Some(BufferBindingLayout {
                        ty: etalon_types::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    }),
                    sampler: FfiOption::None,
                    texture: FfiOption::None,
                    storage_texture: FfiOption::None,
                    external_texture: false,
                }]),
            },
            layout,
        );
        global.device_create_bind_group(
            live,
            &BindGroupDescriptor {
                label: None,
                layout,
                entries: Cow::Owned(vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer(BufferBinding {
                        buffer: invalid_buffer,
                        offset: 0,
                        size: FfiOption::Some(16),
                    }),
                }]),
            },
            ids.bind_groups.process(),
        );
        let error = global
            .device_pop_error_scope(live)
            .unwrap()
            .expect("Cross-device invalid resource must be rejected");
        assert!(matches!(error, etalon_types::error::Error::Validation { .. }));
        assert!(global.resolve_device_id(live).is_valid());
        let texture = ids.textures.process();
        global.device_create_texture(
            live,
            &etalon_core_remote_types::TextureDescriptor {
                label: None,
                size: etalon_types::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: etalon_types::TextureDimension::D2,
                format: etalon_types::TextureFormat::Rgba8Unorm,
                usage: etalon_types::TextureUsages::TEXTURE_BINDING,
                view_formats: vec![],
            },
            texture,
        );
        let invalid_view = ids.texture_views.process();
        global.device_push_error_scope(live, etalon_types::error::ErrorFilter::Validation);
        crate::resource_errors::invalid_texture_view(&global, live, texture, invalid_view);
        assert!(
            global.device_pop_error_scope(live).unwrap().is_none(),
            "Adapter must not duplicate content's descriptor validation"
        );
        let texture_layout = ids.bind_group_layouts.process();
        global.device_create_bind_group_layout(
            live,
            &BindGroupLayoutDescriptor {
                label: None,
                entries: Cow::Owned(vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: etalon_types::ShaderStagesWebGPU::COMPUTE,
                    buffer: FfiOption::None,
                    sampler: FfiOption::None,
                    texture: FfiOption::Some(TextureBindingLayout {
                        sample_type: etalon_types::TextureSampleType::Float { filterable: true },
                        view_dimension: etalon_types::TextureViewDimension::D2,
                        multisampled: false,
                    }),
                    storage_texture: FfiOption::None,
                    external_texture: false,
                }]),
            },
            texture_layout,
        );
        global.device_push_error_scope(live, etalon_types::error::ErrorFilter::Validation);
        global.device_create_bind_group(
            live,
            &BindGroupDescriptor {
                label: None,
                layout: texture_layout,
                entries: Cow::Owned(vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(invalid_view),
                }]),
            },
            ids.bind_groups.process(),
        );
        assert!(
            matches!(
                global.device_pop_error_scope(live).unwrap(),
                Some(etalon_types::error::Error::Validation { .. })
            ),
            "Failed conversion must register an invalid view, not an absent or valid ID"
        );
    }
    #[test]
    fn lost_async_pipeline_resolves_with_registered_invalid_resource() {
        let factory = ClosedDeviceFactory::new().unwrap();
        let global = target();
        let ids = IdentityHub::default();
        let device = ids.devices.process();
        factory
            .import_closed(&global, device, ids.queues.process())
            .unwrap();
        let shader = ids.shader_modules.process();
        global.device_create_shader_module(
            device,
            &etalon_core_remote_types::ShaderModuleDescriptor {
                label: None,
                code: Cow::Borrowed("@compute @workgroup_size(1) fn main() {}"),
            },
            shader,
        );
        let pipeline = ids.compute_pipelines.process();
        let descriptor = etalon_core_remote_types::pipelines::ComputePipelineDescriptor {
            label: None,
            layout: None,
            stage: etalon_core_remote_types::pipelines::ProgrammableStageDescriptor {
                module: shader,
                entry_point: Some(Cow::Borrowed("main")),
                constants: Default::default(),
            },
        };
        crate::pipeline_creation::compute(&global, device, &descriptor, pipeline).unwrap();
        // Resolving would panic if the helper merely returned an invented ID.
        drop(global.resolve_compute_pipeline_id(pipeline));
    }
    #[test]
    fn map_delivery_retains_only_acknowledged_successful_mappings() {
        let factory = ClosedDeviceFactory::new().unwrap();
        let global = target();
        let ids = IdentityHub::default();
        let (device, queue) = factory
            .adapter
            .request_device(&etalon_types::DeviceDescriptor {
                label: None,
                required_limits: etalon_types::Limits::downlevel_defaults(),
                ..Default::default()
            })
            .unwrap();
        let device_id = ids.devices.process();
        global.import_device(device, device_id);
        global.import_queue(queue, ids.queues.process());
        for delivered in [false, true] {
            let id = ids.buffers.process();
            global.device_create_buffer(
                device_id,
                &BufferDescriptor {
                    label: None,
                    size: 16,
                    usage: etalon_types::BufferUsagesWebGPU::MAP_WRITE,
                    mapped_at_creation: true,
                },
                id,
            );
            let buffer = global.resolve_buffer_id(id);
            assert!(buffer.get_mapped_range(0, Some(16)).is_ok());
            assert!(crate::map_delivery::write_mapped_bytes(&buffer, &[7; 16], 0..16).is_ok());
            assert!(crate::map_delivery::write_mapped_bytes(&buffer, &[7; 16], 12..8).is_err());
            assert!(crate::map_delivery::write_mapped_bytes(&buffer, &[7; 8], 0..8).is_err());
            assert!(crate::map_delivery::write_mapped_bytes(&buffer, &[7; 16], 8..20).is_err());
            assert!(buffer.get_mapped_range(0, Some(16)).is_ok());
            let delivery = crate::map_delivery::MapDelivery::new(buffer.clone());
            if delivered {
                delivery.delivered();
            } else {
                // Includes a dropped response or failed shared-memory validation.
                assert!(crate::map_delivery::mapping_range(buffer.size(), 8, 0, Some(8)).is_err());
                drop(delivery);
            }
            assert_eq!(buffer.get_mapped_range(0, Some(16)).is_ok(), delivered);
            buffer.unmap();
            drop(global.buffer_remove(id));
        }
    }

    #[test]
    fn map_completion_precedes_queue_done_after_owner_marshalling() {
        use std::{cell::RefCell, rc::Rc};
        let factory = ClosedDeviceFactory::new().unwrap();
        let global = target();
        let ids = IdentityHub::default();
        let device = ids.devices.process();
        let queue = ids.queues.process();
        factory.import_closed(&global, device, queue).unwrap();
        let buffer = ids.buffers.process();
        global.device_create_buffer(
            device,
            &BufferDescriptor {
                label: None,
                size: 16,
                usage: etalon_types::BufferUsagesWebGPU::MAP_READ,
                mapped_at_creation: false,
            },
            buffer,
        );
        let completions =
            crate::owner_queue::OwnerQueue::<Global, etalon_core::resource::BufferAccessResult>::new(
            );
        let events = Rc::new(RefCell::new(vec![]));
        let mapped_events = events.clone();
        let mapped = completions.register(move |_, result| {
            assert!(matches!(
                etalon_core_remote::map_buffer_access_error(result.unwrap_err()),
                etalon_core_remote_types::BufferMapError::Aborted(_)
            ));
            mapped_events.borrow_mut().push("map-aborted");
        });
        global.buffer_map_async(
            buffer,
            0,
            Some(16),
            etalon_core::resource::BufferMapOperation {
                mode: etalon_types::MapMode::Read,
                callback: Some(mapped),
            },
        );
        let done_events = events.clone();
        let done = completions.register_signal(Ok(()), move |_| {
            done_events.borrow_mut().push("queue-done");
        });
        global.queue_on_submitted_work_done(queue, done);
        factory.poll().unwrap();
        assert!(
            events.borrow().is_empty(),
            "Backend callbacks only signal the owner"
        );
        completions.drain(&global);
        assert_eq!(*events.borrow(), vec!["map-aborted", "queue-done"]);
    }
}
