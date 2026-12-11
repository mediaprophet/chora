# 01 — Etalon WebGPU Lifecycle & Vello Canvas Behavioral Specification

**Target Clean-Room Work Packets:** `WP-5` (`render-vello-etalon`), `WP-9` (`dom-v8-bindings`, WebGPU DOM/IPC)  
**Extraction Mode:** Pure Black-Box Behavioral Specification (Room 1; zero Rust source code copied)

---

## 1. Architecture & Process Ownership Boundary

WebGPU and 2D vector canvas rendering are split across an untrusted content/script domain and a trusted GPU owner domain:

1. **Content / Script Domain:**
   - Owns DOM WebGPU objects (`GPU`, `GPUAdapter`, `GPUDevice`, `GPUQueue`, `GPUBuffer`, `GPUTexture`, `GPUCanvasContext`, pipelines, encoders) and generational resource ID allocation (`IdentityHub`).
   - Holds zero direct GPU driver handles or raw GPU memory pointers.
   - Communicates exclusively via typed request/notification messages (`WebGPURequest` -> GPU owner, `WebGPUMsg` <- GPU owner) and shared-memory buffers for staging read/write payloads.

2. **Trusted GPU Owner Domain:**
   - Single-threaded GPU owner loop (`Etalon` owner thread) owning the `etalon-core-remote` `Global` hub (deliberately non-`Send`, non-`Sync`).
   - Polls GPU devices non-blockingly (`poll_all_devices(false)` on a 2 ms idle cadence when the request channel is empty) and drains completion queues on the owner thread.
   - Enforces W3C WebGPU compliance flags (`STRICT_WEBGPU_COMPLIANCE`, `AUTOMATIC_TIMESTAMP_NORMALIZATION`), memory budget thresholds (`95%` for resource creation, `99%` for device loss), and backend selection (`PRIMARY` by default, or comma-separated preference override).
   - Rejects any untrusted device request specifying native-only (`etalon`-internal) feature flags fail-closed before driver device creation. Trusted host-only capabilities (such as external-texture support when the adapter advertises it) are attached solely by the GPU owner, never accepted from content descriptors.

---

## 2. Generational Identity Allocation & Lifetime Invariant

- **Per-Family Isolation:** Every WebGPU resource family (`Adapter`, `Device`, `Queue`, `Buffer`, `BindGroup`, `BindGroupLayout`, `ComputePipeline`, `PipelineLayout`, `ShaderModule`, `CommandEncoder`, `CommandBuffer`, `Texture`, `TextureView`, `Sampler`, `RenderPipeline`, `RenderBundle`, `ComputePassEncoder`, `RenderPassEncoder`, `QuerySet`, `ExternalTexture`, `RenderBundleEncoder`) maintains an independent ID allocator (`(index, epoch)`).
- **Concurrency Safety:** Each family allocator is independently guarded so allocating/freeing an ID in one family never blocks another, and no IPC, callback, or cross-family operation occurs while holding an allocator lock. Allocator lock poisoning is terminal (never reuse potentially corrupted ID state).
- **Epoch Monotonicity:** Freeing an ID advances its epoch on reuse so a newly allocated ID is never equal to a previously freed ID at the same index.
- **Owner-First Retirement Rule:** Content MUST NOT free a resource ID back to its `IdentityHub` immediately on DOM garbage collection or drop unless the GPU owner never received the reservation (e.g., IPC send failed). Instead:
  1. Content sends `Drop<Resource>(id)` (or `DropDevice(device_id)`).
  2. GPU owner removes the resource from its backend hub and releases backend objects.
  3. GPU owner sends `Free<Resource>(id)` (or `FreeDevice { device_id, queue_id, pipeline_id }` / `FreeRejectedDevice { device_id, queue_id }`) back to script.
  4. Only upon receiving `Free*` does script return the ID to `IdentityHub`.

---

## 3. Device Readiness & Device-Loss Barrier (`DeviceReady` State Machine)

When `RequestDevice` succeeds asynchronously, a `DeviceLost` callback could fire on the GPU owner before script receives the `RequestDevice` response and inserts the `GPUDevice` into its weak DOM registry (`GlobalScope::gpu_devices`). Without a barrier, a `DeviceLost` message could overtake `RequestDevice` completion or address an unregistered device.

### 3.1 State Variables per Device Scope

| Field | Initial Value | Meaning |
| :--- | :--- | :--- |
| `ready` | `false` | Whether content has registered the `GPUDevice` weak entry and sent `DeviceReady` |
| `retired` | `false` | Whether the device ID epoch has been retired (`DropDevice` or undelivered success) |
| `lost` | `false` | Whether a loss event has already been recorded |
| `pending` | `None` | Buffered `(DeviceLostReason, message)` awaiting `DeviceReady` |

### 3.2 State Transitions

| Event | Precondition | Next State | Output / Side Effect |
| :--- | :--- | :--- | :--- |
| `record_loss(reason, msg)` | `retired == true` OR `lost == true` | Unchanged | No-op (`None`); loss delivered at most once |
| `record_loss(reason, msg)` | `!retired && !lost && ready` | `lost = true` | Emit `WebGPUMsg::DeviceLost` immediately |
| `record_loss(reason, msg)` | `!retired && !lost && !ready` | `lost = true`, `pending = Some((reason, msg))` | Buffer event; emit nothing yet |
| `DeviceReady` received (`registered()`) | `retired == true` | Unchanged | No-op (`None`) |
| `DeviceReady` received (`registered()`) | `!retired` and `pending == Some(ev)` | `ready = true`, `pending = None` | Flush buffered `WebGPUMsg::DeviceLost` once |
| `DeviceReady` received (`registered()`) | `!retired` and `pending == None` | `ready = true` | No message emitted; future loss emits immediately |
| `DropDevice` / `retire()` | Any | `retired = true`, `pending = None` | Cancels any undelivered early loss; subsequent `record_loss` and `registered` return `None`; removes device scope before freeing backend `Queue`/`Device` IDs |

### 3.3 `RequestDevice` Outcome Matrix

| Backend Outcome | IPC Delivery | GPU Owner Action | Script Action |
| :--- | :--- | :--- | :--- |
| Success | Delivered | Register `DeviceScope`, attach `uncapturederror` + `device_lost` handlers, mask features to WebGPU-public set | Create `GPUDevice`, insert into weak registry, send `DeviceReady`, resolve `requestDevice` promise |
| Success | Undelivered (channel closed) | Retire scope, remove backend queue & device, send `FreeRejectedDevice` | N/A (promise abandoned); IDs freed via `FreeRejectedDevice` |
| `UnsupportedFeature` | Delivered or Undelivered | Do not register scope; send `FreeRejectedDevice` | Reject `requestDevice` promise with `TypeError`; free IDs on `FreeRejectedDevice` |
| `LimitsExceeded` | Delivered or Undelivered | Do not register scope; send `FreeRejectedDevice` | Reject `requestDevice` promise with `OperationError`; free IDs on `FreeRejectedDevice` |
| `Other` (unfulfillable request) | Delivered | Import a **Closed Device** (`ClosedDeviceFactory`, §4) into `(device_id, queue_id)`, insert `DeviceScope` with `is_lost = true` | Create `GPUDevice`, register it, resolve `lost` promise immediately with `reason = "unknown"`, resolve `requestDevice` promise with that already-lost `GPUDevice` |

---

## 4. Closed-Device Semantics (`ClosedDeviceFactory`)

Per the W3C WebGPU spec, when `requestDevice()` fails for environmental reasons (`RequestDeviceError::Other`), `requestDevice()` MUST NOT reject; it MUST resolve with an already-lost `GPUDevice`.

### 4.1 Invariants
1. **Private Noop Instance Isolation:** A dedicated private backend instance with `Backends::NOOP` (downlevel defaults) is used exclusively to mint already-destroyed `(device, queue)` pairs. This private instance MUST NEVER appear in browser adapter enumeration (`requestAdapter`).
2. **Pre-Publication Destruction:** The minted device is destroyed (`device.destroy()`) and verified invalid (`!is_valid()`) *before* its IDs are imported into the GPU owner's `Global` hub.
3. **Canonical Error Propagation:** Because the closed device is a real backend resource in the `Global` hub (not a fabricated sentinel ID), all subsequent operations on it follow canonical WebGPU rules:
   - Resource creation (`createBuffer`, `createTexture`, etc.) returns valid-ID objects backed by invalid backend resources.
   - `buffer.mapAsync` completes with `BufferMapError::Aborted`.
   - `queue.submit` and `queue.onSubmittedWorkDone` complete without executing GPU work.
   - Lost devices do NOT emit validation errors (`popErrorScope` returns `None`).
   - Referencing a resource owned by a closed device from a separate *live* device produces a `Validation` error on the live device.
4. **Polling:** The private Noop instance MUST be polled alongside the main `Global` hub on each owner loop tick so closed-device work/map callbacks drain cleanly.

---

## 5. Async Map-Delivery & Shared Memory Staging (`MapDelivery` & `OwnerQueue`)

### 5.1 Owner-Thread Callback Marshalling (`OwnerQueue`)
1. Backend completion callbacks (from any driver/worker thread) MUST NOT borrow or capture the non-`Send` GPU `Global` hub.
2. Instead, `OwnerQueue` assigns a monotonic `u64` ID (checked increment; panics on `u64::MAX` exhaustion) and returns a `Send + FnOnce(Result)` closure that pushes `(id, result)` onto an MPSC channel.
3. On the GPU owner thread, `drain()` pops `(id, result)`, removes the callback from the pending `BTreeMap` **before** invoking it (preventing re-entrancy borrow panics if a callback enqueues new work), and executes it on the owner thread.
4. **Teardown / Cancellation:**
   - `cancel_all` swaps out all pending callbacks in registration order and invokes each with `BufferAccessError::MapAborted`. Late backend signals for cancelled IDs are silently ignored.
   - Dropping `OwnerQueue` drops uncompleted callbacks immediately; late backend signals see a closed receiver and are no-ops.
5. **Cross-Operation Ordering Invariant:** `queue.onSubmittedWorkDone` signals share the exact same `OwnerQueue` FIFO (`register_signal`) as `BufferMapAsync` callbacks. Therefore, any `mapAsync` completion enqueued prior to `onSubmittedWorkDone` is **guaranteed** to drain and be delivered to content before `onSubmittedWorkDone` resolves.

### 5.2 Acknowledged Map-Delivery Guard (`MapDelivery`)
1. When `BufferMapAsync` succeeds on the GPU owner:
   - Bounds validation (`mapping_range`) MUST verify `actual_size == claimed_size`, `offset + size` does not overflow `u64`, `offset <= end <= actual_size`, and both fit `usize`. Mismatches fail with `BufferAccessError::Failed` before any allocation or slicing.
   - For `HostMap::Read`, the mapped GPU bytes are copied into a `GenericSharedMemory` region sized to `actual_size`.
   - A `MapDelivery` guard holding a reference to the backend buffer is constructed *only* after backend map success.
   - Only if sending the `Mapping` response over IPC to content **succeeds** is `MapDelivery::delivered()` called (disarming the guard).
   - If IPC send fails or shared-memory validation fails, `MapDelivery` drops and immediately unmaps the backend buffer so no orphaned GPU mapping remains locked.
2. **Unmap / Write-Back Validation (`write_mapped_bytes`):**
   - On `UnmapBuffer` with `BufferUpdate::Write(shared_mem, range)`, validate `range.start <= range.end`, `shared_mem.len() == actual_size`, and `range.end <= actual_size` before obtaining a write-only slice and copying into the GPU mapping; only then invoke `buffer_unmap` and retain the `GenericSharedMemory` for potential reuse.

---

## 6. Async Pipeline Creation & Resource Error Semantics

### 6.1 Async Pipeline Creation After Device Loss (`pipeline_creation`)
- For `createComputePipelineAsync` and `createRenderPipelineAsync`:
  1. Attempt creation via `device_create_*_pipeline_or_error`.
  2. If creation returns an error AND `!global.resolve_device_id(device).is_valid()` (the device is lost/destroyed):
     - Fall back to registering the pipeline through the non-erroring `device_create_*_pipeline` path so a real invalid pipeline object is bound to `pipeline_id` in the `Global` hub.
     - Resolve the async promise successfully with that pipeline handle (matching W3C WebGPU: async pipeline creation on a lost device resolves rather than rejecting with `GPUPipelineError`).
  3. Otherwise, propagate `PipelineError::Validation` -> `Error::Validation` or `PipelineError::Internal` -> `Error::Internal`.
  4. If creation failed on a live device OR sending the async result over IPC failed (`undelivered`), remove any registered pipeline from `Global` and emit `WebGPUMsg::Free*Pipeline(id)` so script frees the ID.

### 6.2 Materializing Invalid Resources (`resource_errors`)
- When content-side descriptor conversion fails (e.g., invalid `GPUTextureViewDescriptor` where `descriptor` is `None`), content already generated the validation error or must surface an invalid resource without duplicating validation errors on the device timeline.
- For `CreateTextureView` with `descriptor = None`:
  1. Push a nested `ErrorFilter::Validation` scope on `device_id`.
  2. Invoke `texture_create_view` with an unconditionally invalid descriptor (`mip_level_count: Some(0)`), which forces Etalon's canonical validator to register a real invalid `TextureView` object at `texture_view_id`.
  3. Pop and discard the nested validation scope so the adapter does not emit a duplicate validation error to content.
- For `CreateBindGroupLayout` with `descriptor = None` and `ImportExternalTexture` with `plane0 = None`: invoke the explicit `create_bind_group_layout_error` / `create_external_texture_error` registration entry points so the ID resolves to a genuine invalid resource rather than an absent ID.
- Error mapping (`Error::from_etalon_error`): `Validation`, `OutOfMemory`, and `Internal` map 1:1; `ErrorType::DeviceLost` returns `None` (suppressed from validation scopes and `uncapturederror`, handled exclusively via the `DeviceLost` callback).
- `dispatch_error`: Only dispatches to `device_handle_error` if `device_id` is registered and `!is_lost`.

---

## 7. WebGPU Canvas Presentation & Vello 2D Canvas Semantics

### 7.1 `GPUCanvasContext` Presentation Pipeline
- **Supported Formats:** `bgra8unorm`, `rgba8unorm`. `TRANSIENT_ATTACHMENT` usage is rejected with `TypeError`.
- **Staging Ring:** Reserves `PRESENTATION_BUFFER_COUNT = 10` `BufferId`s per context in `Unassigned` state, transitioning through `Unassigned -> Available -> Mapping -> Mapped -> Available`.
- **Presentation (`Present`):**
  1. Content sends `PendingTexture { texture_id, encoder_id, command_buffer_id, configuration }` and `canvas_epoch`, then expires `[[currentTexture]]` (`texture.destroy()`).
  2. GPU owner selects a compatible `Available` staging buffer (recreating if device/size changed, aligned to `COPY_BYTES_PER_ROW_ALIGNMENT`), encodes `copy_texture_to_buffer`, submits to `queue_id`, and issues `buffer_map_async(Read)`.
  3. On completion, the GPU owner copies mapped bytes to an owned CPU `Vec<u8>`, drops the mapping guard, unmaps the GPU buffer, promotes the `PresentationStagingBuffer` if its monotonic `Epoch` >= current presentation epoch, and calls `paint_api.update_image(...)`.
  4. On `DestroyContext`, inactive staging buffers notify `Poller` via `release_sender`; `Poller` removes allocated buffers from `Global` and sends `WebGPUMsg::FreeBuffer(id)` back to script, and deletes the compositor `ImageKey`.
- **Target Clean-Room Enhancement (`WP-5`):** Replace CPU readback staging with zero-copy cross-process GPU texture handles (`DXGI Shared Handle` / `DMA-BUF` / `IOSurface`) over `etalon-core-remote` while preserving the exact epoch ordering, `GetImage` snapshot semantics, and resource teardown invariants.

### 7.2 Vello 2D Canvas Target (`VelloDrawTarget`)
- **Backend Selection:** Uses Etalon (`vello::etalon`) with `Backends::from_env() - Backends::GL` (GL excluded to avoid collision with compositor GL contexts).
- **Pixel Format:** Unpremultiplied `RGBA8` (`Rgba8Unorm`), `COPY_BYTES_PER_ROW_ALIGNMENT`-padded readback buffer.
- **3-State Render Machine (`State`):**
  - `Drawing`: Recording commands into `vello::Scene`.
  - `RenderedToTexture`: `vello::Renderer::render_to_texture` executed; `scene` reset and active clip stack re-pushed.
  - `RenderedToBuffer`: `render_texture` copied to `rendered_buffer` via `copy_texture_to_buffer` and submitted to `queue`.
- **Transitions:**
  - Any draw call in `RenderedToTexture` or `RenderedToBuffer` calls `ensure_drawing()`, temporarily popping clip layers, drawing the previous `render_image` (`override_image` bound to `render_texture`) as background, re-pushing clips, and entering `Drawing`.
  - `clear_rect` covering the full unclipped viewport resets `scene`, clears `clips`, and enters `Drawing` without rendering the prior background.
  - `snapshot()` / `image_descriptor_and_serializable_data()` triggers `render_to_buffer()` -> `map_async(Read)` -> `block_on_etalon` -> read slice -> `unmap()`.
  - `Drop` unbinds `override_image(..., None)`.

---

## 8. GPU Dependency Pinning Invariant

- Upstream `wgpu*` (other than the pinned Etalon `wgpu` compatibility shim if present), `vello`, `vello_shaders`, and `deno_webgpu` are forbidden.
- All GPU/shader crates (`etalon`, `etalon-core`, `etalon-core-remote`, `etalon-core-remote-types`, `etalon-types`, `etalon-hal`, `prism`, `prism-types`) and vector-compute crates (`vector-compute-renderer`, `vector-compute-shaders`, `gpu-command-profiler`) MUST resolve strictly to reviewed pinned revisions/hashes.
