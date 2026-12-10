# 08 — `git log` Provenance Report (`C:\github\chora`)

**Repository Audited:** `C:\github\chora` (`WebCivics/chora`, product name `webizen-WWW-engine`, Cargo package `servo`)  
**Audit Scope:** Commit history (`git log -- . ":(exclude)tests/wpt"`) and working-tree status (`git status --untracked-files=all -- . ":(exclude)tests/wpt"`).  
**Clean-Room Compliance:** `C:\github\chora\tests\wpt` was **NEVER** read, listed, grepped, or included in any `git` query.

---

## 1. Fork Provenance & Commit Timeline

| Milestone | Commit SHA | Author | Date | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **Upstream Servo Snapshot** | `79ee827b6a5a60a40cab662223f555528571ebcc` | Nico Burns (`servo/servo` `main`) | `2026-10-19T23:38:03Z` | `layout: Upgrade Taffy to v0.15.0 (#49024)` (last upstream Servo commit before fork divergence) |
| **Commit 1 (First-Party)** | `f42e01c686ba24aa6f25d24ad308a6c004077220` | `mediaprophet` (`34872169+mediaprophet@users.noreply.github.com`) | `2026-10-21T01:07:44+1100` | `chora: Transform into embeddable Chora library, update README and CI workflows` (`63` non-WPT files: `embedded_library` profile, PQ TLS 1.3, custom protocol handlers, `keystore.rs`, `user_contents.rs`, `ffi/capi/lib.rs`, `DEPENDENCY_AUDIT_REPORT.md`) |
| **Commit 2 (First-Party)** | `562be9ad547469ac8c3f94cf36980d78d23a3b82` | `mediaprophet` | `2026-11-20T12:50:52+1100` | `docs: record Servo fork provenance and MPL license boundary` (`AGENTS.md`, `LICENSE-BOUNDARY.md`, `README.md`) |
| **Commit 3 (First-Party / `HEAD`)** | `eb08f91573301c59ba30d368657c90e4960ec15f` | `mediaprophet` | `2026-11-20T13:43:12+1100` | `docs: point independent Chora repository at WebCivics/chora` (`LICENSE-BOUNDARY.md`, `README.md`) |
| **Working Tree (Uncommitted)** | *(dirty working tree atop `eb08f915733`)* | Local workspace | Post-`2026-11-20` | Etalon WebGPU migration & lifecycle hardening, `TlsController` live root reload, WebCrypto host-key admission hardening, Solid/LDP/WebID-TLS client modules, `HostMessaging` (`ChoraMessaging`) lifecycle & origin scoping, fail-closed `sandbox.rs`, `owned_handle.rs`, `vendor/hypermedia/` overlay, `docs/WWW-STANDARDS.md` |

---

## 2. Classification Matrix: First-Party Standalone Files vs. Behind-the-Wall Servo Files

### 2.1 Category A — 100%-Original Standalone Files (Zero Servo Code Derivation)
These files were authored 100% from scratch by the copyright holder (`Timothy Charles Holborn` / `WebCivics` / `mediaprophet`), contain **zero** upstream Servo code, and **do not** import internal Servo DOM/layout/constellation crates (note: source files still carry MPL-2.0 headers in `chora` today, so any direct reuse outside `chora` requires explicit relicensing by the sole copyright holder; for the clean-room browser `WP-0`–`WP-12`, only black-box specs in `specs/extracted/` are consumed by Room 2):

| File Path | Status in `git` | Origin & Dependencies | Direct Relicensing Eligibility (by Sole Author) |
| :--- | :--- | :--- | :--- |
| `DEPENDENCY_AUDIT_REPORT.md` | Committed (`f42e01c686b`) | Cross-workspace crates.io audit Markdown | Yes (pure documentation) |
| `LICENSE-BOUNDARY.md` | Committed (`562be9ad547`, `eb08f915733`) | Ring-fence & fork provenance doc | Yes (pure documentation) |
| `docs/WWW-STANDARDS.md` | Untracked | Solid / WWW standards architecture doc | Yes (pure documentation) |
| `components/script_bindings/webidls/ChoraMessaging.webidl` | Untracked | 13-line pure WebIDL interface contract | Yes (pure WebIDL; clean-room generalized to `HostMessaging.webidl`) |
| `components/shared/embedder/message_lifecycle.rs` | Untracked | Stdlib-only (`HashMap`, `Duration`, `Instant`) bounded `PendingRequests` state machine + unit tests | Yes (zero Servo deps) |
| `ffi/capi/owned_handle.rs` | Untracked | Stdlib-only `Box::from_raw` transfer helper + unit tests | Yes (zero Servo deps) |
| `components/config/sandbox.rs` | Untracked | Stdlib-only fail-closed `SandboxPolicyError` & `validate_sandbox_request` + unit tests | Yes (zero Servo deps) |
| `components/net/solid/webid_tls.rs` | Untracked | Stdlib-only `WebIdTlsSession` cache + unit tests | Yes (zero Servo deps) |
| `components/net/solid/backend.rs` | Untracked | Pure trait/struct (`SocialWebBackend`, `SolidWriteRequest`, `SolidNativeBackend`), imports only sibling `webid_tls` | Yes (zero Servo deps) |
| `components/shared/embedder/keystore.rs` | Committed (`f42e01c686b`) | `EmbedderKeystoreProvider` trait + `HostKeyHandle` (`std`, `serde`, `malloc_size_of_derive`) | Yes if `malloc_size_of_derive` removed (pure trait) |
| `support/etalon/check_gpu_sources.py` | Untracked | Python stdlib GPU lockfile/overlay inventory verifier | Yes (zero Servo code) |
| `support/etalon/test_gpu_sources.py` | Untracked | Python stdlib unit tests for `check_gpu_sources.py` | Yes (zero Servo code) |

### 2.2 Category B — First-Party Standalone Files Coupled to Servo Crates (Keep Behind Two-Room Wall)
These files were newly added in `C:\github\chora`, but they depend on internal Servo crates/types (`servo_url`, `servo_base`, `http`, `etalon_core`, `dom_struct`, `script_bindings`, `net_traits`, `paint_api`) and carry MPL-2.0 headers. They MUST remain behind the Two-Room wall (`C:\github\chora` only); Room 2 workers consume only their black-box specifications in `specs/extracted/`:

| File Path | Status in `git` | Coupled Crates | Black-Box Spec Target |
| :--- | :--- | :--- | :--- |
| `components/webgpu/etalon_thread.rs` | Untracked (replaces deleted `wgpu_thread.rs`) | `etalon_core*`, `webgpu_traits`, `paint_api`, `servo_base` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/webgpu/device_ready.rs` | Untracked | `components/webgpu` internal module | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/webgpu/closed_device.rs` | Untracked | `etalon_core`, `etalon_core_remote` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/webgpu/map_delivery.rs` | Untracked | `etalon_core`, `etalon_types` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/webgpu/owner_queue.rs` | Untracked | `components/webgpu` (and included by `api-probe`) | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/webgpu/pipeline_creation.rs` | Untracked | `etalon_core_remote*` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/webgpu/resource_errors.rs` | Untracked | `etalon_core_remote*` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/shared/webgpu/types.rs` | Untracked | `etalon_types`, `etalon_core_remote_types` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/script_webgpu/identityhub_tests.rs` | Untracked | `components/script_webgpu` | `01-etalon-webgpu-vello-lifecycle.md` |
| `components/net/tls_control.rs`, `tls_control/tests.rs`, `tests/tls_configuration.rs` | Untracked | `components/net`, `net_traits`, `rustls`, `rcgen` | `02-pq-tls-host-control.md` |
| `components/script_webcrypto/host_key_admission_tests.rs` | Untracked | `components/script_webcrypto`, `aws_lc_rs` | `03-host-keystore-webcrypto-admission.md` |
| `components/net/solid/mod.rs` | Untracked | `http`, `components/net` | `04-custom-protocols-solid-support.md` |
| `components/shared/embedder/chora_messaging.rs` | Untracked | `servo_base`, `servo_url`, `uuid` | `05-host-messaging-lifecycle.md` |
| `components/script/dom/choramessaging.rs` | Untracked | `dom_struct`, `script_bindings`, `servo_constellation_traits` | `05-host-messaging-lifecycle.md` |
| `components/servo/initialization_error.rs` | Untracked | `net::connector`, `servo_config::sandbox` | `06-sandbox-profiles-owned-handle-abi.md` |
| `support/etalon/api-probe/*` | Untracked | `etalon_*`, `vector-compute-renderer`, `#[path]` into `components/webgpu/*` | `01-etalon-webgpu-vello-lifecycle.md` |

### 2.3 Category C — Attributed Permissive Vendor Overlay (`vendor/hypermedia/`)
Untracked directory containing three crates extracted from `https://github.com/mediaprophet/hypermedia-production.git` at `af57e82120b30b47fca238edb21a839d2cdb4278`:
- `vector-compute-renderer` (`0.11.0`, Apache-2.0 / MIT)
- `vector-compute-shaders` (`0.11.0`, Apache-2.0 / MIT / UNLICENSE shaders)
- `gpu-command-profiler` (`0.28.0`, Apache-2.0 / MIT)
- Bound via `[patch."https://github.com/mediaprophet/hypermedia-production.git"]` in `Cargo.toml`, with SHA-256 baseline/final verification in `vendor/hypermedia/SOURCE.json` and `vendor/hypermedia/README.md` (local maintenance compatibility edits adapt `wgpu` -> `etalon`). Clean-room `WP-5` consumes `hypermedia-production` directly (no MPL-2.0 wrapper).

### 2.4 Category D — Edits Inside Upstream Servo Files (Strictly Behind the Two-Room Wall, MPL-2.0)
All edits to existing upstream Servo files MUST remain strictly behind the Two-Room Spec Wall and MUST NEVER be read or copied by `WP-0B` or `WP-1`..`WP-12`:
- **Committed (`f42e01c686b`, `562be9ad547`, `eb08f915733`) + Working-Tree Modified:**
  - Root & CI: `.cargo/config.toml`, `.github/*`, `AGENTS.md`, `Cargo.toml`, `Cargo.lock`, `README.md`, `rust-toolchain.toml`, `uv.lock`, `resources/wpt-prefs.json`, `python/servo/testing_commands.py`
  - Engine & C ABI: `components/servo/{Cargo.toml,lib.rs,network_manager.rs,servo.rs,webview_delegate.rs,tests/servo.rs}`, `ffi/capi/{Cargo.toml,lib.rs}`, `ports/servoshell/{Cargo.toml,prefs.rs}`
  - Networking & TLS & Protocols: `components/net/{Cargo.toml,connector.rs,http_loader.rs,lib.rs,protocols/mod.rs,resource_thread.rs,tests/http_loader.rs,tests/main.rs}`, `components/shared/net/lib.rs`
  - Config & Constellation & Embedder: `components/config/{lib.rs,opts.rs,prefs.rs}`, `components/constellation/{constellation.rs,sandboxing.rs,tracing.rs}`, `components/shared/constellation/{Cargo.toml,from_script_message.rs,lib.rs}`, `components/shared/embedder/{lib.rs,user_contents.rs}`, `components/shared/paint/rendering_context.rs`
  - Script / WebCrypto / WebGPU / Canvas: `components/script/{dom/mod.rs,dom/globalscope/globalscope.rs,dom/navigator/navigator.rs,dom/webgpu/gpucanvascontext.rs,dom/webgpu/mod.rs,dom/window/dissimilaroriginwindow.rs,dom/workers/sharedworker.rs,dom/workers/worker.rs,dom/worklet/workletglobalscope.rs,event_loop/script_thread.rs}`, `components/script_bindings/codegen/Bindings.conf`, `components/script_webcrypto/{Cargo.toml,cryptokey.rs,subtlecrypto.rs}`, `components/script_webgpu/*`, `components/shared/webgpu/*`, `components/webgpu/{Cargo.toml,canvas_context.rs,encoders.rs,lib.rs,poll_thread.rs}` (plus deleted `wgpu_thread.rs`), `components/canvas/vello_backend.rs`
  - Unit tests: `tests/unit/{malloc_size_of,profile,script,style}/*`

---

## 3. Two-Room Compliance Summary

1. **Zero Source Leakage:** All behavioral contracts from Categories B, C, and D have been distilled into pure black-box specifications (`01` through `07`) + `HostMessaging.webidl` with zero Rust code copied from `C:\github\chora`.
2. **Forbidden Path Untouched:** `C:\github\chora\tests\wpt` was completely excluded from all directory listings, file reads, searches, and `git` commands.
3. **Room 2 Unmount Requirement:** Before dispatching `WP-0B` and `WP-1`..`WP-12`, unmount/revoke worker read access to `C:\github\chora` so Room 2 sees only `specs/extracted/`, W3C/WHATWG specs, IETF RFCs, and permissive/QualiaDB/Etalon crates.
