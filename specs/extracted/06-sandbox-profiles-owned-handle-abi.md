# 06 — Sandbox Profiles & Owned-Handle C/IPC ABI Boundary Behavioral Specification

**Target Clean-Room Work Packets:** `WP-0B` (`browser-abi`), `WP-8` (`os-sandbox`, `ipc-broker`), `WP-12` (`compat-tab-helper`)  
**Extraction Mode:** Pure Black-Box Behavioral Specification (Room 1; zero Rust source code copied)

---

## 1. Fail-Closed Sandbox Policy Admission (`validate_sandbox_request`)

Explicitly requested content-process sandboxing MUST fail closed before initializing global engine state, spawning threads, creating TLS clients, or launching child processes. The engine MUST NEVER silently downgrade a `sandbox = true` request to unsandboxed or single-process execution.

### 1.1 Supported Execution Profiles

| Request (`sandbox`, `multiprocess`, `multiprocess_compiled`, `platform_supported`) | Outcome | Error Classification |
| :--- | :--- | :--- |
| `(false, *, *, *)` | `Ok(())` — Explicitly unsandboxed trusted embedding mode permitted | N/A |
| `(true, *, false, *)` | `Err(MultiprocessNotCompiled)` | `io::ErrorKind::Unsupported` |
| `(true, false, true, *)` | `Err(MultiprocessDisabled)` | `io::ErrorKind::Unsupported` |
| `(true, true, true, false)` | `Err(PlatformUnsupported)` | `io::ErrorKind::Unsupported` |
| `(true, true, true, true)` | `Ok(())` — Admitted | N/A |

### 1.2 Platform Support Matrix (Legacy `gaol` vs. Clean-Room `WP-8` `os-sandbox`)
- **Legacy Engine Profile (`platform_supports_content_sandbox`):**
  - Supported only on non-Windows, non-iOS, non-Android, non-OpenHarmony, `x86_64` macOS and Linux.
  - Explicitly unsupported on Windows, iOS, Android, OpenHarmony, ARM, AArch64 (except macOS child activation path), RISC-V 32/64.
- **Content-Process Re-Validation:** When a child content process starts (`run_content_process`), after receiving `UnprivilegedContent` options over the one-shot IPC channel, it MUST re-run `validate_sandbox_request(opts.sandbox, opts.multiprocess, true)` before initializing options or continuing execution.
- **CLI & Builder Admission:**
  - CLI (`--sandbox`) validates prior to returning `ChromeProcess`; `--sandbox` without `--multiprocess` (or on unsupported platforms) exits with a configuration error.
  - Builder (`try_build`) validates prior to `opts::initialize_options`, returning `InitializationError::Sandbox(SandboxPolicyError)` without touching global state.

---

## 2. OS Sandbox Profile Rules (Content & ServiceWorker Processes)

### 2.1 macOS Seatbelt Profile (`content_process_sandbox_profile`)
Default-deny sandbox permitting **only**:
- Read-all on `/dev/urandom`, `/Library/Fonts`, `/System/Library/Fonts`, `/System/Library/Frameworks/ApplicationServices.framework`, `/System/Library/Frameworks/CoreGraphics.framework`.
- Read-metadata on `/`, `/Library`, `/System`, `/etc`.
- System-info read.
- Mach lookup on `com.apple.FontServer`.
- Read-all on explicit engine resource files (`sandbox_access_files`) and resource directories (`sandbox_access_files_dirs`).

### 2.2 Linux Profile
Default-deny sandbox permitting **only**:
- Read-all on `/dev/urandom`.
- Read-all on explicit engine resource files (`sandbox_access_files`) and resource directories (`sandbox_access_files_dirs`).
- Note: Clean-room `WP-8` (`os-sandbox`) extends this to **Windows** (AppContainer + Restricted Tokens + Job Objects + Win32k lockdown) and **Linux** (`seccomp-bpf` + `landlock` + user/mount/network namespaces) + **macOS** (Seatbelt), eliminating the Windows/ARM64 unsupported gap while preserving the exact fail-closed admission rule when a platform lacks a qualified sandbox.

### 2.3 Child Launch Handshake (`spawn_multiprocess`)
1. Create an `IpcOneShotServer` yielding `(server, token)`.
2. Launch child executable (`Sandbox::new(profile).start(&mut command)` when `sandbox == true`, else `Command::spawn`) with args `--content-process <token>` and optional `RUST_BACKTRACE`/`RUST_LOG` env vars.
3. Accept one-shot connection from child and transmit `UnprivilegedContent` (`ScriptEventLoop` or `ServiceWorker`, carrying `opts` and `prefs`).
4. Child re-validates sandbox policy, initializes options/prefs, enters OS sandbox before processing untrusted web content.

---

## 3. Safe Owned-Handle C ABI Boundary (`ffi/capi`)

### 3.1 Owned-Handle Transfer & Unwind-Safe Startup (`owned_handle::take` + `builder_build`)
When a foreign C/C++/Swift caller passes an opaque heap-allocated builder handle (`*mut EngineBuilder`) into a consuming constructor (`*_builder_build`):

| Step | Invariant | Failure Behavior |
| :--- | :--- | :--- |
| 1. Null Check | Reject `builder == NULL` immediately | Log error, return `NULL` |
| 2. Unconditional Ownership Reclaim | Reclaim the boxed allocation (`owned_handle::take(builder)`) **before** any fallible Rust setup or default construction runs | Caller MUST NEVER free `builder` again, regardless of whether build succeeds, returns `Err`, or panics |
| 3. Panic Fence | Wrap all Rust initialization (`try_build`) inside `std::panic::catch_unwind` | No Rust unwind may cross `extern "C"` boundary |
| 4. Error / Panic Return | On `Ok(Ok(engine))`: heap-allocate and transfer `*mut Engine`. On `Ok(Err(err))` or `Err(_panic)`: log failure and return `NULL` | Consumed `builder` and any partially taken sub-handles (`options`, `preferences`) are dropped cleanly once (zero double-free, zero leak) |

### 3.2 Builder & Engine Ownership Matrix

| C ABI Symbol Pattern | Ownership Transfer | Thread Affinity |
| :--- | :--- | :--- |
| `*_builder_create()` -> `*mut Builder` | Caller owns returned handle | Main / event-loop thread |
| `*_builder_set_preferences(builder, prefs)` | `builder` borrowed; `prefs` **consumed** (replaces & frees prior prefs) | Same thread as `build` |
| `*_builder_set_options(builder, opts)` | `builder` borrowed; `opts` **consumed** (replaces & frees prior opts) | Same thread as `build` |
| `*_builder_set_event_loop_waker(builder, waker)` | `builder` borrowed; `waker` copied by value (`extern "C" fn()` must be thread-safe, non-unwinding, valid for engine lifetime) | Same thread as `build` |
| `*_builder_build(builder)` -> `*mut Engine` | `builder` **unconditionally consumed** (even on error/panic); caller owns returned `*mut Engine` if non-null | Creates thread affinity for `Engine` |
| `*_builder_free(builder)` | `builder` **consumed** (must not be called after `build`) | Same thread |
| `*_spin_event_loop(engine)` | `engine` borrowed | Must be called on creator thread |
| `*_setup_logging(engine)` | `engine` borrowed | Creator thread |
| `*_free(engine)` | `engine` **consumed** | Must be called on creator thread |

---

## 4. Ring B Out-of-Process IPC Wire Contract (`aether-chora-bridge-protocol`)

When running the browser engine as an isolated sibling worker process (Ring B parent <-> Ring C worker):

1. **Binary Framing Header (`12` bytes, little-endian):**
   - Bytes `0..4`: Magic `b"CHOR"`
   - Bytes `4..6`: Version `u16 = 1`
   - Byte `6`: Kind (`1` = Control JSON, `2` = Copied-Frame RGBA8)
   - Byte `7`: Reserved (`0`, must be zero)
   - Bytes `8..12`: Payload length `u32` (`1 <= len <= MAX_CONTROL_BYTES (128 KiB)` for Control; `FRAME_HEADER (72) <= len <= MAX_FRAME_BYTES (16 MiB) + 72` for Frame).
   - Any framing mismatch or length violation is terminal; caller closes pipe without resynchronization.

2. **Frame Payload Layout (`72`-byte header + `width * height * 4` RGBA8 bytes):**
   - `stamp.session` (`[u8; 16]`), `stamp.view` (`u64`), `stamp.generation` (`u64`), `stamp.document` (`u64`), `stamp.viewport` (`u64`), `sequence` (`u64`), `capture_id` (`u64`), `width` (`u32`), `height` (`u32`), followed by `rgba` pixel bytes.
   - Pre-readback memory admission (`checked_frame_layout`): `width > 0 && height > 0`, `width * height * 4 <= 16 MiB`, and `4x` conservative readback reservation (`rgba_bytes * 4`) must not overflow `usize`.
   - `FrameMailbox` enforces at most **one** outstanding `capture_id` (`Busy` if occupied) and retains at most **one** latest `Frame` matching the exact active `RouteStamp` (stale stamps/captures rejected with `StaleFrame`).

3. **Worker Control State & Bounds:**
   - `Initialize { profile: TrustedEmbedding | RequireSandbox, private_browsing: bool }` -> `Ready { profile }` or `Failed { reason: UnsupportedSandbox | Initialization | Rendering | Protocol | ShutdownDeadline }`.
   - `Navigate { url }` (`1..=8192` bytes), `Resize { width, height }`, `Capture { capture_id }`, `Invalidate { reason }`, `InputPointer` (finite coords, 5-bit button mask, Down/Up require `button`), `InputWheel` (finite deltas/coords), `InputKey` (`1..=64` byte key/code, no NUL bytes, `location <= 3`), `InputIme` (`Preedit` valid UTF-8 char boundaries `start <= end`, `<= 16 KiB`), `SetFocus { focused }`, `Shutdown` -> `Stopped`.
   - Note: For `WP-5` + `WP-8` clean-room browser tabs, copied-frame RGBA8 readback is upgraded to zero-copy cross-process GPU texture handles (`DXGI Shared Handle` / `DMA-BUF` / `IOSurface`) while retaining `RouteStamp`, `PeerGuard`, and bounded control-channel invariants.
