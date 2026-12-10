# Clean-Room Browser — Extracted Black-Box Specifications (`WP-0A` / Room 1)

This directory contains the pure black-box behavioral specifications, state-machine tables, wire/ABI contracts, WebIDL definitions, dependency/WPT audits, and provenance report extracted by **WP-0A (Room 1)** for downstream clean-room implementation packets (`WP-0B` and `WP-1`..`WP-12`).

---

## Specification Index

| File | Scope | Target Work Packet(s) |
| :--- | :--- | :--- |
| [`01-etalon-webgpu-vello-lifecycle.md`](./01-etalon-webgpu-vello-lifecycle.md) | Etalon WebGPU lifecycle (`DeviceReady` barrier, `ClosedDeviceFactory`, `MapDelivery`, `OwnerQueue`, lost-device async pipelines, resource errors, `GPUCanvasContext` & `VelloDrawTarget` state machines) | `WP-5`, `WP-9` |
| [`02-pq-tls-host-control.md`](./02-pq-tls-host-control.md) | Post-Quantum TLS 1.3 (`X25519MLKEM768`), `RootTrustPolicy`, fail-closed root parsing, `EmbedderCertVerifier`, public/private profile isolation, atomic `TlsController` live reload, mTLS | `WP-7` |
| [`03-host-keystore-webcrypto-admission.md`](./03-host-keystore-webcrypto-admission.md) | Host Keystore delegation (`EmbedderKeystoreProvider`), fail-closed unscoped handle rejection, prohibition of lexical markers in `importKey`, non-extractable/non-serializable keys, WebCrypto + PQC algorithm matrix | `WP-8`, `WP-9` |
| [`04-custom-protocols-solid-support.md`](./04-custom-protocols-solid-support.md) | `ProtocolRegistry` (`qualia://`, `solid://`, forbidden schemes, `is_fetchable`/`is_secure`/privileged paths), Solid Protocol LDP discovery (`Link` parser), `network_solid_content_negotiation` `Accept` header, `SocialWebBackend`, `WebIdTlsSession` | `WP-7`, `WP-12` |
| [`05-host-messaging-lifecycle.md`](./05-host-messaging-lifecycle.md) | Lifecycle-managed `HostMessaging` channel, dual-side origin/eligibility gating, `CallerContext`, `PendingRequests` capacity/30s timeout/navigation-epoch cancellation, Ring B pipe framing | `WP-9`, `WP-12` |
| [`HostMessaging.webidl`](./HostMessaging.webidl) | Pure WebIDL interface contract for `HostMessaging` and `Navigator.host` | `WP-0B`, `WP-9` |
| [`06-sandbox-profiles-owned-handle-abi.md`](./06-sandbox-profiles-owned-handle-abi.md) | Fail-closed `validate_sandbox_request`, OS sandbox profile rules, `ffi/capi` owned-handle transfer & `catch_unwind` ABI boundary, Ring B IPC framing & `FrameMailbox` protocol | `WP-0B`, `WP-8`, `WP-12` |
| [`07-dependency-standards-audit.md`](./07-dependency-standards-audit.md) | Banned MPL/LGPL/GPL/OpenSSL/`wgpu` crates, GPU source inventory gate, cross-workspace dependency alignment, WPT preference toggles, standards & WPT priority checklist | `WP-0B`, CI Gate |
| [`08-git-log-provenance-report.md`](./08-git-log-provenance-report.md) | `git log` & working-tree provenance audit separating 100%-original standalone files from Servo-coupled / behind-the-wall files | `WP-0` / Legal Audit |

---

## Room 1 Clean-Room Certification

I certify that during the extraction of all specifications in `C:\github\WIP\clean-room-browser\specs\extracted\`:

1. **Zero Rust Source Code Copied:** No Rust source files, `struct`/`enum`/`impl`/`fn` bodies, macros, or inline code snippets were copied from `C:\github\chora` into any deliverable in this directory. All specifications are written strictly in black-box behavioral terms (inputs, outputs, state transitions, error codes, invariants, lifecycle ordering, and pure WebIDL).
2. **`tests\wpt` Never Accessed:** `C:\github\chora\tests\wpt` was **never** read, listed, grepped, or included in any `git log` or `git status` query (`:(exclude)tests/wpt` enforced throughout). All WPT priority checklists in `07-dependency-standards-audit.md` were derived solely from standards documentation, `resources/wpt-prefs.json`, and extracted capability contracts.
3. **Disjoint Path Ownership:** Only files inside `C:\github\WIP\clean-room-browser\specs\extracted\` were created or modified.
