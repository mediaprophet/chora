# 07 — Dependency & Standards Audits (Clean-Room Target & WPT Priority Checklist)

**Target Clean-Room Scope:** Workspace `deny.toml`, `cargo-vet`, GPU inventory gate, and WPT Priority Matrix  
**Extraction Mode:** Derived from `C:\github\chora` dependency/audit manifests, `docs/WWW-STANDARDS.md`, and `resources/wpt-prefs.json` (**`C:\github\chora\tests\wpt` was NEVER read, listed, or accessed**).

---

## 1. Banned Crates & Clean-Room License Policy (`WP-0B` `deny.toml` Gate)

In `C:\github\chora`, `deny.toml` permitted `MPL-2.0`, `OpenSSL` (via `about.toml`), `cssparser`, `webrender`, `mozjs`, and `gstreamer`. For the clean-room browser (`C:\github\WIP\clean-room-browser`), **every** MPL-2.0, GPL, LGPL, AGPL, OpenSSL-clause, and duplicate-GPU crate MUST be banned fail-closed:

### 1.1 Allowed Permissive License Set Only
`MIT`, `Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Zlib`, `0BSD`, `BSL-1.0`, `Unicode-3.0`, `Unlicense` (and clean-room first-party crates).

### 1.2 Explicitly Banned Crates

| Category | Banned Crate Names / Patterns | Clean-Room Replacement |
| :--- | :--- | :--- |
| **MPL-2.0 CSS / Style Stack** | `stylo`, `stylo_dom`, `stylo_traits`, `stylo_atoms`, `stylo_derive`, `stylo_malloc_size_of`, `stylo_static_prefs`, `selectors`, `cssparser`, `cssparser-color`, `cssparser-macros`, `lightningcss` | `css-syntax`, `css-selectors`, `css-cascade`, `css-layout-bridge` (`WP-1`..`WP-4`) |
| **MPL-2.0 Compositor** | `webrender`, `webrender_api` | `render-vello-etalon` + `etalon-core-remote` (`WP-5`) |
| **MPL-2.0 Media Crates** | `symphonia`, `symphonia-core`, `mp4parse` | Clean-room `media-demux` + `rav1d-safe` + OS decoders in Media Utility Process (`WP-7`) |
| **LGPL / GPL Media & WebView** | `gstreamer*`, `webkit2gtk`, `ffmpeg*` | Omit `media-gstreamer`; isolate optional OS WebView into standalone opt-in `compat-tab-helper` (`WP-12`) |
| **MPL-2.0 JS Engine** | `mozjs`, `mozjs_sys`, `servo-script-bindings` (SpiderMonkey coupling) | `v8` (BSD-3-Clause, `v8::cppgc`) + `webidl-codegen` (`weedle2`, MIT) (`WP-0B`, `WP-9`) |
| **Legacy OpenSSL-Clause Crypto** | `ring` | `aws-lc-rs` + RustCrypto + `qualia-core-db/crypto` (`default-features = false` on `rustls`, `quinn`, `webrtc`) (`WP-7`, `WP-8`) |
| **Unreviewed / Upstream GPU Collisions** | `wgpu`, `wgpu-core`, `wgpu-types`, `wgpu-hal`, `deno_webgpu`, `vello` (crates.io upstream), `vello_shaders` | Pinned `etalon*` + `prism*` + reviewed `vector-compute-renderer`/`vector-compute-shaders` overlay (`WP-5`) |
| **Duplicate / Legacy Numerics** | `num` | `num-traits` |

### 1.3 GPU Source Inventory Gate (Derived from `support/etalon/check_gpu_sources.py`)
1. Every resolved GPU/shader crate (`etalon`, `etalon-core`, `etalon-core-remote`, `etalon-core-remote-types`, `etalon-types`, `etalon-hal`, `prism`, `prism-types`) MUST resolve to a single exact pinned Git URL and commit SHA (never unpinned branch or upstream `wgpu`/`vello`).
2. Local compatibility overlays (if used) MUST maintain a cryptographic SHA-256 manifest (`SOURCE.json`), preserve upstream `LICENSE-APACHE`/`LICENSE-MIT`, reject symlinks/junctions/path traversal, and be verified against full `cargo metadata` (not `--no-deps`).
3. Source identity verification is necessary but NOT sufficient: runtime, feature/target, and GPU test qualification remain mandatory.

### 1.4 Cross-Workspace Dependency Harmonization Findings (from `DEPENDENCY_AUDIT_REPORT.md`)
- **`aws-lc-sys` Clarification:** Requires explicit `[[licenses.clarify]]` (`Apache-2.0 AND BSD-3-Clause AND ISC AND MIT`) plus `cargo vet` audit.
- **`rustls` / `aws-lc-rs` / PQC Stack:** `rustls 0.23+`, `aws-lc-rs 1.18+`, `rustls-pki-types`, `rustls-platform-verifier`, `webpki-roots`, `ml-kem 0.3`, `ml-dsa 0.1`, `x-wing 0.1`, `ed25519-dalek 3.0`, `x25519-dalek 3.0`, `zeroize 1.8+`.
- **RustCrypto Pre-Release Coupling:** `rsa` (`0.10.0-rc`), `ed448-goldilocks` (`0.14.0-pre`), and `x448` (`0.14.0-pre`) are coupled to `crypto-bigint 0.7`, `pkcs8 0.11`, and `elliptic-curve 0.14`.
- **Windows Crate Alignment:** Align on `windows` / `windows-core` `0.62.x` and `windows-sys` `0.61.x` (avoiding the un-yanked `0.100.0` test artifact on crates.io).
- **Zero-Allocation / `cargo-vet` Gate:** Gate FFI crates (`v8`, `aws-lc-sys`) with `cargo vet` and regenerate `THIRD_PARTY_LICENSES.md` via `cargo-about` on `Cargo.lock` changes.

---

## 2. Standards Support & WPT Preference Matrix

### 2.1 Standards & Protocol Coverage Required

| Standard / Specification | Clean-Room Owner | Key Behavioral Requirements |
| :--- | :--- | :--- |
| **WHATWG HTML5 & DOM** | `dom-core`, `dom-v8-bindings`, `html5ever` | `html5ever`/`xml5ever` parsing, Oilpan `v8::cppgc` cross-heap GC, `EventTarget`/observers, `registerProtocolHandler` |
| **W3C CSS Syntax / Selectors L4 / Cascade & Values** | `css-syntax`, `css-selectors`, `css-cascade` | State-machine tokenizer, RTL matcher + Bloom filter, `@layer`, `var()`, `calc()`, `@media`, `@supports`, `@container`, `:is()`/`:where()`/`:has()` |
| **W3C CSS2 / Flexbox / Grid / Pagination** | `layout-fc`, `layout-floats-tables`, `layout-pagination` | Root BFC/IFC/Floats/Tables/Stacking + `taffy` Flex/Grid sub-solvers + `parley`/`icu4x` text & `@page` |
| **W3C WebGPU & WGSL** | `render-vello-etalon`, `dom-v8-bindings` | `DeviceReady` barrier, `ClosedDeviceFactory`, `OwnerQueue` ordering, `MapDelivery` guard, lost-device async pipeline resolution |
| **W3C WebNN** | `webnn-core`, `webnn-etalon`, `webnn-cpu` | `navigator.ml`, `MLGraphBuilder`, `MLTensor`, `wgsl_forge` + CPU SIMD parity |
| **WHATWG Fetch, HTTP/1.1/2/3, TLS 1.3 (PQ)** | `net-http3`, `web-security-policy` | `X25519MLKEM768` KEX, `RootTrustPolicy`, atomic `TlsController`, CSP3, Trusted Types, COOP/COEP/CORP, CORS, CHIPS |
| **W3C WebCrypto + PQC Extensions** | `host-keystore`, `dom-v8-bindings` | Standard W3C algorithms + ML-DSA/ML-KEM/X-Wing; fail-closed rejection of unscoped host handles & lexical markers |
| **W3C Solid Protocol / LDP / WebID-TLS / RFC 8288** | `protocol-router`, `net-http3`, `qualia-web-bridge` | Relative `Link` header discovery, `network_solid_content_negotiation` `Accept` toggle, `SolidWriteRequest`, `WebIdTlsSession` |
| **HostMessaging (Engine-Native)** | `browser-abi`, `dom-v8-bindings`, `ipc-broker` | `HostMessaging.webidl`, top-level HTTP(S) active non-sandboxed gate, 30s timeout, navigation epoch cancellation |
| **W3C WebRTC / WebAudio / WASM / IndexedDB** | `rtc-bridge`, `webaudio`, `wasm-host`, `storage-redb` | Sans-I/O `webrtc-rs/rtc`, `cpal` + `qualia-audio` HRTF, `wasmtime`/`wasmi`, `redb` origin-scoped storage |

### 2.2 WPT Preference Profile (`resources/wpt-prefs.json`)
When running upstream Fetch/WebPlatform Tests (WPT), non-standard browser defaults that alter wire headers MUST be toggled off:
- `network_solid_content_negotiation = false` (ensures Fetch-spec `Accept` header remains exact `text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8` without Solid RDF media types during standard Fetch WPTs).
- `dom_webxr_test = true`, `dom_testutils_enabled = true`, `accessibility_enabled = true`, `editing_caret_blink_time = 0`, `gfx_text_antialiasing_enabled = false`.

---

## 3. Clean-Room WPT & Conformance Priority Checklist (Derived from Standards, Without Reading `tests/wpt`)

| Priority | Suite / Target | Governing Work Packet | Exit Criterion |
| :---: | :--- | :---: | :--- |
| **P0** | `css/css-syntax` + `cargo-fuzz` (1M inputs) | `WP-1` | Baseline green; zero fuzz panics |
| **P0** | `css/selectors` (L4, `:is`, `:where`, `:has`, `:nth-child`) | `WP-2` | Slice 1–2 green; zero Bloom false negatives |
| **P0** | `css/css-cascade`, `css/css-variables`, `css/css-values` | `WP-3` | Deterministic `ComputedStyle` resolution |
| **P0** | `dom`, `events`, `html` + Test262 + 1,000-cycle SPA GC soak | `WP-4`, `WP-9` | Zero Oilpan `v8::cppgc` leaks; zero regressions |
| **P0** | `webgpu` (device loss, buffer map ordering, async pipeline, canvas) | `WP-5`, `WP-9` | All `DeviceReady`/`MapDelivery`/`ClosedDevice`/`OwnerQueue` invariants green |
| **P1** | `fetch`, `csp`, `coop`, `coep`, `cors`, `mixed-content` | `WP-7` | Security policies & PQ TLS 1.3 + `TlsController` atomic reload tests pass |
| **P1** | `WebCryptoAPI` + PQC + Host Keystore admission tests | `WP-8`, `WP-9` | Zero private key exposure; lexical markers & unscoped handles fail closed |
| **P1** | Custom `HostMessaging` lifecycle & origin-scoping conformance tests | `WP-9`, `WP-12` | Subframes/workers/opaque origins denied; navigation/timeout/shutdown cancel cleanly |
| **P1** | Solid LDP `Link` discovery, `Accept` toggle, `WebIdTlsSession` tests | `WP-7`, `WP-12` | Relative `Link` parsing, RDF negotiation toggle, single-prompt mTLS session reuse pass |
| **P1** | `css/CSS2` (floats, tables, normal-flow IFC, stacking) | `WP-10` | Floats/tables/IFC green; print-to-PDF diffs pass |
| **P2** | `wasm`, `IndexedDB`, OS sandbox escape suite | `WP-8` | Sandbox escape & admission suites fail closed |
| **P2** | `webnn/conformance_tests` | `WP-6` | Etalon WGSL and CPU SIMD numerical parity (`atol`/`rtol`) green |
