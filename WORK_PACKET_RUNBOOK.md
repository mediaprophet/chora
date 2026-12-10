# Clean-Room Rust Browser — Executable Work-Packet Runbook (`/teamwork` & `/goal`)

**Master Architecture Spec:** `C:\Users\Hp\Downloads\health\Clean-Room Rust Browser Architecture & Sub-Agent Execution Plan.md`  
**Machine-Readable Register:** `C:\github\WIP\clean-room-browser\browser-work-packets.json`  
**Licensing Posture:** 100% permissive upstream dependencies (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `ISC`, `Zlib`, `Unicode-3.0`); clean-room first-party crates governed by CC BY-NC-ND 4.0 transitioning to **Permissive Commons** commercial-paydown.

---

## 1. Execution Modes (`/teamwork`, `/goal`, or Both)

This runbook and `browser-work-packets.json` are designed to run in three modes:

1. **Parallel Swarm Mode (`/teamwork`):**
   - Start a `/teamwork` session pointing the Coordinator at this runbook and `browser-work-packets.json`.
   - Coordinator acts as **Tier 1 (Root Architect)** — never edits implementation crates.
   - Spawn **Tier 2 (WP Sub-Planners)**, **Tier 3 (Worktree Workers in `workspace: "share"` or isolated git worktrees)**, and **Tier 4 (Independent Gate Judge)** per active Wave.
   - Only dispatch packets whose `depends_on` entries are all `done` in `browser-work-packets.json`.
2. **Autonomous Long-Running Mode (`/goal`):**
   - Start a `/goal` session targeting a single Wave exit gate (e.g., *"Complete Wave 0 (`WP-0`) in `C:\github\WIP\clean-room-browser\browser-work-packets.json` until every Wave 0 exit gate passes"*).
   - The agent loops through `ready` packets, runs the 5-step Gate after each Atomic Task Prompt, updates `browser-work-packets.json`, and does not stop until the Wave exit gate is green (or a circuit-breaker / human ADR gate triggers).
3. **Hybrid Mode (`/goal` + `/teamwork` — Recommended for Waves 1–3):**
   - Use `/goal` to drive the wave-by-wave state machine (`Wave 0 → Wave 1 → Wave 2 → Wave 3`), and inside each wave dispatch the wave's parallel `ready` packets concurrently to isolated workers with an Independent Gate Judge verifying every merge.

---

## 2. Global Non-Negotiable Rules (Applies to Every Worker & Judge)

1. **Two-Room Spec Wall:**
   - **ONLY `WP-0A` (Spec Extractor)** may read `C:\github\chora`, and its ONLY output is pure black-box Markdown specs, state-machine tables, and WebIDL contracts in `specs/extracted/`.
   - **ALL other packets (`WP-0B`, `WP-1`..`WP-12`) are STRICTLY FORBIDDEN from reading, grepping, or mounting `C:\github\chora`** or any MPL-2.0 / GPL / LGPL repository.
2. **Frozen Contract Rule:**
   - Once `WP-0B` seals `crates/browser-abi/` and `crates/host-capabilities/`, NO worker in `WP-1`..`WP-12` may edit them without an explicit human-approved ADR in `docs/adr/`.
3. **Disjoint Ownership:**
   - Each worker may ONLY modify files under its `owned_crates` paths listed in `browser-work-packets.json`. Root `Cargo.toml` / `Cargo.lock` / `deny.toml` edits are owned exclusively by the Coordinator / Judge during integration merges.
4. **License & Safety Fail-Closed:**
   - Every commit MUST pass `cargo deny check licenses bans advisories sources` (bans `stylo*`, `selectors`, `cssparser*`, `webrender*`, `lightningcss`, `symphonia*`, `mp4parse`, `ring`, `deno_webgpu`).
   - All clean-room crates MUST declare `#![forbid(unsafe_code)]` at crate root (explicit crate-level exemptions only for audited `os-sandbox` and FFI bridge modules, where every `unsafe` requires a `// SAFETY:` comment).
   - Third-party FFI crates (`v8`, `aws-lc-sys`) MUST be gated via `cargo vet`.
5. **Mandatory Reuse-First Gate (First-Party Ecosystem First, Permissive Second):**
   - Before any worker writes **>300 net LoC** of standard spec, parser, demuxer, codec, renderer, crypto, licensing, sandbox, clipboard, or protocol logic, the WP Sub-Planner MUST check in strict priority order:
     1. **Priority 1 — Existing First-Party Ecosystem Repos (`CC-BY-NC-ND-4.0`):** Audit `C:\github\qualiaDB`, `C:\github\etalon`, `C:\github\hypermedia-production`, `C:\github\Aether`, `C:\github\qap-compiler`, `C:\github\license`, and `C:\github\vibe-script` (never `C:\github\chora`). Reuse existing first-party crates/modules directly (adding explicit per-crate `exceptions` in `deny.toml` for those first-party `CC-BY-NC-ND-4.0` crates, never a blanket third-party allowance).
     2. **Priority 2 — Vetted Permissive Crates (`MIT`/`Apache-2.0`/`BSD`/`ISC`/`Zlib`):** Only if no first-party crate covers the capability, adopt a vetted permissive crate verified with `cargo metadata` + `cargo deny check licenses bans advisories sources`.
     3. **Priority 3 — Clean-Room Build:** Only when neither Priority 1 nor Priority 2 fits frozen `browser-abi` contracts.
   - Prefer thin integration adapters + WPT conformance gap-filling over rewrites.
6. **Atomic Task Prompt & Circuit-Breaker:**
   - Scope each prompt to a single W3C algorithm, 150–300 net LoC slice, or bounded WPT failure batch (~18 inner tool-call turns; 65K–110K active context window).
   - **`ΔWPT / MTok_out` Circuit-Breaker:** If a worker burns **>3 consecutive Atomic Task Prompts** without increasing passing WPT/unit assertions, **auto-halt** the worker and escalate to the WP Sub-Planner.

---

## 3. Executable Work-Packet Briefs (`WP-0` through `WP-12`)

### `WP-0` — Spec Wall, Local W3C Specs, `browser-abi` & `webidl-codegen` (Wave 0)
- **Depends On:** *(none — entry packet)*
- **Sub-Packets:**
  - **`WP-0A` (Spec Extractor — Isolated Room 1):** Read `C:\github\chora` *only* to emit pure black-box Markdown specs & WebIDL in `specs/extracted/` (Etalon WebGPU lifecycle, PQ TLS control, Host Keystore delegation, Solid/custom protocols, HostMessaging lifecycle, sandbox profiles, owned-handle C ABI) plus `git log` provenance report of 100%-original standalone files. **Zero Rust code copied.**
  - **`WP-0B` (Contract Freeze & Codegen — Room 2, `chora` unmounted):**
    - Owned paths: `Cargo.toml`, `deny.toml`, `supply-chain/config.toml`, `specs/w3c/` (read-only Git submodules for CSS, HTML, DOM, WebIDL, WebNN), `crates/browser-abi/`, `crates/host-capabilities/`, `crates/webidl-codegen/`.
    - Freeze: `DomElement`, `DomMutation`, `EventDispatch`, **V8 `cppgc` Oilpan trace traits** (`GarbageCollected`, `Member`, `Persistent`, `Traced`), `ComputedStyle`, **Root Formatting Context (`BFC`/`IFC`/Float `ExclusionSpace`/Table) traits**, `LayoutBox`, `DisplayList`, **zero-copy GPU texture handles** (`DXGI`/`DMA-BUF`/`IOSurface`), `ScriptHost`, and `HostCapabilities`.
    - Build `webidl-codegen` (`weedle2`, MIT) emitting compiling `v8::cppgc` wrapper stubs.
    - Pin `RUSTY_V8_MIRROR` (hash-verified archive) or `V8_FROM_SOURCE=1` and MSRV `1.92.0`.
- **Budget:** ~15K LoC · 2 peak workers · 100–140 prompts · 170M–238M gross tokens
- **Verification:**
  - `cargo deny check licenses bans advisories sources`
  - `cargo check --workspace --all-targets`
  - `cargo test -p browser-abi -p webidl-codegen`
- **Exit Gate:** `C:\github\chora` unmounted for Room 2; `deny.toml` + `cargo-vet` fail-closed; `webidl-codegen` emits compiling `v8::cppgc` stubs; W3C spec submodules pinned.

---

### `WP-1` — Clean-Room CSS Tokenizer & Parser (Wave 1)
- **Depends On:** `WP-0`
- **Owned Paths:** `crates/css-syntax/`
- **Reused Crates:** *(zero external dependencies; `#![forbid(unsafe_code)]`)*
- **Deliverables:** Pure state-machine implementation of W3C CSS Syntax Module Level 3 tokenizer, component-value parser, at-rule & qualified-rule grammar, error recovery, and `cargo-fuzz` harness.
- **Budget:** ~10K LoC · 1 worker · 60–75 prompts · 102M–128M gross tokens
- **Verification:** `cargo test -p css-syntax` + WPT `css/css-syntax` + `cargo fuzz` (zero panics on 1M inputs).
- **Exit Gate:** WPT `css/css-syntax` baseline green; zero fuzz panics across 1M malformed inputs.

---

### `WP-2` — Clean-Room CSS Selectors (Wave 1)
- **Depends On:** `WP-0`, `WP-1`
- **Owned Paths:** `crates/css-selectors/`
- **Reused Crates:** `browser-abi`, `css-syntax` (`#![forbid(unsafe_code)]`)
- **Deliverables:** Selectors Level 4 AST, specificity tuple `(a, b, c)`, right-to-left matcher against `browser_abi::DomElement`, ancestor Bloom filters for fast rejection, `:hover`/`:focus`/`:nth-child` (Slice 1), `:is()`/`:where()`/`:has()` (Slice 3).
- **Budget:** ~12K LoC · 1 worker · 75–95 prompts · 128M–162M gross tokens
- **Verification:** `cargo test -p css-selectors` + WPT `css/selectors` + Bloom-filter benchmark tests.
- **Exit Gate:** WPT `css/selectors` Slice 1–2 green; Bloom filter rejection verified with zero false negatives.

---

### `WP-3` — Clean-Room CSS Cascade & Values (Wave 1, Slice 3 in Wave 3)
- **Depends On:** `WP-0`, `WP-1`, `WP-2`
- **Owned Paths:** `crates/css-cascade/`
- **Reused Crates:** `browser-abi`, `css-syntax`, `css-selectors` (`#![forbid(unsafe_code)]`)
- **Deliverables:** Origin & `@layer` sorting, specificity resolution, inheritance, CSS Custom Properties (`var()`), math (`calc()`, `min()`, `max()`, `clamp()`), `@media`, `@supports`, `@container`, transitions/keyframes (Slice 3).
- **Budget:** ~28K LoC · 2 workers · 180–220 prompts · 306M–374M gross tokens
- **Verification:** `cargo test -p css-cascade` + WPT `css/css-cascade`, `css/css-variables`, `css/css-values`.
- **Exit Gate:** Deterministic `ComputedStyle` resolution across WPT cascade/variables/values suites.

---

### `WP-4` — Oilpan DOM Core, Root Layout Dispatcher & Aether CSS Swap (Wave 1)
- **Depends On:** `WP-0`, `WP-1`, `WP-2`, `WP-3`
- **Owned Paths:** `crates/dom-core/`, `crates/layout-fc/`, `crates/css-layout-bridge/`, plus `aether-native` CSS adapter PR (coordinated with Root Architect)
- **Reused Crates:** `html5ever`, `taffy` (low-level Flex & Grid sub-solvers only), `parley`, `aether-native-dom`
- **Deliverables:**
  - Oilpan-traced DOM tree (`dom-core`) implementing `browser_abi::DomElement` + `DomMutation`.
  - Clean-room **Root Formatting Context dispatcher (`layout-fc`)** owning Block Formatting Contexts + float `ExclusionSpace` hooks and invoking `taffy::compute_flexbox_layout` / `compute_grid_layout` as sub-solvers.
  - Migrate `aether-native` off `blitz-dom`'s transitive `stylo` onto `css-syntax`/`css-selectors`/`css-cascade`.
- **Budget:** ~30K LoC · 2 workers · 205–255 prompts · 349M–434M gross tokens
- **Verification:** Oilpan GC cycle-leak tests + layout-box `(x, y, w, h)` JSON snapshot diffs + `cargo deny` proving **zero MPL-2.0 in `aether-native`**.
- **Exit Gate:** Zero MPL-2.0 across both Aether and Browser; static docs & Wikipedia layout boxes match reference snapshots.

---

### `WP-5` — Zero-Copy GPU Compositor, Text, Vector PDF & A11y (Wave 1)
- **Depends On:** `WP-0`, `WP-4`
- **Owned Paths:** `crates/render-vello-etalon/`, `crates/text-parley/`, `crates/pdf-vello/`, `crates/a11y-bridge/`
- **Reused Crates:** `etalon`, `etalon-core-remote`, `aether-native`, `parley`, `fontique`, `harfrust`, `hayro-interpret` (`0.10.0`), `pdf-writer` (`0.15.0`), `accesskit`, `unicode-bidi` (`0.3.18`), `png` (`0.18.1`), `zune-jpeg` (`0.5.15`), `image-webp` (`0.2.5`), `gif` (`0.14.2`)
- **Deliverables:**
  - Vello + Etalon display-list renderer with **zero-copy cross-process GPU texture handles** (`DXGI Shared Handle` / `DMA-BUF` / `IOSurface`) over `etalon-core-remote`.
  - Etalon WebGPU lifecycle compliance (per `WP-0A` black-box spec: device-ready, closed-device, async map-delivery, resource errors).
  - Thin integration adapters for Vector PDF rendering (`hayro-interpret` → Vello), Print-to-PDF (`pdf-writer`), raster image decoding, and `accesskit` OS accessibility tree.
- **Budget:** ~15K LoC *(reduced from 22K via permissive reuse)* · 1 worker · 100–125 prompts · 170M–213M gross tokens
- **Verification:** Headless PNG pixel-diff suite + zero-copy frame-time benchmark + `accesskit` tree assertions + PDF round-trip tests.
- **Exit Gate:** Zero CPU frame copies on composited tabs; visual pixel-diffs and accessibility assertions green.

---

### `WP-6` — First-Class WebNN Engine (Wave 3)
- **Depends On:** `WP-0`, `WP-5`, `WP-9`
- **Owned Paths:** `crates/webnn-core/`, `crates/webnn-etalon/`, `crates/webnn-cpu/`
- **Reused Crates:** `qualia-inference-kernel`, `qualia-core-db/{wgsl_forge,inference,tensor}`, `etalon`, `faer`/`gemm`
- **Deliverables:** W3C WebNN DAG IR, operator fusion, static shape inference, `wgsl_forge` + Etalon WGSL compute backend, deterministic pure-Rust CPU SIMD fallback, zero-copy `.p64` weight-vault `MLTensor` sharing, and feature-gated DirectML/CoreML NPU adapters via Anvil.
- **Budget:** ~16K LoC *(reduced from 25K via direct `qualia-inference-kernel` / `wgsl_forge` / `faer` reuse)* · 2 workers · 115–145 prompts · 196M–247M gross tokens
- **Verification:** WPT `webnn/conformance_tests` + `atol`/`rtol` numerical parity checks between Etalon WGSL and CPU SIMD.
- **Exit Gate:** WPT WebNN conformance green on both Etalon GPU and deterministic CPU backends; `.p64` zero-copy load verified.

---

### `WP-7` — HTTP/3 Networking, Web Security Policy, WebRTC & Media Utility Process (Wave 2)
- **Depends On:** `WP-0`
- **Owned Paths:** `crates/net-http3/`, `crates/web-security-policy/`, `crates/rtc-bridge/`, `crates/media-utility/`, `crates/media-demux/`, `crates/webaudio/`
- **Reused Crates:** `hyper`, `quinn`, `tungstenite`, `rustls` (`default-features = false`, `aws-lc-rs`), `webrtc-rs/rtc` (`default-features = false`), `qualia-audio` (HRTF), `qualia-peer`, `qualia-core-db/crypto/network`, `cpal`, `opus`, `rav1e`, `rav1d-safe`, `iso-bmff` (`0.1.3`, MSRV `1.96` on installed `rustc 1.99.1`), `matroska-demuxer` (`0.8.1`), `webm-iterable` (`0.7.1`), `content-security-policy` (`0.9.0`), `cookie` (`0.18.3`), `cookie_store` (`0.22.1`), `psl` (`2.1.276`), `mime` (`0.3.18`), `encoding_rs` (`0.8.44`), `http-body-util` (`0.1.5`), `png` (`0.18.1`), `zune-jpeg` (`0.5.15`), `image-webp` (`0.2.5`), `gif` (`0.14.2`)
- **Deliverables:**
  - HTTP/1.1, HTTP/2, HTTP/3 (QUIC), WebTransport, WebSockets, PQ TLS 1.3 + host TLS control (`http-body-util`, `mime`, `encoding_rs`).
  - Thin `web-security-policy` adapter over `content-security-policy`, `cookie`/`cookie_store`/`psl` (CHIPS), plus clean-room COOP/COEP/CORP, Trusted Types, Permissions-Policy, and Mixed-Content enforcement.
  - Isolated **Media Utility Process**: `matroska-demuxer` + `webm-iterable` (WebM/MKV) + MP4 demuxer adapter, safe AV1 (`rav1d-safe`), raster images, OS-native H.264/AAC decode (Media Foundation / VideoToolbox / VA-API / OpenH264), and WebAudio + HRTF ring buffers.
- **Budget:** ~18K LoC *(reduced from 35K via permissive reuse)* · 2 workers · 130–165 prompts · 221M–281M gross tokens
- **Verification:** `webrtc-rs` `runtime-mock` virtual-clock tests + WPT `fetch`/`csp`/`coop`/`coep` + Media Utility sandbox crash-isolation tests.
- **Exit Gate:** Full security policy & PQ TLS tests pass; WebRTC DataChannel loopback and isolated Media Utility decode green.

---

### `WP-8` — WASM, Storage, Host Keystore & OS Sandboxes (Wave 2)
- **Depends On:** `WP-0`
- **Owned Paths:** `crates/wasm-host/`, `crates/storage-redb/`, `crates/host-keystore/`, `crates/os-sandbox/`, `crates/ipc-broker/`
- **Reused Crates:** `wasmtime`, `wasmi`, `redb`, `ipc-channel`, `landlock` (`0.4.8`), `seccompiler` (`0.5.0`), `windows-sys` (`0.61.2`), `aether-chora-bridge-protocol`, `qualia-core-db/{q42,crypto/{sanctuary_keychain,key_provider,threshold_pq,pq_sd,zk_pq,network}}`, `qap-format-core`
- **Deliverables:**
  - Multi-tab pooling `wasmtime` host + `wasmi` micro-sandboxes.
  - Origin-scoped `IndexedDB`, `localStorage`, Cache API, OPFS (`redb`) + optional QualiaDB `.q42`/`.qar` Sanctuary hook.
  - Thin **Host Keystore (`host-keystore`)** adapter over QualiaDB `sanctuary_keychain`, `key_provider`, M-of-N `threshold_pq`, `pq_sd`, and `zk_pq` STARKs, enforcing key-admission rules from `WP-0A`.
  - **`os-sandbox`:** Windows AppContainer + Job Objects (`windows-sys`), Linux `seccompiler` + `landlock`, macOS Seatbelt.
- **Budget:** ~15K LoC *(reduced from 28K via permissive sandbox & QualiaDB crypto reuse)* · 2 workers · 110–140 prompts · 187M–238M gross tokens
- **Verification:** WPT `wasm` + `IndexedDB` + keystore admission & NIST ACVP PQC/ZK tests + adversarial sandbox escape-attempt tests.
- **Exit Gate:** Sandbox escape suite passes fail-closed; Host Keystore handles all `SubtleCrypto` requests with zero private key exposure in tab processes.

---

### `WP-9` — V8 JS Runtime (`cppgc`) & Generated WebIDL Bindings (Wave 2)
- **Depends On:** `WP-0`, `WP-4`, `WP-7`, `WP-8`
- **Owned Paths:** `crates/js-v8-host/`, `crates/dom-v8-bindings/`
- **Reused Crates:** `v8` (`crates.io` `v8` with `v8::cppgc`), `webidl-codegen`, `encoding_rs` (`0.8.44`), `url`, `mime` (`0.3.18`), vendored pure-data MIT helpers (`Streams`, `URLPattern`, `structuredClone`), `etalon-core-remote`
- **Deliverables:**
  - Per-origin `v8` isolate host with Oilpan (`v8::cppgc`) cross-heap DOM tracing (zero `JS → DOM → EventListener → JS` leaks).
  - Auto-generated WebIDL bindings (~200K+ LoC via `webidl-codegen`) + custom DOM behavior implementations (`EventTarget`, `Node`, `Element`, `Document`, `Window`, `ShadowRoot`, `MutationObserver`, `ResizeObserver`, `IntersectionObserver`, `Canvas2D`, `WebGPU` via `etalon-core-remote`).
  - Route `fetch`, `WebSocket`, `WebTransport`, `SubtleCrypto`, and `HostMessaging` exclusively over `HostCapabilities` IPC.
- **Budget:** ~32K handwritten LoC *(reduced from 45K; +200K generated)* · 3 workers · 235–295 prompts · 400M–502M gross tokens
- **Verification:** Test262 (via V8) + WPT `dom`, `html`, `events`, `webgpu` + SPA navigation GC/memory soak tests.
- **Exit Gate:** Zero Oilpan GC leaks across 1,000-cycle SPA navigation soak; top-100 informational/dev sites run JS cleanly.

---

### `WP-10` — Extended Layout: IFC, Floats, Tables & Pagination (Wave 1 Slice 1 → Wave 2 Slice 2)
- **Depends On:** `WP-0`, `WP-4`
- **Owned Paths:** `crates/layout-floats-tables/`, `crates/layout-pagination/`
- **Reused Crates:** `layout-fc`, `taffy`, `parley`, `icu4x`, `unicode-bidi` (`0.3.18`)
- **Deliverables:** Inline Formatting Contexts (IFC) mixed with blocks, CSS Floats (`left`/`right`/`clear`) with multi-level `ExclusionSpace`, HTML Tables (`auto`/`fixed`, `colspan`/`rowspan`, `border-collapse`), `position: sticky`, stacking contexts (`z-index`, `isolation`, `backdrop-filter`), vertical/RTL writing modes (`unicode-bidi`), and `@page` pagination.
- **Budget:** ~30K LoC *(reduced from 39K via `unicode-bidi`/`parley`/`taffy` reuse)* · 2 workers · 225–275 prompts · 383M–468M gross tokens
- **Verification:** WPT `css/CSS2` (floats, tables, normal-flow IFC, stacking) + Print-to-PDF visual diffs.
- **Exit Gate:** WPT CSS2 floats/tables/IFC suites green; zero rewrite of `layout-fc` root traits.

---

### `WP-11` — Aether Browser Shell, Forms/IME & Multi-Domain DevTools (Wave 3)
- **Depends On:** `WP-4`, `WP-5`, `WP-9`
- **Owned Paths:** `crates/browser-shell/`, `crates/forms-ime/`, `crates/devtools-cdp/`
- **Reused Crates:** `aether-native`, `aether-qualia-host`, `aether-devtools`, `aether-router`, `chromiumoxide_cdp` (`0.9.1`), `arboard` (`3.7.0`)
- **Deliverables:**
  - Full User-Agent UI (tabs, omnibox, history, bookmarks, downloads, session restore, find-in-page, zoom, Reader Mode, per-site permission prompts).
  - Native HTML Forms, Text Selection, Clipboard (`arboard`), Drag-and-Drop, and CJK/dead-key IME.
  - CDP-compatible DevTools using generated `chromiumoxide_cdp` protocol types: DOM/CSS Inspector, V8 Debugger/Profiler, Network Waterfall, **Etalon GPU/WGSL Frame Inspector**, **WebNN Graph/Tensor Inspector**, and **QualiaDB N3/SPARQL Inspector**.
- **Budget:** ~17K LoC *(reduced from 30K via `chromiumoxide_cdp` + `arboard` reuse)* · 2 workers · 125–155 prompts · 213M–264M gross tokens
- **Verification:** End-to-end headless interaction suite (forms, IME, selection, clipboard, CDP breakpoints/inspectors).
- **Exit Gate:** All interactive browser UX flows and CDP/Etalon/WebNN/Qualia DevTools panels pass E2E tests.

---

### `WP-12` — Dual-Web Router, Qualia/Solid Bridge, Extensions & Isolated Compat Helper (Wave 2 Core → Wave 3 Polish)
- **Depends On:** `WP-0`, `WP-7`, `WP-8`, `WP-9`
- **Owned Paths:** `crates/protocol-router/`, `crates/qualia-web-bridge/`, `crates/compat-tab-helper/` (standalone opt-in binary)
- **Reused Crates:** `aether-desktop` (in `compat-tab-helper` binary ONLY), `qualiaDB/crates/{vibe,qualia-solid-bridge,work-graph}`, `qap-compiler-engine`, `mime` (`0.3.18`), `cookie` (`0.18.3`), `url`
- **Deliverables:**
  - Unified HTTP/3 + `qualia://` + `solid://` content router dispatching Old-Web pages to sandboxed V8 tabs and `.qap`/`.q42`/`.10d`/`.vibe` to native Aether + QualiaDB + Etalon viewports.
  - WebExtensions compatibility + QECP (`Ed25519 + ML-DSA-87`) signed `.qap` extensions with Sanctuary Staging Quarantine (`collect != activate`) and `.qar` rollback.
  - Standalone **`compat-tab-helper`** binary (opt-in Cargo feature) wrapping OS WebView over IPC so Linux LGPL `libwebkit2gtk` never links into the core browser binary.
- **Budget:** ~19K LoC *(reduced from 34K via direct `qap-compiler-engine`/`qualia-solid-bridge`/`vibe` wiring)* · 2 workers · 140–175 prompts · 238M–298M gross tokens
- **Verification:** Dual-web routing tests + `.qap`/`.q42`/`.10d`/`VibeScript` E2E + `ldd`/binary linkage check proving zero LGPL in core browser binary.
- **Exit Gate:** Seamless dual-web browsing; `.qap` quarantine/activation/rollback green; core binary 100% free of LGPL/MPL linkage.

---

## 4. Independent Gate Judge Checklist & `work-graph` Receipt Format

Before flipping any packet or slice to `done` in `browser-work-packets.json`, the **Gate Judge** runs all 5 checks and emits a receipt:

1. `cargo deny check licenses bans advisories sources` → **0 errors**
2. `cargo vet` (for FFI crates) + Two-Room check (no `C:\github\chora` references in diff) → **pass**
3. `cargo clippy --all-targets -- -D warnings` + `cargo fmt --check` + `#![forbid(unsafe_code)]` check → **pass**
4. Packet verification harness (WPT / fuzz / pixel-diff / GC soak / sandbox escape) → **ΔWPT ≥ 0, zero regressions**
5. Emit receipt into `receipts/<packet_id>-<commit_sha>.json` (and N3/CBOR-LD into QualiaDB `work-graph`):

```json
{
  "work_packet": "WP-1",
  "commit_sha": "<sha>",
  "agent_role": "worktree-worker",
  "model_id": "<model>",
  "prompts_used": 1,
  "tool_calls": 18,
  "tokens_cached_in": 1500000,
  "tokens_uncached_in": 180000,
  "tokens_out": 22000,
  "wpt_pass_delta": 42,
  "fuzz_runs": 1000000,
  "cargo_deny_ok": true,
  "judge_verdict": "approved"
}
```
