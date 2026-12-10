# First-Party Ecosystem Reuse Catalog (`WP-5`–`WP-12`)

**Priority 1 Rule:** Before adopting an external `crates.io` crate or writing >300 net LoC of clean-room code, every WP Sub-Planner MUST reuse the existing first-party crates below (adding explicit per-crate entries to `[licenses].exceptions` in `deny.toml` for `CC-BY-NC-ND-4.0` first-party crates — never a global allowance, and NEVER reading `C:\github\chora`).

---

## `WP-5` — Zero-Copy GPU Compositor, Vector 2D, Text, PDF & A11y
| Existing First-Party Crate | Repo Path | Capability Already Built |
| :--- | :--- | :--- |
| `vector-compute-renderer`, `vector-hybrid-renderer`, `vector-gpu-render-adapter`, `vector-hybrid-render-adapter`, `vector-cpu-render-adapter` | `C:\github\hypermedia-production\crates\` | Etalon-backed Vello / AnyRender 2D GPU & CPU vector renderers (zero upstream `wgpu` collision) |
| `gpu-device-context`, `gpu-command-profiler` | `C:\github\hypermedia-production\crates\` | Etalon surface management & GPU timer-query profiler |
| `vector-glyph-shaping` | `C:\github\hypermedia-production\crates\` | OpenType features, UAX #9 BiDi run ordering, Knuth-Plass line-breaking, hyphenation |
| `raster-blend-operators` | `C:\github\hypermedia-production\crates\` | W3C/PDF channel & HDRI blend modes |
| `discourse-academic-tex`, `discourse-pdf-compliance` | `C:\github\hypermedia-production\crates\` | TrueType PDF generator, PDF/UA accessibility, AcroForm/XFDF, PAdES signatures, PDF/A-X preflight |
| `etalon`, `etalon-core-remote`, `etalon-core-remote-types` | `C:\github\etalon\` | Pure-Rust WebGPU/GPU stack & untrusted-to-GPU-process IPC boundary |

## `WP-6` — First-Class WebNN Engine
| Existing First-Party Crate / Module | Repo Path | Capability Already Built |
| :--- | :--- | :--- |
| `qualia-inference-kernel` | `C:\github\qualiaDB\crates\qualia-inference-kernel` | Inference kernel contracts & correctness oracles |
| `qualia-core-db` (`wgsl_forge`, `inference`, `tensor`, `lora`, `gguf_bridge`, `wasm_llm`) | `C:\github\qualiaDB\crates\qualia-core-db` | Dynamic WGSL shader synthesis, tensor/inference engine, `.p64`/GGUF/LoRA loading |

## `WP-7` — HTTP/3 Net, Web Security Policy, WebRTC & Media Utility
| Existing First-Party Crate | Repo Path | Capability Already Built |
| :--- | :--- | :--- |
| `media-isobmff` | `C:\github\hypermedia-production\crates\media-isobmff` | ISO base media (MP4) & QuickTime demuxing and muxing |
| `chronicle-broadcast-containers` | `C:\github\hypermedia-production\crates\chronicle-broadcast-containers` | Matroska / WebM (EBML), MXF, MPEG-2 TS containers |
| `media-ogg` | `C:\github\hypermedia-production\crates\media-ogg` | Ogg demuxing & bounded Opus admission |
| `video-h264-codec`, `video-h264-preview` | `C:\github\hypermedia-production\crates\` | H.264/AVC software decoder & MP4/MOV preview |
| `video-prores-codec` | `C:\github\hypermedia-production\crates\video-prores-codec` | Clean-room ProRes codec & QuickTime MOV |
| `audio-aac-codec`, `audio-opus-codec` | `C:\github\hypermedia-production\crates\` | AAC-LC encode/decode & Opus software decoder |
| `audio-device-cpal`, `pcm-device-output`, `audio-timebase`, `bitstream-codec` | `C:\github\hypermedia-production\crates\` | Cross-platform CPAL audio I/O, deterministic timebases, compressed media bitstreams |
| `chronicle-timeline-interchange` | `C:\github\hypermedia-production\crates\chronicle-timeline-interchange` | WebVTT, SRT, CEA-608/708 closed captions |
| `color-transforms`, `radiance-color-grading` | `C:\github\hypermedia-production\crates\` | Rec.709, Rec.2020, ACES color-space & transfer-function transforms |
| `qualia-audio`, `qualia-peer` | `C:\github\qualiaDB\crates\` | Spatial HRTF audio & native QDNF P2P runtime |

*(Note: H.265/HEVC is not yet a local crate, so H.265/HEVC routes to OS-native hardware decode in the isolated Media Utility Process alongside `rav1d-safe` for AV1.)*

## `WP-8` — WASM, Storage, Host Keystore & OS Sandboxes
| Existing First-Party Crate / Module | Repo Path | Capability Already Built |
| :--- | :--- | :--- |
| `qualia-core-db/src/crypto/` | `C:\github\qualiaDB\crates\qualia-core-db\src\crypto` | Full FIPS 203/204/205 (`kem`, `mldsa`, `slh_dsa`), X-Wing & CNSA 2.0 `hybrid_kem`, `hpke_pq`, `pq_handshake`, `fn_dsa`, `hqc_kem`, `stateful_hbs`, `cose`, `threshold_pq`, `sanctuary_keychain`, `key_provider`, `pq_sd`, `zk_pq` (STARK), `bbs_plus`, `verifiable_credential`, NIST ACVP `vectors` |
| `qualia-core-db/src/q42` | `C:\github\qualiaDB\crates\qualia-core-db\src\q42` | 42 MiB Prolog Sentinel `.q42` semantic store |
| `qap-format-core` | `C:\github\qap-compiler\crates\qap-format-core` | `.qap` & `.qar` container formats |
| `aether-chora-bridge-protocol` | `C:\github\Aether\packages\chora-bridge-protocol` | Out-of-process worker IPC protocol |

## `WP-10` — Extended Layout (IFC, Floats, Tables, Pagination, Math, CJK)
| Existing First-Party Crate | Repo Path | Capability Already Built |
| :--- | :--- | :--- |
| `layout-paged-typesetter` | `C:\github\hypermedia-production\crates\layout-paged-typesetter` | Multi-page pagination with widow/orphan control, table auto-fit, Liang TeX hyphenation, Kinsoku Shori CJK line-breaking, MathML/LaTeX/UnicodeMath equation layout |
| `layout-box-autolayout` | `C:\github\hypermedia-production\crates\layout-box-autolayout` | Pure-Rust Flexbox & CSS Grid auto-layout solver |
| `vector-glyph-shaping` | `C:\github\hypermedia-production\crates\vector-glyph-shaping` | UAX #9 BiDi, Knuth-Plass line-breaking, hyphenation |

## `WP-11` & `WP-12` — Shell, DevTools, Dual-Web Router & Extensions
| Existing First-Party Crate | Repo Path | Capability Already Built |
| :--- | :--- | :--- |
| `aether-native`, `aether-qualia-host`, `aether-devtools`, `aether-router`, `aether-desktop` (isolated helper binary only) | `C:\github\Aether\packages\` | Native browser shell, QualiaDB viewport/graph UI, router, DevTools, opt-in OS WebView helper |
| `gpu-command-profiler`, `kinetics-motion-compositor` | `C:\github\hypermedia-production\crates\` | Etalon GPU profiler for DevTools, cubic Bézier keyframe velocity graphs & Lottie animations |
| `vibe`, `vibescript-abi`, `qualia-solid-bridge`, `work-graph`, `qap-compiler-engine` | `C:\github\qualiaDB\crates\`, `C:\github\qap-compiler\crates\` | VibeScript runtime, W3C Solid Pods, contributor `work-graph`, signed `.qap` quarantine/activation & `.qar` rollback |
