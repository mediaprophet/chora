// Copyright (c) 2026 Timothy Charles Holborn
// SPDX-License-Identifier: CC-BY-NC-ND-4.0

//! Runnable Clean-Room Rust Browser binary (`chora-browser`).
//! Wires `net-http3` (live PQ-TLS 1.3 + HTTP/1.1/2), `dom-core` (`html5ever`),
//! `css-syntax`/`css-selectors`/`css-cascade`, `layout-fc`/`css-layout-bridge`
//! (`taffy` + `parley`), `render-vello-etalon`, `pdf-vello`, and `a11y-bridge`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use a11y_bridge::build_accessibility_tree;
use browser_abi::layout::{DisplayItem, LayoutRect, LayoutSize};
use browser_abi::script::{ScriptEvalRequest, ScriptHost, ScriptRealmConfig};
use browser_abi::style::RgbaColor;
use browser_shell::BrowserShell;
use css_cascade::Origin;
use css_cascade::media_supports::MediaEnvironment;
use css_cascade::stylesheet::{CollectedStylesheet, NoImportResolver};
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind, parse_html_document};
use js_v8_host::realm::JsV8Host;
use layout_fc::types::TextLayoutStyle;
use layout_floats_tables::{ExtendedStyleMap, layout_document_extended};
use net_http3::client::{DEFAULT_WPT_DOCUMENT_ACCEPT, decode_response_text, send_http_request};
use net_http3::controller::{HttpState, NetworkProfileId};
use net_http3::tls::TlsConfiguration;
use pdf_vello::{DisplayListPdfWriter, PdfPrintOptions};
use peniko::{Blob, FontData};
use qualia_web_bridge::{build_minimal_holo_10d_v2, validate_10d_holographic_v2};
use render_vello_etalon::{
    CompositorRenderer, GlyphRunShaper, RenderBackendPolicy, RenderedFrame, ShapedFontRun,
    encode_rgba8_png,
};
use text_parley::ParleyShapeEngine;

struct ParleyDisplayListShaper {
    engine: ParleyShapeEngine,
}

impl ParleyDisplayListShaper {
    fn new() -> Self {
        Self {
            engine: ParleyShapeEngine::new(),
        }
    }
}

impl GlyphRunShaper for ParleyDisplayListShaper {
    fn shape_run(&mut self, text: &str, font_size_px: f32) -> Vec<ShapedFontRun> {
        let style = TextLayoutStyle {
            font_size_px,
            line_height_px: (font_size_px * 1.25).max(font_size_px),
            ..Default::default()
        };
        let shaped = self.engine.shape_text(text, &style, None);
        let mut out = Vec::new();
        for line in shaped.lines {
            for run in line.runs {
                let blob: Blob<u8> = Blob::from(run.font_bytes.to_vec());
                let font = FontData::new(blob, run.font_index);
                let glyphs = run
                    .glyphs
                    .into_iter()
                    .map(|g| anyrender::Glyph {
                        id: g.glyph_id,
                        x: g.x,
                        y: g.y,
                    })
                    .collect();
                out.push(ShapedFontRun {
                    font,
                    font_size: run.font_size_px,
                    normalized_coords: run.normalized_coords,
                    glyphs,
                });
            }
        }
        out
    }
}

struct CliArgs {
    target: String,
    width: f32,
    height: f32,
    screenshot: Option<PathBuf>,
    pdf: Option<PathBuf>,
    show_a11y: bool,
    enable_js: bool,
    open_window: bool,
    with_chrome: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut args = std::env::args().skip(1);
    let mut target: Option<String> = None;
    let mut width = 1024.0_f32;
    let mut height = 768.0_f32;
    let mut screenshot: Option<PathBuf> = None;
    let mut pdf: Option<PathBuf> = None;
    let mut show_a11y = false;
    let mut enable_js = true;
    let mut open_window = false;
    let mut with_chrome = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--width" => {
                let v = args.next().ok_or("--width requires a value")?;
                width = v.parse::<f32>().map_err(|e| format!("invalid --width: {e}"))?;
            }
            "--height" => {
                let v = args.next().ok_or("--height requires a value")?;
                height = v.parse::<f32>().map_err(|e| format!("invalid --height: {e}"))?;
            }
            "--screenshot" => {
                let v = args.next().ok_or("--screenshot requires a path")?;
                screenshot = Some(PathBuf::from(v));
            }
            "--pdf" => {
                let v = args.next().ok_or("--pdf requires a path")?;
                pdf = Some(PathBuf::from(v));
            }
            "--a11y" => {
                show_a11y = true;
            }
            "--no-js" => {
                enable_js = false;
            }
            "--window" => {
                open_window = true;
            }
            "--chrome" => {
                with_chrome = true;
            }
            "--help" | "-h" => {
                return Err(
                    "Usage: chora-browser <url|qualia://...|file.html> [--width 1024] [--height 768] [--screenshot out.png] [--pdf out.pdf] [--a11y] [--no-js] [--chrome] [--window]".to_string(),
                );
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag: {other}"));
            }
            positional => {
                if target.is_none() {
                    target = Some(positional.to_string());
                } else {
                    return Err(format!("unexpected extra argument: {positional}"));
                }
            }
        }
    }

    let target = target.unwrap_or_else(|| "qualia://chora/home".to_string());
    Ok(CliArgs {
        target,
        width,
        height,
        screenshot,
        pdf,
        show_a11y,
        enable_js,
        open_window,
        with_chrome,
    })
}

fn collect_subresources(tree: &DocumentTree, base_url: &str) -> (Vec<String>, Vec<(String, Option<String>)>) {
    let base = url::Url::parse(base_url).ok();
    let mut stylesheet_urls = Vec::new();
    let mut scripts: Vec<(String, Option<String>)> = Vec::new();
    let mut stack = vec![tree.root_node_id()];
    while let Some(id) = stack.pop() {
        if let Some(node) = tree.node(id)
            && let NodeKind::Element(el) = &node.kind
        {
            if el.tag_name.eq_ignore_ascii_case("link") {
                let is_sheet = el.attrs.iter().any(|a| {
                    a.local_name.eq_ignore_ascii_case("rel")
                        && a.value.to_ascii_lowercase().contains("stylesheet")
                });
                if is_sheet
                    && let Some(href) = el
                        .attrs
                        .iter()
                        .find(|a| a.local_name.eq_ignore_ascii_case("href"))
                        .map(|a| a.value.as_str())
                    && let Some(resolved) = base.as_ref().and_then(|b| b.join(href).ok())
                    && matches!(resolved.scheme(), "http" | "https")
                {
                    stylesheet_urls.push(resolved.to_string());
                }
            } else if el.tag_name.eq_ignore_ascii_case("script") {
                if let Some(src) = el
                    .attrs
                    .iter()
                    .find(|a| a.local_name.eq_ignore_ascii_case("src"))
                    .map(|a| a.value.as_str())
                {
                    if let Some(resolved) = base.as_ref().and_then(|b| b.join(src).ok())
                        && matches!(resolved.scheme(), "http" | "https")
                    {
                        scripts.push((resolved.to_string(), None));
                    }
                } else {
                    let mut inline = String::new();
                    for &cid in tree.children(id) {
                        if let Some(cn) = tree.node(cid)
                            && let NodeKind::Text(t) = &cn.kind
                        {
                            inline.push_str(t);
                        }
                    }
                    if !inline.trim().is_empty() {
                        scripts.push((format!("{base_url}#inline-script"), Some(inline)));
                    }
                }
            }
        }
        for &c in tree.children(id).iter().rev() {
            stack.push(c);
        }
    }
    (stylesheet_urls, scripts)
}

async fn fetch_http_with_redirects(initial_url: &str) -> Result<(String, u16, String), String> {
    let tls = TlsConfiguration::default();
    let state = HttpState::try_new(NetworkProfileId::Public, &tls)
        .map_err(|e| format!("TLS init failed: {e}"))?;
    let snapshot = state.snapshot();

    let mut current = initial_url.to_string();
    let req_headers = vec![
        ("accept".to_string(), DEFAULT_WPT_DOCUMENT_ACCEPT.to_string()),
        (
            "user-agent".to_string(),
            "ChoraBrowser/0.1 (Clean-Room Rust; Etalon; +qualia)".to_string(),
        ),
    ];

    for _hop in 0..5 {
        let resp = send_http_request(&snapshot, &current, "GET", &req_headers, None)
            .await
            .map_err(|e| format!("HTTP fetch '{current}' failed: {e}"))?;

        if matches!(resp.status, 301 | 302 | 303 | 307 | 308)
            && let Some((_, loc)) = resp
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("location"))
        {
            let base = url::Url::parse(&current).map_err(|e| format!("bad base URL: {e}"))?;
            let next = base
                .join(loc)
                .map_err(|e| format!("bad redirect '{loc}': {e}"))?;
            current = next.to_string();
            continue;
        }

        let content_type = resp
            .headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.as_str());
        let (text, _enc) = decode_response_text(content_type, &resp.body);
        return Ok((current, resp.status, text));
    }

    Err(format!("too many redirects fetching '{initial_url}'"))
}

fn render_qualia_home_html(uri: &str) -> String {
    let holo_bytes = build_minimal_holo_10d_v2();
    let holo_status = match validate_10d_holographic_v2(&holo_bytes) {
        Ok(meta) => format!(
            "HOLO 0x0306 Validated · {} bytes · v{} · {} sections · <= {} raymarch steps",
            holo_bytes.len(),
            meta.version,
            meta.section_count,
            meta.max_raymarch_steps,
        ),
        Err(e) => format!("HOLO validation error: {e}"),
    };
    format!(
        r##"<!DOCTYPE html>
<html>
<head>
  <title>Chora — Dual-Web Clean-Room Browser</title>
  <style>
    body {{ margin: 0px; background-color: #0f172a; color: #e2e8f0; font-size: 16px; }}
    header {{ background-color: #1e293b; color: #38bdf8; padding: 24px; border-bottom: 2px solid #334155; }}
    main {{ padding: 24px; }}
    .card {{ background-color: #1e293b; border: 1px solid #475569; padding: 16px; margin-bottom: 16px; }}
    .badge {{ background-color: #065f46; color: #d1fae5; padding: 4px; }}
  </style>
</head>
<body>
  <header>
    <h1>Chora Dual-Realm Browser</h1>
    <p>Active Route: {uri}</p>
  </header>
  <main>
    <section class="card">
      <h2>Old-Web Clean-Room Engine (0 MPL-2.0 / 0 GPL / 0 LGPL)</h2>
      <p>HTML5 + Clean-Room CSS + CSS2 Floats/Tables/Taffy + Parley + Etalon/Vello + V8 (cppgc) + WebNN.</p>
      <span class="badge">LICENSE GATE: 100% CLEAN-ROOM &amp; PERMISSIVE</span>
    </section>
    <section class="card">
      <h2>3D Cosmos &amp; QualiaDB Native Realm</h2>
      <p>{holo_status}</p>
      <p>Native QualiaDB (.q42 / .qar), VibeScript (.vibe), Holographic 10D v2 (.10d), QECP (.qap), Solid Pods.</p>
    </section>
  </main>
</body>
</html>"##
    )
}

fn resolve_canvas_bg(tree: &DocumentTree, styles: &DocumentStyleHost) -> Option<RgbaColor> {
    let mut stack = vec![tree.root_node_id()];
    while let Some(id) = stack.pop() {
        if let Some(node) = tree.node(id)
            && let NodeKind::Element(el) = &node.kind
            && (el.tag_name.eq_ignore_ascii_case("html") || el.tag_name.eq_ignore_ascii_case("body"))
            && let Some(st) = styles.resolved_style(id)
            && st.base.background_color.a > 0
        {
            return Some(st.base.background_color);
        }
        for &c in tree.children(id).iter().rev() {
            stack.push(c);
        }
    }
    None
}

fn present_in_etalon_window(
    initial_url: &str,
    initial_html: &str,
    width: u32,
    height: u32,
    rt_handle: tokio::runtime::Handle,
) -> Result<(), String> {
    use std::time::{SystemTime, UNIX_EPOCH};
    use winit::application::ApplicationHandler;
    use winit::dpi::LogicalSize;
    use winit::event::WindowEvent;
    use winit::event_loop::{ActiveEventLoop, EventLoop};
    use winit::window::{Window, WindowId};

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    struct ChoraWindowApp {
        shell: BrowserShell,
        loaded_url: String,
        shaper: ParleyDisplayListShaper,
        compositor: CompositorRenderer,
        rt_handle: tokio::runtime::Handle,
        width: u32,
        height: u32,
        dirty: bool,
        cached_frame: Option<RenderedFrame>,
        window: Option<Arc<Window>>,
        surface: Option<etalon::Surface<'static>>,
        device: Option<etalon::Device>,
        queue: Option<etalon::Queue>,
        surface_config: Option<etalon::SurfaceConfiguration>,
    }

    impl ChoraWindowApp {
        fn sync_navigation_if_needed(&mut self) {
            let active_url = self
                .shell
                .tabs
                .active_tab()
                .map(|t| t.url.clone())
                .unwrap_or_default();
            if active_url.is_empty() || active_url == self.loaded_url {
                return;
            }
            let html = if active_url.starts_with("http://") || active_url.starts_with("https://") {
                match self.rt_handle.block_on(fetch_http_with_redirects(&active_url)) {
                    Ok((_, _, body)) => body,
                    Err(e) => format!(
                        "<!doctype html><html><body style=\"margin:0;background:#1e1b2e;color:#fca5a5;padding:24px;\"><h1>Load Error</h1><p>{e}</p></body></html>"
                    ),
                }
            } else if active_url.starts_with("qualia://") {
                render_qualia_home_html(&active_url)
            } else {
                let p = active_url.strip_prefix("file://").unwrap_or(&active_url);
                fs::read_to_string(p).unwrap_or_else(|e| {
                    format!(
                        "<!doctype html><html><body style=\"margin:0;background:#1e1b2e;color:#fca5a5;padding:24px;\"><h1>File Error</h1><p>{e}</p></body></html>"
                    )
                })
            };
            let title = active_url.clone();
            let _ = self
                .shell
                .load_html_into_active_tab(&active_url, &title, &html, false, now_ms());
            self.loaded_url = active_url;
            self.dirty = true;
            if let Some(win) = &self.window {
                win.set_title(&format!("Chora — {}", self.loaded_url));
            }
        }

        fn ensure_frame(&mut self) {
            self.sync_navigation_if_needed();
            if !self.dirty && self.cached_frame.is_some() {
                return;
            }
            let dl = self.shell.compose_chrome_display_list();
            if let Ok(frame) =
                self.compositor
                    .render_display_list(&dl, Some(&mut self.shaper), None)
            {
                self.cached_frame = Some(frame);
                self.dirty = false;
            }
        }
    }

    impl ApplicationHandler for ChoraWindowApp {
        fn resumed(&mut self, event_loop: &ActiveEventLoop) {
            if self.window.is_some() {
                return;
            }
            let attrs = Window::default_attributes()
                .with_title(format!("Chora — {}", self.loaded_url))
                .with_inner_size(LogicalSize::new(self.width, self.height));
            let Ok(win) = event_loop.create_window(attrs) else {
                event_loop.exit();
                return;
            };
            let win = Arc::new(win);
            let instance =
                etalon::Instance::new(etalon::InstanceDescriptor::new_without_display_handle());
            let Ok(surface) = instance.create_surface(Arc::clone(&win)) else {
                event_loop.exit();
                return;
            };
            let Some(adapter) = pollster::block_on(instance.request_adapter(
                &etalon::RequestAdapterOptions {
                    power_preference: etalon::PowerPreference::default(),
                    compatible_surface: Some(&surface),
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                },
            ))
            .ok() else {
                event_loop.exit();
                return;
            };
            let Ok((device, queue)) =
                pollster::block_on(adapter.request_device(&etalon::DeviceDescriptor::default()))
            else {
                event_loop.exit();
                return;
            };
            let caps = surface.get_capabilities(&adapter);
            let format = caps
                .formats
                .iter()
                .copied()
                .find(|f| {
                    *f == etalon::TextureFormat::Rgba8UnormSrgb
                        || *f == etalon::TextureFormat::Rgba8Unorm
                })
                .unwrap_or(caps.formats[0]);
            let config = etalon::SurfaceConfiguration {
                usage: etalon::TextureUsages::RENDER_ATTACHMENT | etalon::TextureUsages::COPY_DST,
                format,
                width: self.width.max(1),
                height: self.height.max(1),
                present_mode: etalon::PresentMode::Fifo,
                alpha_mode: caps.alpha_modes[0],
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
                color_space: Default::default(),
            };
            surface.configure(&device, &config);
            win.request_redraw();
            self.window = Some(win);
            self.surface = Some(surface);
            self.device = Some(device);
            self.queue = Some(queue);
            self.surface_config = Some(config);
        }

        fn window_event(
            &mut self,
            event_loop: &ActiveEventLoop,
            _id: WindowId,
            event: WindowEvent,
        ) {
            match event {
                WindowEvent::CloseRequested => event_loop.exit(),
                WindowEvent::Resized(new_size) if new_size.width > 0 && new_size.height > 0 => {
                    self.width = new_size.width;
                    self.height = new_size.height;
                    if let (Some(surface), Some(device), Some(cfg)) =
                        (&self.surface, &self.device, &mut self.surface_config)
                    {
                        cfg.width = new_size.width;
                        cfg.height = new_size.height;
                        surface.configure(device, cfg);
                    }
                    self.shell.handle_winit_window_event(&event, now_ms());
                    self.dirty = true;
                    if let Some(win) = &self.window {
                        win.request_redraw();
                    }
                }
                WindowEvent::RedrawRequested => {
                    self.ensure_frame();
                    if let (Some(surface), Some(queue), Some(frame)) =
                        (&self.surface, &self.queue, &self.cached_frame)
                        && let etalon::CurrentSurfaceTexture::Success(output)
                        | etalon::CurrentSurfaceTexture::Suboptimal(output) =
                            surface.get_current_texture()
                    {
                        let tex_w = output.texture.width().min(frame.width);
                        let tex_h = output.texture.height().min(frame.height);
                        let bpr = frame.width * 4;
                        queue.write_texture(
                            etalon::TexelCopyTextureInfo {
                                texture: &output.texture,
                                mip_level: 0,
                                origin: etalon::Origin3d::ZERO,
                                aspect: etalon::TextureAspect::All,
                            },
                            &frame.rgba,
                            etalon::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(bpr),
                                rows_per_image: Some(frame.height),
                            },
                            etalon::Extent3d {
                                width: tex_w,
                                height: tex_h,
                                depth_or_array_layers: 1,
                            },
                        );
                        queue.present(output);
                    }
                }
                other => {
                    self.shell.handle_winit_window_event(&other, now_ms());
                    self.dirty = true;
                    if let Some(win) = &self.window {
                        win.request_redraw();
                    }
                }
            }
        }
    }

    let mut shell = BrowserShell::new_headless(width.max(1), height.max(1))
        .map_err(|e| format!("BrowserShell init failed: {e}"))?;
    let _ = shell.load_html_into_active_tab(initial_url, initial_url, initial_html, true, now_ms());

    let event_loop = EventLoop::new().map_err(|e| format!("EventLoop init failed: {e}"))?;
    let mut app = ChoraWindowApp {
        shell,
        loaded_url: initial_url.to_string(),
        shaper: ParleyDisplayListShaper::new(),
        compositor: CompositorRenderer::new(RenderBackendPolicy::CpuOnly),
        rt_handle,
        width: width.max(1),
        height: height.max(1),
        dirty: true,
        cached_frame: None,
        window: None,
        surface: None,
        device: None,
        queue: None,
        surface_config: None,
    };
    event_loop
        .run_app(&mut app)
        .map_err(|e| format!("Window loop error: {e}"))
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };

    let (resolved_url, status, html) =
        if args.target.starts_with("http://") || args.target.starts_with("https://") {
            match fetch_http_with_redirects(&args.target).await {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else if args.target.starts_with("qualia://") {
            (args.target.clone(), 200, render_qualia_home_html(&args.target))
        } else {
            let path = args.target.strip_prefix("file://").unwrap_or(&args.target);
            match fs::read_to_string(path) {
                Ok(content) => (args.target.clone(), 200, content),
                Err(e) => {
                    eprintln!("ERROR reading '{path}': {e}");
                    return ExitCode::FAILURE;
                }
            }
        };

    println!(
        "[chora-browser] Loaded {resolved_url} (HTTP {status}, {} bytes HTML)",
        html.len()
    );

    let mut tree = parse_html_document(&html);
    let media = MediaEnvironment {
        viewport_width_px: args.width,
        viewport_height_px: args.height,
        ..MediaEnvironment::default()
    };

    let (sheet_urls, scripts) = collect_subresources(&tree, &resolved_url);
    let mut external_sheets: Vec<CollectedStylesheet> = Vec::new();
    let mut null_resolver = NoImportResolver;
    for css_url in sheet_urls.iter().take(16) {
        if let Ok((_, 200, css_text)) = fetch_http_with_redirects(css_url).await {
            external_sheets.push(CollectedStylesheet::collect_from_str(
                &css_text,
                Origin::Author,
                &media,
                &mut null_resolver,
            ));
        }
    }
    if !external_sheets.is_empty() {
        println!(
            "[chora-browser] Loaded {} external stylesheet(s)",
            external_sheets.len()
        );
    }

    if args.enable_js && !scripts.is_empty() {
        let mut js_sources: Vec<(String, String)> = Vec::new();
        for (src_url, inline) in scripts.into_iter().take(16) {
            if let Some(code) = inline {
                js_sources.push((src_url, code));
            } else if let Ok((_, 200, code)) = fetch_http_with_redirects(&src_url).await {
                js_sources.push((src_url, code));
            }
        }
        if !js_sources.is_empty() {
            let mut host = JsV8Host::new();
            let origin = url::Url::parse(&resolved_url)
                .map(|u| u.origin().ascii_serialization())
                .unwrap_or_else(|_| "null".to_string());
            if let Ok(realm_id) = host.create_realm(ScriptRealmConfig {
                origin,
                private_browsing: false,
                navigation_epoch: [1u8; 16],
                max_heap_bytes: 32 * 1024 * 1024,
                max_ticks: 1_000_000,
            }) {
                let mut ok_count = 0usize;
                for (src_name, code) in &js_sources {
                    match host.eval_source(ScriptEvalRequest {
                        realm: realm_id,
                        source_name: src_name.clone(),
                        source_utf8: code.clone(),
                    }) {
                        Ok(outcome) if outcome.exception.is_none() => ok_count += 1,
                        Ok(outcome) => {
                            eprintln!(
                                "[chora-browser] JS exception in {src_name}: {}",
                                outcome.exception.unwrap_or_default()
                            );
                        }
                        Err(e) => {
                            eprintln!("[chora-browser] JS host error in {src_name}: {e}");
                        }
                    }
                }
                let _ = host.teardown_realm(realm_id);
                println!(
                    "[chora-browser] V8 executed {ok_count}/{} script(s)",
                    js_sources.len()
                );
            }
        }
    }

    let mut styles = DocumentStyleHost::with_media(media);
    let sheet_refs: Vec<&CollectedStylesheet> = external_sheets.iter().collect();
    styles.resolve_styles(&mut tree, &sheet_refs);

    let viewport = LayoutSize {
        width: args.width,
        height: args.height,
    };
    let ext = ExtendedStyleMap::extract(&tree, &styles);
    let mut measurer = ParleyShapeEngine::new();
    let ext_out = layout_document_extended(&tree, &styles, &ext, viewport, &mut measurer);
    let mut display_list = ext_out.display_list;
    if let Some(canvas_bg) = resolve_canvas_bg(&tree, &styles) {
        display_list.items.insert(
            0,
            DisplayItem::SolidRect {
                rect: LayoutRect::new(0.0, 0.0, viewport.width, viewport.height),
                color: canvas_bg,
            },
        );
    }
    println!(
        "[chora-browser] Extended CSS2 layout complete: {} display-list items ({}x{})",
        display_list.items.len(),
        args.width as u32,
        args.height as u32
    );

    if args.show_a11y {
        let a11y = build_accessibility_tree(&tree, &styles, &ext_out.root_box, None);
        println!(
            "[chora-browser] Accessibility tree: {} nodes",
            a11y.nodes.len()
        );
    }

    if let Some(pdf_path) = &args.pdf {
        let pdf_bytes = DisplayListPdfWriter::write_display_list(
            &display_list,
            &PdfPrintOptions {
                page_size_pt: Some((args.width * 0.75, args.height * 0.75)),
                title: Some(resolved_url.clone()),
                margins_pt: 0.0,
            },
        );
        if let Err(e) = fs::write(pdf_path, &pdf_bytes) {
            eprintln!("ERROR writing PDF '{}': {e}", pdf_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[chora-browser] Wrote PDF ({} bytes) -> {}",
            pdf_bytes.len(),
            pdf_path.display()
        );
    }

    let mut shaper = ParleyDisplayListShaper::new();
    let mut compositor = CompositorRenderer::new(RenderBackendPolicy::CpuOnly);
    let rendered = if args.with_chrome {
        let mut shell = match BrowserShell::new_headless(args.width as u32, args.height as u32) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERROR initializing BrowserShell: {e}");
                return ExitCode::FAILURE;
            }
        };
        let _ = shell.load_html_into_active_tab(&resolved_url, &resolved_url, &html, true, 0);
        let chrome_dl = shell.compose_chrome_display_list();
        match compositor.render_display_list(&chrome_dl, Some(&mut shaper), None) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("ERROR rendering browser chrome: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        match compositor.render_display_list(&display_list, Some(&mut shaper), None) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("ERROR rendering display list: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    if args.screenshot.is_some() || !args.open_window {
        let out_png = args
            .screenshot
            .unwrap_or_else(|| PathBuf::from("chora-render.png"));
        let png_bytes = match encode_rgba8_png(rendered.width, rendered.height, &rendered.rgba) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("ERROR encoding PNG: {e}");
                return ExitCode::FAILURE;
            }
        };
        if let Err(e) = fs::write(&out_png, &png_bytes) {
            eprintln!("ERROR writing PNG '{}': {e}", out_png.display());
            return ExitCode::FAILURE;
        }
        println!(
            "[chora-browser] Rendered {}x{} PNG ({} bytes) -> {}",
            rendered.width,
            rendered.height,
            png_bytes.len(),
            out_png.display()
        );
    }

    if args.open_window
        && let Err(e) = present_in_etalon_window(
            &resolved_url,
            &html,
            args.width as u32,
            args.height as u32,
            tokio::runtime::Handle::current(),
        )
    {
        eprintln!("ERROR presenting window: {e}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
