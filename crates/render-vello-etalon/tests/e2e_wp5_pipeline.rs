use std::collections::BTreeMap;

use a11y_bridge::build_accessibility_tree;
use accesskit::{NodeId as AccessNodeId, Role, Toggled};
use browser_abi::dom::{ElementState, NodeId};
use browser_abi::gpu::{GpuSurfacePresenter, SurfacePixelFormat, ZeroCopyGpuHandle};
use browser_abi::ipc::{FrameMailbox, RouteStamp};
use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect, LayoutSize};
use css_cascade::media_supports::MediaEnvironment;
use css_layout_bridge::layout_and_paint_document;
use dom_core::{DocumentStyleHost, DocumentTree, NodeKind, parse_html_document};
use layout_fc::types::TextLayoutStyle;
use pdf_vello::{DisplayListPdfWriter, PdfInterpretLimits, PdfPrintOptions, interpret_pdf_page};
use peniko::{Blob, FontData};
use render_vello_etalon::{
    CompositorRenderer, EtalonSurfacePresenter, GlyphRunShaper, RenderBackendPolicy, ShapedFontRun,
    compare_rgba_against_golden_png, decode_image_auto, diff_rgba8, encode_rgba8_png,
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
            line_height_px: (font_size_px * 1.2).max(font_size_px),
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

fn find_first_tag(tree: &DocumentTree, tag: &str) -> Option<NodeId> {
    let mut stack = vec![tree.root_node_id()];
    while let Some(id) = stack.pop() {
        if let Some(node) = tree.node(id)
            && let NodeKind::Element(el) = &node.kind
            && el.tag_name.eq_ignore_ascii_case(tag)
        {
            return Some(id);
        }
        for &c in tree.children(id).iter().rev() {
            stack.push(c);
        }
    }
    None
}

#[test]
fn e2e_dom_cascade_layout_text_render_pdf_roundtrip_and_a11y() {
    let html = r##"<!DOCTYPE html>
<html>
<head>
  <style>
    body { margin: 0px; background-color: #ffffff; }
    header { background-color: #1e3a8a; color: #ffffff; padding: 12px; }
    main { padding: 16px; }
    .card { background-color: #f1f5f9; border: 2px solid #334155; padding: 10px; }
    .hidden-note { display: none; }
  </style>
</head>
<body>
  <header><h1>Clean-Room Browser</h1></header>
  <nav aria-label="Sections"><a href="#overview">Overview</a></nav>
  <main>
    <article class="card">
      <p>Zero-copy Etalon Vello compositor.</p>
      <button disabled>Action</button>
      <input type="checkbox" checked aria-label="Verified" />
      <span class="hidden-note">Should not appear in a11y</span>
    </article>
  </main>
</body>
</html>"##;

    let mut tree = parse_html_document(html);
    let mut styles = DocumentStyleHost::with_media(MediaEnvironment {
        viewport_width_px: 320.0,
        viewport_height_px: 240.0,
        ..MediaEnvironment::default()
    });
    styles.resolve_styles(&mut tree, &[]);

    let chk_id = find_first_tag(&tree, "input").unwrap();
    tree.set_element_state(chk_id, ElementState::CHECKED | ElementState::FOCUS);

    let viewport = LayoutSize {
        width: 320.0,
        height: 240.0,
    };
    let mut measurer = ParleyShapeEngine::new();
    let frame_out = layout_and_paint_document(&tree, &styles, viewport, &mut measurer);
    assert!(!frame_out.display_list.items.is_empty());

    // 1. Decode an embedded PNG raster image and attach as a GpuCanvasLayer
    let mut raw_png = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut raw_png, 8, 8);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        let px = [16_u8, 185, 129, 255].repeat(64);
        w.write_image_data(&px).unwrap();
    }
    let decoded = decode_image_auto(&raw_png).unwrap();
    let mut layers = BTreeMap::new();
    layers.insert(77_u64, decoded.into_peniko_image());

    let mut dl_with_layer = frame_out.display_list.clone();
    dl_with_layer.items.push(DisplayItem::GpuCanvasLayer {
        rect: LayoutRect::new(280.0, 200.0, 24.0, 24.0),
        surface_id: 77,
    });

    // 2. Render via render-vello-etalon + text-parley glyph shaper and verify PNG golden match
    let mut shaper = ParleyDisplayListShaper::new();
    let mut compositor = CompositorRenderer::new(RenderBackendPolicy::CpuOnly);
    let rendered = compositor
        .render_display_list(&dl_with_layer, Some(&mut shaper), Some(&layers))
        .unwrap();
    assert_eq!(rendered.width, 320);
    assert_eq!(rendered.height, 240);

    // Check embedded GPU image layer pixel at (292, 212)
    let layer_idx = ((212 * 320 + 292) * 4) as usize;
    assert!(rendered.rgba[layer_idx + 1] > 160);

    let png_bytes = encode_rgba8_png(rendered.width, rendered.height, &rendered.rgba).unwrap();
    let golden_diff = compare_rgba_against_golden_png(
        rendered.width,
        rendered.height,
        &rendered.rgba,
        &png_bytes,
    )
    .unwrap();
    assert!(golden_diff.is_exact_match());

    // 3. Print-to-PDF round-trip: DisplayList (rectangles + borders) -> PDF 1.7 -> hayro-interpret -> DisplayList -> PNG pixel-diff
    let vector_dl = DisplayList {
        viewport: LayoutSize {
            width: 240.0,
            height: 160.0,
        },
        items: frame_out
            .display_list
            .items
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    DisplayItem::SolidRect { .. } | DisplayItem::Border { .. }
                )
            })
            .cloned()
            .collect(),
    };
    let src_frame = compositor
        .render_display_list(&vector_dl, None, None)
        .unwrap();
    let pdf_bytes = DisplayListPdfWriter::write_display_list(
        &vector_dl,
        &PdfPrintOptions {
            page_size_pt: Some((240.0, 160.0)),
            title: Some("E2E Clean-Room PDF".to_string()),
            margins_pt: 0.0,
        },
    );
    assert!(pdf_bytes.starts_with(b"%PDF-1.7"));

    let pdf_scene = interpret_pdf_page(&pdf_bytes, 0, PdfInterpretLimits::default()).unwrap();
    let rt_frame = compositor
        .render_display_list(&pdf_scene.display_list, None, None)
        .unwrap();
    let pdf_diff = diff_rgba8(
        src_frame.width,
        src_frame.height,
        &rt_frame.rgba,
        &src_frame.rgba,
    )
    .unwrap();
    assert!(
        pdf_diff.within_tolerance(2, 5.0),
        "PDF round-trip pixel diff exceeded tolerance: {pdf_diff:?}"
    );

    // 4. Accessibility tree (`accesskit::TreeUpdate`) assertions
    let a11y = build_accessibility_tree(&tree, &styles, &frame_out.root_box, None);
    assert_eq!(a11y.focus, AccessNodeId(chk_id.0));
    let h1_id = find_first_tag(&tree, "h1").unwrap();
    let btn_id = find_first_tag(&tree, "button").unwrap();
    let nav_id = find_first_tag(&tree, "nav").unwrap();

    let node_of = |id: NodeId| {
        a11y.nodes
            .iter()
            .find(|(aid, _)| *aid == AccessNodeId(id.0))
            .map(|(_, n)| n)
            .expect("a11y node present")
    };
    assert_eq!(node_of(h1_id).role(), Role::Heading);
    assert_eq!(node_of(h1_id).level(), Some(1));
    assert_eq!(node_of(h1_id).label(), Some("Clean-Room Browser"));
    assert!(node_of(h1_id).bounds().is_some());
    assert_eq!(node_of(nav_id).role(), Role::Navigation);
    assert!(node_of(btn_id).is_disabled());
    assert_eq!(node_of(chk_id).toggled(), Some(Toggled::True));
    assert!(
        !a11y
            .nodes
            .iter()
            .any(|(_, n)| n.value() == Some("Should not appear in a11y"))
    );

    // 5. Zero-copy FrameMailbox surface presentation
    let stamp = RouteStamp {
        session: [0x33; 16],
        view: 1,
        generation: 1,
        document: 1,
        viewport: 1,
    };
    let mut presenter = EtalonSurfacePresenter::new();
    let sid = presenter.register_surface(stamp, SurfacePixelFormat::Bgra8Unorm);
    let mut mailbox = FrameMailbox::new(stamp);
    mailbox.begin_capture(1).unwrap();
    presenter
        .publish_to_mailbox(
            &mut mailbox,
            sid,
            stamp,
            1,
            1,
            ZeroCopyGpuHandle::DxgiSharedHandle {
                handle: 0xFACE_B00C,
                width: 320,
                height: 240,
                format: SurfacePixelFormat::Bgra8Unorm,
            },
        )
        .unwrap();
    let zc = EtalonSurfacePresenter::take_zero_copy_frame(&mut mailbox).unwrap();
    assert!(EtalonSurfacePresenter::is_zero_copy_handle(&zc.handle));
}
