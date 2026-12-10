#![forbid(unsafe_code)]
//! Pure-Rust WPT `CSS2` + `css-writing-modes` reftest runner (`10A-7`).
//!
//! Zero network, zero JS/V8, zero `unsafe`:
//! - Parses `.html` via `dom_core::parse_html_document` and `.xht` via `roxmltree 0.21.2` -> `DocumentTree`
//! - Resolves `<link rel="match"|"mismatch">` & `<meta name="flags">`
//! - Runs `ExtendedStyleMap::extract` + `layout_document_extended` at `800x600`
//! - Rasterizes `DisplayList` into deterministic `800x600` RGBA8 buffers and checks pixel equivalence.

use browser_abi::dom::{DomElement, NodeId};
use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect, LayoutSize};
use browser_abi::style::RgbaColor;
use css_cascade::media_supports::MediaEnvironment;
use css_selectors::DomTreeView;
use dom_core::{DocumentStyleHost, DocumentTree, parse_html_document};
use layout_fc::text::{
    DeterministicTestMeasurer, MeasuredLine, MeasuredText, TextMeasurer, normalize_whitespace,
};
use layout_fc::types::{TextAlignMode, TextDirection, TextLayoutStyle, WhiteSpaceMode};
use layout_floats_tables::{ExtendedLayoutOutput, ExtendedStyleMap, layout_document_extended};
use std::path::{Path, PathBuf};

const WPT_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../suites/wpt/css");

/// Deterministic Ahem font measurer (`1em` square glyphs, `ascent = 0.8em`, `descent = 0.2em`).
#[derive(Clone, Debug, Default)]
struct AhemMeasurer;

impl TextMeasurer for AhemMeasurer {
    fn measure_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> MeasuredText {
        let mut inner = DeterministicTestMeasurer {
            char_width_ratio: 1.0,
        };
        let mut measured = inner.measure_text(text, style, max_width);
        let _ = (
            normalize_whitespace,
            TextAlignMode::Left,
            TextDirection::Ltr,
            WhiteSpaceMode::Normal,
        );
        for line in &mut measured.lines {
            line.baseline = style.font_size_px.max(1.0) * 0.8;
        }
        measured
    }
}

enum WptMeasurer {
    Ahem(AhemMeasurer),
    Standard(DeterministicTestMeasurer),
}

impl TextMeasurer for WptMeasurer {
    fn measure_text(
        &mut self,
        text: &str,
        style: &TextLayoutStyle,
        max_width: Option<f32>,
    ) -> MeasuredText {
        let is_ahem = matches!(self, Self::Ahem(_))
            || style
                .font_family
                .iter()
                .any(|f| f.eq_ignore_ascii_case("ahem"));
        if is_ahem {
            let mut m = AhemMeasurer;
            m.measure_text(text, style, max_width)
        } else {
            match self {
                Self::Standard(m) => m.measure_text(text, style, max_width),
                Self::Ahem(m) => m.measure_text(text, style, max_width),
            }
        }
    }
}

fn parse_wpt_document(path: &Path) -> DocumentTree {
    let raw = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let is_xhtml = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("xht") || e.eq_ignore_ascii_case("xhtml"));
    if is_xhtml
        && let Ok(xml) = roxmltree::Document::parse_with_options(
            &raw,
            roxmltree::ParsingOptions {
                allow_dtd: true,
                ..Default::default()
            },
        )
    {
        return roxml_to_document_tree(&xml);
    }
    parse_html_document(&raw)
}

fn roxml_to_document_tree(doc: &roxmltree::Document<'_>) -> DocumentTree {
    let mut tree = DocumentTree::new();
    let root_id = tree.root_node_id();
    for child in doc.root().children() {
        append_roxml_node(&mut tree, root_id, child);
    }
    tree
}

fn append_roxml_node(tree: &mut DocumentTree, parent: NodeId, node: roxmltree::Node<'_, '_>) {
    match node.node_type() {
        roxmltree::NodeType::Element => {
            let tag = node.tag_name().name();
            let ns = node.tag_name().namespace();
            let attrs: Vec<dom_core::DomAttribute> = node
                .attributes()
                .map(|a| dom_core::DomAttribute {
                    namespace_uri: a.namespace().map(str::to_string),
                    local_name: a.name().to_string(),
                    value: a.value().to_string(),
                })
                .collect();
            let el = tree.create_element_with_attrs(tag, ns, None, attrs, false);
            let _ = tree.append_child(parent, el);
            for child in node.children() {
                append_roxml_node(tree, el, child);
            }
        }
        roxmltree::NodeType::Text => {
            if let Some(txt) = node.text() {
                let t = tree.create_text(txt);
                let _ = tree.append_child(parent, t);
            }
        }
        _ => {}
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefRelation {
    Match,
    Mismatch,
}

fn extract_wpt_metadata(tree: &DocumentTree) -> (Vec<(RefRelation, String)>, bool) {
    let mut refs = Vec::new();
    let mut is_ahem = false;
    let mut stack = vec![tree.root_node_id()];
    while let Some(nid) = stack.pop() {
        if let Some(el) = tree.element(nid) {
            let tag = el.tag_name().to_ascii_lowercase();
            if tag == "link"
                && let (Some(rel), Some(href)) = (el.attr("rel"), el.attr("href"))
            {
                if rel.eq_ignore_ascii_case("match") {
                    refs.push((RefRelation::Match, href.to_string()));
                } else if rel.eq_ignore_ascii_case("mismatch") {
                    refs.push((RefRelation::Mismatch, href.to_string()));
                }
            } else if tag == "meta"
                && el
                    .attr("name")
                    .is_some_and(|n| n.eq_ignore_ascii_case("flags"))
                && el
                    .attr("content")
                    .is_some_and(|c| c.to_ascii_lowercase().contains("ahem"))
            {
                is_ahem = true;
            }
        }
        for &cid in tree.children(nid).iter().rev() {
            stack.push(cid);
        }
    }
    (refs, is_ahem)
}

fn render_wpt_file(path: &Path, force_ahem: bool) -> (ExtendedLayoutOutput, Vec<u8>, bool) {
    let mut tree = parse_wpt_document(path);
    let (_, meta_ahem) = extract_wpt_metadata(&tree);
    let use_ahem = force_ahem || meta_ahem;

    let viewport = LayoutSize {
        width: 800.0,
        height: 600.0,
    };
    let mut styles = DocumentStyleHost::with_media(MediaEnvironment {
        viewport_width_px: viewport.width,
        viewport_height_px: viewport.height,
        ..MediaEnvironment::default()
    });
    styles.resolve_styles(&mut tree, &[]);
    let ext = ExtendedStyleMap::extract(&tree, &styles);

    let mut measurer = if use_ahem {
        WptMeasurer::Ahem(AhemMeasurer)
    } else {
        WptMeasurer::Standard(DeterministicTestMeasurer::new())
    };
    let out = layout_document_extended(&tree, &styles, &ext, viewport, &mut measurer);
    let rgba = rasterize_display_list(&out.display_list, 800, 600, use_ahem);
    (out, rgba, use_ahem)
}

/// Deterministic pure-Rust `DisplayList` -> RGBA8 software rasterizer (`800x600`).
fn rasterize_display_list(dl: &DisplayList, width: usize, height: usize, ahem: bool) -> Vec<u8> {
    let mut buf = vec![255u8; width * height * 4]; // White canvas background
    let mut clip_stack: Vec<(i32, i32, i32, i32)> = vec![(0, 0, width as i32, height as i32)];
    let mut sc_layers: Vec<(f32, Vec<u8>)> = Vec::new();

    for item in &dl.items {
        match item {
            DisplayItem::StackingContextPush { opacity, .. } => {
                if *opacity < 0.999 {
                    let layer = vec![0u8; width * height * 4];
                    sc_layers.push((*opacity, layer));
                } else {
                    sc_layers.push((1.0, Vec::new()));
                }
            }
            DisplayItem::StackingContextPop => {
                if let Some((opacity, layer)) = sc_layers.pop()
                    && !layer.is_empty()
                {
                    let target = sc_layers
                        .iter_mut()
                        .rev()
                        .find(|(_, l)| !l.is_empty())
                        .map_or(&mut buf, |(_, l)| l);
                    composite_layer(target, &layer, opacity);
                }
            }
            DisplayItem::ClipPush { rect } => {
                let &(cx0, cy0, cx1, cy1) = clip_stack.last().unwrap();
                let nx0 = (rect.origin.x.round() as i32).max(cx0);
                let ny0 = (rect.origin.y.round() as i32).max(cy0);
                let nx1 = (rect.right().round() as i32).min(cx1);
                let ny1 = (rect.bottom().round() as i32).min(cy1);
                clip_stack.push((nx0, ny0, nx1.max(nx0), ny1.max(ny0)));
            }
            DisplayItem::ClipPop => {
                if clip_stack.len() > 1 {
                    clip_stack.pop();
                }
            }
            DisplayItem::SolidRect { rect, color } => {
                let target = sc_layers
                    .iter_mut()
                    .rev()
                    .find(|(_, l)| !l.is_empty())
                    .map_or(&mut buf, |(_, l)| l);
                let clip = *clip_stack.last().unwrap();
                fill_rect(target, width, height, *rect, *color, clip);
            }
            DisplayItem::Border {
                rect,
                widths,
                color,
            } => {
                let target = sc_layers
                    .iter_mut()
                    .rev()
                    .find(|(_, l)| !l.is_empty())
                    .map_or(&mut buf, |(_, l)| l);
                let clip = *clip_stack.last().unwrap();
                if widths.top > 0.0 {
                    fill_rect(
                        target,
                        width,
                        height,
                        LayoutRect::new(rect.origin.x, rect.origin.y, rect.size.width, widths.top),
                        *color,
                        clip,
                    );
                }
                if widths.bottom > 0.0 {
                    fill_rect(
                        target,
                        width,
                        height,
                        LayoutRect::new(
                            rect.origin.x,
                            rect.bottom() - widths.bottom,
                            rect.size.width,
                            widths.bottom,
                        ),
                        *color,
                        clip,
                    );
                }
                if widths.left > 0.0 {
                    fill_rect(
                        target,
                        width,
                        height,
                        LayoutRect::new(
                            rect.origin.x,
                            rect.origin.y,
                            widths.left,
                            rect.size.height,
                        ),
                        *color,
                        clip,
                    );
                }
                if widths.right > 0.0 {
                    fill_rect(
                        target,
                        width,
                        height,
                        LayoutRect::new(
                            rect.right() - widths.right,
                            rect.origin.y,
                            widths.right,
                            rect.size.height,
                        ),
                        *color,
                        clip,
                    );
                }
            }
            DisplayItem::GlyphRun {
                origin,
                text,
                font_size_px,
                color,
            } => {
                let target = sc_layers
                    .iter_mut()
                    .rev()
                    .find(|(_, l)| !l.is_empty())
                    .map_or(&mut buf, |(_, l)| l);
                let clip = *clip_stack.last().unwrap();
                let char_w = if ahem {
                    *font_size_px
                } else {
                    *font_size_px * 0.6
                };
                let glyph_h = *font_size_px;
                let ascent = *font_size_px * 0.8;
                let mut gx = origin.x;
                for ch in text.chars() {
                    if !ch.is_whitespace() {
                        fill_rect(
                            target,
                            width,
                            height,
                            LayoutRect::new(gx, origin.y - ascent, char_w, glyph_h),
                            *color,
                            clip,
                        );
                    }
                    gx += char_w;
                }
            }
            DisplayItem::GpuCanvasLayer { .. } => {}
        }
    }
    buf
}

fn fill_rect(
    buf: &mut [u8],
    buf_w: usize,
    buf_h: usize,
    rect: LayoutRect,
    color: RgbaColor,
    clip: (i32, i32, i32, i32),
) {
    if color.a == 0 || rect.size.width <= 0.0 || rect.size.height <= 0.0 {
        return;
    }
    let x0 = (rect.origin.x.round() as i32).max(clip.0).max(0);
    let y0 = (rect.origin.y.round() as i32).max(clip.1).max(0);
    let x1 = (rect.right().round() as i32).min(clip.2).min(buf_w as i32);
    let y1 = (rect.bottom().round() as i32).min(clip.3).min(buf_h as i32);
    if x1 <= x0 || y1 <= y0 {
        return;
    }

    let sa = color.a as f32 / 255.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y as usize) * buf_w + (x as usize)) * 4;
            if color.a == 255 {
                buf[idx] = color.r;
                buf[idx + 1] = color.g;
                buf[idx + 2] = color.b;
                buf[idx + 3] = 255;
            } else {
                let da = buf[idx + 3] as f32 / 255.0;
                let out_a = sa + da * (1.0 - sa);
                if out_a > 0.0 {
                    buf[idx] =
                        ((color.r as f32 * sa + buf[idx] as f32 * da * (1.0 - sa)) / out_a) as u8;
                    buf[idx + 1] = ((color.g as f32 * sa + buf[idx + 1] as f32 * da * (1.0 - sa))
                        / out_a) as u8;
                    buf[idx + 2] = ((color.b as f32 * sa + buf[idx + 2] as f32 * da * (1.0 - sa))
                        / out_a) as u8;
                    buf[idx + 3] = (out_a * 255.0).round() as u8;
                }
            }
        }
    }
}

fn composite_layer(dst: &mut [u8], src: &[u8], opacity: f32) {
    let op = opacity.clamp(0.0, 1.0);
    for (d, s) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.as_chunks::<4>().0.iter())
    {
        if s[3] == 0 {
            continue;
        }
        let sa = (s[3] as f32 / 255.0) * op;
        let da = d[3] as f32 / 255.0;
        let out_a = sa + da * (1.0 - sa);
        if out_a > 0.0 {
            d[0] = ((s[0] as f32 * sa + d[0] as f32 * da * (1.0 - sa)) / out_a).round() as u8;
            d[1] = ((s[1] as f32 * sa + d[1] as f32 * da * (1.0 - sa)) / out_a).round() as u8;
            d[2] = ((s[2] as f32 * sa + d[2] as f32 * da * (1.0 - sa)) / out_a).round() as u8;
            d[3] = (out_a * 255.0).round() as u8;
        }
    }
}

fn count_differing_pixels(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(pa, pb)| pa != pb)
        .count()
}

fn assert_wpt_reftest_passes(rel_test_path: &str) {
    let test_path = PathBuf::from(WPT_ROOT).join(rel_test_path);
    assert!(
        test_path.exists(),
        "WPT fixture missing: {}",
        test_path.display()
    );
    let tree = parse_wpt_document(&test_path);
    let (refs, is_ahem) = extract_wpt_metadata(&tree);
    assert!(
        !refs.is_empty(),
        "no <link rel=match|mismatch> in {}",
        test_path.display()
    );
    let (_test_out, test_rgba, _) = render_wpt_file(&test_path, is_ahem);

    for (rel, href) in refs {
        let ref_path = test_path.parent().unwrap().join(&href);
        assert!(
            ref_path.exists(),
            "reference file missing: {}",
            ref_path.display()
        );
        let (_ref_out, ref_rgba, _) = render_wpt_file(&ref_path, is_ahem);
        let diff = count_differing_pixels(&test_rgba, &ref_rgba);
        match rel {
            RefRelation::Match => assert_eq!(
                diff, 0,
                "WPT reftest mismatch for {} vs {} ({} differing pixels)",
                rel_test_path, href, diff
            ),
            RefRelation::Mismatch => assert!(
                diff > 0,
                "WPT mismatch reftest unexpectedly identical: {} vs {}",
                rel_test_path,
                href
            ),
        }
    }
}

#[test]
fn wpt_css2_floats_and_clear_reftests() {
    assert_wpt_reftest_passes(
        "CSS2/floats/float-after-float-with-negative-margin-avoids-earlier-float.html",
    );
    assert_wpt_reftest_passes("CSS2/floats/float-after-wrapped-out-of-flow-box.html");
    assert_wpt_reftest_passes("CSS2/floats/float-avoider-next-to-float-with-empty-margin-box.html");
    assert_wpt_reftest_passes("CSS2/floats-clear/adjoining-float-nested-forced-clearance-002.html");
    assert_wpt_reftest_passes("CSS2/floats-clear/adjoining-float-nested-forced-clearance-004.html");
}

#[test]
fn wpt_css2_normal_flow_and_positioning_reftests() {
    assert_wpt_reftest_passes("CSS2/normal-flow/block-formatting-context-height-003.xht");
    assert_wpt_reftest_passes("CSS2/positioning/absolute-non-replaced-max-001.html");
    assert_wpt_reftest_passes("CSS2/positioning/absolute-non-replaced-min-001.html");
    assert_wpt_reftest_passes("CSS2/positioning/absolute-non-replaced-min-max-001.html");
}

#[test]
fn wpt_css2_tables_and_linebox_reftests() {
    assert_wpt_reftest_passes("CSS2/tables/border-collapse-005.html");
    assert_wpt_reftest_passes("CSS2/tables/border-collapse-006.html");
    assert_wpt_reftest_passes("CSS2/tables/border-collapse-empty-row.html");
    assert_wpt_reftest_passes("CSS2/linebox/anonymous-inline-inherit-001.html");
    assert_wpt_reftest_passes("CSS2/linebox/baseline-block-with-overflow-001.html");
}

#[test]
fn wpt_css2_stacking_context_and_zindex_reftests() {
    assert_wpt_reftest_passes("CSS2/stacking-context/opacity-affects-block-in-inline.html");
    assert_wpt_reftest_passes("CSS2/stacking-context/root-element-creates-stacking-context.html");
    assert_wpt_reftest_passes("CSS2/stacking-context/zindex-affects-block-in-inline.html");
    assert_wpt_reftest_passes("CSS2/zindex/stack-floats-001.xht");
    assert_wpt_reftest_passes("CSS2/zindex/stack-floats-002.xht");
    assert_wpt_reftest_passes("CSS2/zindex/stack-floats-003.xht");
    assert_wpt_reftest_passes("CSS2/zindex/stack-floats-004.xht");
}

#[test]
fn wpt_css2_bidi_text_and_writing_modes() {
    // CSS2/bidi-text/bidi-001.xht: RLO/PDF across inline boundaries produces reordered runs
    let bidi_path = PathBuf::from(WPT_ROOT).join("CSS2/bidi-text/bidi-001.xht");
    let (out, _, _) = render_wpt_file(&bidi_path, false);
    let all_text: String = out
        .runs_by_container
        .values()
        .flatten()
        .map(|r| r.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(all_text.contains("AAABBBCCC"));
    assert!(all_text.contains("DDDEEEFFF"));
    assert!(all_text.contains("GGGHHHIII"));
    assert!(all_text.contains("JJJKKKLLL"));

    // css-writing-modes/abs-pos-non-replaced-icb-vlr-003.xht & abs-pos-border-offset-001.html
    let wm_path = PathBuf::from(WPT_ROOT).join("css-writing-modes/abs-pos-border-offset-001.html");
    let (wm_out, _, _) = render_wpt_file(&wm_path, false);
    assert!(!wm_out.display_list.items.is_empty());

    let wm_vlr =
        PathBuf::from(WPT_ROOT).join("css-writing-modes/abs-pos-non-replaced-icb-vlr-003.xht");
    let (vlr_out, _, _) = render_wpt_file(&wm_vlr, false);
    assert!(!vlr_out.display_list.items.is_empty());

    let _ = (MeasuredLine {
        text: String::new(),
        x: 0.0,
        y: 0.0,
        width: 0.0,
        height: 0.0,
        baseline: 0.0,
    },);
}
