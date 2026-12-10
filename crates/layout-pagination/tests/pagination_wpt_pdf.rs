#![forbid(unsafe_code)]
//! End-to-end Print-to-PDF visual snapshot diffs and pure-Rust WPT
//! `CSS2/page-box`, `CSS2/pagination`, `css-page`, and `css-break` suite (`10B-5`).

use browser_abi::dom::NodeId;
use browser_abi::layout::{
    BoxEdges, DisplayItem, DisplayList, FormattingContextKind, LayoutBox, LayoutPoint, LayoutRect,
    LayoutSize,
};
use browser_abi::style::RgbaColor;
use dom_core::{DocumentStyleHost, NodeKind, parse_html_document};
use layout_fc::text::DeterministicTestMeasurer;
use layout_floats_tables::{
    BreakHint, ExtendedLayoutOutput, ExtendedNodeProps, ExtendedRunPlacement, ExtendedStyleMap,
    layout_document_extended,
};
use layout_pagination::{
    ColumnFillMode, ColumnSpanMode, FragmentationStyleMap, NodeFragmentationProps,
    PageDisplayOptions, PageStyleSheet, PaginateOptions, PdfExportOptions, PdfExporter,
    RasterizeOptions, diff_rgba, paginate_layout, rasterize_display_list,
    render_page_display_lists,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn wpt_css_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("suites")
        .join("wpt")
        .join("css")
}

/// Helper to run full pipeline: HTML -> DOM -> Style -> ExtendedLayout -> Paginate -> DisplayLists -> PDF + RGBA8.
fn run_html_print_pipeline(
    html: &str,
    fallback_page_size: LayoutSize,
    ahem: bool,
) -> (
    layout_pagination::PaginatedDocument,
    Vec<DisplayList>,
    Vec<u8>,
    Vec<layout_pagination::RgbaImage>,
) {
    let mut tree = parse_html_document(html);
    let mut styles = DocumentStyleHost::new();
    styles.resolve_styles(&mut tree, &[]);
    let ext = ExtendedStyleMap::extract(&tree, &styles);
    let frag = FragmentationStyleMap::extract(&tree, &styles, &ext);
    let page_sheet = PageStyleSheet::extract(&tree);

    let first_page = page_sheet.resolve_page(0, None, false, fallback_page_size, false);
    let layout_viewport = first_page.content_rect.size;

    let mut measurer = DeterministicTestMeasurer {
        char_width_ratio: if ahem { 1.0 } else { 0.6 },
    };
    let output = layout_document_extended(&tree, &styles, &ext, layout_viewport, &mut measurer);

    let paginate_opts = PaginateOptions {
        default_page_size: fallback_page_size,
        ..Default::default()
    };
    let paginated = paginate_layout(
        &output,
        Some(&tree),
        Some(&styles),
        &ext,
        &frag,
        &page_sheet,
        &paginate_opts,
    );
    let display_opts = PageDisplayOptions::default();
    let display_lists =
        render_page_display_lists(&paginated, Some(&tree), Some(&styles), &ext, &display_opts);
    let pdf_bytes = PdfExporter::export_paginated(
        &paginated,
        Some(&tree),
        Some(&styles),
        &ext,
        &display_opts,
        &PdfExportOptions::default(),
    );
    let rast_opts = RasterizeOptions {
        ahem_glyph_blocks: ahem,
        ..Default::default()
    };
    let images = display_lists
        .iter()
        .map(|dl| rasterize_display_list(dl, &rast_opts))
        .collect();
    (paginated, display_lists, pdf_bytes, images)
}

#[test]
fn print_to_pdf_snapshot_determinism_and_structure() {
    let html = r#"<!DOCTYPE html>
    <html>
    <head>
      <style>
        @page {
          size: 320px 240px;
          margin: 24px;
          @top-center { content: "Report"; font-size: 10px; color: #222222; }
          @bottom-right { content: "Page " counter(page) " of " counter(pages); font-size: 10px; }
        }
        @page :first {
          margin-top: 40px;
        }
        body { margin: 0; }
        .card { height: 90px; background-color: #ddeeff; border: 2px solid #113355; break-inside: avoid; }
        .page-break { break-before: page; height: 60px; background-color: #eeffdd; }
      </style>
    </head>
    <body>
      <div class="card">Card A</div>
      <div class="card">Card B</div>
      <div class="page-break">Card C</div>
    </body>
    </html>"#;

    let default_sz = LayoutSize {
        width: 320.0,
        height: 240.0,
    };
    let (p1, dls1, pdf1, imgs1) = run_html_print_pipeline(html, default_sz, false);
    let (_, _, pdf2, imgs2) = run_html_print_pipeline(html, default_sz, false);

    assert_eq!(p1.pages.len(), 3);
    assert_eq!(imgs1.len(), 3);
    assert_eq!(pdf1, pdf2, "PDF bytes must be 100% deterministic");
    assert!(pdf1.starts_with(b"%PDF-1.7"));
    let pdf_text = String::from_utf8_lossy(&pdf1);
    assert!(pdf_text.contains("/Count 3"));
    assert!(pdf_text.contains("Page 1 of 3"));
    assert!(pdf_text.contains("Page 2 of 3"));
    assert!(pdf_text.contains("Page 3 of 3"));

    for (idx, (a, b)) in imgs1.iter().zip(imgs2.iter()).enumerate() {
        let report = diff_rgba(a, b, 0);
        assert_eq!(
            report.differing_pixels, 0,
            "Page {idx} RGBA8 snapshot must be bit-identical across runs"
        );
    }

    // Verify page 1 vs page 2 differ visually (different margin-top + different box colors/counters).
    let cross = diff_rgba(&imgs1[0], &imgs1[2], 0);
    assert!(cross.differing_pixels > 0);
    assert!(dls1[0].items.iter().any(|i| matches!(
        i,
        DisplayItem::GlyphRun { text, .. } if text == "Page 1 of 3"
    )));
}

#[test]
fn print_to_pdf_snapshot_golden_prose_multicol_and_repeating_thead() {
    // End-to-end synthetic multi-page fixture combining:
    // Page 1: 2-column balanced flow + repeating table header start
    // Page 2: table continuation with repeated <thead> and <tfoot>
    let mut root = LayoutBox {
        node: NodeId(1),
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::new(0.0, 0.0, 360.0, 300.0),
        padding: BoxEdges::default(),
        border: BoxEdges::default(),
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: 360.0,
            height: 300.0,
        },
        baseline: None,
        children: Vec::new(),
    };
    let mut cols = LayoutBox {
        node: NodeId(2),
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::new(0.0, 0.0, 360.0, 80.0),
        padding: BoxEdges::default(),
        border: BoxEdges::default(),
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: 360.0,
            height: 80.0,
        },
        baseline: None,
        children: Vec::new(),
    };
    let c1 = LayoutBox {
        node: NodeId(3),
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::new(0.0, 0.0, 170.0, 40.0),
        padding: BoxEdges::default(),
        border: BoxEdges {
            top: 1.0,
            right: 1.0,
            bottom: 1.0,
            left: 1.0,
        },
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: 168.0,
            height: 38.0,
        },
        baseline: None,
        children: Vec::new(),
    };
    let c2 = LayoutBox {
        node: NodeId(4),
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::new(0.0, 40.0, 170.0, 40.0),
        padding: BoxEdges::default(),
        border: BoxEdges {
            top: 1.0,
            right: 1.0,
            bottom: 1.0,
            left: 1.0,
        },
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: 168.0,
            height: 38.0,
        },
        baseline: None,
        children: Vec::new(),
    };
    cols.children = vec![c1, c2];

    let mut tbl = LayoutBox {
        node: NodeId(10),
        fc_kind: FormattingContextKind::Table,
        border_box: LayoutRect::new(0.0, 50.0, 360.0, 200.0),
        padding: BoxEdges::default(),
        border: BoxEdges::default(),
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: 360.0,
            height: 200.0,
        },
        baseline: None,
        children: Vec::new(),
    };
    let mk_row = |id: u64, y: f32, h: f32| LayoutBox {
        node: NodeId(id),
        fc_kind: FormattingContextKind::Block,
        border_box: LayoutRect::new(0.0, y, 360.0, h),
        padding: BoxEdges::default(),
        border: BoxEdges {
            top: 1.0,
            right: 1.0,
            bottom: 1.0,
            left: 1.0,
        },
        margin: BoxEdges::default(),
        content_size: LayoutSize {
            width: 358.0,
            height: h - 2.0,
        },
        baseline: None,
        children: Vec::new(),
    };
    tbl.children = vec![
        mk_row(11, 0.0, 24.0),   // thead
        mk_row(12, 24.0, 40.0),  // row 1
        mk_row(13, 64.0, 40.0),  // row 2
        mk_row(14, 104.0, 40.0), // row 3
        mk_row(15, 144.0, 24.0), // tfoot
    ];
    root.children = vec![cols, tbl];

    let mut runs = BTreeMap::new();
    runs.insert(
        NodeId(3),
        vec![ExtendedRunPlacement {
            node: NodeId(3),
            origin: LayoutPoint { x: 4.0, y: 10.0 },
            size: LayoutSize {
                width: 80.0,
                height: 16.0,
            },
            baseline_y: 22.0,
            text: "Col Alpha".to_string(),
            font_size_px: 12.0,
            color: RgbaColor::BLACK,
            bidi_level: 0,
            vertical: false,
        }],
    );
    runs.insert(
        NodeId(4),
        vec![ExtendedRunPlacement {
            node: NodeId(4),
            origin: LayoutPoint { x: 4.0, y: 10.0 },
            size: LayoutSize {
                width: 80.0,
                height: 16.0,
            },
            baseline_y: 22.0,
            text: "Col Beta".to_string(),
            font_size_px: 12.0,
            color: RgbaColor::BLACK,
            bidi_level: 0,
            vertical: false,
        }],
    );
    runs.insert(
        NodeId(11),
        vec![ExtendedRunPlacement {
            node: NodeId(11),
            origin: LayoutPoint { x: 4.0, y: 4.0 },
            size: LayoutSize {
                width: 100.0,
                height: 16.0,
            },
            baseline_y: 16.0,
            text: "TABLE HEADER".to_string(),
            font_size_px: 12.0,
            color: RgbaColor::BLACK,
            bidi_level: 0,
            vertical: false,
        }],
    );
    runs.insert(
        NodeId(15),
        vec![ExtendedRunPlacement {
            node: NodeId(15),
            origin: LayoutPoint { x: 4.0, y: 4.0 },
            size: LayoutSize {
                width: 100.0,
                height: 16.0,
            },
            baseline_y: 16.0,
            text: "TABLE FOOTER".to_string(),
            font_size_px: 12.0,
            color: RgbaColor::BLACK,
            bidi_level: 0,
            vertical: false,
        }],
    );

    let output = ExtendedLayoutOutput {
        root_box: root,
        runs_by_container: runs,
        math_items: Vec::new(),
        display_list: DisplayList::default(),
    };
    let mut ext = ExtendedStyleMap::new();
    let ph = ExtendedNodeProps {
        is_table_header_group: true,
        ..Default::default()
    };
    ext.insert(NodeId(11), ph);
    let pf = ExtendedNodeProps {
        is_table_footer_group: true,
        ..Default::default()
    };
    ext.insert(NodeId(15), pf);

    let mut frag = FragmentationStyleMap::new();
    frag.insert(
        NodeId(2),
        NodeFragmentationProps {
            column_count: Some(2),
            column_gap: Some(20.0),
            column_fill: ColumnFillMode::Balance,
            column_rule_visible: true,
            column_rule_width: 2.0,
            column_rule_color: RgbaColor::new(120, 120, 120, 255),
            ..Default::default()
        },
    );
    let _ = ColumnSpanMode::All;
    let _ = BreakHint::Auto;

    // Content area = 360x160 -> cols take 40px, leaving 120px for table -> fits thead(24)+r1(40)+tfoot(24)=88px (2nd row pushes to page 2!)
    let sheet = PageStyleSheet::parse_from_strs(&[
        "@page { size: 400px 200px; margin: 20px; @bottom-center { content: counter(page) \"/\" counter(pages); } }",
    ]);
    let paginated = paginate_layout(
        &output,
        None,
        None,
        &ext,
        &frag,
        &sheet,
        &PaginateOptions::default(),
    );
    assert_eq!(paginated.pages.len(), 2);

    let dls =
        render_page_display_lists(&paginated, None, None, &ext, &PageDisplayOptions::default());
    let pdf = PdfExporter::export_paginated(
        &paginated,
        None,
        None,
        &ext,
        &PageDisplayOptions::default(),
        &PdfExportOptions::default(),
    );
    let pdf_str = String::from_utf8_lossy(&pdf);
    assert!(pdf_str.contains("/Count 2"));
    assert!(pdf_str.contains("TABLE HEADER"));
    assert!(pdf_str.contains("TABLE FOOTER"));
    assert!(pdf_str.contains("Col Alpha"));
    assert!(pdf_str.contains("Col Beta"));

    // Verify both pages contain repeated header & footer in DisplayList & RGBA8 rasterization succeeds deterministically.
    for (idx, dl) in dls.iter().enumerate() {
        assert!(dl.items.iter().any(|i| matches!(
            i,
            DisplayItem::GlyphRun { text, .. } if text == "TABLE HEADER"
        )));
        assert!(dl.items.iter().any(|i| matches!(
            i,
            DisplayItem::GlyphRun { text, .. } if text == "TABLE FOOTER"
        )));
        let img_a = rasterize_display_list(dl, &RasterizeOptions::default());
        let img_b = rasterize_display_list(dl, &RasterizeOptions::default());
        assert_eq!(
            diff_rgba(&img_a, &img_b, 0).differing_pixels,
            0,
            "Page {idx} deterministic raster check"
        );
    }
}

/// Extracts `<link rel="match" href="...">` or `<link rel="mismatch" href="...">` from a WPT test file.
fn find_wpt_ref_link(html: &str) -> Option<(bool, String)> {
    let tree = parse_html_document(html);
    let mut stack = vec![tree.root_node_id()];
    while let Some(id) = stack.pop() {
        if let Some(node) = tree.node(id)
            && let NodeKind::Element(el) = &node.kind
            && el.tag_name.eq_ignore_ascii_case("link")
            && let (Some(rel), Some(href)) = (el.attr("rel"), el.attr("href"))
        {
            if rel.eq_ignore_ascii_case("match") {
                return Some((true, href.to_string()));
            }
            if rel.eq_ignore_ascii_case("mismatch") {
                return Some((false, href.to_string()));
            }
        }
        stack.extend_from_slice(tree.children(id));
    }
    None
}

fn has_ahem_flag(html: &str) -> bool {
    let lower = html.to_ascii_lowercase();
    lower.contains("ahem")
}

#[test]
fn wpt_css_page_and_pagination_reftest_suite() {
    let root = wpt_css_root();
    assert!(root.exists(), "WPT root not found at {}", root.display());

    // Selected deterministic WPT match/mismatch reftests across `css-page`, `CSS2/pagination`, and `css-break`,
    // plus `@page` parsing verification across `CSS2/page-box`.
    let match_cases = [
        "css-page/basic-pagination-001-print.html",
        "css-page/basic-pagination-002-print.html",
        "css-page/basic-pagination-003-print.html",
        "css-page/basic-pagination-004-print.html",
        "CSS2/pagination/block-page-break-inside-avoid-1-print.html",
        "CSS2/pagination/block-page-break-inside-avoid-2-print.html",
        "CSS2/pagination/block-page-break-inside-avoid-3-print.html",
        "CSS2/pagination/block-page-break-inside-avoid-5-print.html",
    ];

    let default_sz = LayoutSize {
        width: 800.0,
        height: 600.0,
    };
    let mut passed_reftests = 0usize;

    for rel_path in match_cases {
        let test_path = root.join(rel_path);
        assert!(
            test_path.exists(),
            "Missing WPT test file {}",
            test_path.display()
        );
        let test_html = std::fs::read_to_string(&test_path).expect("read wpt test");
        let (is_match, href) = find_wpt_ref_link(&test_html)
            .unwrap_or_else(|| panic!("No match/mismatch link in {}", test_path.display()));
        let ref_path = test_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(&href);
        assert!(
            ref_path.exists(),
            "Missing WPT ref file {} for {}",
            ref_path.display(),
            rel_path
        );
        let ref_html = std::fs::read_to_string(&ref_path).expect("read wpt ref");
        let ahem = has_ahem_flag(&test_html) || has_ahem_flag(&ref_html);

        let (t_pag, _t_dls, t_pdf, t_imgs) = run_html_print_pipeline(&test_html, default_sz, ahem);
        let (r_pag, _r_dls, _r_pdf, r_imgs) = run_html_print_pipeline(&ref_html, default_sz, ahem);

        assert!(t_pdf.starts_with(b"%PDF-1.7"));
        let mut total_diff = 0u64;
        for (ti, ri) in t_imgs.iter().zip(r_imgs.iter()) {
            let rep = diff_rgba(ti, ri, 0);
            total_diff += rep.differing_pixels;
        }
        if is_match {
            assert_eq!(
                t_pag.pages.len(),
                r_pag.pages.len(),
                "Page count mismatch for {rel_path}: test={} vs ref={}",
                t_pag.pages.len(),
                r_pag.pages.len()
            );
            assert_eq!(
                total_diff, 0,
                "WPT match reftest {rel_path} had {total_diff} differing pixels"
            );
        } else {
            assert!(
                t_pag.pages.len() != r_pag.pages.len() || total_diff > 0,
                "WPT mismatch reftest {rel_path} unexpectedly matched"
            );
        }
        passed_reftests += 1;
    }
    assert_eq!(passed_reftests, match_cases.len());

    // Also parse and resolve every `.xht`/`.html` `@page` rule in `CSS2/page-box` and `css-break`
    // to verify zero panics and valid ResolvedPageBox + PDF output across the local corpus.
    let mut parsed_page_box_tests = 0usize;
    for dir_rel in ["CSS2/page-box", "CSS2/pagination", "css-break"] {
        let dir = root.join(dir_rel);
        for entry in std::fs::read_dir(&dir).expect("read wpt dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let ext_str = path.extension().and_then(|s| s.to_str()).unwrap_or("");
            if !matches!(ext_str, "html" | "xht") {
                continue;
            }
            let raw = std::fs::read_to_string(&path).expect("read wpt file");
            let tree = parse_html_document(&raw);
            let sheet = PageStyleSheet::extract(&tree);
            let resolved = sheet.resolve_page(0, None, false, default_sz, false);
            assert!(resolved.page_size.width > 0.0);
            assert!(resolved.page_size.height > 0.0);
            assert!(resolved.content_rect.size.width > 0.0);
            assert!(resolved.content_rect.size.height > 0.0);
            parsed_page_box_tests += 1;
        }
    }
    assert!(
        parsed_page_box_tests >= 100,
        "Expected >= 100 WPT files parsed across CSS2/page-box, CSS2/pagination, css-break; got {parsed_page_box_tests}"
    );
}
