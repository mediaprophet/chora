#![forbid(unsafe_code)]

use browser_abi::layout::{DisplayItem, LayoutSize};
use css_cascade::media_supports::MediaEnvironment;
use css_layout_bridge::{
    SnapshotBoxNode, layout_and_paint_document, to_snapshot_json, to_snapshot_tree,
};
use dom_core::{DocumentStyleHost, parse_html_document};
use layout_fc::text::DeterministicTestMeasurer;

fn assert_approx(actual: f32, expected: f32, label: &str) {
    assert!(
        (actual - expected).abs() <= 0.01,
        "{label}: expected {expected} +/- 0.01, got {actual}"
    );
}

fn find_first_tag<'a>(node: &'a SnapshotBoxNode, tag: &str) -> Option<&'a SnapshotBoxNode> {
    if node.tag.eq_ignore_ascii_case(tag) {
        return Some(node);
    }
    for ch in &node.children {
        if let Some(found) = find_first_tag(ch, tag) {
            return Some(found);
        }
    }
    None
}

fn find_all_tag<'a>(node: &'a SnapshotBoxNode, tag: &str, out: &mut Vec<&'a SnapshotBoxNode>) {
    if node.tag.eq_ignore_ascii_case(tag) {
        out.push(node);
    }
    for ch in &node.children {
        find_all_tag(ch, tag, out);
    }
}

fn render_html(
    html: &str,
    width: f32,
    height: f32,
) -> (
    css_layout_bridge::LayoutFrameOutput,
    SnapshotBoxNode,
    String,
) {
    let mut doc = parse_html_document(html);
    let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
    styles.resolve_styles(&mut doc, &[]);
    let mut measurer = DeterministicTestMeasurer::new();
    let frame =
        layout_and_paint_document(&doc, &styles, LayoutSize { width, height }, &mut measurer);
    let snap = to_snapshot_tree(&frame.root_box, &doc);
    let json = to_snapshot_json(&frame.root_box, &doc);
    (frame, snap, json)
}

#[test]
fn snapshot_1_static_prose_document() {
    let html = r#"<!doctype html>
    <html>
      <head><style>
        body { margin: 0; font-size: 16px; line-height: 20px; }
        h1 { font-size: 32px; line-height: 40px; margin: 0 0 16px 0; }
        p { margin: 12px 0; }
      </style></head>
      <body>
        <h1>Clean-Room Browser</h1>
        <p>First paragraph of deterministic prose layout.</p>
        <p>Second paragraph below collapsed margin.</p>
      </body>
    </html>"#;

    let (frame, snap, json) = render_html(html, 800.0, 600.0);
    assert!(json.contains("\"tag\": \"h1\""));
    assert!(json.contains("\"fc_kind\": \"Block\""));

    let h1 = find_first_tag(&snap, "h1").expect("h1");
    assert_approx(h1.x, 0.0, "h1.x");
    assert_approx(h1.y, 0.0, "h1.y");
    assert_approx(h1.w, 800.0, "h1.w");
    assert_approx(h1.h, 40.0, "h1.h");

    let mut paras = Vec::new();
    find_all_tag(&snap, "p", &mut paras);
    assert_eq!(paras.len(), 2);
    // Margin collapse: h1 margin-bottom 16 collapses with p1 margin-top 12 -> 16 -> p1.y = 40 + 16 = 56
    assert_approx(paras[0].y, 56.0, "p1.y");
    // p1 height 20, margin-bottom 12 collapses with p2 margin-top 12 -> 12 -> p2.y = 56 + 20 + 12 = 88
    assert_approx(paras[1].y, 88.0, "p2.y");

    let glyph_count = frame
        .display_list
        .items
        .iter()
        .filter(|i| matches!(i, DisplayItem::GlyphRun { .. }))
        .count();
    assert!(
        glyph_count >= 3,
        "expected at least 3 glyph runs, got {glyph_count}"
    );
}

#[test]
fn snapshot_2_flex_and_grid_layout() {
    let html = r#"<!doctype html>
    <html>
      <head><style>
        body { margin: 0; }
        nav { display: flex; justify-content: space-between; height: 48px; background-color: #223344; }
        .brand { width: 120px; height: 48px; }
        .links { flex-grow: 1; height: 48px; }
        main { display: grid; grid-template-columns: 200px 1fr; column-gap: 20px; }
        aside { height: 200px; }
        section { height: 240px; }
      </style></head>
      <body>
        <nav>
          <div class="brand">Brand</div>
          <div class="links">Home</div>
        </nav>
        <main>
          <aside>Sidebar</aside>
          <section>Content</section>
        </main>
      </body>
    </html>"#;

    let (frame, snap, _json) = render_html(html, 820.0, 600.0);
    let nav = find_first_tag(&snap, "nav").expect("nav");
    assert_eq!(nav.fc_kind, "Flex");
    assert_approx(nav.w, 820.0, "nav.w");
    assert_approx(nav.h, 48.0, "nav.h");
    assert_approx(nav.children[0].w, 120.0, "brand.w");
    assert_approx(nav.children[1].w, 700.0, "links.w");

    let main_box = find_first_tag(&snap, "main").expect("main");
    assert_eq!(main_box.fc_kind, "Grid");
    assert_approx(main_box.y, 48.0, "main.y");
    let aside = find_first_tag(&snap, "aside").expect("aside");
    let section = find_first_tag(&snap, "section").expect("section");
    assert_approx(aside.w, 200.0, "aside.w");
    assert_approx(section.x, 220.0, "section.x");
    assert_approx(section.w, 600.0, "section.w");

    assert!(
        frame
            .display_list
            .items
            .iter()
            .any(|i| matches!(i, DisplayItem::SolidRect { .. }))
    );
}

#[test]
fn snapshot_3_float_sidebar_and_ifc_wrap() {
    let html = r#"<!doctype html>
    <html>
      <head><style>
        body { margin: 0; font-size: 10px; line-height: 15px; }
        .wrap { width: 300px; overflow: hidden; }
        .float-box { float: left; width: 100px; height: 30px; background-color: #cccccc; }
        p { margin: 0; }
      </style></head>
      <body>
        <div class="wrap">
          <div class="float-box">Float</div>
          <p>Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron.</p>
        </div>
      </body>
    </html>"#;

    let (frame, snap, _json) = render_html(html, 600.0, 400.0);
    let wrap = snap
        .children
        .iter()
        .find(|c| c.tag == "body")
        .and_then(|b| b.children.first())
        .expect("wrap");
    assert_approx(wrap.w, 300.0, "wrap.w");
    let float_box = &wrap.children[0];
    assert_approx(float_box.x, 0.0, "float.x");
    assert_approx(float_box.w, 100.0, "float.w");
    assert_approx(float_box.h, 30.0, "float.h");

    // Verify first glyph runs inside the paragraph wrap start at x=100 beside float, then return to x=0 below y=30
    let runs: Vec<(f32, f32)> = frame
        .display_list
        .items
        .iter()
        .filter_map(|item| match item {
            DisplayItem::GlyphRun { origin, text, .. } if text != "Float" => {
                Some((origin.x, origin.y))
            }
            _ => None,
        })
        .collect();
    assert!(
        runs.len() >= 3,
        "expected wrapped prose lines, got {runs:?}"
    );
    assert_approx(runs[0].0, 100.0, "line1.x");
    assert_approx(runs[1].0, 100.0, "line2.x");
    assert_approx(runs[2].0, 0.0, "line3.x");
}

#[test]
fn snapshot_4_wikipedia_like_article_infobox_and_sections() {
    let html = r#"<!doctype html>
    <html>
      <head><style>
        body { margin: 0; font-size: 14px; line-height: 20px; }
        header { display: flex; justify-content: space-between; padding: 10px; background-color: #f8f9fa; border-bottom: 1px solid #a2a9b1; }
        .wiki-body { padding: 16px; }
        table.infobox { float: right; width: 260px; margin: 0 0 12px 16px; border: 1px solid #a2a9b1; background-color: #f8f9fa; }
        th, td { padding: 4px 8px; }
        h1 { font-size: 28px; line-height: 36px; margin: 0 0 12px 0; }
        h2 { font-size: 20px; line-height: 28px; margin: 16px 0 8px 0; }
        p { margin: 0 0 10px 0; }
        footer { clear: both; padding: 12px 16px; background-color: #eaecf0; }
      </style></head>
      <body>
        <header>
          <div>Encyclopedia</div>
          <div>Search</div>
        </header>
        <div class="wiki-body">
          <table class="infobox">
            <tr><th>Category</th><td>Clean-Room Engine</td></tr>
            <tr><th>License</th><td>CC-BY-NC-ND-4.0</td></tr>
            <tr><th>Layout</th><td>BFC + IFC + Taffy</td></tr>
          </table>
          <h1>Clean-room Web Engine</h1>
          <p>A clean-room browser engine separates specification study from implementation and avoids copyleft dependencies across style and layout.</p>
          <h2>Architecture</h2>
          <p>Oilpan DOM nodes feed CSS Cascade Level 5 into root Block and Inline Formatting Contexts with Taffy Flexbox and Grid sub-solvers.</p>
          <footer>End of article</footer>
        </div>
      </body>
    </html>"#;

    let (frame, snap, json) = render_html(html, 960.0, 800.0);
    // Repeat layout to verify 100% deterministic JSON output
    let (_frame2, _snap2, json2) = render_html(html, 960.0, 800.0);
    assert_eq!(json, json2, "snapshot JSON must be 100% deterministic");

    let header = find_first_tag(&snap, "header").expect("header");
    assert_eq!(header.fc_kind, "Flex");
    assert_approx(header.w, 960.0, "header.w");

    let table = find_first_tag(&snap, "table").expect("infobox table");
    assert_eq!(table.fc_kind, "Table");
    // content width 260px + 1px left/right border = 262px border-box
    assert_approx(table.w, 262.0, "infobox.w");
    // Float right inside .wiki-body (width 960 - 32 padding = 928) -> x = 16 + (928 - 262) = 682
    assert_approx(table.x, 682.0, "infobox.x");

    let footer = find_first_tag(&snap, "footer").expect("footer");
    assert!(
        footer.y >= table.y + table.h - 0.01,
        "clear:both footer y={} must be below infobox bottom {}",
        footer.y,
        table.y + table.h
    );

    assert!(
        frame
            .display_list
            .items
            .iter()
            .any(|i| matches!(i, DisplayItem::Border { .. }))
    );
}
