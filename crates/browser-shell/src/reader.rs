//! Clean-room Reader Mode extractor: article candidate scoring, boilerplate
//! (`<nav>`, `<aside>`, `<script>`, `<style>`, `<footer>`, ads) stripping,
//! and Reader theme HTML/CSS rendering.

use browser_abi::dom::NodeId;
use dom_core::{DocumentTree, ElementData, NodeKind};
use serde::{Deserialize, Serialize};

/// Visual theme for Reader Mode rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReaderTheme {
    #[default]
    Light,
    Sepia,
    Dark,
}

/// Extracted semantic block in Reader Mode output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReaderBlock {
    Heading { level: u8, text: String },
    Paragraph(String),
    Blockquote(String),
    Code(String),
    ListItem(String),
}

/// Extracted article representation produced by `ReaderModeExtractor`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReaderArticle {
    pub title: String,
    pub byline: Option<String>,
    pub excerpt: String,
    pub blocks: Vec<ReaderBlock>,
    pub word_count: usize,
    pub estimated_minutes: usize,
}

/// Clean-room HTML article extractor over `dom_core::DocumentTree`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReaderModeExtractor;

impl ReaderModeExtractor {
    pub fn extract(tree: &DocumentTree) -> Option<ReaderArticle> {
        let doc_title = find_document_title(tree);
        let byline = find_byline(tree);
        let best_root = find_best_article_root(tree)?;

        let mut blocks = Vec::new();
        collect_reader_blocks(tree, best_root, &mut blocks);
        if blocks.is_empty() {
            return None;
        }

        let title = doc_title
            .or_else(|| {
                blocks.iter().find_map(|b| match b {
                    ReaderBlock::Heading { level: 1, text } => Some(text.clone()),
                    _ => None,
                })
            })
            .unwrap_or_else(|| "Article".to_string());

        let excerpt = blocks
            .iter()
            .find_map(|b| match b {
                ReaderBlock::Paragraph(p) if p.len() >= 20 => Some(p.clone()),
                _ => None,
            })
            .unwrap_or_default();

        let word_count: usize = blocks
            .iter()
            .map(|b| match b {
                ReaderBlock::Heading { text, .. }
                | ReaderBlock::Paragraph(text)
                | ReaderBlock::Blockquote(text)
                | ReaderBlock::Code(text)
                | ReaderBlock::ListItem(text) => text.split_whitespace().count(),
            })
            .sum();
        let estimated_minutes = (word_count / 200).max(1);

        Some(ReaderArticle {
            title,
            byline,
            excerpt,
            blocks,
            word_count,
            estimated_minutes,
        })
    }

    /// Renders `article` into a clean, self-contained HTML5 + CSS document for the selected theme.
    pub fn render_reader_html(article: &ReaderArticle, theme: ReaderTheme) -> String {
        let (bg, fg, muted, border) = match theme {
            ReaderTheme::Light => ("#ffffff", "#1d2129", "#5b6472", "#d8dee9"),
            ReaderTheme::Sepia => ("#f7f1e3", "#3b2f24", "#705d49", "#dfd4be"),
            ReaderTheme::Dark => ("#16191f", "#e5e9f0", "#9aa5b5", "#2e3440"),
        };

        let mut body = String::new();
        body.push_str(&format!("<h1>{}</h1>\n", escape_html(&article.title)));
        if let Some(byline) = &article.byline {
            body.push_str(&format!(
                "<p class=\"byline\">{}</p>\n",
                escape_html(byline)
            ));
        }
        for block in &article.blocks {
            match block {
                ReaderBlock::Heading { level, text } => {
                    let lvl = (*level).clamp(2, 6);
                    body.push_str(&format!("<h{lvl}>{}</h{lvl}>\n", escape_html(text)));
                }
                ReaderBlock::Paragraph(t) => {
                    body.push_str(&format!("<p>{}</p>\n", escape_html(t)));
                }
                ReaderBlock::Blockquote(t) => {
                    body.push_str(&format!("<blockquote>{}</blockquote>\n", escape_html(t)));
                }
                ReaderBlock::Code(t) => {
                    body.push_str(&format!("<pre><code>{}</code></pre>\n", escape_html(t)));
                }
                ReaderBlock::ListItem(t) => {
                    body.push_str(&format!("<li>{}</li>\n", escape_html(t)));
                }
            }
        }

        format!(
            r#"<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ background: {bg}; color: {fg}; max-width: 680px; margin: 32px auto; padding: 0 20px; font-family: Georgia, serif; font-size: 18px; line-height: 1.6; }}
    .byline {{ color: {muted}; font-size: 14px; margin-bottom: 24px; }}
    blockquote {{ border-left: 3px solid {border}; padding-left: 16px; color: {muted}; }}
    pre {{ background: {border}; padding: 12px; overflow-x: auto; font-size: 14px; }}
  </style>
</head>
<body>
  <main>
{body}
  </main>
</body>
</html>"#,
            title = escape_html(&article.title)
        )
    }
}

fn is_boilerplate_element(el: &ElementData) -> bool {
    let tag = el.tag_name.to_ascii_lowercase();
    if matches!(
        tag.as_str(),
        "script" | "style" | "noscript" | "nav" | "aside" | "footer" | "header" | "form" | "dialog"
    ) {
        return true;
    }
    if el.attr("hidden").is_some()
        || el
            .attr("aria-hidden")
            .is_some_and(|v| v.eq_ignore_ascii_case("true"))
    {
        return true;
    }
    if let Some(role) = el.attr("role")
        && matches!(
            role.to_ascii_lowercase().as_str(),
            "navigation" | "banner" | "complementary" | "contentinfo" | "search"
        )
    {
        return true;
    }
    let id_and_class =
        format!("{} {}", el.id().unwrap_or(""), el.classes().join(" ")).to_ascii_lowercase();
    [
        "sidebar", "navbar", "nav-", "footer", "cookie", "advert", "promo", "comment",
    ]
    .iter()
    .any(|kw| id_and_class.contains(kw))
}

fn find_best_article_root(tree: &DocumentTree) -> Option<NodeId> {
    let mut best: Option<(f64, NodeId)> = None;
    let mut stack = vec![tree.root_node_id()];

    while let Some(nid) = stack.pop() {
        let Some(node) = tree.node(nid) else {
            continue;
        };
        if let NodeKind::Element(el) = &node.kind {
            if is_boilerplate_element(el) {
                continue;
            }
            let tag = el.tag_name.to_ascii_lowercase();
            if matches!(
                tag.as_str(),
                "article" | "main" | "section" | "div" | "body"
            ) {
                let score = score_candidate(tree, nid, &tag);
                if score > 0.0 && best.is_none_or(|(b_score, _)| score > b_score) {
                    best = Some((score, nid));
                }
            }
        }
        for &cid in tree.children(nid).iter().rev() {
            stack.push(cid);
        }
    }

    best.map(|(_, nid)| nid)
}

fn score_candidate(tree: &DocumentTree, root: NodeId, tag: &str) -> f64 {
    let mut total_chars = 0usize;
    let mut link_chars = 0usize;
    let mut paragraph_count = 0usize;

    fn walk(
        tree: &DocumentTree,
        nid: NodeId,
        in_link: bool,
        total_chars: &mut usize,
        link_chars: &mut usize,
        paragraph_count: &mut usize,
    ) {
        let Some(node) = tree.node(nid) else {
            return;
        };
        match &node.kind {
            NodeKind::Element(el) => {
                if is_boilerplate_element(el) {
                    return;
                }
                let tag = el.tag_name.to_ascii_lowercase();
                if tag == "p" {
                    *paragraph_count += 1;
                }
                let next_in_link = in_link || tag == "a";
                for &cid in tree.children(nid) {
                    walk(
                        tree,
                        cid,
                        next_in_link,
                        total_chars,
                        link_chars,
                        paragraph_count,
                    );
                }
            }
            NodeKind::Text(t) => {
                let len = t.split_whitespace().map(|w| w.len() + 1).sum::<usize>();
                *total_chars += len;
                if in_link {
                    *link_chars += len;
                }
            }
            NodeKind::Document => {
                for &cid in tree.children(nid) {
                    walk(tree, cid, in_link, total_chars, link_chars, paragraph_count);
                }
            }
            _ => {}
        }
    }

    walk(
        tree,
        root,
        false,
        &mut total_chars,
        &mut link_chars,
        &mut paragraph_count,
    );
    if total_chars < 25 {
        return 0.0;
    }

    let tag_bonus = match tag {
        "article" => 40.0,
        "main" => 30.0,
        "section" => 10.0,
        "div" => 5.0,
        _ => 0.0,
    };
    let link_density = link_chars as f64 / total_chars.max(1) as f64;
    let base = (total_chars as f64).sqrt() * 4.0 + (paragraph_count as f64) * 12.0 + tag_bonus;
    base * (1.0 - link_density * 0.8).max(0.1)
}

fn collect_reader_blocks(tree: &DocumentTree, nid: NodeId, out: &mut Vec<ReaderBlock>) {
    let Some(node) = tree.node(nid) else {
        return;
    };
    if let NodeKind::Element(el) = &node.kind {
        if is_boilerplate_element(el) {
            return;
        }
        let tag = el.tag_name.to_ascii_lowercase();
        match tag.as_str() {
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                let txt = collect_plain_text(tree, nid);
                if !txt.is_empty() {
                    let level = tag[1..].parse::<u8>().unwrap_or(2);
                    out.push(ReaderBlock::Heading { level, text: txt });
                }
                return;
            }
            "p" => {
                let txt = collect_plain_text(tree, nid);
                if !txt.is_empty() {
                    out.push(ReaderBlock::Paragraph(txt));
                }
                return;
            }
            "blockquote" => {
                let txt = collect_plain_text(tree, nid);
                if !txt.is_empty() {
                    out.push(ReaderBlock::Blockquote(txt));
                }
                return;
            }
            "pre" => {
                let txt = collect_plain_text(tree, nid);
                if !txt.is_empty() {
                    out.push(ReaderBlock::Code(txt));
                }
                return;
            }
            "li" => {
                let txt = collect_plain_text(tree, nid);
                if !txt.is_empty() {
                    out.push(ReaderBlock::ListItem(txt));
                }
                return;
            }
            _ => {}
        }
    }
    for &cid in tree.children(nid) {
        collect_reader_blocks(tree, cid, out);
    }
}

fn collect_plain_text(tree: &DocumentTree, nid: NodeId) -> String {
    let mut buf = String::new();
    fn walk(tree: &DocumentTree, id: NodeId, out: &mut String) {
        let Some(node) = tree.node(id) else {
            return;
        };
        match &node.kind {
            NodeKind::Text(t) => {
                let trimmed = t.split_whitespace().collect::<Vec<_>>().join(" ");
                if !trimmed.is_empty() {
                    if !out.is_empty() {
                        out.push(' ');
                    }
                    out.push_str(&trimmed);
                }
            }
            NodeKind::Element(el)
                if !matches!(
                    el.tag_name.to_ascii_lowercase().as_str(),
                    "script" | "style"
                ) =>
            {
                for &cid in tree.children(id) {
                    walk(tree, cid, out);
                }
            }
            _ => {}
        }
    }
    walk(tree, nid, &mut buf);
    buf
}

fn find_document_title(tree: &DocumentTree) -> Option<String> {
    let mut stack = vec![tree.root_node_id()];
    while let Some(nid) = stack.pop() {
        if let Some(el) = tree.node(nid).and_then(|n| n.as_element_data())
            && el.tag_name.eq_ignore_ascii_case("title")
        {
            let t = collect_plain_text(tree, nid);
            if !t.is_empty() {
                return Some(t);
            }
        }
        for &cid in tree.children(nid).iter().rev() {
            stack.push(cid);
        }
    }
    None
}

fn find_byline(tree: &DocumentTree) -> Option<String> {
    let mut stack = vec![tree.root_node_id()];
    while let Some(nid) = stack.pop() {
        if let Some(el) = tree.node(nid).and_then(|n| n.as_element_data()) {
            if el.tag_name.eq_ignore_ascii_case("meta")
                && el
                    .attr("name")
                    .is_some_and(|n| n.eq_ignore_ascii_case("author"))
                && let Some(content) = el.attr("content").map(str::trim).filter(|s| !s.is_empty())
            {
                return Some(content.to_string());
            }
            if (el.classes().iter().any(|c| c == "byline") || el.attr("rel") == Some("author"))
                && !is_boilerplate_element(el)
            {
                let txt = collect_plain_text(tree, nid);
                if !txt.is_empty() {
                    return Some(txt);
                }
            }
        }
        for &cid in tree.children(nid).iter().rev() {
            stack.push(cid);
        }
    }
    None
}

fn escape_html(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::*;
    use dom_core::parse_html_document;

    #[test]
    fn extracts_main_article_strips_nav_aside_script_and_renders_theme() {
        let html = r#"<!DOCTYPE html>
<html>
<head>
  <title>Clean-Room Architecture</title>
  <meta name="author" content="Timothy Holborn" />
</head>
<body>
  <header><nav><a href="/">Home</a> <a href="/docs">Docs</a> <a href="/about">About</a></nav></header>
  <aside class="sidebar"><p>Subscribe to ads and promotional noise.</p></aside>
  <article>
    <h1>Clean-Room Browser Engine</h1>
    <p>First real article paragraph explaining the zero-unsafe architecture and memory boundaries.</p>
    <p>Second detailed paragraph explaining how layout and GPU rendering compose cleanly.</p>
    <blockquote>Simplicity and determinism are primary engineering values.</blockquote>
    <script>console.log("should be stripped");</script>
  </article>
  <footer>Copyright Notice</footer>
</body>
</html>"#;

        let tree = parse_html_document(html);
        let article = ReaderModeExtractor::extract(&tree).expect("article extracted");
        assert_eq!(article.title, "Clean-Room Architecture");
        assert_eq!(article.byline.as_deref(), Some("Timothy Holborn"));
        assert!(article.blocks.iter().any(|b| matches!(
            b,
            ReaderBlock::Paragraph(p) if p.contains("First real article paragraph")
        )));
        assert!(
            !article
                .blocks
                .iter()
                .any(|b| format!("{b:?}").contains("promotional noise"))
        );
        assert!(
            !article
                .blocks
                .iter()
                .any(|b| format!("{b:?}").contains("console.log"))
        );
        assert!(
            !article
                .blocks
                .iter()
                .any(|b| format!("{b:?}").contains("Copyright Notice"))
        );

        let rendered = ReaderModeExtractor::render_reader_html(&article, ReaderTheme::Sepia);
        assert!(rendered.contains("#f7f1e3"));
        assert!(rendered.contains("Timothy Holborn"));
        assert!(rendered.contains("First real article paragraph"));
    }
}
