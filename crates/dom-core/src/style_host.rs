//! CSS Cascade host (`DocumentStyleHost`) owning UA stylesheet, `<style>` collection,
//! `DocumentStyleCache`, `MediaEnvironment`, and `DomMutation`-driven style invalidation.

use std::collections::BTreeSet;

use browser_abi::dom::{DomMutation, DomMutationSink, NodeId};
use browser_abi::style::{ComputedStyle, StyleResolver};
use css_cascade::Origin;
use css_cascade::animations::ActiveOverrideSet;
use css_cascade::computed::{DocumentStyleCache, ResolvedStyle};
use css_cascade::media_supports::{MediaEnvironment, NoContainerContext};
use css_cascade::stylesheet::{CollectedStylesheet, DataUrlImportResolver};

use crate::tree::{DocumentTree, NodeKind};

/// Clean-room HTML5 User-Agent baseline stylesheet derived from W3C HTML §15 Rendering.
pub const HTML5_UA_CSS: &str = r#"
html, body, div, p, section, article, aside, header, footer, main, nav,
figure, figcaption, blockquote, pre, ul, ol, li, dl, dt, dd,
h1, h2, h3, h4, h5, h6, form, fieldset, address, details, summary {
    display: block;
}
head, style, script, title, meta, link, template, [hidden] {
    display: none;
}
span, a, em, strong, b, i, u, s, code, small, sub, sup, abbr, cite, q, label, time, mark {
    display: inline;
}
table { display: table; }
tr { display: table-row; }
td, th { display: table-cell; }
li { display: list-item; }
body { margin: 8px; }
h1 { font-size: 2em; font-weight: bold; margin-top: 0.67em; margin-bottom: 0.67em; }
h2 { font-size: 1.5em; font-weight: bold; margin-top: 0.83em; margin-bottom: 0.83em; }
h3 { font-size: 1.17em; font-weight: bold; margin-top: 1em; margin-bottom: 1em; }
h4 { font-weight: bold; margin-top: 1.33em; margin-bottom: 1.33em; }
h5 { font-size: 0.83em; font-weight: bold; margin-top: 1.67em; margin-bottom: 1.67em; }
h6 { font-size: 0.67em; font-weight: bold; margin-top: 2.33em; margin-bottom: 2.33em; }
p, ul, ol, blockquote, pre { margin-top: 1em; margin-bottom: 1em; }
strong, b, th { font-weight: bold; }
em, i, cite { font-style: italic; }
pre { font-family: monospace; white-space: pre; }
code { font-family: monospace; }
a:link { color: #0000ee; }
"#;

/// Document-level CSS cascade host integrating `DocumentTree` with `css_cascade::DocumentStyleCache`.
#[derive(Clone, Debug)]
pub struct DocumentStyleHost {
    cache: DocumentStyleCache,
    ua_stylesheet: CollectedStylesheet,
    media: MediaEnvironment,
    overrides: ActiveOverrideSet,
    cached_author_css: Vec<String>,
    cached_author_sheet: CollectedStylesheet,
    dirty_nodes: BTreeSet<NodeId>,
    needs_full_restyle: bool,
    restyle_generation: u64,
}

impl Default for DocumentStyleHost {
    fn default() -> Self {
        Self::new()
    }
}

impl DocumentStyleHost {
    pub fn new() -> Self {
        Self::with_media(MediaEnvironment::default())
    }

    pub fn with_media(media: MediaEnvironment) -> Self {
        let mut resolver = DataUrlImportResolver;
        let ua_stylesheet = CollectedStylesheet::collect_from_str(
            HTML5_UA_CSS,
            Origin::UserAgent,
            &media,
            &mut resolver,
        );
        let cached_author_sheet = CollectedStylesheet::new(Origin::Author);
        Self {
            cache: DocumentStyleCache::new(),
            ua_stylesheet,
            media,
            overrides: ActiveOverrideSet::new(),
            cached_author_css: Vec::new(),
            cached_author_sheet,
            dirty_nodes: BTreeSet::new(),
            needs_full_restyle: true,
            restyle_generation: 0,
        }
    }

    pub fn set_media(&mut self, media: MediaEnvironment) {
        if self.media != media {
            self.media = media;
            let mut resolver = DataUrlImportResolver;
            self.ua_stylesheet = CollectedStylesheet::collect_from_str(
                HTML5_UA_CSS,
                Origin::UserAgent,
                &self.media,
                &mut resolver,
            );
            // Re-parse `<style>` rules under updated `@media` environment on next resolve.
            self.cached_author_css.clear();
            self.needs_full_restyle = true;
        }
    }

    #[inline]
    pub fn media(&self) -> &MediaEnvironment {
        &self.media
    }

    #[inline]
    pub fn active_overrides(&self) -> &ActiveOverrideSet {
        &self.overrides
    }

    #[inline]
    pub fn active_overrides_mut(&mut self) -> &mut ActiveOverrideSet {
        self.needs_full_restyle = true;
        &mut self.overrides
    }

    #[inline]
    pub fn dirty_nodes(&self) -> &BTreeSet<NodeId> {
        &self.dirty_nodes
    }

    #[inline]
    pub fn restyle_generation(&self) -> u64 {
        self.restyle_generation
    }

    pub fn invalidate_node(&mut self, node: NodeId) {
        self.dirty_nodes.insert(node);
    }

    /// Records DOM mutations into the dirty-node set for incremental restyle tracking.
    pub fn record_mutations(&mut self, tree: &DocumentTree, mutations: &[DomMutation]) {
        for m in mutations {
            match m {
                DomMutation::ChildListAdded { parent, node, .. } => {
                    self.mark_subtree_dirty(tree, *node);
                    self.dirty_nodes.insert(*parent);
                    if self.is_style_element(tree, *node) || self.is_style_element(tree, *parent) {
                        self.needs_full_restyle = true;
                    }
                }
                DomMutation::ChildListRemoved { parent, node, .. } => {
                    self.dirty_nodes.insert(*parent);
                    self.dirty_nodes.insert(*node);
                    self.cache.styles.remove(node);
                    if self.is_style_element(tree, *node) || self.is_style_element(tree, *parent) {
                        self.needs_full_restyle = true;
                    }
                }
                DomMutation::AttributeChanged { element, .. } => {
                    self.mark_subtree_dirty(tree, *element);
                }
                DomMutation::CharacterDataChanged { node, .. } => {
                    if let Some(parent) = tree.parent(*node) {
                        self.dirty_nodes.insert(parent);
                        if self.is_style_element(tree, parent) {
                            self.needs_full_restyle = true;
                        }
                    }
                }
                DomMutation::StateChanged { element, .. } => {
                    self.mark_subtree_dirty(tree, *element);
                }
            }
        }
    }

    fn mark_subtree_dirty(&mut self, tree: &DocumentTree, root: NodeId) {
        let mut stack = vec![root];
        while let Some(nid) = stack.pop() {
            if self.dirty_nodes.insert(nid) {
                for &cid in tree.children(nid) {
                    stack.push(cid);
                }
            }
        }
    }

    fn is_style_element(&self, tree: &DocumentTree, id: NodeId) -> bool {
        tree.node(id)
            .and_then(|n| match &n.kind {
                NodeKind::Element(d) => Some(d.tag_name.eq_ignore_ascii_case("style")),
                _ => None,
            })
            .unwrap_or(false)
    }

    /// Resolves computed styles for `tree` combining UA rules, in-document `<style>` elements,
    /// and any caller-supplied `extra_author_sheets`.
    pub fn resolve_styles(
        &mut self,
        tree: &mut DocumentTree,
        extra_author_sheets: &[&CollectedStylesheet],
    ) {
        let pending = tree.flush_mutations();
        if !pending.is_empty() {
            self.record_mutations(tree, &pending);
        }

        let author_css = tree.collect_style_elements_css();
        if author_css != self.cached_author_css {
            let mut sheet = CollectedStylesheet::new(Origin::Author);
            let mut resolver = DataUrlImportResolver;
            for css in &author_css {
                sheet.append_stylesheet_str(css, None, &self.media, &mut resolver);
            }
            sheet.finalize();
            self.cached_author_sheet = sheet;
            self.cached_author_css = author_css;
            self.needs_full_restyle = true;
        }

        if !self.needs_full_restyle
            && self.dirty_nodes.is_empty()
            && extra_author_sheets.is_empty()
            && !self.cache.styles.is_empty()
        {
            return;
        }

        let mut sheets: Vec<&CollectedStylesheet> =
            Vec::with_capacity(2 + extra_author_sheets.len());
        sheets.push(&self.ua_stylesheet);
        if !self.cached_author_sheet.rules.is_empty()
            || !self.cached_author_sheet.properties.is_empty()
            || !self.cached_author_sheet.keyframes.is_empty()
        {
            sheets.push(&self.cached_author_sheet);
        }
        sheets.extend_from_slice(extra_author_sheets);

        self.cache.resolve_document(
            tree,
            &sheets,
            &self.media,
            &NoContainerContext,
            Some(&self.overrides),
        );
        self.dirty_nodes.clear();
        self.needs_full_restyle = false;
        self.restyle_generation = self.restyle_generation.saturating_add(1);
    }

    #[inline]
    pub fn resolved_style(&self, node: NodeId) -> Option<&ResolvedStyle> {
        self.cache.resolved_style(node)
    }

    #[inline]
    pub fn style_resolver(&self) -> &DocumentStyleCache {
        &self.cache
    }
}

impl StyleResolver for DocumentStyleHost {
    #[inline]
    fn resolve_element_style(&self, node: NodeId) -> Option<ComputedStyle> {
        self.cache.resolve_element_style(node)
    }

    #[inline]
    fn custom_property(&self, node: NodeId, name: &str) -> Option<&str> {
        self.cache.custom_property(node, name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::html_parser::parse_html_document;
    use browser_abi::dom::ElementState;
    use browser_abi::style::{DisplayMode, LengthPercentageAuto, RgbaColor};
    use css_selectors::{MatchContext, parse_selector_list, query_selector_all_document};

    #[test]
    fn resolves_layers_var_calc_and_hover_state_restyle() {
        let html = r#"<!DOCTYPE html>
<html>
<head>
  <style>
    @layer base, theme;
    :root { --accent: #112233; --pad: 10px; }
    @layer theme {
      .btn { color: var(--accent); width: calc(100px + 20px); }
    }
    @layer base {
      .btn { color: #ff0000; }
    }
    .btn:hover { color: #00aa55; }
  </style>
</head>
<body>
  <button id="go" class="btn">Click</button>
  <span id="inline-el">Inline</span>
</body>
</html>"#;

        let mut tree = parse_html_document(html);
        let mut host = DocumentStyleHost::new();
        host.resolve_styles(&mut tree, &[]);

        let btn = query_selector_all_document(
            &tree,
            &parse_selector_list("#go").unwrap(),
            &MatchContext::new(),
        )[0];
        let span = query_selector_all_document(
            &tree,
            &parse_selector_list("#inline-el").unwrap(),
            &MatchContext::new(),
        )[0];

        // UA stylesheet gives <span> `display: inline`.
        assert_eq!(
            host.resolved_style(span).unwrap().base.display,
            DisplayMode::Inline
        );

        // `@layer theme` wins over `@layer base`; `var(--accent)` and `calc(100px + 20px)` resolve.
        let s_initial = host.resolved_style(btn).unwrap();
        assert_eq!(s_initial.base.color, RgbaColor::new(0x11, 0x22, 0x33, 255));
        assert_eq!(s_initial.base.width, LengthPercentageAuto::Px(120.0));
        assert_eq!(host.custom_property(btn, "--accent"), Some("#112233"));

        // Second resolve without mutations is a no-op cache hit.
        let gen_before = host.restyle_generation();
        host.resolve_styles(&mut tree, &[]);
        assert_eq!(host.restyle_generation(), gen_before);

        // Mutating `:hover` state emits `DomMutation::StateChanged` and triggers restyle.
        tree.set_element_state(btn, ElementState::HOVER);
        host.resolve_styles(&mut tree, &[]);
        assert_eq!(host.restyle_generation(), gen_before + 1);
        assert_eq!(
            host.resolved_style(btn).unwrap().base.color,
            RgbaColor::new(0x00, 0xaa, 0x55, 255)
        );
    }

    #[test]
    fn media_query_and_style_element_mutation_restyle() {
        let html = r#"<!DOCTYPE html>
<html>
<head>
  <style>
    @media (min-width: 800px) {
      main { width: 640px; }
    }
    @media (max-width: 799px) {
      main { width: 300px; }
    }
  </style>
</head>
<body><main id="m">Hello</main></body>
</html>"#;

        let mut tree = parse_html_document(html);
        let mut host = DocumentStyleHost::with_media(MediaEnvironment {
            viewport_width_px: 1024.0,
            ..MediaEnvironment::default()
        });
        host.resolve_styles(&mut tree, &[]);

        let main_id = query_selector_all_document(
            &tree,
            &parse_selector_list("#m").unwrap(),
            &MatchContext::new(),
        )[0];
        assert_eq!(
            host.resolved_style(main_id).unwrap().base.width,
            LengthPercentageAuto::Px(640.0)
        );

        host.set_media(MediaEnvironment {
            viewport_width_px: 500.0,
            ..MediaEnvironment::default()
        });
        host.resolve_styles(&mut tree, &[]);
        assert_eq!(
            host.resolved_style(main_id).unwrap().base.width,
            LengthPercentageAuto::Px(300.0)
        );
    }
}
