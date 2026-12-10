//! Find-in-page controller (`dom-core` text search, wrap-around `current/total`,
//! highlight `LayoutRect`s) and page zoom (`0.25x..=5.0x`).

use std::collections::BTreeMap;

use browser_abi::dom::NodeId;
use browser_abi::layout::{LayoutBox, LayoutPoint, LayoutRect, LayoutSize};
use dom_core::{DocumentTree, NodeKind};
use serde::{Deserialize, Serialize};

pub const MIN_ZOOM_FACTOR: f32 = 0.25;
pub const MAX_ZOOM_FACTOR: f32 = 5.0;
pub const DEFAULT_ZOOM_FACTOR: f32 = 1.0;

const ZOOM_STEPS: &[f32] = &[
    0.25, 0.33, 0.50, 0.67, 0.75, 0.80, 0.90, 1.00, 1.10, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00, 4.00,
    5.00,
];

/// Single text match produced by `FindInPageController`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FindMatch {
    pub node: NodeId,
    pub start_byte: usize,
    pub end_byte: usize,
    pub snippet: String,
    pub rect: LayoutRect,
}

/// Find-in-page search state and match navigation.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FindInPageController {
    pub open: bool,
    pub query: String,
    pub case_sensitive: bool,
    pub matches: Vec<FindMatch>,
    pub current_index: Option<usize>,
}

impl FindInPageController {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open_bar(&mut self) {
        self.open = true;
    }

    pub fn close_bar(&mut self) {
        self.open = false;
        self.matches.clear();
        self.current_index = None;
    }

    /// Searches all visible text nodes in `tree` and computes highlight `LayoutRect`s.
    pub fn search(
        &mut self,
        tree: &DocumentTree,
        layout_root: Option<&LayoutBox>,
        query: &str,
        case_sensitive: bool,
    ) -> usize {
        self.query = query.to_string();
        self.case_sensitive = case_sensitive;
        self.matches.clear();
        self.current_index = None;

        if query.is_empty() {
            return 0;
        }

        let mut box_rects = BTreeMap::new();
        if let Some(root) = layout_root {
            collect_abs_rects(root, LayoutPoint::default(), &mut box_rects);
        }

        let needle = if case_sensitive {
            query.to_string()
        } else {
            query.to_ascii_lowercase()
        };

        let mut stack = vec![tree.root_node_id()];
        while let Some(nid) = stack.pop() {
            let Some(node) = tree.node(nid) else {
                continue;
            };
            match &node.kind {
                NodeKind::Element(el) => {
                    if matches!(
                        el.tag_name.to_ascii_lowercase().as_str(),
                        "head" | "style" | "script" | "title" | "meta" | "link" | "template"
                    ) || el.attr("hidden").is_some()
                    {
                        continue;
                    }
                    for &cid in tree.children(nid).iter().rev() {
                        stack.push(cid);
                    }
                }
                NodeKind::Document => {
                    for &cid in tree.children(nid).iter().rev() {
                        stack.push(cid);
                    }
                }
                NodeKind::Text(text) => {
                    let haystack = if case_sensitive {
                        text.clone()
                    } else {
                        text.to_ascii_lowercase()
                    };
                    let mut search_from = 0usize;
                    let parent_rect = box_rects
                        .get(&nid)
                        .copied()
                        .or_else(|| {
                            tree.parent(nid)
                                .and_then(|pid| box_rects.get(&pid).copied())
                        })
                        .unwrap_or_else(|| LayoutRect::new(0.0, 0.0, 120.0, 18.0));

                    while let Some(rel_idx) = haystack[search_from..].find(&needle) {
                        let start = search_from + rel_idx;
                        let end = start + needle.len();
                        let approx_char_w = 8.0_f32;
                        let x_off = text[..start].chars().count() as f32 * approx_char_w;
                        let w = (query.chars().count() as f32 * approx_char_w).max(8.0);
                        let rect = LayoutRect::new(
                            parent_rect.origin.x + x_off,
                            parent_rect.origin.y,
                            w.min(parent_rect.size.width.max(w)),
                            parent_rect.size.height.clamp(14.0, 28.0),
                        );
                        self.matches.push(FindMatch {
                            node: nid,
                            start_byte: start,
                            end_byte: end,
                            snippet: text[start..end].to_string(),
                            rect,
                        });
                        search_from = end.max(start + 1);
                        if search_from >= haystack.len() {
                            break;
                        }
                    }
                }
                NodeKind::Comment(_) | NodeKind::Doctype { .. } => {}
            }
        }

        if !self.matches.is_empty() {
            self.current_index = Some(0);
        }
        self.matches.len()
    }

    pub fn next_match(&mut self) -> Option<&FindMatch> {
        if self.matches.is_empty() {
            return None;
        }
        let next = match self.current_index {
            Some(i) => (i + 1) % self.matches.len(),
            None => 0,
        };
        self.current_index = Some(next);
        self.matches.get(next)
    }

    pub fn prev_match(&mut self) -> Option<&FindMatch> {
        if self.matches.is_empty() {
            return None;
        }
        let prev = match self.current_index {
            Some(0) | None => self.matches.len() - 1,
            Some(i) => i - 1,
        };
        self.current_index = Some(prev);
        self.matches.get(prev)
    }

    /// Returns `(1-based active index, total matches)`.
    pub fn counter(&self) -> (usize, usize) {
        match (self.current_index, self.matches.len()) {
            (_, 0) => (0, 0),
            (Some(i), total) => (i + 1, total),
            (None, total) => (0, total),
        }
    }

    /// Returns `(LayoutRect, is_active_match)` pairs for overlay rendering.
    pub fn highlight_rects(&self) -> Vec<(LayoutRect, bool)> {
        self.matches
            .iter()
            .enumerate()
            .map(|(idx, m)| (m.rect, self.current_index == Some(idx)))
            .collect()
    }
}

/// Page zoom controller bounded to `[0.25x, 5.0x]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ZoomController {
    factor: f32,
}

impl Default for ZoomController {
    fn default() -> Self {
        Self::new()
    }
}

impl ZoomController {
    pub const fn new() -> Self {
        Self {
            factor: DEFAULT_ZOOM_FACTOR,
        }
    }

    pub fn factor(self) -> f32 {
        self.factor
    }

    pub fn percentage(self) -> u32 {
        (self.factor * 100.0).round() as u32
    }

    pub fn set_zoom(&mut self, factor: f32) -> f32 {
        if factor.is_finite() {
            self.factor = factor.clamp(MIN_ZOOM_FACTOR, MAX_ZOOM_FACTOR);
        }
        self.factor
    }

    pub fn zoom_in(&mut self) -> f32 {
        for &step in ZOOM_STEPS {
            if step > self.factor + 0.001 {
                self.factor = step;
                return self.factor;
            }
        }
        self.factor = MAX_ZOOM_FACTOR;
        self.factor
    }

    pub fn zoom_out(&mut self) -> f32 {
        for &step in ZOOM_STEPS.iter().rev() {
            if step < self.factor - 0.001 {
                self.factor = step;
                return self.factor;
            }
        }
        self.factor = MIN_ZOOM_FACTOR;
        self.factor
    }

    pub fn reset(&mut self) -> f32 {
        self.factor = DEFAULT_ZOOM_FACTOR;
        self.factor
    }

    /// Computes CSS layout viewport size after applying `dpr` and page zoom `factor`.
    pub fn effective_css_viewport(
        self,
        physical_width: u32,
        physical_height: u32,
        device_pixel_ratio: f32,
    ) -> LayoutSize {
        let scale = (device_pixel_ratio.max(0.25) * self.factor).max(0.1);
        LayoutSize {
            width: (physical_width as f32 / scale).max(1.0),
            height: (physical_height as f32 / scale).max(1.0),
        }
    }
}

fn collect_abs_rects(
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
    out: &mut BTreeMap<NodeId, LayoutRect>,
) {
    let abs = LayoutRect::new(
        parent_abs.x + lbox.border_box.origin.x,
        parent_abs.y + lbox.border_box.origin.y,
        lbox.border_box.size.width,
        lbox.border_box.size.height,
    );
    out.insert(lbox.node, abs);
    for child in &lbox.children {
        collect_abs_rects(child, abs.origin, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_cascade::media_supports::MediaEnvironment;
    use css_layout_bridge::layout_and_paint_document;
    use dom_core::{DocumentStyleHost, parse_html_document};
    use layout_fc::text::DeterministicTestMeasurer;

    #[test]
    fn find_in_page_wrap_around_and_zoom_viewport_rescaling() {
        let html = r#"<!DOCTYPE html>
<html><body>
  <p>Rust clean-room engine. Rust layout and rust rendering.</p>
  <script>const rust = "ignored";</script>
</body></html>"#;
        let mut tree = parse_html_document(html);
        let mut styles = DocumentStyleHost::with_media(MediaEnvironment::default());
        styles.resolve_styles(&mut tree, &[]);
        let mut measurer = DeterministicTestMeasurer::new();
        let frame = layout_and_paint_document(
            &tree,
            &styles,
            LayoutSize {
                width: 800.0,
                height: 600.0,
            },
            &mut measurer,
        );

        let mut finder = FindInPageController::new();
        finder.open_bar();
        // Case-insensitive: 3 hits in <p>, 0 in <script>
        let count = finder.search(&tree, Some(&frame.root_box), "rust", false);
        assert_eq!(count, 3);
        assert_eq!(finder.counter(), (1, 3));

        finder.next_match();
        assert_eq!(finder.counter(), (2, 3));
        finder.next_match();
        assert_eq!(finder.counter(), (3, 3));
        // Wrap forward -> 1/3
        finder.next_match();
        assert_eq!(finder.counter(), (1, 3));
        // Wrap backward -> 3/3
        finder.prev_match();
        assert_eq!(finder.counter(), (3, 3));

        // Case-sensitive: 2 hits ("Rust"), excludes "rust"
        let cs_count = finder.search(&tree, Some(&frame.root_box), "Rust", true);
        assert_eq!(cs_count, 2);
        assert_eq!(finder.highlight_rects().len(), 2);

        // Zoom bounds & viewport scaling
        let mut zoom = ZoomController::new();
        assert_eq!(zoom.factor(), 1.0);
        let v1 = zoom.effective_css_viewport(1200, 800, 1.0);
        assert_eq!(v1.width, 1200.0);

        zoom.set_zoom(2.0);
        let v2 = zoom.effective_css_viewport(1200, 800, 1.0);
        assert_eq!(v2.width, 600.0);
        assert_eq!(v2.height, 400.0);

        zoom.set_zoom(0.1);
        assert_eq!(zoom.factor(), 0.25);
        zoom.set_zoom(9.0);
        assert_eq!(zoom.factor(), 5.0);
        zoom.reset();
        assert_eq!(zoom.percentage(), 100);
    }
}
