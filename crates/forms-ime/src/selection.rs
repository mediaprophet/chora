//! UAX #29 grapheme & word caret/selection engine, pointer hit-testing over
//! `LayoutBox` / `InlineRunPlacement`, multi-line `<textarea>` wrap navigation,
//! and `accesskit` selection synchronization.

use accesskit::{
    Node as AccessNode, NodeId as AccessNodeId, Role, TextPosition as AccessTextPos,
    TextSelection as AccessTextSelection,
};
use browser_abi::dom::NodeId;
use browser_abi::layout::{LayoutBox, LayoutPoint, LayoutRect};
use icu_segmenter::options::WordBreakInvariantOptions;
use icu_segmenter::{GraphemeClusterSegmenter, WordSegmenter};
use layout_fc::types::InlineRunPlacement;
use serde::{Deserialize, Serialize};

/// UTF-8 byte position within a DOM node's text or form control value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TextPosition {
    pub node: NodeId,
    pub byte_offset: usize,
}

impl TextPosition {
    pub const fn new(node: NodeId, byte_offset: usize) -> Self {
        Self { node, byte_offset }
    }
}

/// Active anchor/focus selection range (`anchor == focus` indicates a collapsed caret).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextSelectionRange {
    pub anchor: TextPosition,
    pub focus: TextPosition,
}

impl TextSelectionRange {
    pub const fn collapsed(pos: TextPosition) -> Self {
        Self {
            anchor: pos,
            focus: pos,
        }
    }

    pub fn is_collapsed(&self) -> bool {
        self.anchor == self.focus
    }

    /// Ordered `(start_offset, end_offset)` when `anchor` and `focus` share the same `NodeId`.
    pub fn ordered_offsets_for(&self, node: NodeId) -> Option<(usize, usize)> {
        if self.anchor.node != node || self.focus.node != node {
            return None;
        }
        if self.anchor.byte_offset <= self.focus.byte_offset {
            Some((self.anchor.byte_offset, self.focus.byte_offset))
        } else {
            Some((self.focus.byte_offset, self.anchor.byte_offset))
        }
    }
}

/// Visual wrapped line slice of a text value for multi-line `<textarea>` navigation.
#[derive(Clone, Debug, PartialEq)]
pub struct WrappedLineSlice {
    pub line_index: usize,
    pub start_byte: usize,
    pub end_byte: usize,
    pub rect: LayoutRect,
    pub text: String,
}

/// Computes UAX #29 grapheme cluster boundary offsets (`[0, ..., text.len()]`).
pub fn grapheme_boundaries(text: &str) -> Vec<usize> {
    let segmenter = GraphemeClusterSegmenter::new();
    let mut bounds: Vec<usize> = segmenter.segment_str(text).collect();
    if bounds.is_empty() {
        bounds.push(0);
    }
    if *bounds.last().unwrap_or(&0) != text.len() {
        bounds.push(text.len());
    }
    bounds.dedup();
    bounds
}

/// Computes UAX #29 word boundary offsets (`[0, ..., text.len()]`).
pub fn word_boundaries(text: &str) -> Vec<usize> {
    let segmenter = WordSegmenter::new_auto(WordBreakInvariantOptions::default());
    let mut bounds: Vec<usize> = segmenter.segment_str(text).collect();
    if bounds.is_empty() {
        bounds.push(0);
    }
    if *bounds.last().unwrap_or(&0) != text.len() {
        bounds.push(text.len());
    }
    bounds.dedup();
    bounds
}

/// Clamps `offset` to a valid UTF-8 grapheme boundary within `text`.
pub fn clamp_to_grapheme_boundary(text: &str, offset: usize) -> usize {
    let clamped = offset.min(text.len());
    let bounds = grapheme_boundaries(text);
    for &b in bounds.iter().rev() {
        if b <= clamped {
            return b;
        }
    }
    0
}

/// Returns the previous UAX #29 grapheme cluster boundary strictly before `offset` (or `0`).
pub fn prev_grapheme_offset(text: &str, offset: usize) -> usize {
    let cur = clamp_to_grapheme_boundary(text, offset);
    let bounds = grapheme_boundaries(text);
    bounds.into_iter().rev().find(|&b| b < cur).unwrap_or(0)
}

/// Returns the next UAX #29 grapheme cluster boundary strictly after `offset` (or `text.len()`).
pub fn next_grapheme_offset(text: &str, offset: usize) -> usize {
    let cur = clamp_to_grapheme_boundary(text, offset);
    let bounds = grapheme_boundaries(text);
    bounds.into_iter().find(|&b| b > cur).unwrap_or(text.len())
}

/// Returns the start of the previous word-like segment before `offset`.
pub fn prev_word_offset(text: &str, offset: usize) -> usize {
    let cur = clamp_to_grapheme_boundary(text, offset);
    if cur == 0 {
        return 0;
    }
    let bounds = word_boundaries(text);
    for idx in (1..bounds.len()).rev() {
        let start = bounds[idx - 1];
        let end = bounds[idx];
        if start < cur {
            let slice = &text[start..end.min(cur)];
            if slice.chars().any(|c| !c.is_whitespace()) {
                return start;
            }
        }
    }
    0
}

/// Returns the end of the next word-like segment after `offset`.
pub fn next_word_offset(text: &str, offset: usize) -> usize {
    let cur = clamp_to_grapheme_boundary(text, offset);
    if cur >= text.len() {
        return text.len();
    }
    let bounds = word_boundaries(text);
    for idx in 1..bounds.len() {
        let start = bounds[idx - 1];
        let end = bounds[idx];
        if end > cur {
            let slice = &text[start.max(cur)..end];
            if slice.chars().any(|c| !c.is_whitespace()) {
                return end;
            }
        }
    }
    text.len()
}

/// Stateful caret & selection controller supporting single-line and wrapped multi-line controls.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextSelectionState {
    pub selection: Option<TextSelectionRange>,
    pub dragging: bool,
    pub preferred_x: Option<f32>,
}

impl TextSelectionState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_caret(&mut self, node: NodeId, offset: usize, text: &str) {
        let clamped = clamp_to_grapheme_boundary(text, offset);
        self.selection = Some(TextSelectionRange::collapsed(TextPosition::new(
            node, clamped,
        )));
        self.preferred_x = None;
    }

    pub fn set_range(&mut self, node: NodeId, anchor: usize, focus: usize, text: &str) {
        let a = clamp_to_grapheme_boundary(text, anchor);
        let f = clamp_to_grapheme_boundary(text, focus);
        self.selection = Some(TextSelectionRange {
            anchor: TextPosition::new(node, a),
            focus: TextPosition::new(node, f),
        });
        self.preferred_x = None;
    }

    pub fn clear(&mut self) {
        self.selection = None;
        self.dragging = false;
        self.preferred_x = None;
    }

    pub fn select_all(&mut self, node: NodeId, text: &str) {
        self.selection = Some(TextSelectionRange {
            anchor: TextPosition::new(node, 0),
            focus: TextPosition::new(node, text.len()),
        });
        self.preferred_x = None;
    }

    /// Returns the currently selected substring inside `node`, if any.
    pub fn selected_text<'a>(&self, node: NodeId, text: &'a str) -> Option<&'a str> {
        let (start, end) = self.selection?.ordered_offsets_for(node)?;
        if start == end || end > text.len() {
            return None;
        }
        text.get(start..end)
    }

    /// Steps left by one UAX #29 grapheme cluster (or collapses active selection if `!extend`).
    pub fn move_left(&mut self, node: NodeId, text: &str, extend: bool) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let target = if !extend
            && let Some((s, e)) = self.selection.and_then(|r| r.ordered_offsets_for(node))
            && s < e
        {
            s
        } else {
            prev_grapheme_offset(text, cur)
        };
        self.apply_motion(node, target, extend);
        self.preferred_x = None;
        target
    }

    /// Steps right by one UAX #29 grapheme cluster.
    pub fn move_right(&mut self, node: NodeId, text: &str, extend: bool) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let target = if !extend
            && let Some((s, e)) = self.selection.and_then(|r| r.ordered_offsets_for(node))
            && s < e
        {
            e
        } else {
            next_grapheme_offset(text, cur)
        };
        self.apply_motion(node, target, extend);
        self.preferred_x = None;
        target
    }

    pub fn move_word_left(&mut self, node: NodeId, text: &str, extend: bool) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let target = prev_word_offset(text, cur);
        self.apply_motion(node, target, extend);
        self.preferred_x = None;
        target
    }

    pub fn move_word_right(&mut self, node: NodeId, text: &str, extend: bool) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let target = next_word_offset(text, cur);
        self.apply_motion(node, target, extend);
        self.preferred_x = None;
        target
    }

    /// Moves to start of current wrapped line (or start of `text` for single-line controls).
    pub fn move_home(
        &mut self,
        node: NodeId,
        text: &str,
        max_width_px: Option<f32>,
        char_width_px: f32,
        extend: bool,
    ) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let lines = compute_wrapped_lines(text, max_width_px, char_width_px, 18.0);
        let target = find_line_for_offset(&lines, cur)
            .map(|l| l.start_byte)
            .unwrap_or(0);
        self.apply_motion(node, target, extend);
        self.preferred_x = None;
        target
    }

    /// Moves to end of current wrapped line (or end of `text` for single-line controls).
    pub fn move_end(
        &mut self,
        node: NodeId,
        text: &str,
        max_width_px: Option<f32>,
        char_width_px: f32,
        extend: bool,
    ) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let lines = compute_wrapped_lines(text, max_width_px, char_width_px, 18.0);
        let target = find_line_for_offset(&lines, cur)
            .map(|l| l.end_byte)
            .unwrap_or(text.len());
        self.apply_motion(node, target, extend);
        self.preferred_x = None;
        target
    }

    /// Moves caret up one visual wrapped line inside a multi-line `<textarea>`.
    pub fn move_up(
        &mut self,
        node: NodeId,
        text: &str,
        max_width_px: f32,
        char_width_px: f32,
        line_height_px: f32,
        extend: bool,
    ) -> usize {
        self.move_vertical(
            node,
            text,
            max_width_px,
            char_width_px,
            line_height_px,
            -1,
            extend,
        )
    }

    /// Moves caret down one visual wrapped line inside a multi-line `<textarea>`.
    pub fn move_down(
        &mut self,
        node: NodeId,
        text: &str,
        max_width_px: f32,
        char_width_px: f32,
        line_height_px: f32,
        extend: bool,
    ) -> usize {
        self.move_vertical(
            node,
            text,
            max_width_px,
            char_width_px,
            line_height_px,
            1,
            extend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn move_vertical(
        &mut self,
        node: NodeId,
        text: &str,
        max_width_px: f32,
        char_width_px: f32,
        line_height_px: f32,
        delta: isize,
        extend: bool,
    ) -> usize {
        let cur = self.focus_offset_or_end(node, text);
        let lines = compute_wrapped_lines(text, Some(max_width_px), char_width_px, line_height_px);
        if lines.is_empty() {
            return cur;
        }
        let cur_line_idx = find_line_for_offset(&lines, cur)
            .map(|l| l.line_index)
            .unwrap_or(0);
        let cur_line = &lines[cur_line_idx];
        let x_in_line = self.preferred_x.unwrap_or_else(|| {
            let prefix =
                &text[cur_line.start_byte..cur.min(cur_line.end_byte).max(cur_line.start_byte)];
            grapheme_count(prefix) as f32 * char_width_px
        });
        self.preferred_x = Some(x_in_line);

        let next_idx =
            (cur_line_idx as isize + delta).clamp(0, (lines.len() - 1) as isize) as usize;
        if next_idx == cur_line_idx && delta < 0 {
            let target = 0;
            self.apply_motion(node, target, extend);
            return target;
        }
        if next_idx == cur_line_idx && delta > 0 {
            let target = text.len();
            self.apply_motion(node, target, extend);
            return target;
        }

        let target_line = &lines[next_idx];
        let target = offset_for_x_in_slice(
            &target_line.text,
            target_line.start_byte,
            x_in_line,
            char_width_px,
        );
        self.apply_motion(node, target, extend);
        target
    }

    /// Replaces the current selection (or inserts at caret) and returns `(new_text, new_caret)`.
    pub fn replace_selection(
        &mut self,
        node: NodeId,
        text: &str,
        replacement: &str,
        maxlength: Option<usize>,
    ) -> (String, usize) {
        let (start, end) = self
            .selection
            .and_then(|r| r.ordered_offsets_for(node))
            .unwrap_or((text.len(), text.len()));
        let start = clamp_to_grapheme_boundary(text, start);
        let end = clamp_to_grapheme_boundary(text, end).max(start);

        let prefix = &text[..start];
        let suffix = &text[end..];
        let mut insert_owned = replacement.to_string();

        if let Some(max_len) = maxlength {
            let kept = prefix.chars().count() + suffix.chars().count();
            let room = max_len.saturating_sub(kept);
            if insert_owned.chars().count() > room {
                insert_owned = insert_owned.chars().take(room).collect();
            }
        }

        let mut new_text = String::with_capacity(prefix.len() + insert_owned.len() + suffix.len());
        new_text.push_str(prefix);
        new_text.push_str(&insert_owned);
        new_text.push_str(suffix);
        let new_caret = prefix.len() + insert_owned.len();
        self.set_caret(node, new_caret, &new_text);
        (new_text, new_caret)
    }

    /// Deletes one grapheme backward (Backspace) or the active non-empty selection.
    pub fn backspace(&mut self, node: NodeId, text: &str) -> (String, usize) {
        let (start, end) = self
            .selection
            .and_then(|r| r.ordered_offsets_for(node))
            .unwrap_or((text.len(), text.len()));
        if start < end {
            return self.replace_selection(node, text, "", None);
        }
        if start == 0 {
            return (text.to_string(), 0);
        }
        let prev = prev_grapheme_offset(text, start);
        let mut out = String::with_capacity(text.len() - (start - prev));
        out.push_str(&text[..prev]);
        out.push_str(&text[start..]);
        self.set_caret(node, prev, &out);
        (out, prev)
    }

    /// Deletes one grapheme forward (Delete) or the active non-empty selection.
    pub fn delete_forward(&mut self, node: NodeId, text: &str) -> (String, usize) {
        let (start, end) = self
            .selection
            .and_then(|r| r.ordered_offsets_for(node))
            .unwrap_or((text.len(), text.len()));
        if start < end {
            return self.replace_selection(node, text, "", None);
        }
        if start >= text.len() {
            return (text.to_string(), text.len());
        }
        let next = next_grapheme_offset(text, start);
        let mut out = String::with_capacity(text.len() - (next - start));
        out.push_str(&text[..start]);
        out.push_str(&text[next..]);
        self.set_caret(node, start, &out);
        (out, start)
    }

    /// Hit-tests `(x, y)` against a `LayoutBox` tree and `InlineRunPlacement`s,
    /// returning the closest `TextPosition`.
    pub fn hit_test_layout_and_runs(
        x: f32,
        y: f32,
        root: &LayoutBox,
        runs: &[InlineRunPlacement],
        char_width_px: f32,
    ) -> Option<TextPosition> {
        if !runs.is_empty()
            && let Some(pos) = hit_test_inline_runs(x, y, runs, char_width_px)
        {
            return Some(pos);
        }
        hit_test_layout_box_node(x, y, root, LayoutPoint::default())
            .map(|nid| TextPosition::new(nid, 0))
    }

    /// Begins pointer drag selection at `(x, y)` inside `node`'s text box.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_drag_in_control(
        &mut self,
        node: NodeId,
        text: &str,
        box_rect: LayoutRect,
        pointer_x: f32,
        pointer_y: f32,
        max_width_px: Option<f32>,
        char_width_px: f32,
        line_height_px: f32,
    ) -> usize {
        let offset = hit_test_control_text(
            text,
            box_rect,
            pointer_x,
            pointer_y,
            max_width_px,
            char_width_px,
            line_height_px,
        );
        self.set_caret(node, offset, text);
        self.dragging = true;
        offset
    }

    /// Updates pointer drag selection while mouse is held.
    #[allow(clippy::too_many_arguments)]
    pub fn update_drag_in_control(
        &mut self,
        node: NodeId,
        text: &str,
        box_rect: LayoutRect,
        pointer_x: f32,
        pointer_y: f32,
        max_width_px: Option<f32>,
        char_width_px: f32,
        line_height_px: f32,
    ) -> usize {
        let offset = hit_test_control_text(
            text,
            box_rect,
            pointer_x,
            pointer_y,
            max_width_px,
            char_width_px,
            line_height_px,
        );
        self.apply_motion(node, offset, true);
        offset
    }

    pub fn end_drag(&mut self) {
        self.dragging = false;
    }

    /// Computes highlight rectangles for the selection inside `node`.
    pub fn selection_rects(
        &self,
        node: NodeId,
        text: &str,
        box_rect: LayoutRect,
        max_width_px: Option<f32>,
        char_width_px: f32,
        line_height_px: f32,
    ) -> Vec<LayoutRect> {
        let Some((start, end)) = self.selection.and_then(|r| r.ordered_offsets_for(node)) else {
            return Vec::new();
        };
        if start >= end {
            return Vec::new();
        }
        let lines = compute_wrapped_lines(text, max_width_px, char_width_px, line_height_px);
        let mut rects = Vec::new();
        for line in lines {
            let line_s = start.max(line.start_byte);
            let line_e = end.min(line.end_byte);
            if line_s < line_e {
                let x_off = grapheme_count(&text[line.start_byte..line_s]) as f32 * char_width_px;
                let width = grapheme_count(&text[line_s..line_e]) as f32 * char_width_px;
                rects.push(LayoutRect::new(
                    box_rect.origin.x + x_off,
                    box_rect.origin.y + line.rect.origin.y,
                    width.max(2.0),
                    line_height_px,
                ));
            }
        }
        rects
    }

    /// Synchronizes an `accesskit::Node` (`Role::TextRun`) with `character_lengths`
    /// and `TextSelection` matching this selection state.
    pub fn sync_accesskit_text_run(
        &self,
        dom_node: NodeId,
        text_run_access_id: AccessNodeId,
        text: &str,
        access_node: &mut AccessNode,
    ) {
        if access_node.role() != Role::TextRun {
            access_node.set_value(text.to_string());
        }
        let bounds = grapheme_boundaries(text);
        let char_lengths: Vec<u8> = bounds
            .windows(2)
            .map(|w| (w[1] - w[0]).min(u8::MAX as usize) as u8)
            .collect();
        let char_count = char_lengths.len();
        access_node.set_character_lengths(char_lengths);

        if let Some(sel) = self.selection
            && sel.anchor.node == dom_node
            && sel.focus.node == dom_node
        {
            let anchor_idx =
                byte_offset_to_grapheme_index(&bounds, sel.anchor.byte_offset).min(char_count);
            let focus_idx =
                byte_offset_to_grapheme_index(&bounds, sel.focus.byte_offset).min(char_count);
            access_node.set_text_selection(AccessTextSelection {
                anchor: AccessTextPos {
                    node: text_run_access_id,
                    character_index: anchor_idx,
                },
                focus: AccessTextPos {
                    node: text_run_access_id,
                    character_index: focus_idx,
                },
            });
        }
    }

    fn focus_offset_or_end(&self, node: NodeId, text: &str) -> usize {
        match self.selection {
            Some(r) if r.focus.node == node => {
                clamp_to_grapheme_boundary(text, r.focus.byte_offset)
            }
            _ => text.len(),
        }
    }

    fn apply_motion(&mut self, node: NodeId, target: usize, extend: bool) {
        let focus = TextPosition::new(node, target);
        let anchor = if extend {
            match self.selection {
                Some(r) if r.anchor.node == node => r.anchor,
                _ => focus,
            }
        } else {
            focus
        };
        self.selection = Some(TextSelectionRange { anchor, focus });
    }
}

/// Breaks `text` into wrapped visual lines using UAX #29 grapheme boundaries.
pub fn compute_wrapped_lines(
    text: &str,
    max_width_px: Option<f32>,
    char_width_px: f32,
    line_height_px: f32,
) -> Vec<WrappedLineSlice> {
    let char_w = char_width_px.max(1.0);
    let line_h = line_height_px.max(1.0);
    let max_cols = max_width_px
        .map(|w| ((w / char_w).floor() as usize).max(1))
        .unwrap_or(usize::MAX);

    let mut out = Vec::new();
    let mut line_idx = 0usize;
    let mut para_start = 0usize;

    for para in text.split('\n') {
        let para_end = para_start + para.len();
        if para.is_empty() {
            out.push(WrappedLineSlice {
                line_index: line_idx,
                start_byte: para_start,
                end_byte: para_start,
                rect: LayoutRect::new(0.0, line_idx as f32 * line_h, 0.0, line_h),
                text: String::new(),
            });
            line_idx += 1;
        } else {
            let bounds = grapheme_boundaries(para);
            let mut g_start = 0usize;
            while g_start < bounds.len() - 1 {
                let g_end = (g_start + max_cols).min(bounds.len() - 1);
                let b_start = para_start + bounds[g_start];
                let b_end = para_start + bounds[g_end];
                let slice = &text[b_start..b_end];
                let width = (g_end - g_start) as f32 * char_w;
                out.push(WrappedLineSlice {
                    line_index: line_idx,
                    start_byte: b_start,
                    end_byte: b_end,
                    rect: LayoutRect::new(0.0, line_idx as f32 * line_h, width, line_h),
                    text: slice.to_string(),
                });
                line_idx += 1;
                g_start = g_end;
            }
        }
        para_start = (para_end + 1).min(text.len() + 1);
    }

    if out.is_empty() {
        out.push(WrappedLineSlice {
            line_index: 0,
            start_byte: 0,
            end_byte: 0,
            rect: LayoutRect::new(0.0, 0.0, 0.0, line_h),
            text: String::new(),
        });
    }
    out
}

fn find_line_for_offset(lines: &[WrappedLineSlice], offset: usize) -> Option<&WrappedLineSlice> {
    lines
        .iter()
        .find(|l| offset >= l.start_byte && offset <= l.end_byte)
        .or_else(|| lines.last())
}

fn grapheme_count(s: &str) -> usize {
    let bounds = grapheme_boundaries(s);
    bounds.len().saturating_sub(1)
}

fn byte_offset_to_grapheme_index(bounds: &[usize], byte_offset: usize) -> usize {
    bounds
        .iter()
        .position(|&b| b >= byte_offset)
        .unwrap_or_else(|| bounds.len().saturating_sub(1))
}

fn offset_for_x_in_slice(slice: &str, base_offset: usize, rel_x: f32, char_width_px: f32) -> usize {
    if rel_x <= 0.0 {
        return base_offset;
    }
    let char_w = char_width_px.max(1.0);
    let bounds = grapheme_boundaries(slice);
    let col = (rel_x / char_w).round() as usize;
    let clamped_idx = col.min(bounds.len().saturating_sub(1));
    base_offset + bounds[clamped_idx]
}

/// Hit-tests `(x, y)` against positioned `InlineRunPlacement` fragments.
pub fn hit_test_inline_runs(
    x: f32,
    y: f32,
    runs: &[InlineRunPlacement],
    char_width_px: f32,
) -> Option<TextPosition> {
    let mut best: Option<(f32, &InlineRunPlacement)> = None;
    for run in runs {
        let line_h = (run.font_size_px * 1.2).max(12.0);
        let run_w = grapheme_count(&run.text) as f32 * char_width_px.max(1.0);
        let in_y = y >= run.origin.y - line_h && y <= run.origin.y + line_h * 0.4;
        let dx = if x < run.origin.x {
            run.origin.x - x
        } else if x > run.origin.x + run_w {
            x - (run.origin.x + run_w)
        } else {
            0.0
        };
        let dy = if in_y { 0.0 } else { (y - run.origin.y).abs() };
        let dist = dx * dx + dy * dy * 4.0;
        if best.is_none_or(|(best_d, _)| dist < best_d) {
            best = Some((dist, run));
        }
    }
    let (_, run) = best?;
    let rel_x = (x - run.origin.x).max(0.0);
    let byte_offset = offset_for_x_in_slice(&run.text, 0, rel_x, char_width_px);
    Some(TextPosition::new(run.node, byte_offset))
}

/// Hit-tests `(x, y)` inside a form control's text box.
pub fn hit_test_control_text(
    text: &str,
    box_rect: LayoutRect,
    pointer_x: f32,
    pointer_y: f32,
    max_width_px: Option<f32>,
    char_width_px: f32,
    line_height_px: f32,
) -> usize {
    let lines = compute_wrapped_lines(text, max_width_px, char_width_px, line_height_px);
    let rel_y = (pointer_y - box_rect.origin.y).max(0.0);
    let line_idx = ((rel_y / line_height_px.max(1.0)).floor() as usize).min(lines.len() - 1);
    let line = &lines[line_idx];
    let rel_x = (pointer_x - box_rect.origin.x).max(0.0);
    offset_for_x_in_slice(&line.text, line.start_byte, rel_x, char_width_px)
}

fn hit_test_layout_box_node(
    x: f32,
    y: f32,
    lbox: &LayoutBox,
    parent_abs: LayoutPoint,
) -> Option<NodeId> {
    let abs_x = parent_abs.x + lbox.border_box.origin.x;
    let abs_y = parent_abs.y + lbox.border_box.origin.y;
    let origin = LayoutPoint { x: abs_x, y: abs_y };
    for child in lbox.children.iter().rev() {
        if let Some(hit) = hit_test_layout_box_node(x, y, child, origin) {
            return Some(hit);
        }
    }
    if x >= abs_x
        && x <= abs_x + lbox.border_box.size.width
        && y >= abs_y
        && y <= abs_y + lbox.border_box.size.height
    {
        Some(lbox.node)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uax29_grapheme_stepping_handles_emoji_and_combining_marks() {
        let node = NodeId(42);
        // "a" (1) + "e\u{0301}" (3) + "👨‍👩‍👧" (18 bytes) + "日" (3)
        let text = "ae\u{0301}👨‍👩‍👧日";
        let bounds = grapheme_boundaries(text);
        assert_eq!(bounds.len(), 5); // 4 graphemes -> 5 boundaries

        let mut sel = TextSelectionState::new();
        sel.set_caret(node, text.len(), text);

        // Step left over "日"
        let off1 = sel.move_left(node, text, false);
        assert_eq!(&text[off1..], "日");

        // Step left over ZWJ family emoji as a single grapheme
        let off2 = sel.move_left(node, text, true);
        assert_eq!(sel.selected_text(node, text), Some("👨‍👩‍👧"));

        // Step left over combining accent "e\u{0301}"
        let off3 = sel.move_left(node, text, true);
        assert_eq!(sel.selected_text(node, text), Some("e\u{0301}👨‍👩‍👧"));
        assert!(off3 < off2);

        // Word stepping
        let sentence = "hello   clean-room world";
        sel.set_caret(node, 0, sentence);
        let w1 = sel.move_word_right(node, sentence, true);
        assert_eq!(&sentence[..w1], "hello");
        let w2 = sel.move_word_left(node, sentence, false);
        assert_eq!(w2, 0);
    }

    #[test]
    fn pointer_hittest_multiline_wrap_navigation_and_accesskit_sync() {
        let node = NodeId(7);
        let text = "abcdefghij"; // 10 chars; at max_width=40px with char_w=8px -> 5 chars/line => 2 lines
        let box_rect = LayoutRect::new(10.0, 20.0, 40.0, 40.0);

        let mut sel = TextSelectionState::new();
        // Click line 0 col 2 -> (10 + 16, 20 + 5)
        let off =
            sel.begin_drag_in_control(node, text, box_rect, 26.0, 25.0, Some(40.0), 8.0, 16.0);
        assert_eq!(off, 2);

        // Move down to line 1 col 2 -> index 7
        let down_off = sel.move_down(node, text, 40.0, 8.0, 16.0, true);
        assert_eq!(down_off, 7);
        assert_eq!(sel.selected_text(node, text), Some("cdefg"));

        let rects = sel.selection_rects(node, text, box_rect, Some(40.0), 8.0, 16.0);
        assert_eq!(rects.len(), 2);

        let runs = [InlineRunPlacement {
            node,
            origin: LayoutPoint { x: 10.0, y: 20.0 },
            text: "Japan 日本".to_string(),
            font_size_px: 16.0,
        }];
        let hit = hit_test_inline_runs(58.0, 16.0, &runs, 8.0).unwrap();
        assert_eq!(hit.node, node);
        assert_eq!(hit.byte_offset, 6); // "Japan " = 6 bytes

        let mut acc_node = AccessNode::new(Role::TextRun);
        sel.set_range(node, 2, 7, text);
        sel.sync_accesskit_text_run(node, AccessNodeId(node.0), text, &mut acc_node);
        let acc_sel = acc_node.text_selection().unwrap();
        assert_eq!(acc_sel.anchor.character_index, 2);
        assert_eq!(acc_sel.focus.character_index, 7);
    }
}
