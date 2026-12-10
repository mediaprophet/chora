//! Clean-room W3C CSS Cascade Level 5 & CSS Variables Level 1 Two-Phase Computed Style
//! Resolution, `ResolvedStyle`, and `DocumentStyleCache` (`impl StyleResolver`).

use crate::animations::{
    ActiveOverrideSet, ComputedTransformOp, KeyframeRegistry, initial_animation_progress,
    sample_keyframe_declarations,
};
use crate::cascade::{
    ALL_STANDARD_PROPERTIES, CascadeEngine, ElementCascadeMap, PropertyCandidate,
    origin_importance_rank,
};
use crate::color::{CssColor, resolve_color};
use crate::custom_props::{
    CustomPropertyMap, PropertyRegistry, SubstitutionOutcome, resolve_custom_properties,
    serialize_custom_property, substitute_vars_in_declaration,
};
use crate::math::{CalcResolved, CalcType, eval_calc, sanitize_computed_float};
use crate::media_supports::{ContainerQueryContext, MediaEnvironment};
use crate::stylesheet::CollectedStylesheet;
use crate::values::{
    AlignContent, AlignItems, AnimationSpec, BorderStyle, ContainerType, CssWideKeyword,
    FlexDirection, FlexWrap, FontSizeKeyword, FontStyleMode, FontWeight, GridAutoFlow, GridLine,
    GridTrackList, JustifyContent, SpecifiedBorderRadius, SpecifiedBorderWidth, SpecifiedFlexBasis,
    SpecifiedFontSize, SpecifiedGap, SpecifiedInteger, SpecifiedLength, SpecifiedLengthPercentage,
    SpecifiedLengthPercentageAuto, SpecifiedLengthPercentageNone, SpecifiedLineHeight,
    SpecifiedNumber, SpecifiedPropertyValue, SpecifiedZIndex, TextAlignMode, TransformOp,
    TransitionSpec, VisibilityMode, WhiteSpaceMode, parse_longhand_value, property_metadata,
    resolve_length,
};
use crate::{Origin, ValueEvalContext};
use browser_abi::dom::{DomElement, NodeId};
use browser_abi::style::{
    ComputedStyle, EdgeSizes, LengthPercentageAuto, OverflowMode, PropertyId, RgbaColor,
    StyleResolver, TextDirection, WritingMode,
};
use css_selectors::{CountingAncestorBloom, DomTreeView, PseudoElement};
use std::collections::{BTreeMap, HashMap};

/// Four-corner radii (`top_left`, `top_right`, `bottom_right`, `bottom_left`),
/// each storing `(horizontal, vertical)` radii.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CornerRadii<T> {
    pub top_left: (T, T),
    pub top_right: (T, T),
    pub bottom_right: (T, T),
    pub bottom_left: (T, T),
}

impl Default for CornerRadii<LengthPercentageAuto> {
    fn default() -> Self {
        let zero = (LengthPercentageAuto::Px(0.0), LengthPercentageAuto::Px(0.0));
        Self {
            top_left: zero,
            top_right: zero,
            bottom_right: zero,
            bottom_left: zero,
        }
    }
}

/// Extended Flexbox computed properties for `WP-4` layout.
#[derive(Clone, Debug, PartialEq)]
pub struct FlexComputedStyle {
    pub direction: FlexDirection,
    pub wrap: FlexWrap,
    pub grow: f32,
    pub shrink: f32,
    pub basis: LengthPercentageAuto,
    pub basis_is_content: bool,
    pub justify_content: JustifyContent,
    pub align_items: AlignItems,
    pub align_self: Option<AlignItems>,
    pub align_content: AlignContent,
    pub row_gap: Option<LengthPercentageAuto>,
    pub column_gap: Option<LengthPercentageAuto>,
    pub order: i32,
}

impl Default for FlexComputedStyle {
    fn default() -> Self {
        Self {
            direction: FlexDirection::Row,
            wrap: FlexWrap::Nowrap,
            grow: 0.0,
            shrink: 1.0,
            basis: LengthPercentageAuto::Auto,
            basis_is_content: false,
            justify_content: JustifyContent::Normal,
            align_items: AlignItems::Normal,
            align_self: None,
            align_content: AlignContent::Normal,
            row_gap: None,
            column_gap: None,
            order: 0,
        }
    }
}

/// Extended CSS Grid computed properties for `WP-4` layout.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GridComputedStyle {
    pub template_columns: GridTrackList,
    pub template_rows: GridTrackList,
    pub auto_flow: GridAutoFlow,
    pub auto_columns: GridTrackList,
    pub auto_rows: GridTrackList,
    pub column_start: GridLine,
    pub column_end: GridLine,
    pub row_start: GridLine,
    pub row_end: GridLine,
}

/// Extended Typography computed properties for `WP-4` layout & painting.
#[derive(Clone, Debug, PartialEq)]
pub struct TypographyComputedStyle {
    pub font_family: Vec<String>,
    pub font_weight: u16,
    pub font_style: FontStyleMode,
    pub text_align: TextAlignMode,
    pub white_space: WhiteSpaceMode,
}

impl Default for TypographyComputedStyle {
    fn default() -> Self {
        Self {
            font_family: Vec::new(),
            font_weight: 400,
            font_style: FontStyleMode::Normal,
            text_align: TextAlignMode::Start,
            white_space: WhiteSpaceMode::Normal,
        }
    }
}

/// Extended `@container` containment metadata on an element.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContainerComputedStyle {
    pub container_type: ContainerType,
    pub container_names: Vec<String>,
}

/// Complete resolved element style embedding frozen `browser_abi::style::ComputedStyle`
/// plus extended Slice 1–3 layout/visual/animation structures for `WP-4`.
#[derive(Clone, Debug, PartialEq)]
pub struct ResolvedStyle {
    pub base: ComputedStyle,
    pub border_style: EdgeSizes<BorderStyle>,
    pub border_radius: CornerRadii<LengthPercentageAuto>,
    pub visibility: VisibilityMode,
    pub flex: FlexComputedStyle,
    pub grid: GridComputedStyle,
    pub typography: TypographyComputedStyle,
    pub transform: Vec<ComputedTransformOp>,
    pub container: ContainerComputedStyle,
    pub transitions: Vec<TransitionSpec>,
    pub animations: Vec<AnimationSpec>,
    pub specified_custom_props: CustomPropertyMap,
    /// Deferred mixed `(px, percent)` linear combinations from `calc(...)` on percentage-capable properties.
    pub deferred_calc_lengths: HashMap<PropertyId, (f32, f32)>,
}

impl Default for ResolvedStyle {
    fn default() -> Self {
        Self {
            base: ComputedStyle::default(),
            border_style: EdgeSizes::all(BorderStyle::None),
            border_radius: CornerRadii::default(),
            visibility: VisibilityMode::Visible,
            flex: FlexComputedStyle::default(),
            grid: GridComputedStyle::default(),
            typography: TypographyComputedStyle::default(),
            transform: Vec::new(),
            container: ContainerComputedStyle::default(),
            transitions: Vec::new(),
            animations: Vec::new(),
            specified_custom_props: CustomPropertyMap::new(),
            deferred_calc_lengths: HashMap::new(),
        }
    }
}

impl ResolvedStyle {
    /// Constructs an initial style where `border-*-color` defaults to `currentColor` (`base.color`).
    pub fn initial_root() -> Self {
        let mut s = Self::default();
        s.base.border_color = EdgeSizes::all(s.base.color);
        s
    }

    /// Constructs the initial inherited baseline for a child element given `parent`.
    pub fn inherit_from(parent: &ResolvedStyle) -> Self {
        let mut s = Self::initial_root();
        s.base.writing_mode = parent.base.writing_mode;
        s.base.direction = parent.base.direction;
        s.base.color = parent.base.color;
        s.base.border_color = EdgeSizes::all(parent.base.color);
        s.base.font_size_px = parent.base.font_size_px;
        s.base.line_height_px = parent.base.line_height_px;
        s.visibility = parent.visibility;
        s.typography = parent.typography.clone();
        s
    }
}

/// Document-wide computed style cache implementing frozen `browser_abi::style::StyleResolver`.
#[derive(Clone, Debug, Default)]
pub struct DocumentStyleCache {
    pub styles: BTreeMap<NodeId, ResolvedStyle>,
    pub property_registry: PropertyRegistry,
    pub keyframe_registry: KeyframeRegistry,
}

impl DocumentStyleCache {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn resolved_style(&self, node: NodeId) -> Option<&ResolvedStyle> {
        self.styles.get(&node)
    }

    /// Resolves computed styles for every element in `tree` via an iterative pre-order DFS
    /// with a `CountingAncestorBloom` filter.
    pub fn resolve_document<T: DomTreeView>(
        &mut self,
        tree: &T,
        stylesheets: &[&CollectedStylesheet],
        media: &MediaEnvironment,
        container_ctx: &dyn ContainerQueryContext,
        active_overrides: Option<&ActiveOverrideSet>,
    ) {
        self.styles.clear();
        self.property_registry = merge_property_registries(stylesheets);
        self.keyframe_registry = merge_keyframe_registries(stylesheets);

        let Some(doc_el) = tree.document_element() else {
            return;
        };

        let engine = CascadeEngine::new();
        let mut bloom = CountingAncestorBloom::new();

        enum WalkStep {
            Enter(NodeId),
            Exit(NodeId),
        }

        let mut stack = vec![WalkStep::Enter(doc_el)];
        let mut root_font_size_px = 16.0f32;
        let mut root_line_height_px = 19.2f32;

        while let Some(step) = stack.pop() {
            match step {
                WalkStep::Exit(nid) => {
                    if let Some(el) = tree.element(nid) {
                        bloom.pop_element(el);
                    }
                }
                WalkStep::Enter(nid) => {
                    let Some(el) = tree.element(nid) else {
                        continue;
                    };
                    let parent_style = el
                        .parent_element()
                        .and_then(|pid| self.styles.get(&pid))
                        .cloned();
                    let ancestor_filter = bloom.as_filter();
                    let cascade_map = engine.collect_element_cascade(
                        tree,
                        nid,
                        stylesheets,
                        Some(&ancestor_filter),
                        container_ctx,
                        active_overrides,
                        None,
                        None,
                    );

                    let resolved = resolve_element_from_cascade(
                        &cascade_map,
                        parent_style.as_ref(),
                        root_font_size_px,
                        root_line_height_px,
                        media,
                        &self.property_registry,
                        &self.keyframe_registry,
                    );

                    if nid == doc_el {
                        root_font_size_px = resolved.base.font_size_px;
                        root_line_height_px = resolved.base.line_height_px;
                    }
                    self.styles.insert(nid, resolved);

                    let mut children = Vec::new();
                    let mut c = el.first_child_element();
                    while let Some(cid) = c {
                        children.push(cid);
                        c = tree.element(cid).and_then(DomElement::next_sibling_element);
                    }
                    if !children.is_empty() {
                        bloom.push_element(el);
                        stack.push(WalkStep::Exit(nid));
                        for cid in children.into_iter().rev() {
                            stack.push(WalkStep::Enter(cid));
                        }
                    }
                }
            }
        }
    }

    /// Resolves computed style for a pseudo-element (e.g. `::before`, `::after`, `::marker`)
    /// inheriting from the originating element's cached `ResolvedStyle`.
    pub fn resolve_pseudo_element_style<T: DomTreeView>(
        &self,
        tree: &T,
        node_id: NodeId,
        pseudo: &PseudoElement,
        stylesheets: &[&CollectedStylesheet],
        media: &MediaEnvironment,
        container_ctx: &dyn ContainerQueryContext,
    ) -> Option<ResolvedStyle> {
        let parent_style = self.styles.get(&node_id)?;
        let root_style = tree.document_element().and_then(|id| self.styles.get(&id));
        let root_font_size_px = root_style.map(|s| s.base.font_size_px).unwrap_or(16.0);
        let root_line_height_px = root_style.map(|s| s.base.line_height_px).unwrap_or(19.2);

        let engine = CascadeEngine::new();
        let cascade_map = engine.collect_element_cascade(
            tree,
            node_id,
            stylesheets,
            None,
            container_ctx,
            None,
            Some(pseudo),
            None,
        );
        if cascade_map.properties.is_empty() && cascade_map.custom_properties.is_empty() {
            return None;
        }
        Some(resolve_element_from_cascade(
            &cascade_map,
            Some(parent_style),
            root_font_size_px,
            root_line_height_px,
            media,
            &self.property_registry,
            &self.keyframe_registry,
        ))
    }
}

impl StyleResolver for DocumentStyleCache {
    fn resolve_element_style(&self, node: NodeId) -> Option<ComputedStyle> {
        self.styles.get(&node).map(|r| r.base.clone())
    }

    fn custom_property(&self, node: NodeId, name: &str) -> Option<&str> {
        self.styles
            .get(&node)
            .and_then(|r| r.base.custom_properties.get(name))
            .map(String::as_str)
    }
}

fn merge_property_registries(stylesheets: &[&CollectedStylesheet]) -> PropertyRegistry {
    let mut best: BTreeMap<
        String,
        (
            Origin,
            u32,
            usize,
            u64,
            &crate::custom_props::RegisteredPropertyDescriptor,
        ),
    > = BTreeMap::new();
    for (sheet_idx, sheet) in stylesheets.iter().enumerate() {
        for reg in &sheet.properties {
            let key = (reg.origin, reg.layer_rank, sheet_idx, reg.source_order);
            let replace = match best.get(&reg.descriptor.name) {
                None => true,
                Some((o, lr, si, so, _)) => key >= (*o, *lr, *si, *so),
            };
            if replace {
                best.insert(
                    reg.descriptor.name.clone(),
                    (
                        reg.origin,
                        reg.layer_rank,
                        sheet_idx,
                        reg.source_order,
                        &reg.descriptor,
                    ),
                );
            }
        }
    }
    let mut registry = PropertyRegistry::default();
    for (name, (_, _, _, _, desc)) in best {
        registry.descriptors.insert(name, desc.clone());
    }
    registry
}

fn merge_keyframe_registries(stylesheets: &[&CollectedStylesheet]) -> KeyframeRegistry {
    let mut reg = KeyframeRegistry::new();
    for (sheet_idx, sheet) in stylesheets.iter().enumerate() {
        for kf in &sheet.keyframes {
            let mut cloned = kf.rule.clone();
            cloned.source_order = ((sheet_idx as u64) << 32) | (cloned.source_order & 0xFFFF_FFFF);
            reg.register(cloned);
        }
    }
    reg
}

enum ResolvedCandidate {
    Value(Box<SpecifiedPropertyValue>),
    Unset,
    Initial,
    Inherit,
}

fn resolve_candidate_stack(
    candidates: &[PropertyCandidate],
    custom_props: &CustomPropertyMap,
    property: &PropertyId,
) -> ResolvedCandidate {
    if candidates.is_empty() {
        return ResolvedCandidate::Unset;
    }
    let mut idx = 0usize;
    while idx < candidates.len() {
        let cand = &candidates[idx];
        let spec_val = if cand.is_pending_substitution {
            let Some(raw) = &cand.raw_tokens else {
                return ResolvedCandidate::Unset;
            };
            match substitute_vars_in_declaration(raw, custom_props) {
                SubstitutionOutcome::InvalidAtComputedValueTime => {
                    // IACVT falls back directly to unset (inherited/initial), NOT lower cascade candidates.
                    return ResolvedCandidate::Unset;
                }
                SubstitutionOutcome::CssWideKeyword(kw) => SpecifiedPropertyValue::CssWide(kw),
                SubstitutionOutcome::Substituted(toks) => {
                    match parse_longhand_value(property, &toks) {
                        Ok(v) => v,
                        Err(()) => return ResolvedCandidate::Unset,
                    }
                }
            }
        } else {
            cand.value.clone()
        };

        match spec_val {
            SpecifiedPropertyValue::CssWide(CssWideKeyword::Initial) => {
                return ResolvedCandidate::Initial;
            }
            SpecifiedPropertyValue::CssWide(CssWideKeyword::Inherit) => {
                return ResolvedCandidate::Inherit;
            }
            SpecifiedPropertyValue::CssWide(CssWideKeyword::Unset) => {
                return ResolvedCandidate::Unset;
            }
            SpecifiedPropertyValue::CssWide(
                kw @ (CssWideKeyword::Revert | CssWideKeyword::RevertLayer),
            ) => {
                if let Some(next_idx) = ElementCascadeMap::rollback_index(candidates, idx, kw) {
                    idx = next_idx;
                    continue;
                }
                return ResolvedCandidate::Unset;
            }
            SpecifiedPropertyValue::PendingSubstitution => return ResolvedCandidate::Unset,
            other => return ResolvedCandidate::Value(Box::new(other)),
        }
    }
    ResolvedCandidate::Unset
}

fn resolve_element_from_cascade(
    cascade: &ElementCascadeMap,
    parent: Option<&ResolvedStyle>,
    root_font_size_px: f32,
    root_line_height_px: f32,
    media: &MediaEnvironment,
    property_registry: &PropertyRegistry,
    keyframe_registry: &KeyframeRegistry,
) -> ResolvedStyle {
    let mut out = match parent {
        Some(p) => ResolvedStyle::inherit_from(p),
        None => ResolvedStyle::initial_root(),
    };

    // Phase 1: Custom Properties (`--*`)
    let empty_custom = CustomPropertyMap::new();
    let parent_custom = parent
        .map(|p| &p.specified_custom_props)
        .unwrap_or(&empty_custom);
    let custom_map =
        resolve_custom_properties(&cascade.custom_properties, parent_custom, property_registry);
    for (name, val) in &custom_map {
        if !matches!(
            val,
            crate::custom_props::CustomPropertyValue::GuaranteedInvalid
        ) {
            out.base
                .custom_properties
                .insert(name.clone(), serialize_custom_property(val));
        }
    }
    out.specified_custom_props = custom_map;

    let parent_font_size = parent.map(|p| p.base.font_size_px).unwrap_or(16.0);
    let parent_color = parent.map(|p| p.base.color).unwrap_or(RgbaColor::BLACK);

    // Phase 1b: Prerequisites (`writing-mode`, `direction`, `font-size`, `line-height`, `color`)
    let mut ctx = ValueEvalContext {
        viewport_width_px: media.viewport_width_px,
        viewport_height_px: media.viewport_height_px,
        root_font_size_px,
        element_font_size_px: parent_font_size,
        parent_font_size_px: parent_font_size,
        root_line_height_px,
        element_line_height_px: parent.map(|p| p.base.line_height_px).unwrap_or(19.2),
        ch_advance_px: 0.5 * parent_font_size,
        ex_height_px: 0.5 * parent_font_size,
        cap_height_px: 0.7 * parent_font_size,
        ic_advance_px: parent_font_size,
        writing_mode: out.base.writing_mode,
        direction: out.base.direction,
        current_color: parent_color,
        is_visited_link: false,
        is_dark_color_scheme: matches!(
            media.prefers_color_scheme,
            crate::media_supports::ColorSchemePreference::Dark
        ),
    };

    // Resolve `writing-mode` & `direction`
    apply_single_property(&PropertyId::WritingMode, cascade, parent, &ctx, &mut out);
    apply_single_property(&PropertyId::Direction, cascade, parent, &ctx, &mut out);
    ctx.writing_mode = out.base.writing_mode;
    ctx.direction = out.base.direction;

    // Resolve `font-size`
    apply_single_property(&PropertyId::FontSize, cascade, parent, &ctx, &mut out);
    ctx.element_font_size_px = out.base.font_size_px;
    ctx.ch_advance_px = 0.5 * out.base.font_size_px;
    ctx.ex_height_px = 0.5 * out.base.font_size_px;
    ctx.cap_height_px = 0.7 * out.base.font_size_px;
    ctx.ic_advance_px = out.base.font_size_px;

    // Resolve `line-height`
    apply_single_property(&PropertyId::LineHeight, cascade, parent, &ctx, &mut out);
    ctx.element_line_height_px = out.base.line_height_px;

    // Resolve `color` (note: `color: currentColor` resolves against parent color!)
    apply_single_property(&PropertyId::Color, cascade, parent, &ctx, &mut out);
    ctx.current_color = out.base.color;

    // Phase 2: All remaining standard properties
    for pid in ALL_STANDARD_PROPERTIES {
        if matches!(
            pid,
            PropertyId::WritingMode
                | PropertyId::Direction
                | PropertyId::FontSize
                | PropertyId::LineHeight
                | PropertyId::Color
        ) {
            continue;
        }
        apply_single_property(pid, cascade, parent, &ctx, &mut out);
    }

    // Apply initial `@keyframes` overrides if `animation` names active rules in `keyframe_registry`.
    if !out.animations.is_empty() && !keyframe_registry.rules.is_empty() {
        let anim_rank = origin_importance_rank(Origin::Animation, false);
        for spec in out.animations.clone() {
            if let Some(kf) = keyframe_registry.get(&spec.name)
                && let Some(progress) = initial_animation_progress(&spec)
            {
                let sampled =
                    sample_keyframe_declarations(kf, progress, &out.specified_custom_props);
                for (pid, val) in sampled {
                    let top_rank = cascade
                        .candidates(&pid)
                        .first()
                        .map(|c| c.key.origin_importance)
                        .unwrap_or(0);
                    if top_rank > anim_rank {
                        continue;
                    }
                    apply_resolved_specified_value(
                        &pid,
                        ResolvedCandidate::Value(Box::new(val)),
                        parent,
                        &ctx,
                        &mut out,
                    );
                    if pid == PropertyId::Color {
                        ctx.current_color = out.base.color;
                    }
                }
            }
        }
    }

    // CSS Backgrounds & Borders 3 §3.3: `border-style: none | hidden` forces computed `border-width` to 0.
    if matches!(
        out.border_style.top,
        BorderStyle::None | BorderStyle::Hidden
    ) {
        out.base.border_width.top = 0.0;
    }
    if matches!(
        out.border_style.right,
        BorderStyle::None | BorderStyle::Hidden
    ) {
        out.base.border_width.right = 0.0;
    }
    if matches!(
        out.border_style.bottom,
        BorderStyle::None | BorderStyle::Hidden
    ) {
        out.base.border_width.bottom = 0.0;
    }
    if matches!(
        out.border_style.left,
        BorderStyle::None | BorderStyle::Hidden
    ) {
        out.base.border_width.left = 0.0;
    }

    out
}

fn apply_single_property(
    pid: &PropertyId,
    cascade: &ElementCascadeMap,
    parent: Option<&ResolvedStyle>,
    ctx: &ValueEvalContext,
    out: &mut ResolvedStyle,
) {
    let resolved =
        resolve_candidate_stack(cascade.candidates(pid), &out.specified_custom_props, pid);
    apply_resolved_specified_value(pid, resolved, parent, ctx, out);
}

fn apply_resolved_specified_value(
    pid: &PropertyId,
    resolved: ResolvedCandidate,
    parent: Option<&ResolvedStyle>,
    ctx: &ValueEvalContext,
    out: &mut ResolvedStyle,
) {
    let meta = property_metadata(pid);
    match resolved {
        ResolvedCandidate::Initial => apply_initial_property(pid, ctx, out),
        ResolvedCandidate::Inherit => {
            if let Some(p) = parent {
                copy_property_from_parent(pid, p, out);
            } else {
                apply_initial_property(pid, ctx, out);
            }
        }
        ResolvedCandidate::Unset => {
            if meta.inherited {
                if let Some(p) = parent {
                    copy_property_from_parent(pid, p, out);
                } else {
                    apply_initial_property(pid, ctx, out);
                }
            } else {
                apply_initial_property(pid, ctx, out);
            }
        }
        ResolvedCandidate::Value(val) => apply_typed_value(pid, *val, ctx, out),
    }
}

fn apply_initial_property(pid: &PropertyId, ctx: &ValueEvalContext, out: &mut ResolvedStyle) {
    let init = ResolvedStyle::initial_root();
    match pid {
        PropertyId::Display => out.base.display = init.base.display,
        PropertyId::Position => out.base.position = init.base.position,
        PropertyId::Top => out.base.inset.top = init.base.inset.top,
        PropertyId::Right => out.base.inset.right = init.base.inset.right,
        PropertyId::Bottom => out.base.inset.bottom = init.base.inset.bottom,
        PropertyId::Left => out.base.inset.left = init.base.inset.left,
        PropertyId::Float => out.base.float = init.base.float,
        PropertyId::Clear => out.base.clear = init.base.clear,
        PropertyId::BoxSizing => out.base.box_sizing = init.base.box_sizing,
        PropertyId::Width => out.base.width = init.base.width,
        PropertyId::Height => out.base.height = init.base.height,
        PropertyId::MinWidth => out.base.min_width = init.base.min_width,
        PropertyId::MinHeight => out.base.min_height = init.base.min_height,
        PropertyId::MaxWidth => out.base.max_width = init.base.max_width,
        PropertyId::MaxHeight => out.base.max_height = init.base.max_height,
        PropertyId::MarginTop => out.base.margin.top = init.base.margin.top,
        PropertyId::MarginRight => out.base.margin.right = init.base.margin.right,
        PropertyId::MarginBottom => out.base.margin.bottom = init.base.margin.bottom,
        PropertyId::MarginLeft => out.base.margin.left = init.base.margin.left,
        PropertyId::PaddingTop => out.base.padding.top = init.base.padding.top,
        PropertyId::PaddingRight => out.base.padding.right = init.base.padding.right,
        PropertyId::PaddingBottom => out.base.padding.bottom = init.base.padding.bottom,
        PropertyId::PaddingLeft => out.base.padding.left = init.base.padding.left,
        PropertyId::BorderTopWidth => out.base.border_width.top = 3.0, // medium
        PropertyId::BorderRightWidth => out.base.border_width.right = 3.0,
        PropertyId::BorderBottomWidth => out.base.border_width.bottom = 3.0,
        PropertyId::BorderLeftWidth => out.base.border_width.left = 3.0,
        PropertyId::BorderTopColor => out.base.border_color.top = ctx.current_color,
        PropertyId::BorderRightColor => out.base.border_color.right = ctx.current_color,
        PropertyId::BorderBottomColor => out.base.border_color.bottom = ctx.current_color,
        PropertyId::BorderLeftColor => out.base.border_color.left = ctx.current_color,
        PropertyId::BorderTopStyle => out.border_style.top = BorderStyle::None,
        PropertyId::BorderRightStyle => out.border_style.right = BorderStyle::None,
        PropertyId::BorderBottomStyle => out.border_style.bottom = BorderStyle::None,
        PropertyId::BorderLeftStyle => out.border_style.left = BorderStyle::None,
        PropertyId::BorderRadius => out.border_radius = CornerRadii::default(),
        PropertyId::FlexDirection => out.flex.direction = init.flex.direction,
        PropertyId::FlexWrap => out.flex.wrap = init.flex.wrap,
        PropertyId::FlexGrow => out.flex.grow = init.flex.grow,
        PropertyId::FlexShrink => out.flex.shrink = init.flex.shrink,
        PropertyId::FlexBasis => {
            out.flex.basis = LengthPercentageAuto::Auto;
            out.flex.basis_is_content = false;
        }
        PropertyId::JustifyContent => out.flex.justify_content = init.flex.justify_content,
        PropertyId::AlignItems => out.flex.align_items = init.flex.align_items,
        PropertyId::AlignSelf => out.flex.align_self = None,
        PropertyId::AlignContent => out.flex.align_content = init.flex.align_content,
        PropertyId::RowGap => out.flex.row_gap = None,
        PropertyId::ColumnGap => out.flex.column_gap = None,
        PropertyId::Order => out.flex.order = 0,
        PropertyId::GridTemplateColumns => out.grid.template_columns = GridTrackList::None,
        PropertyId::GridTemplateRows => out.grid.template_rows = GridTrackList::None,
        PropertyId::GridAutoFlow => out.grid.auto_flow = GridAutoFlow::Row,
        PropertyId::GridAutoColumns => out.grid.auto_columns = GridTrackList::None,
        PropertyId::GridAutoRows => out.grid.auto_rows = GridTrackList::None,
        PropertyId::GridColumnStart => out.grid.column_start = GridLine::Auto,
        PropertyId::GridColumnEnd => out.grid.column_end = GridLine::Auto,
        PropertyId::GridRowStart => out.grid.row_start = GridLine::Auto,
        PropertyId::GridRowEnd => out.grid.row_end = GridLine::Auto,
        PropertyId::FontFamily => out.typography.font_family.clear(),
        PropertyId::FontSize => out.base.font_size_px = 16.0,
        PropertyId::FontWeight => out.typography.font_weight = 400,
        PropertyId::FontStyle => out.typography.font_style = FontStyleMode::Normal,
        PropertyId::LineHeight => out.base.line_height_px = out.base.font_size_px * 1.2,
        PropertyId::TextAlign => out.typography.text_align = TextAlignMode::Start,
        PropertyId::WhiteSpace => out.typography.white_space = WhiteSpaceMode::Normal,
        PropertyId::WritingMode => out.base.writing_mode = WritingMode::HorizontalTb,
        PropertyId::Direction => out.base.direction = TextDirection::Ltr,
        PropertyId::Color => out.base.color = RgbaColor::BLACK,
        PropertyId::BackgroundColor => out.base.background_color = RgbaColor::TRANSPARENT,
        PropertyId::Opacity => out.base.opacity = 1.0,
        PropertyId::OverflowX => out.base.overflow_x = OverflowMode::Visible,
        PropertyId::OverflowY => out.base.overflow_y = OverflowMode::Visible,
        PropertyId::ZIndex => out.base.z_index = None,
        PropertyId::Visibility => out.visibility = VisibilityMode::Visible,
        PropertyId::Transform => out.transform.clear(),
        PropertyId::Transition => out.transitions.clear(),
        PropertyId::Animation => out.animations.clear(),
        PropertyId::Custom(_) => {}
    }
}

fn copy_property_from_parent(pid: &PropertyId, p: &ResolvedStyle, out: &mut ResolvedStyle) {
    match pid {
        PropertyId::Display => out.base.display = p.base.display,
        PropertyId::Position => out.base.position = p.base.position,
        PropertyId::Top => out.base.inset.top = p.base.inset.top,
        PropertyId::Right => out.base.inset.right = p.base.inset.right,
        PropertyId::Bottom => out.base.inset.bottom = p.base.inset.bottom,
        PropertyId::Left => out.base.inset.left = p.base.inset.left,
        PropertyId::Float => out.base.float = p.base.float,
        PropertyId::Clear => out.base.clear = p.base.clear,
        PropertyId::BoxSizing => out.base.box_sizing = p.base.box_sizing,
        PropertyId::Width => out.base.width = p.base.width,
        PropertyId::Height => out.base.height = p.base.height,
        PropertyId::MinWidth => out.base.min_width = p.base.min_width,
        PropertyId::MinHeight => out.base.min_height = p.base.min_height,
        PropertyId::MaxWidth => out.base.max_width = p.base.max_width,
        PropertyId::MaxHeight => out.base.max_height = p.base.max_height,
        PropertyId::MarginTop => out.base.margin.top = p.base.margin.top,
        PropertyId::MarginRight => out.base.margin.right = p.base.margin.right,
        PropertyId::MarginBottom => out.base.margin.bottom = p.base.margin.bottom,
        PropertyId::MarginLeft => out.base.margin.left = p.base.margin.left,
        PropertyId::PaddingTop => out.base.padding.top = p.base.padding.top,
        PropertyId::PaddingRight => out.base.padding.right = p.base.padding.right,
        PropertyId::PaddingBottom => out.base.padding.bottom = p.base.padding.bottom,
        PropertyId::PaddingLeft => out.base.padding.left = p.base.padding.left,
        PropertyId::BorderTopWidth => out.base.border_width.top = p.base.border_width.top,
        PropertyId::BorderRightWidth => out.base.border_width.right = p.base.border_width.right,
        PropertyId::BorderBottomWidth => out.base.border_width.bottom = p.base.border_width.bottom,
        PropertyId::BorderLeftWidth => out.base.border_width.left = p.base.border_width.left,
        PropertyId::BorderTopColor => out.base.border_color.top = p.base.border_color.top,
        PropertyId::BorderRightColor => out.base.border_color.right = p.base.border_color.right,
        PropertyId::BorderBottomColor => out.base.border_color.bottom = p.base.border_color.bottom,
        PropertyId::BorderLeftColor => out.base.border_color.left = p.base.border_color.left,
        PropertyId::BorderTopStyle => out.border_style.top = p.border_style.top,
        PropertyId::BorderRightStyle => out.border_style.right = p.border_style.right,
        PropertyId::BorderBottomStyle => out.border_style.bottom = p.border_style.bottom,
        PropertyId::BorderLeftStyle => out.border_style.left = p.border_style.left,
        PropertyId::BorderRadius => out.border_radius = p.border_radius,
        PropertyId::FlexDirection => out.flex.direction = p.flex.direction,
        PropertyId::FlexWrap => out.flex.wrap = p.flex.wrap,
        PropertyId::FlexGrow => out.flex.grow = p.flex.grow,
        PropertyId::FlexShrink => out.flex.shrink = p.flex.shrink,
        PropertyId::FlexBasis => {
            out.flex.basis = p.flex.basis;
            out.flex.basis_is_content = p.flex.basis_is_content;
        }
        PropertyId::JustifyContent => out.flex.justify_content = p.flex.justify_content,
        PropertyId::AlignItems => out.flex.align_items = p.flex.align_items,
        PropertyId::AlignSelf => out.flex.align_self = p.flex.align_self,
        PropertyId::AlignContent => out.flex.align_content = p.flex.align_content,
        PropertyId::RowGap => out.flex.row_gap = p.flex.row_gap,
        PropertyId::ColumnGap => out.flex.column_gap = p.flex.column_gap,
        PropertyId::Order => out.flex.order = p.flex.order,
        PropertyId::GridTemplateColumns => {
            out.grid.template_columns = p.grid.template_columns.clone();
        }
        PropertyId::GridTemplateRows => out.grid.template_rows = p.grid.template_rows.clone(),
        PropertyId::GridAutoFlow => out.grid.auto_flow = p.grid.auto_flow,
        PropertyId::GridAutoColumns => out.grid.auto_columns = p.grid.auto_columns.clone(),
        PropertyId::GridAutoRows => out.grid.auto_rows = p.grid.auto_rows.clone(),
        PropertyId::GridColumnStart => out.grid.column_start = p.grid.column_start.clone(),
        PropertyId::GridColumnEnd => out.grid.column_end = p.grid.column_end.clone(),
        PropertyId::GridRowStart => out.grid.row_start = p.grid.row_start.clone(),
        PropertyId::GridRowEnd => out.grid.row_end = p.grid.row_end.clone(),
        PropertyId::FontFamily => out.typography.font_family = p.typography.font_family.clone(),
        PropertyId::FontSize => out.base.font_size_px = p.base.font_size_px,
        PropertyId::FontWeight => out.typography.font_weight = p.typography.font_weight,
        PropertyId::FontStyle => out.typography.font_style = p.typography.font_style,
        PropertyId::LineHeight => out.base.line_height_px = p.base.line_height_px,
        PropertyId::TextAlign => out.typography.text_align = p.typography.text_align,
        PropertyId::WhiteSpace => out.typography.white_space = p.typography.white_space,
        PropertyId::WritingMode => out.base.writing_mode = p.base.writing_mode,
        PropertyId::Direction => out.base.direction = p.base.direction,
        PropertyId::Color => out.base.color = p.base.color,
        PropertyId::BackgroundColor => out.base.background_color = p.base.background_color,
        PropertyId::Opacity => out.base.opacity = p.base.opacity,
        PropertyId::OverflowX => out.base.overflow_x = p.base.overflow_x,
        PropertyId::OverflowY => out.base.overflow_y = p.base.overflow_y,
        PropertyId::ZIndex => out.base.z_index = p.base.z_index,
        PropertyId::Visibility => out.visibility = p.visibility,
        PropertyId::Transform => out.transform = p.transform.clone(),
        PropertyId::Transition => out.transitions = p.transitions.clone(),
        PropertyId::Animation => out.animations = p.animations.clone(),
        PropertyId::Custom(_) => {}
    }
}

fn apply_typed_value(
    pid: &PropertyId,
    val: SpecifiedPropertyValue,
    ctx: &ValueEvalContext,
    out: &mut ResolvedStyle,
) {
    match (pid, val) {
        (PropertyId::Display, SpecifiedPropertyValue::Display(m)) => out.base.display = m,
        (PropertyId::Position, SpecifiedPropertyValue::Position(m)) => out.base.position = m,
        (PropertyId::Float, SpecifiedPropertyValue::Float(m)) => out.base.float = m,
        (PropertyId::Clear, SpecifiedPropertyValue::Clear(m)) => out.base.clear = m,
        (PropertyId::BoxSizing, SpecifiedPropertyValue::BoxSizing(m)) => out.base.box_sizing = m,
        (PropertyId::OverflowX, SpecifiedPropertyValue::Overflow(m)) => out.base.overflow_x = m,
        (PropertyId::OverflowY, SpecifiedPropertyValue::Overflow(m)) => out.base.overflow_y = m,
        (PropertyId::WritingMode, SpecifiedPropertyValue::WritingMode(m)) => {
            out.base.writing_mode = m;
        }
        (PropertyId::Direction, SpecifiedPropertyValue::Direction(m)) => out.base.direction = m,

        (PropertyId::Top, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.inset.top = eval_lpa(pid, &v, ctx, false, out);
        }
        (PropertyId::Right, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.inset.right = eval_lpa(pid, &v, ctx, false, out);
        }
        (PropertyId::Bottom, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.inset.bottom = eval_lpa(pid, &v, ctx, false, out);
        }
        (PropertyId::Left, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.inset.left = eval_lpa(pid, &v, ctx, false, out);
        }

        (PropertyId::Width, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.width = eval_lpa(pid, &v, ctx, true, out);
        }
        (PropertyId::Height, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.height = eval_lpa(pid, &v, ctx, true, out);
        }
        (PropertyId::MinWidth, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.min_width = eval_lpa(pid, &v, ctx, true, out);
        }
        (PropertyId::MinHeight, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.min_height = eval_lpa(pid, &v, ctx, true, out);
        }
        (PropertyId::MaxWidth, SpecifiedPropertyValue::LengthPercentageNone(v)) => {
            out.base.max_width = eval_lpn(pid, &v, ctx, out);
        }
        (PropertyId::MaxHeight, SpecifiedPropertyValue::LengthPercentageNone(v)) => {
            out.base.max_height = eval_lpn(pid, &v, ctx, out);
        }

        (PropertyId::MarginTop, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.margin.top = eval_lpa(pid, &v, ctx, false, out);
        }
        (PropertyId::MarginRight, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.margin.right = eval_lpa(pid, &v, ctx, false, out);
        }
        (PropertyId::MarginBottom, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.margin.bottom = eval_lpa(pid, &v, ctx, false, out);
        }
        (PropertyId::MarginLeft, SpecifiedPropertyValue::LengthPercentageAuto(v)) => {
            out.base.margin.left = eval_lpa(pid, &v, ctx, false, out);
        }

        (PropertyId::PaddingTop, SpecifiedPropertyValue::LengthPercentage(v)) => {
            out.base.padding.top = eval_lp_px(&v, ctx, true);
        }
        (PropertyId::PaddingRight, SpecifiedPropertyValue::LengthPercentage(v)) => {
            out.base.padding.right = eval_lp_px(&v, ctx, true);
        }
        (PropertyId::PaddingBottom, SpecifiedPropertyValue::LengthPercentage(v)) => {
            out.base.padding.bottom = eval_lp_px(&v, ctx, true);
        }
        (PropertyId::PaddingLeft, SpecifiedPropertyValue::LengthPercentage(v)) => {
            out.base.padding.left = eval_lp_px(&v, ctx, true);
        }

        (PropertyId::BorderTopWidth, SpecifiedPropertyValue::BorderWidth(w)) => {
            out.base.border_width.top = eval_border_width(&w, ctx);
        }
        (PropertyId::BorderRightWidth, SpecifiedPropertyValue::BorderWidth(w)) => {
            out.base.border_width.right = eval_border_width(&w, ctx);
        }
        (PropertyId::BorderBottomWidth, SpecifiedPropertyValue::BorderWidth(w)) => {
            out.base.border_width.bottom = eval_border_width(&w, ctx);
        }
        (PropertyId::BorderLeftWidth, SpecifiedPropertyValue::BorderWidth(w)) => {
            out.base.border_width.left = eval_border_width(&w, ctx);
        }

        (PropertyId::BorderTopColor, SpecifiedPropertyValue::Color(c)) => {
            out.base.border_color.top = resolve_color(&c, ctx);
        }
        (PropertyId::BorderRightColor, SpecifiedPropertyValue::Color(c)) => {
            out.base.border_color.right = resolve_color(&c, ctx);
        }
        (PropertyId::BorderBottomColor, SpecifiedPropertyValue::Color(c)) => {
            out.base.border_color.bottom = resolve_color(&c, ctx);
        }
        (PropertyId::BorderLeftColor, SpecifiedPropertyValue::Color(c)) => {
            out.base.border_color.left = resolve_color(&c, ctx);
        }

        (PropertyId::BorderTopStyle, SpecifiedPropertyValue::BorderStyle(s)) => {
            out.border_style.top = s;
        }
        (PropertyId::BorderRightStyle, SpecifiedPropertyValue::BorderStyle(s)) => {
            out.border_style.right = s;
        }
        (PropertyId::BorderBottomStyle, SpecifiedPropertyValue::BorderStyle(s)) => {
            out.border_style.bottom = s;
        }
        (PropertyId::BorderLeftStyle, SpecifiedPropertyValue::BorderStyle(s)) => {
            out.border_style.left = s;
        }

        (PropertyId::BorderRadius, SpecifiedPropertyValue::BorderRadius(br)) => {
            out.border_radius = resolve_border_radius(&br, ctx);
        }

        (PropertyId::Color, SpecifiedPropertyValue::Color(c)) => {
            out.base.color = match c {
                CssColor::CurrentColor => ctx.current_color,
                other => resolve_color(&other, ctx),
            };
        }
        (PropertyId::BackgroundColor, SpecifiedPropertyValue::Color(c)) => {
            out.base.background_color = resolve_color(&c, ctx);
        }
        (PropertyId::Opacity, SpecifiedPropertyValue::Number(n)) => {
            out.base.opacity = eval_number(&n, ctx).clamp(0.0, 1.0);
        }
        (PropertyId::ZIndex, SpecifiedPropertyValue::ZIndex(z)) => {
            out.base.z_index = match z {
                SpecifiedZIndex::Auto => None,
                SpecifiedZIndex::Integer(i) => Some(eval_integer(&i, ctx)),
            };
        }

        (PropertyId::FontFamily, SpecifiedPropertyValue::FontFamily(f)) => {
            out.typography.font_family = f;
        }
        (PropertyId::FontSize, SpecifiedPropertyValue::FontSize(fs)) => {
            out.base.font_size_px = eval_font_size(&fs, ctx);
        }
        (PropertyId::FontWeight, SpecifiedPropertyValue::FontWeight(fw)) => {
            out.typography.font_weight = match fw {
                FontWeight::Normal => 400,
                FontWeight::Bold => 700,
                FontWeight::Bolder => bolder_weight(out.typography.font_weight),
                FontWeight::Lighter => lighter_weight(out.typography.font_weight),
                FontWeight::Number(n) => n.round().clamp(1.0, 1000.0) as u16,
            };
        }
        (PropertyId::FontStyle, SpecifiedPropertyValue::FontStyle(fs)) => {
            out.typography.font_style = fs;
        }
        (PropertyId::LineHeight, SpecifiedPropertyValue::LineHeight(lh)) => {
            out.base.line_height_px = eval_line_height(&lh, ctx);
        }
        (PropertyId::TextAlign, SpecifiedPropertyValue::TextAlign(ta)) => {
            out.typography.text_align = ta;
        }
        (PropertyId::WhiteSpace, SpecifiedPropertyValue::WhiteSpace(ws)) => {
            out.typography.white_space = ws;
        }
        (PropertyId::Visibility, SpecifiedPropertyValue::Visibility(v)) => {
            out.visibility = v;
        }

        (PropertyId::FlexDirection, SpecifiedPropertyValue::FlexDirection(d)) => {
            out.flex.direction = d;
        }
        (PropertyId::FlexWrap, SpecifiedPropertyValue::FlexWrap(w)) => {
            out.flex.wrap = w;
        }
        (PropertyId::FlexGrow, SpecifiedPropertyValue::Number(n)) => {
            out.flex.grow = eval_number(&n, ctx).max(0.0);
        }
        (PropertyId::FlexShrink, SpecifiedPropertyValue::Number(n)) => {
            out.flex.shrink = eval_number(&n, ctx).max(0.0);
        }
        (PropertyId::FlexBasis, SpecifiedPropertyValue::FlexBasis(fb)) => match fb {
            SpecifiedFlexBasis::Auto => {
                out.flex.basis = LengthPercentageAuto::Auto;
                out.flex.basis_is_content = false;
            }
            SpecifiedFlexBasis::Content => {
                out.flex.basis = LengthPercentageAuto::Auto;
                out.flex.basis_is_content = true;
            }
            SpecifiedFlexBasis::LengthPercentage(lp) => {
                out.flex.basis = eval_lp(pid, &lp, ctx, true, out);
                out.flex.basis_is_content = false;
            }
        },
        (PropertyId::JustifyContent, SpecifiedPropertyValue::JustifyContent(j)) => {
            out.flex.justify_content = j;
        }
        (PropertyId::AlignItems, SpecifiedPropertyValue::AlignItems(a)) => {
            out.flex.align_items = a;
        }
        (PropertyId::AlignSelf, SpecifiedPropertyValue::AlignSelf(a)) => {
            out.flex.align_self = a;
        }
        (PropertyId::AlignContent, SpecifiedPropertyValue::AlignContent(a)) => {
            out.flex.align_content = a;
        }
        (PropertyId::RowGap, SpecifiedPropertyValue::Gap(g)) => {
            out.flex.row_gap = match g {
                SpecifiedGap::Normal => None,
                SpecifiedGap::LengthPercentage(lp) => Some(eval_lp(pid, &lp, ctx, true, out)),
            };
        }
        (PropertyId::ColumnGap, SpecifiedPropertyValue::Gap(g)) => {
            out.flex.column_gap = match g {
                SpecifiedGap::Normal => None,
                SpecifiedGap::LengthPercentage(lp) => Some(eval_lp(pid, &lp, ctx, true, out)),
            };
        }
        (PropertyId::Order, SpecifiedPropertyValue::Integer(i)) => {
            out.flex.order = eval_integer(&i, ctx);
        }

        (PropertyId::GridTemplateColumns, SpecifiedPropertyValue::GridTrackList(t)) => {
            out.grid.template_columns = t;
        }
        (PropertyId::GridTemplateRows, SpecifiedPropertyValue::GridTrackList(t)) => {
            out.grid.template_rows = t;
        }
        (PropertyId::GridAutoFlow, SpecifiedPropertyValue::GridAutoFlow(f)) => {
            out.grid.auto_flow = f;
        }
        (PropertyId::GridAutoColumns, SpecifiedPropertyValue::GridTrackList(t)) => {
            out.grid.auto_columns = t;
        }
        (PropertyId::GridAutoRows, SpecifiedPropertyValue::GridTrackList(t)) => {
            out.grid.auto_rows = t;
        }
        (PropertyId::GridColumnStart, SpecifiedPropertyValue::GridLine(l)) => {
            out.grid.column_start = l;
        }
        (PropertyId::GridColumnEnd, SpecifiedPropertyValue::GridLine(l)) => {
            out.grid.column_end = l;
        }
        (PropertyId::GridRowStart, SpecifiedPropertyValue::GridLine(l)) => {
            out.grid.row_start = l;
        }
        (PropertyId::GridRowEnd, SpecifiedPropertyValue::GridLine(l)) => {
            out.grid.row_end = l;
        }

        (PropertyId::Transform, SpecifiedPropertyValue::Transform(ops)) => {
            out.transform = ops
                .into_iter()
                .map(|op| resolve_transform_op(op, ctx))
                .collect();
        }
        (PropertyId::Transition, SpecifiedPropertyValue::Transitions(t)) => {
            out.transitions = t;
        }
        (PropertyId::Animation, SpecifiedPropertyValue::Animations(a)) => {
            out.animations = a;
        }
        _ => {}
    }
}

fn eval_lpa(
    pid: &PropertyId,
    v: &SpecifiedLengthPercentageAuto,
    ctx: &ValueEvalContext,
    clamp_non_neg: bool,
    out: &mut ResolvedStyle,
) -> LengthPercentageAuto {
    match v {
        SpecifiedLengthPercentageAuto::Auto => LengthPercentageAuto::Auto,
        SpecifiedLengthPercentageAuto::LengthPercentage(lp) => {
            eval_lp(pid, lp, ctx, clamp_non_neg, out)
        }
    }
}

fn eval_lpn(
    pid: &PropertyId,
    v: &SpecifiedLengthPercentageNone,
    ctx: &ValueEvalContext,
    out: &mut ResolvedStyle,
) -> LengthPercentageAuto {
    match v {
        SpecifiedLengthPercentageNone::None => LengthPercentageAuto::Auto,
        SpecifiedLengthPercentageNone::LengthPercentage(lp) => eval_lp(pid, lp, ctx, true, out),
    }
}

fn eval_lp(
    pid: &PropertyId,
    lp: &SpecifiedLengthPercentage,
    ctx: &ValueEvalContext,
    clamp_non_neg: bool,
    out: &mut ResolvedStyle,
) -> LengthPercentageAuto {
    match lp {
        SpecifiedLengthPercentage::Length(len) => {
            let px = resolve_length(len, ctx);
            LengthPercentageAuto::Px(if clamp_non_neg { px.max(0.0) } else { px })
        }
        SpecifiedLengthPercentage::Percentage(p) => {
            LengthPercentageAuto::Percent(if clamp_non_neg { p.max(0.0) } else { *p })
        }
        SpecifiedLengthPercentage::Calc(expr) => {
            match eval_calc(expr, ctx, None, CalcType::LengthOrPercent) {
                Ok(CalcResolved::Px(px)) => {
                    LengthPercentageAuto::Px(sanitize_computed_float(px, clamp_non_neg))
                }
                Ok(CalcResolved::Percent(pct)) => {
                    LengthPercentageAuto::Percent(sanitize_computed_float(pct, clamp_non_neg))
                }
                Ok(CalcResolved::LengthPercent { px, percent }) => {
                    if percent.abs() <= 1e-9 {
                        LengthPercentageAuto::Px(sanitize_computed_float(px, clamp_non_neg))
                    } else if px.abs() <= 1e-9 {
                        LengthPercentageAuto::Percent(sanitize_computed_float(
                            percent,
                            clamp_non_neg,
                        ))
                    } else {
                        out.deferred_calc_lengths
                            .insert(pid.clone(), (px as f32, percent as f32));
                        LengthPercentageAuto::Px(sanitize_computed_float(px, clamp_non_neg))
                    }
                }
                _ => LengthPercentageAuto::Px(0.0),
            }
        }
    }
}

fn eval_lp_px(lp: &SpecifiedLengthPercentage, ctx: &ValueEvalContext, clamp_non_neg: bool) -> f32 {
    match lp {
        SpecifiedLengthPercentage::Length(len) => {
            let px = resolve_length(len, ctx);
            if clamp_non_neg { px.max(0.0) } else { px }
        }
        SpecifiedLengthPercentage::Percentage(p) => {
            let px = ctx.viewport_width_px * (*p / 100.0);
            if clamp_non_neg { px.max(0.0) } else { px }
        }
        SpecifiedLengthPercentage::Calc(expr) => {
            match eval_calc(
                expr,
                ctx,
                Some(ctx.viewport_width_px),
                CalcType::LengthOrPercent,
            ) {
                Ok(CalcResolved::Px(px)) => sanitize_computed_float(px, clamp_non_neg),
                _ => 0.0,
            }
        }
    }
}

fn eval_border_width(w: &SpecifiedBorderWidth, ctx: &ValueEvalContext) -> f32 {
    match w {
        SpecifiedBorderWidth::Thin => 1.0,
        SpecifiedBorderWidth::Medium => 3.0,
        SpecifiedBorderWidth::Thick => 5.0,
        SpecifiedBorderWidth::Length(len) => resolve_length(len, ctx).max(0.0),
    }
}

fn resolve_border_radius(
    br: &SpecifiedBorderRadius,
    ctx: &ValueEvalContext,
) -> CornerRadii<LengthPercentageAuto> {
    let mut dummy = ResolvedStyle::default();
    let pid = PropertyId::BorderRadius;
    CornerRadii {
        top_left: (
            eval_lp(&pid, &br.top_left.0, ctx, true, &mut dummy),
            eval_lp(&pid, &br.top_left.1, ctx, true, &mut dummy),
        ),
        top_right: (
            eval_lp(&pid, &br.top_right.0, ctx, true, &mut dummy),
            eval_lp(&pid, &br.top_right.1, ctx, true, &mut dummy),
        ),
        bottom_right: (
            eval_lp(&pid, &br.bottom_right.0, ctx, true, &mut dummy),
            eval_lp(&pid, &br.bottom_right.1, ctx, true, &mut dummy),
        ),
        bottom_left: (
            eval_lp(&pid, &br.bottom_left.0, ctx, true, &mut dummy),
            eval_lp(&pid, &br.bottom_left.1, ctx, true, &mut dummy),
        ),
    }
}

fn eval_number(n: &SpecifiedNumber, ctx: &ValueEvalContext) -> f32 {
    match n {
        SpecifiedNumber::Value(v) => *v,
        SpecifiedNumber::Calc(expr) => match eval_calc(expr, ctx, None, CalcType::Number) {
            Ok(CalcResolved::Number(v)) => sanitize_computed_float(v, false),
            _ => 0.0,
        },
    }
}

fn eval_integer(i: &SpecifiedInteger, ctx: &ValueEvalContext) -> i32 {
    match i {
        SpecifiedInteger::Value(v) => *v,
        SpecifiedInteger::Calc(expr) => match eval_calc(expr, ctx, None, CalcType::Number) {
            Ok(CalcResolved::Number(v)) if v.is_finite() => {
                v.round().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
            }
            _ => 0,
        },
    }
}

fn eval_font_size(fs: &SpecifiedFontSize, ctx: &ValueEvalContext) -> f32 {
    match fs {
        SpecifiedFontSize::Keyword(kw) => match kw {
            FontSizeKeyword::XxSmall => 9.0,
            FontSizeKeyword::XSmall => 10.0,
            FontSizeKeyword::Small => 13.0,
            FontSizeKeyword::Medium => 16.0,
            FontSizeKeyword::Large => 18.0,
            FontSizeKeyword::XLarge => 24.0,
            FontSizeKeyword::XxLarge => 32.0,
            FontSizeKeyword::XxxLarge => 48.0,
            FontSizeKeyword::Smaller => (ctx.parent_font_size_px / 1.2).max(1.0),
            FontSizeKeyword::Larger => ctx.parent_font_size_px * 1.2,
        },
        SpecifiedFontSize::LengthPercentage(lp) => match lp {
            SpecifiedLengthPercentage::Length(len) => resolve_length(len, ctx).max(0.0),
            SpecifiedLengthPercentage::Percentage(p) => {
                (ctx.parent_font_size_px * (*p / 100.0)).max(0.0)
            }
            SpecifiedLengthPercentage::Calc(expr) => {
                match eval_calc(
                    expr,
                    ctx,
                    Some(ctx.parent_font_size_px),
                    CalcType::LengthOrPercent,
                ) {
                    Ok(CalcResolved::Px(px)) => sanitize_computed_float(px, true),
                    _ => ctx.parent_font_size_px,
                }
            }
        },
    }
}

fn eval_line_height(lh: &SpecifiedLineHeight, ctx: &ValueEvalContext) -> f32 {
    match lh {
        SpecifiedLineHeight::Normal => ctx.element_font_size_px * 1.2,
        SpecifiedLineHeight::Number(n) => (eval_number(n, ctx) * ctx.element_font_size_px).max(0.0),
        SpecifiedLineHeight::LengthPercentage(lp) => match lp {
            SpecifiedLengthPercentage::Length(len) => resolve_length(len, ctx).max(0.0),
            SpecifiedLengthPercentage::Percentage(p) => {
                (ctx.element_font_size_px * (*p / 100.0)).max(0.0)
            }
            SpecifiedLengthPercentage::Calc(expr) => {
                match eval_calc(
                    expr,
                    ctx,
                    Some(ctx.element_font_size_px),
                    CalcType::LengthOrPercent,
                ) {
                    Ok(CalcResolved::Px(px)) => sanitize_computed_float(px, true),
                    _ => ctx.element_font_size_px * 1.2,
                }
            }
        },
    }
}

fn bolder_weight(parent: u16) -> u16 {
    if parent < 350 {
        400
    } else if parent < 550 {
        700
    } else if parent < 900 {
        900
    } else {
        parent
    }
}

fn lighter_weight(parent: u16) -> u16 {
    if parent < 100 {
        parent
    } else if parent < 550 {
        100
    } else if parent < 750 {
        400
    } else {
        700
    }
}

fn resolve_transform_op(op: TransformOp, ctx: &ValueEvalContext) -> ComputedTransformOp {
    let mut dummy = ResolvedStyle::default();
    let pid = PropertyId::Transform;
    match op {
        TransformOp::Translate(x, y) => ComputedTransformOp::Translate(
            eval_lp(&pid, &x, ctx, false, &mut dummy),
            eval_lp(&pid, &y, ctx, false, &mut dummy),
        ),
        TransformOp::TranslateX(x) => {
            ComputedTransformOp::TranslateX(eval_lp(&pid, &x, ctx, false, &mut dummy))
        }
        TransformOp::TranslateY(y) => {
            ComputedTransformOp::TranslateY(eval_lp(&pid, &y, ctx, false, &mut dummy))
        }
        TransformOp::Translate3d(x, y, z) => ComputedTransformOp::Translate3d(
            eval_lp(&pid, &x, ctx, false, &mut dummy),
            eval_lp(&pid, &y, ctx, false, &mut dummy),
            resolve_length(&z, ctx),
        ),
        TransformOp::Scale(x, y) => ComputedTransformOp::Scale(x, y),
        TransformOp::ScaleX(x) => ComputedTransformOp::ScaleX(x),
        TransformOp::ScaleY(y) => ComputedTransformOp::ScaleY(y),
        TransformOp::Rotate(deg) => ComputedTransformOp::RotateDeg(deg),
        TransformOp::Rotate3d(x, y, z, deg) => ComputedTransformOp::Rotate3d(x, y, z, deg),
        TransformOp::Skew(x, y) => ComputedTransformOp::SkewDeg(x, y),
        TransformOp::SkewX(x) => ComputedTransformOp::SkewXDeg(x),
        TransformOp::SkewY(y) => ComputedTransformOp::SkewYDeg(y),
        TransformOp::Matrix(m) => ComputedTransformOp::Matrix(m),
        TransformOp::Matrix3d(m) => ComputedTransformOp::Matrix3d(m),
        TransformOp::Perspective(len) => {
            ComputedTransformOp::Perspective(len.map(|l| resolve_length(&l, ctx)))
        }
    }
}

#[allow(dead_code)]
fn _unused_length_helper(_len: &SpecifiedLength, _ctx: &ValueEvalContext) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cascade::CascadeSortKey;
    use crate::values::{FontSizeKeyword, LengthUnit, ParsedLonghand};
    use browser_abi::dom::ElementState;
    use css_selectors::Specificity;
    use css_syntax::parse_list_of_component_values;

    struct SimpleElem {
        id: NodeId,
        tag: &'static str,
        parent: Option<NodeId>,
        first_child: Option<NodeId>,
        next_sibling: Option<NodeId>,
    }

    impl DomElement for SimpleElem {
        fn node_id(&self) -> NodeId {
            self.id
        }
        fn tag_name(&self) -> &str {
            self.tag
        }
        fn namespace_uri(&self) -> Option<&str> {
            Some("http://www.w3.org/1999/xhtml")
        }
        fn id(&self) -> Option<&str> {
            None
        }
        fn has_class(&self, _: &str) -> bool {
            false
        }
        fn class_list(&self) -> Vec<&str> {
            Vec::new()
        }
        fn attr(&self, _: &str) -> Option<&str> {
            None
        }
        fn parent_element(&self) -> Option<NodeId> {
            self.parent
        }
        fn prev_sibling_element(&self) -> Option<NodeId> {
            None
        }
        fn next_sibling_element(&self) -> Option<NodeId> {
            self.next_sibling
        }
        fn first_child_element(&self) -> Option<NodeId> {
            self.first_child
        }
        fn last_child_element(&self) -> Option<NodeId> {
            None
        }
        fn is_empty_element(&self) -> bool {
            self.first_child.is_none()
        }
        fn element_state(&self) -> ElementState {
            ElementState::empty()
        }
    }

    struct SimpleTree {
        elems: BTreeMap<NodeId, SimpleElem>,
        root: NodeId,
    }

    impl DomTreeView for SimpleTree {
        type Element = SimpleElem;
        fn element(&self, id: NodeId) -> Option<&Self::Element> {
            self.elems.get(&id)
        }
        fn document_element(&self) -> Option<NodeId> {
            Some(self.root)
        }
    }

    #[test]
    fn resolved_style_inheritance_and_em_rem_resolution() {
        let mut parent = ResolvedStyle::initial_root();
        parent.base.font_size_px = 20.0;
        parent.base.color = RgbaColor::new(10, 20, 30, 255);

        let mut cascade = ElementCascadeMap::default();
        // Child sets font-size: 1.5em -> 30px, width: 2em -> 60px, height: 2rem -> 32px
        cascade.properties.insert(
            PropertyId::FontSize,
            vec![PropertyCandidate {
                key: CascadeSortKey::new(
                    Origin::Author,
                    false,
                    0,
                    false,
                    u32::MAX,
                    Specificity::ZERO,
                    1,
                ),
                value: SpecifiedPropertyValue::FontSize(SpecifiedFontSize::LengthPercentage(
                    SpecifiedLengthPercentage::Length(SpecifiedLength::Unit(1.5, LengthUnit::Em)),
                )),
                is_pending_substitution: false,
                raw_tokens: None,
            }],
        );
        cascade.properties.insert(
            PropertyId::Width,
            vec![PropertyCandidate {
                key: CascadeSortKey::new(
                    Origin::Author,
                    false,
                    0,
                    false,
                    u32::MAX,
                    Specificity::ZERO,
                    2,
                ),
                value: SpecifiedPropertyValue::LengthPercentageAuto(
                    SpecifiedLengthPercentageAuto::LengthPercentage(
                        SpecifiedLengthPercentage::Length(SpecifiedLength::Unit(
                            2.0,
                            LengthUnit::Em,
                        )),
                    ),
                ),
                is_pending_substitution: false,
                raw_tokens: None,
            }],
        );
        cascade.properties.insert(
            PropertyId::Height,
            vec![PropertyCandidate {
                key: CascadeSortKey::new(
                    Origin::Author,
                    false,
                    0,
                    false,
                    u32::MAX,
                    Specificity::ZERO,
                    3,
                ),
                value: SpecifiedPropertyValue::LengthPercentageAuto(
                    SpecifiedLengthPercentageAuto::LengthPercentage(
                        SpecifiedLengthPercentage::Length(SpecifiedLength::Unit(
                            2.0,
                            LengthUnit::Rem,
                        )),
                    ),
                ),
                is_pending_substitution: false,
                raw_tokens: None,
            }],
        );
        cascade.properties.insert(
            PropertyId::BackgroundColor,
            vec![PropertyCandidate {
                key: CascadeSortKey::new(
                    Origin::Author,
                    false,
                    0,
                    false,
                    u32::MAX,
                    Specificity::ZERO,
                    4,
                ),
                value: SpecifiedPropertyValue::Color(CssColor::CurrentColor),
                is_pending_substitution: false,
                raw_tokens: None,
            }],
        );

        let resolved = resolve_element_from_cascade(
            &cascade,
            Some(&parent),
            16.0,
            19.2,
            &MediaEnvironment::default(),
            &PropertyRegistry::default(),
            &KeyframeRegistry::new(),
        );

        assert!((resolved.base.font_size_px - 30.0).abs() < 1e-4);
        assert_eq!(resolved.base.width, LengthPercentageAuto::Px(60.0));
        assert_eq!(resolved.base.height, LengthPercentageAuto::Px(32.0));
        assert_eq!(resolved.base.color, RgbaColor::new(10, 20, 30, 255));
        assert_eq!(
            resolved.base.background_color,
            RgbaColor::new(10, 20, 30, 255)
        );
    }

    #[test]
    fn iacvt_does_not_fall_back_to_lower_cascade_candidates() {
        let mut parent = ResolvedStyle::initial_root();
        parent.base.color = RgbaColor::new(1, 2, 3, 255);
        parent.base.opacity = 0.5;

        let mut cascade = ElementCascadeMap::default();
        // Top candidate is pending `var(--missing)` with NO fallback -> IACVT.
        // Lower candidate sets `opacity: 0.25`. IACVT MUST NOT fall back to 0.25; must become initial (1.0)!
        let raw_missing: Vec<css_syntax::ComponentValue<'static>> =
            parse_list_of_component_values("var(--missing)")
                .iter()
                .map(crate::media_supports::cv_into_owned)
                .collect();
        cascade.properties.insert(
            PropertyId::Opacity,
            vec![
                PropertyCandidate {
                    key: CascadeSortKey::new(
                        Origin::Author,
                        false,
                        0,
                        false,
                        u32::MAX,
                        Specificity::new(1, 0, 0),
                        2,
                    ),
                    value: SpecifiedPropertyValue::PendingSubstitution,
                    is_pending_substitution: true,
                    raw_tokens: Some(raw_missing),
                },
                PropertyCandidate {
                    key: CascadeSortKey::new(
                        Origin::Author,
                        false,
                        0,
                        false,
                        u32::MAX,
                        Specificity::new(0, 0, 1),
                        1,
                    ),
                    value: SpecifiedPropertyValue::Number(SpecifiedNumber::Value(0.25)),
                    is_pending_substitution: false,
                    raw_tokens: None,
                },
            ],
        );

        let resolved = resolve_element_from_cascade(
            &cascade,
            Some(&parent),
            16.0,
            19.2,
            &MediaEnvironment::default(),
            &PropertyRegistry::default(),
            &KeyframeRegistry::new(),
        );

        assert!((resolved.base.opacity - 1.0).abs() < 1e-5);
    }

    #[test]
    fn document_style_cache_style_resolver_roundtrip_and_border_none_zeroes_width() {
        let mut elems = BTreeMap::new();
        elems.insert(
            NodeId(1),
            SimpleElem {
                id: NodeId(1),
                tag: "html",
                parent: None,
                first_child: Some(NodeId(2)),
                next_sibling: None,
            },
        );
        elems.insert(
            NodeId(2),
            SimpleElem {
                id: NodeId(2),
                tag: "div",
                parent: Some(NodeId(1)),
                first_child: None,
                next_sibling: None,
            },
        );
        let tree = SimpleTree {
            elems,
            root: NodeId(1),
        };

        let mut sheet = CollectedStylesheet::new(Origin::Author);
        sheet.rules.push(crate::stylesheet::CollectedRule {
            selectors: css_selectors::parse_selector_list("div").unwrap(),
            declarations: vec![
                crate::stylesheet::CollectedDeclaration::Property(Box::new(ParsedLonghand {
                    property: PropertyId::BorderTopWidth,
                    value: SpecifiedPropertyValue::BorderWidth(SpecifiedBorderWidth::Thick),
                    important: false,
                    is_pending_substitution: false,
                    raw_tokens: None,
                })),
                crate::stylesheet::CollectedDeclaration::Property(Box::new(ParsedLonghand {
                    property: PropertyId::FontSize,
                    value: SpecifiedPropertyValue::FontSize(SpecifiedFontSize::Keyword(
                        FontSizeKeyword::XLarge,
                    )),
                    important: false,
                    is_pending_substitution: false,
                    raw_tokens: None,
                })),
            ],
            origin: Origin::Author,
            layer: None,
            layer_rank: u32::MAX,
            container_conditions: Vec::new(),
            source_order: 1,
        });

        let mut cache = DocumentStyleCache::new();
        cache.resolve_document(
            &tree,
            &[&sheet],
            &MediaEnvironment::default(),
            &crate::media_supports::NoContainerContext,
            None,
        );

        let div_style = cache.resolve_element_style(NodeId(2)).unwrap();
        assert!((div_style.font_size_px - 24.0).abs() < 1e-4);
        // `border-top-style` is `none`, so computed `border-top-width` must be `0.0`.
        assert_eq!(div_style.border_width.top, 0.0);
        assert_eq!(cache.custom_property(NodeId(2), "--none"), None);
    }
}
