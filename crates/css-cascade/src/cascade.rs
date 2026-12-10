//! Clean-room W3C CSS Cascade Level 5 §6.1 Cascade Engine, `CascadeSortKey`,
//! Bloom-accelerated selector matching, `all` shorthand expansion, and `revert`/`revert-layer` rollback.

use crate::Origin;
use crate::animations::ActiveOverrideSet;
use crate::custom_props::{CustomPropertyCascadeInput, CustomPropertyLayeredDecl};
use crate::layer::LayerOrderKey;
use crate::media_supports::ContainerQueryContext;
use crate::stylesheet::{CollectedDeclaration, CollectedStylesheet, parse_inline_style};
use crate::values::{CssWideKeyword, SpecifiedPropertyValue, property_metadata};
use browser_abi::dom::{DomElement, NodeId};
use browser_abi::style::PropertyId;
use css_selectors::{
    AncestorBloomFilter, DomTreeView, MatchContext, PseudoElement, Specificity,
    matches_with_pseudo_element,
};
use css_syntax::ComponentValue;
use std::collections::{BTreeMap, HashMap};

/// All 75 standard (non-custom) `browser_abi::style::PropertyId` variants.
pub const ALL_STANDARD_PROPERTIES: &[PropertyId] = &[
    PropertyId::Display,
    PropertyId::Position,
    PropertyId::Top,
    PropertyId::Right,
    PropertyId::Bottom,
    PropertyId::Left,
    PropertyId::Float,
    PropertyId::Clear,
    PropertyId::BoxSizing,
    PropertyId::Width,
    PropertyId::Height,
    PropertyId::MinWidth,
    PropertyId::MinHeight,
    PropertyId::MaxWidth,
    PropertyId::MaxHeight,
    PropertyId::MarginTop,
    PropertyId::MarginRight,
    PropertyId::MarginBottom,
    PropertyId::MarginLeft,
    PropertyId::PaddingTop,
    PropertyId::PaddingRight,
    PropertyId::PaddingBottom,
    PropertyId::PaddingLeft,
    PropertyId::BorderTopWidth,
    PropertyId::BorderRightWidth,
    PropertyId::BorderBottomWidth,
    PropertyId::BorderLeftWidth,
    PropertyId::BorderTopColor,
    PropertyId::BorderRightColor,
    PropertyId::BorderBottomColor,
    PropertyId::BorderLeftColor,
    PropertyId::BorderTopStyle,
    PropertyId::BorderRightStyle,
    PropertyId::BorderBottomStyle,
    PropertyId::BorderLeftStyle,
    PropertyId::BorderRadius,
    PropertyId::FlexDirection,
    PropertyId::FlexWrap,
    PropertyId::FlexGrow,
    PropertyId::FlexShrink,
    PropertyId::FlexBasis,
    PropertyId::JustifyContent,
    PropertyId::AlignItems,
    PropertyId::AlignSelf,
    PropertyId::AlignContent,
    PropertyId::RowGap,
    PropertyId::ColumnGap,
    PropertyId::Order,
    PropertyId::GridTemplateColumns,
    PropertyId::GridTemplateRows,
    PropertyId::GridAutoFlow,
    PropertyId::GridAutoColumns,
    PropertyId::GridAutoRows,
    PropertyId::GridColumnStart,
    PropertyId::GridColumnEnd,
    PropertyId::GridRowStart,
    PropertyId::GridRowEnd,
    PropertyId::FontFamily,
    PropertyId::FontSize,
    PropertyId::FontWeight,
    PropertyId::FontStyle,
    PropertyId::LineHeight,
    PropertyId::TextAlign,
    PropertyId::WhiteSpace,
    PropertyId::WritingMode,
    PropertyId::Direction,
    PropertyId::Color,
    PropertyId::BackgroundColor,
    PropertyId::Opacity,
    PropertyId::OverflowX,
    PropertyId::OverflowY,
    PropertyId::ZIndex,
    PropertyId::Visibility,
    PropertyId::Transform,
    PropertyId::Transition,
    PropertyId::Animation,
];

/// W3C CSS Cascade Level 5 §6.1 6-criteria sort key (higher key wins).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CascadeSortKey {
    /// 1. Origin & Importance (`0..=8`).
    pub origin_importance: u8,
    /// 2. Encapsulation context (`u16::MAX - depth` for normal, `depth` for `!important`).
    pub context_key: u16,
    /// 3. Element-attached inline `style=""` (`true > false`).
    pub is_inline_style: bool,
    /// 4. Cascade layer precedence (normal: `rank`; important: `u32::MAX - rank`).
    pub layer_key: LayerOrderKey,
    /// 5. Selector specificity (`Specificity::packed_key()`).
    pub specificity: u64,
    /// 6. Document order of appearance.
    pub source_order: u64,
    /// Raw origin preserved for `revert` bucket comparisons.
    pub raw_origin: Origin,
    /// Raw layer rank preserved for `revert-layer` bucket comparisons.
    pub raw_layer_rank: u32,
}

impl CascadeSortKey {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        origin: Origin,
        important: bool,
        context_depth: u16,
        is_inline_style: bool,
        layer_rank: u32,
        specificity: Specificity,
        source_order: u64,
    ) -> Self {
        let origin_importance = origin_importance_rank(origin, important);
        let context_key = if important {
            context_depth
        } else {
            u16::MAX - context_depth
        };
        let layer_key = LayerOrderKey::new(important, layer_rank);
        Self {
            origin_importance,
            context_key,
            is_inline_style,
            layer_key,
            specificity: specificity.packed_key(),
            source_order,
            raw_origin: origin,
            raw_layer_rank: layer_rank,
        }
    }

    /// Bucket identifier for `revert-layer`: `(raw_origin, is_inline_style, raw_layer_rank)`.
    #[inline]
    pub const fn layer_bucket(self) -> (Origin, bool, u32) {
        (self.raw_origin, self.is_inline_style, self.raw_layer_rank)
    }

    /// Bucket identifier for `revert`: `raw_origin`.
    #[inline]
    pub const fn origin_bucket(self) -> Origin {
        self.raw_origin
    }
}

impl Ord for CascadeSortKey {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.origin_importance
            .cmp(&other.origin_importance)
            .then_with(|| self.context_key.cmp(&other.context_key))
            .then_with(|| self.is_inline_style.cmp(&other.is_inline_style))
            .then_with(|| self.layer_key.cmp(&other.layer_key))
            .then_with(|| self.specificity.cmp(&other.specificity))
            .then_with(|| self.source_order.cmp(&other.source_order))
    }
}

impl PartialOrd for CascadeSortKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Maps `(Origin, important)` to W3C Cascade 5 §6.1 precedence `0..=8`.
#[inline]
pub const fn origin_importance_rank(origin: Origin, important: bool) -> u8 {
    match (origin, important) {
        (Origin::UserAgent, false) => 0,
        (Origin::User, false) => 1,
        (Origin::AuthorPresentationalHint, false) => 2,
        (Origin::Author, false) => 3,
        (Origin::Animation, _) => 4,
        (Origin::Author | Origin::AuthorPresentationalHint, true) => 5,
        (Origin::User, true) => 6,
        (Origin::UserAgent, true) => 7,
        (Origin::Transition, _) => 8,
    }
}

/// Candidate declaration for a single standard `PropertyId` during cascade resolution.
#[derive(Clone, Debug)]
pub struct PropertyCandidate {
    pub key: CascadeSortKey,
    pub value: SpecifiedPropertyValue,
    pub is_pending_substitution: bool,
    pub raw_tokens: Option<Vec<ComponentValue<'static>>>,
}

#[derive(Clone, Debug)]
struct CustomCandidate {
    key: CascadeSortKey,
    value: Vec<ComponentValue<'static>>,
    original_text: Option<String>,
}

/// Per-element sorted cascade output (descending priority: index 0 is highest).
#[derive(Clone, Debug, Default)]
pub struct ElementCascadeMap {
    pub properties: HashMap<PropertyId, Vec<PropertyCandidate>>,
    pub custom_properties: BTreeMap<String, CustomPropertyCascadeInput>,
}

impl ElementCascadeMap {
    /// Returns the sorted candidate slice for `property` (highest priority first).
    #[inline]
    pub fn candidates(&self, property: &PropertyId) -> &[PropertyCandidate] {
        self.properties
            .get(property)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Computes the index of the next candidate after applying `revert` or `revert-layer`
    /// starting at `current_idx`. Returns `None` if the stack is exhausted (falls back to `unset`).
    pub fn rollback_index(
        candidates: &[PropertyCandidate],
        current_idx: usize,
        keyword: CssWideKeyword,
    ) -> Option<usize> {
        let cur = candidates.get(current_idx)?;
        match keyword {
            CssWideKeyword::Revert => {
                let origin = cur.key.origin_bucket();
                ((current_idx + 1)..candidates.len())
                    .find(|&i| candidates[i].key.origin_bucket() != origin)
            }
            CssWideKeyword::RevertLayer => {
                let bucket = cur.key.layer_bucket();
                ((current_idx + 1)..candidates.len())
                    .find(|&i| candidates[i].key.layer_bucket() != bucket)
            }
            _ => None,
        }
    }
}

/// Stateless cascade matcher and sorter over collected stylesheets.
#[derive(Clone, Debug, Default)]
pub struct CascadeEngine;

impl CascadeEngine {
    pub fn new() -> Self {
        Self
    }

    /// Matches rules against `node_id` (optionally for a `target_pseudo`) using an ancestor Bloom filter
    /// and returns sorted per-property and per-custom-property candidate stacks.
    #[allow(clippy::too_many_arguments)]
    pub fn collect_element_cascade<T: DomTreeView>(
        &self,
        tree: &T,
        node_id: NodeId,
        stylesheets: &[&CollectedStylesheet],
        bloom: Option<&AncestorBloomFilter>,
        container_ctx: &dyn ContainerQueryContext,
        active_overrides: Option<&ActiveOverrideSet>,
        target_pseudo: Option<&PseudoElement>,
        inline_style_override: Option<&[CollectedDeclaration]>,
    ) -> ElementCascadeMap {
        let own_bloom;
        let bloom_ref = match bloom {
            Some(b) => b,
            None => {
                own_bloom = AncestorBloomFilter::from_ancestors(tree, node_id);
                &own_bloom
            }
        };
        let match_ctx = MatchContext::new().with_bloom(bloom_ref);

        let mut prop_buckets: HashMap<PropertyId, Vec<PropertyCandidate>> = HashMap::new();
        let mut custom_buckets: BTreeMap<String, Vec<CustomCandidate>> = BTreeMap::new();
        let mut max_source_order: u64 = 0;

        for (sheet_idx, sheet) in stylesheets.iter().enumerate() {
            // Bias source_order by sheet index in high bits if multiple unmerged sheets are passed.
            let sheet_base = (sheet_idx as u64) << 32;
            for rule in &sheet.rules {
                if !rule.container_conditions.is_empty() {
                    let container_ok = rule.container_conditions.iter().all(|cond| {
                        let metrics = container_ctx.query_container(node_id, cond.name.as_deref());
                        cond.evaluate(metrics.as_ref())
                    });
                    if !container_ok {
                        continue;
                    }
                }

                let Some(spec) = matches_with_pseudo_element(
                    tree,
                    node_id,
                    &rule.selectors,
                    target_pseudo,
                    &match_ctx,
                ) else {
                    continue;
                };

                for (decl_idx, decl) in rule.declarations.iter().enumerate() {
                    let order = sheet_base
                        .saturating_add(rule.source_order.saturating_mul(1024))
                        .saturating_add(decl_idx as u64);
                    max_source_order = max_source_order.max(order);
                    push_collected_declaration(
                        decl,
                        rule.origin,
                        false,
                        rule.layer_rank,
                        spec,
                        order,
                        &mut prop_buckets,
                        &mut custom_buckets,
                    );
                }
            }
        }

        // Element inline `style=""` (only applies to originating element, not pseudo-elements).
        if target_pseudo.is_none() {
            let parsed_attr;
            let inline_decls = if let Some(override_decls) = inline_style_override {
                Some(override_decls)
            } else if let Some(el) = tree.element(node_id)
                && let Some(attr) = el.attr("style")
            {
                parsed_attr = parse_inline_style(attr);
                Some(parsed_attr.as_slice())
            } else {
                None
            };

            if let Some(decls) = inline_decls {
                for (decl_idx, decl) in decls.iter().enumerate() {
                    let order = max_source_order.saturating_add(1 + decl_idx as u64);
                    push_collected_declaration(
                        decl,
                        Origin::Author,
                        true,
                        u32::MAX,
                        Specificity::ZERO,
                        order,
                        &mut prop_buckets,
                        &mut custom_buckets,
                    );
                }
            }
        }

        // Active animation & transition overrides (`Origin::Animation` / `Origin::Transition`).
        if target_pseudo.is_none()
            && let Some(overrides) = active_overrides
        {
            for entry in overrides.overrides_for(node_id) {
                let key = CascadeSortKey::new(
                    entry.origin,
                    false,
                    0,
                    false,
                    u32::MAX,
                    Specificity::ZERO,
                    entry.source_order,
                );
                prop_buckets
                    .entry(entry.property.clone())
                    .or_default()
                    .push(PropertyCandidate {
                        key,
                        value: entry.value.clone(),
                        is_pending_substitution: false,
                        raw_tokens: None,
                    });
            }
        }

        // Sort every property bucket descending (highest CascadeSortKey first).
        for list in prop_buckets.values_mut() {
            list.sort_by_key(|a| std::cmp::Reverse(a.key));
        }

        let mut custom_properties = BTreeMap::new();
        for (name, mut list) in custom_buckets {
            list.sort_by_key(|a| std::cmp::Reverse(a.key));
            let stack = list
                .into_iter()
                .map(|c| CustomPropertyLayeredDecl {
                    origin: c.key.raw_origin,
                    is_inline_style: c.key.is_inline_style,
                    layer_rank: c.key.raw_layer_rank,
                    value: c.value,
                    original_text: c.original_text,
                })
                .collect();
            custom_properties.insert(name, CustomPropertyCascadeInput { stack });
        }

        ElementCascadeMap {
            properties: prop_buckets,
            custom_properties,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_collected_declaration(
    decl: &CollectedDeclaration,
    origin: Origin,
    is_inline_style: bool,
    layer_rank: u32,
    specificity: Specificity,
    source_order: u64,
    prop_buckets: &mut HashMap<PropertyId, Vec<PropertyCandidate>>,
    custom_buckets: &mut BTreeMap<String, Vec<CustomCandidate>>,
) {
    match decl {
        CollectedDeclaration::Property(lh) => {
            let lh = lh.as_ref();
            let key = CascadeSortKey::new(
                origin,
                lh.important,
                0,
                is_inline_style,
                layer_rank,
                specificity,
                source_order,
            );
            prop_buckets
                .entry(lh.property.clone())
                .or_default()
                .push(PropertyCandidate {
                    key,
                    value: lh.value.clone(),
                    is_pending_substitution: lh.is_pending_substitution,
                    raw_tokens: lh.raw_tokens.clone(),
                });
        }
        CollectedDeclaration::All { keyword, important } => {
            let key = CascadeSortKey::new(
                origin,
                *important,
                0,
                is_inline_style,
                layer_rank,
                specificity,
                source_order,
            );
            for pid in ALL_STANDARD_PROPERTIES {
                if property_metadata(pid).resets_by_all {
                    prop_buckets
                        .entry(pid.clone())
                        .or_default()
                        .push(PropertyCandidate {
                            key,
                            value: SpecifiedPropertyValue::CssWide(*keyword),
                            is_pending_substitution: false,
                            raw_tokens: None,
                        });
                }
            }
        }
        CollectedDeclaration::Custom {
            name,
            value,
            original_text,
            important,
        } => {
            let key = CascadeSortKey::new(
                origin,
                *important,
                0,
                is_inline_style,
                layer_rank,
                specificity,
                source_order,
            );
            custom_buckets
                .entry(name.clone())
                .or_default()
                .push(CustomCandidate {
                    key,
                    value: value.clone(),
                    original_text: original_text.clone(),
                });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_supports::{MediaEnvironment, NoContainerContext};
    use crate::stylesheet::NoImportResolver;
    use browser_abi::dom::ElementState;

    struct TestElement {
        id: NodeId,
        tag: String,
        dom_id: Option<String>,
        classes: Vec<String>,
        attrs: BTreeMap<String, String>,
        parent: Option<NodeId>,
        first_child: Option<NodeId>,
        next_sibling: Option<NodeId>,
        prev_sibling: Option<NodeId>,
    }

    impl DomElement for TestElement {
        fn node_id(&self) -> NodeId {
            self.id
        }
        fn tag_name(&self) -> &str {
            &self.tag
        }
        fn namespace_uri(&self) -> Option<&str> {
            Some("http://www.w3.org/1999/xhtml")
        }
        fn id(&self) -> Option<&str> {
            self.dom_id.as_deref()
        }
        fn has_class(&self, class_name: &str) -> bool {
            self.classes.iter().any(|c| c == class_name)
        }
        fn class_list(&self) -> Vec<&str> {
            self.classes.iter().map(String::as_str).collect()
        }
        fn attr(&self, name: &str) -> Option<&str> {
            self.attrs.get(name).map(String::as_str)
        }
        fn parent_element(&self) -> Option<NodeId> {
            self.parent
        }
        fn prev_sibling_element(&self) -> Option<NodeId> {
            self.prev_sibling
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

    struct TestDom {
        elements: BTreeMap<NodeId, TestElement>,
        root: NodeId,
    }

    impl DomTreeView for TestDom {
        type Element = TestElement;
        fn element(&self, id: NodeId) -> Option<&Self::Element> {
            self.elements.get(&id)
        }
        fn document_element(&self) -> Option<NodeId> {
            Some(self.root)
        }
    }

    fn make_two_node_dom(style_attr: Option<&str>) -> TestDom {
        let mut attrs = BTreeMap::new();
        if let Some(s) = style_attr {
            attrs.insert("style".to_string(), s.to_string());
        }
        let mut elements = BTreeMap::new();
        elements.insert(
            NodeId(1),
            TestElement {
                id: NodeId(1),
                tag: "html".to_string(),
                dom_id: None,
                classes: vec![],
                attrs: BTreeMap::new(),
                parent: None,
                first_child: Some(NodeId(2)),
                next_sibling: None,
                prev_sibling: None,
            },
        );
        elements.insert(
            NodeId(2),
            TestElement {
                id: NodeId(2),
                tag: "div".to_string(),
                dom_id: Some("target".to_string()),
                classes: vec!["card".to_string()],
                attrs,
                parent: Some(NodeId(1)),
                first_child: None,
                next_sibling: None,
                prev_sibling: None,
            },
        );
        TestDom {
            elements,
            root: NodeId(1),
        }
    }

    #[test]
    fn sort_key_6_criteria_precedence() {
        let ua_norm = CascadeSortKey::new(
            Origin::UserAgent,
            false,
            0,
            false,
            u32::MAX,
            Specificity::new(10, 0, 0),
            999,
        );
        let author_norm = CascadeSortKey::new(
            Origin::Author,
            false,
            0,
            false,
            0,
            Specificity::new(0, 0, 1),
            1,
        );
        let inline_norm = CascadeSortKey::new(
            Origin::Author,
            false,
            0,
            true,
            u32::MAX,
            Specificity::ZERO,
            2,
        );
        let anim = CascadeSortKey::new(
            Origin::Animation,
            false,
            0,
            false,
            u32::MAX,
            Specificity::ZERO,
            3,
        );
        let author_imp_layer0 = CascadeSortKey::new(
            Origin::Author,
            true,
            0,
            false,
            0,
            Specificity::new(0, 0, 1),
            4,
        );
        let author_imp_unlayered = CascadeSortKey::new(
            Origin::Author,
            true,
            0,
            false,
            u32::MAX,
            Specificity::new(5, 0, 0),
            5,
        );
        let inline_imp = CascadeSortKey::new(
            Origin::Author,
            true,
            0,
            true,
            u32::MAX,
            Specificity::ZERO,
            6,
        );
        let user_imp =
            CascadeSortKey::new(Origin::User, true, 0, false, u32::MAX, Specificity::ZERO, 7);
        let ua_imp = CascadeSortKey::new(
            Origin::UserAgent,
            true,
            0,
            false,
            u32::MAX,
            Specificity::ZERO,
            8,
        );
        let trans = CascadeSortKey::new(
            Origin::Transition,
            false,
            0,
            false,
            u32::MAX,
            Specificity::ZERO,
            9,
        );

        assert!(ua_norm < author_norm);
        assert!(author_norm < inline_norm);
        assert!(inline_norm < anim);
        assert!(anim < author_imp_unlayered);
        // Earlier layer !important beats unlayered !important regardless of specificity
        assert!(author_imp_unlayered < author_imp_layer0);
        // Inline !important beats all author stylesheet !important
        assert!(author_imp_layer0 < inline_imp);
        assert!(inline_imp < user_imp);
        assert!(user_imp < ua_imp);
        assert!(ua_imp < trans);
    }

    #[test]
    fn all_shorthand_excludes_direction_and_unicode_bidi_and_rolls_back_revert_layer() {
        let dom = make_two_node_dom(Some("--from-inline: 1; all: revert-layer;"));
        let css = r#"
            @layer A, B;
            @layer A {
                div { --k: a; }
            }
            @layer B {
                #target { --k: b; all: initial; }
            }
        "#;
        let sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        let engine = CascadeEngine::new();
        let map = engine.collect_element_cascade(
            &dom,
            NodeId(2),
            &[&sheet],
            None,
            &NoContainerContext,
            None,
            None,
            None,
        );

        // `direction` is NOT reset by `all`
        assert!(map.candidates(&PropertyId::Direction).is_empty());

        // `color` WAS reset by `all` in inline style (`revert-layer`) and layer B (`initial`)
        let color_cands = map.candidates(&PropertyId::Color);
        assert_eq!(color_cands.len(), 2);
        assert!(color_cands[0].key.is_inline_style);
        assert_eq!(
            color_cands[0].value,
            SpecifiedPropertyValue::CssWide(CssWideKeyword::RevertLayer)
        );
        // Rolling back from inline `revert-layer` lands on layer B (`initial`)
        let next_idx =
            ElementCascadeMap::rollback_index(color_cands, 0, CssWideKeyword::RevertLayer).unwrap();
        assert_eq!(next_idx, 1);
        assert_eq!(
            color_cands[next_idx].value,
            SpecifiedPropertyValue::CssWide(CssWideKeyword::Initial)
        );
        // Rolling back from layer B when no lower layer exists returns None -> unset
        assert_eq!(
            ElementCascadeMap::rollback_index(color_cands, 1, CssWideKeyword::RevertLayer),
            None
        );

        // Custom property `--k` stack has layer B on top of layer A (not reset by `all`)
        let k_stack = &map.custom_properties.get("--k").unwrap().stack;
        assert_eq!(k_stack.len(), 2);
        assert!(k_stack[0].layer_rank > k_stack[1].layer_rank);
    }

    #[test]
    fn revert_crosses_origin_boundary() {
        let dom = make_two_node_dom(None);
        let ua = CollectedStylesheet::collect_from_str(
            "div { all: initial; }",
            Origin::UserAgent,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        let author = CollectedStylesheet::collect_from_str(
            "@layer a { div { all: unset; } } #target { all: revert; }",
            Origin::Author,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        let engine = CascadeEngine::new();
        let map = engine.collect_element_cascade(
            &dom,
            NodeId(2),
            &[&ua, &author],
            None,
            &NoContainerContext,
            None,
            None,
            None,
        );
        let cands = map.candidates(&PropertyId::Color);
        // Stack: [Author unlayered revert, Author layer a unset, UA initial]
        assert_eq!(cands.len(), 3);
        let reverted_idx =
            ElementCascadeMap::rollback_index(cands, 0, CssWideKeyword::Revert).unwrap();
        // `revert` skips Author layer `a` and lands on UserAgent (`idx == 2`)!
        assert_eq!(reverted_idx, 2);
        assert_eq!(cands[reverted_idx].key.raw_origin, Origin::UserAgent);
    }
}
