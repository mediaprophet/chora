//! W3C Selectors Level 4 Right-to-Left Matcher & `DomTreeView` over `browser-abi`.

use browser_abi::dom::{DomElement, ElementState, NodeId};
use browser_abi::style::TextDirection;
use css_syntax::AnPlusB;

use crate::ast::{
    AttrCaseModifier, AttrOperator, AttributeSelector, Combinator, ComplexSelector,
    CompoundSelector, ForgivingSelectorItem, NamespaceConstraint, PseudoClass, PseudoElement,
    RelativeSelector, SelectorFlags, SelectorList, SubclassSelector, TypeSelector,
};
use crate::bloom::{AncestorBloomFilter, CountingAncestorBloom};
use crate::specificity::Specificity;

const HTML_NAMESPACE: &str = "http://www.w3.org/1999/xhtml";

/// Read-only DOM tree adapter over `browser_abi::dom::DomElement`.
pub trait DomTreeView {
    type Element: DomElement;

    fn element(&self, id: NodeId) -> Option<&Self::Element>;
    fn document_element(&self) -> Option<NodeId>;

    fn is_html_document(&self) -> bool {
        true
    }

    fn is_quirks_mode(&self) -> bool {
        false
    }

    /// Optional namespaced attribute lookup for `[ns|attr]` / `[*|attr]`.
    /// Default delegates to `element(id)?.attr(local_name)` when `ns.is_none()`.
    fn attr_with_namespace(&self, id: NodeId, ns: Option<&str>, local_name: &str) -> Option<&str> {
        if ns.is_none() {
            self.element(id)?.attr(local_name)
        } else {
            None
        }
    }

    /// Optional multi-namespace attribute lookup for `[*|attr]`.
    fn attr_values_any_namespace<'a>(&'a self, id: NodeId, local_name: &str) -> Vec<&'a str> {
        self.attr_with_namespace(id, None, local_name)
            .into_iter()
            .collect()
    }
}

/// Controls `:link` / `:visited` matching privacy policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VisitedHandling {
    #[default]
    Normal,
    IgnoreVisited,
}

/// Context passed into selector matching operations.
#[derive(Clone, Copy, Debug, Default)]
pub struct MatchContext<'a> {
    pub scoping_roots: &'a [NodeId],
    pub bloom: Option<&'a AncestorBloomFilter>,
    pub visited_handling: VisitedHandling,
    pub default_namespace: Option<&'a str>,
}

impl<'a> MatchContext<'a> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            scoping_roots: &[],
            bloom: None,
            visited_handling: VisitedHandling::Normal,
            default_namespace: None,
        }
    }

    #[inline]
    pub const fn with_scoping_roots(mut self, roots: &'a [NodeId]) -> Self {
        self.scoping_roots = roots;
        self
    }

    #[inline]
    pub const fn with_bloom(mut self, bloom: &'a AncestorBloomFilter) -> Self {
        self.bloom = Some(bloom);
        self
    }

    #[inline]
    pub const fn without_bloom(self) -> Self {
        Self {
            scoping_roots: self.scoping_roots,
            bloom: None,
            visited_handling: self.visited_handling,
            default_namespace: self.default_namespace,
        }
    }
}

impl AncestorBloomFilter {
    /// Populates an `AncestorBloomFilter` from all strict ancestors of `node_id` in `tree`.
    pub fn from_ancestors<T: DomTreeView>(tree: &T, node_id: NodeId) -> Self {
        Self::from_ancestors_with(node_id, |id| tree.element(id))
    }
}

/// Returns `true` if any selector in `list` matches element `node_id` (excluding pseudo-element rules).
pub fn matches<T: DomTreeView>(
    tree: &T,
    node_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
) -> bool {
    list.selectors
        .iter()
        .any(|cs| matches_complex(tree, node_id, cs, ctx))
}

/// Returns `true` if `selector` matches element `node_id` (excluding pseudo-element rules).
pub fn matches_complex<T: DomTreeView>(
    tree: &T,
    node_id: NodeId,
    selector: &ComplexSelector,
    ctx: &MatchContext<'_>,
) -> bool {
    if selector.flags.contains(SelectorFlags::HAS_PSEUDO_ELEMENT) {
        return false;
    }
    if let Some(bloom) = ctx.bloom
        && !bloom.might_match_hints(selector.bloom_hints)
    {
        return false;
    }
    let no_bloom = ctx.without_bloom();
    match_complex_from_unit(tree, node_id, selector, selector.units.len() - 1, &no_bloom)
}

/// Matches a `SelectorList` against element `node_id` and an optional target `PseudoElement`
/// (used by cascade engines for `::before`, `::after`, `::marker`, etc.).
pub fn matches_with_pseudo_element<T: DomTreeView>(
    tree: &T,
    node_id: NodeId,
    list: &SelectorList,
    target_pseudo: Option<&PseudoElement>,
    ctx: &MatchContext<'_>,
) -> Option<Specificity> {
    let mut best: Option<Specificity> = None;
    for cs in &list.selectors {
        if matches_complex_with_pseudo(tree, node_id, cs, target_pseudo, ctx) {
            best = Some(match best {
                Some(prev) if prev >= cs.specificity => prev,
                _ => cs.specificity,
            });
        }
    }
    best
}

fn matches_complex_with_pseudo<T: DomTreeView>(
    tree: &T,
    node_id: NodeId,
    selector: &ComplexSelector,
    target_pseudo: Option<&PseudoElement>,
    ctx: &MatchContext<'_>,
) -> bool {
    let Some(last) = selector.units.last() else {
        return false;
    };
    match (target_pseudo, last.pseudo_compounds.first()) {
        (None, None) => return matches_complex(tree, node_id, selector, ctx),
        (Some(target), Some(pc)) if &pc.pseudo_element == target => {}
        _ => return false,
    }
    if let Some(bloom) = ctx.bloom
        && !bloom.might_match_hints(selector.bloom_hints)
    {
        return false;
    }
    let no_bloom = ctx.without_bloom();
    let Some(el) = tree.element(node_id) else {
        return false;
    };
    if !match_compound(tree, el, &last.compound, &no_bloom) {
        return false;
    }
    if selector.units.len() == 1 {
        return true;
    }
    walk_combinator_left(tree, el, selector, selector.units.len() - 1, &no_bloom)
}

impl SelectorList {
    /// Returns the maximum specificity among all complex selectors in `self` that match `node_id` (§16).
    pub fn specificity_for_match<T: DomTreeView>(
        &self,
        tree: &T,
        node_id: NodeId,
        ctx: &MatchContext<'_>,
    ) -> Option<Specificity> {
        let mut best: Option<Specificity> = None;
        for cs in &self.selectors {
            if matches_complex(tree, node_id, cs, ctx) {
                best = Some(match best {
                    Some(prev) if prev >= cs.specificity => prev,
                    _ => cs.specificity,
                });
            }
        }
        best
    }
}

/// Returns the first strict descendant of `root_id` in tree order matching `list`.
pub fn query_selector<T: DomTreeView>(
    tree: &T,
    root_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
) -> Option<NodeId> {
    let scoping_storage = [root_id];
    let scoped_ctx = if ctx.scoping_roots.is_empty() {
        MatchContext {
            scoping_roots: &scoping_storage,
            bloom: ctx.bloom,
            visited_handling: ctx.visited_handling,
            default_namespace: ctx.default_namespace,
        }
    } else {
        *ctx
    };

    let mut counting = CountingAncestorBloom::from_filter_and_ancestors(tree, root_id);
    if let Some(root_el) = tree.element(root_id) {
        counting.push_element(root_el);
    }
    query_descendants_first(tree, root_id, list, &scoped_ctx, &mut counting)
}

/// Returns all strict descendants of `root_id` in tree order matching `list`.
pub fn query_selector_all<T: DomTreeView>(
    tree: &T,
    root_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
) -> Vec<NodeId> {
    let scoping_storage = [root_id];
    let scoped_ctx = if ctx.scoping_roots.is_empty() {
        MatchContext {
            scoping_roots: &scoping_storage,
            bloom: ctx.bloom,
            visited_handling: ctx.visited_handling,
            default_namespace: ctx.default_namespace,
        }
    } else {
        *ctx
    };

    let mut counting = CountingAncestorBloom::from_filter_and_ancestors(tree, root_id);
    if let Some(root_el) = tree.element(root_id) {
        counting.push_element(root_el);
    }
    let mut out = Vec::new();
    query_descendants_all(tree, root_id, list, &scoped_ctx, &mut counting, &mut out);
    out
}

/// Document-level `querySelector`: searches `tree.document_element()` (inclusive) and all descendants.
pub fn query_selector_document<T: DomTreeView>(
    tree: &T,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
) -> Option<NodeId> {
    let doc_el = tree.document_element()?;
    let mut counting = CountingAncestorBloom::new();
    query_subtree_inclusive_first(tree, doc_el, list, ctx, &mut counting)
}

/// Document-level `querySelectorAll`: searches `tree.document_element()` (inclusive) and all descendants.
pub fn query_selector_all_document<T: DomTreeView>(
    tree: &T,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
) -> Vec<NodeId> {
    let Some(doc_el) = tree.document_element() else {
        return Vec::new();
    };
    let mut counting = CountingAncestorBloom::new();
    let mut out = Vec::new();
    query_subtree_inclusive_all(tree, doc_el, list, ctx, &mut counting, &mut out);
    out
}

/// Walks from `start_id` upward through inclusive ancestors and returns the closest matching element.
pub fn closest<T: DomTreeView>(
    tree: &T,
    start_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
) -> Option<NodeId> {
    let scoping_storage = [start_id];
    let scoped_ctx = if ctx.scoping_roots.is_empty() {
        MatchContext {
            scoping_roots: &scoping_storage,
            bloom: None,
            visited_handling: ctx.visited_handling,
            default_namespace: ctx.default_namespace,
        }
    } else {
        ctx.without_bloom()
    };

    let mut cur = Some(start_id);
    while let Some(nid) = cur {
        if matches(tree, nid, list, &scoped_ctx) {
            return Some(nid);
        }
        cur = tree.element(nid).and_then(DomElement::parent_element);
    }
    None
}

impl CountingAncestorBloom {
    fn from_filter_and_ancestors<T: DomTreeView>(tree: &T, node_id: NodeId) -> Self {
        let mut bloom = Self::new();
        let mut chain = Vec::new();
        let mut cur = tree.element(node_id).and_then(DomElement::parent_element);
        while let Some(pid) = cur {
            chain.push(pid);
            cur = tree.element(pid).and_then(DomElement::parent_element);
        }
        for pid in chain.into_iter().rev() {
            if let Some(el) = tree.element(pid) {
                bloom.push_element(el);
            }
        }
        bloom
    }
}

fn query_descendants_first<T: DomTreeView>(
    tree: &T,
    parent_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
    counting: &mut CountingAncestorBloom,
) -> Option<NodeId> {
    let mut child = tree.element(parent_id)?.first_child_element();
    while let Some(cid) = child {
        if let Some(found) = query_subtree_inclusive_first(tree, cid, list, ctx, counting) {
            return Some(found);
        }
        child = tree.element(cid)?.next_sibling_element();
    }
    None
}

fn query_subtree_inclusive_first<T: DomTreeView>(
    tree: &T,
    root_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
    counting: &mut CountingAncestorBloom,
) -> Option<NodeId> {
    let filter = counting.as_filter();
    let eval_ctx = ctx.with_bloom(&filter);
    if matches(tree, root_id, list, &eval_ctx) {
        return Some(root_id);
    }
    let el = tree.element(root_id)?;
    counting.push_element(el);
    let mut child = el.first_child_element();
    while let Some(cid) = child {
        if let Some(found) = query_subtree_inclusive_first(tree, cid, list, ctx, counting) {
            counting.pop_element(el);
            return Some(found);
        }
        child = tree.element(cid)?.next_sibling_element();
    }
    counting.pop_element(el);
    None
}

fn query_descendants_all<T: DomTreeView>(
    tree: &T,
    parent_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
    counting: &mut CountingAncestorBloom,
    out: &mut Vec<NodeId>,
) {
    let Some(parent_el) = tree.element(parent_id) else {
        return;
    };
    let mut child = parent_el.first_child_element();
    while let Some(cid) = child {
        query_subtree_inclusive_all(tree, cid, list, ctx, counting, out);
        child = tree.element(cid).and_then(DomElement::next_sibling_element);
    }
}

fn query_subtree_inclusive_all<T: DomTreeView>(
    tree: &T,
    root_id: NodeId,
    list: &SelectorList,
    ctx: &MatchContext<'_>,
    counting: &mut CountingAncestorBloom,
    out: &mut Vec<NodeId>,
) {
    // Iterative pre-order DFS to stay stack-safe on arbitrarily deep DOM trees.
    enum DfsOp {
        Enter(NodeId),
        Exit(NodeId),
    }

    let mut stack = vec![DfsOp::Enter(root_id)];
    while let Some(op) = stack.pop() {
        match op {
            DfsOp::Exit(nid) => {
                if let Some(el) = tree.element(nid) {
                    counting.pop_element(el);
                }
            }
            DfsOp::Enter(nid) => {
                let filter = counting.as_filter();
                let eval_ctx = ctx.with_bloom(&filter);
                if matches(tree, nid, list, &eval_ctx) {
                    out.push(nid);
                }
                if let Some(el) = tree.element(nid) {
                    let mut children = Vec::new();
                    let mut c = el.first_child_element();
                    while let Some(cid) = c {
                        children.push(cid);
                        c = tree.element(cid).and_then(DomElement::next_sibling_element);
                    }
                    if !children.is_empty() {
                        counting.push_element(el);
                        stack.push(DfsOp::Exit(nid));
                        for cid in children.into_iter().rev() {
                            stack.push(DfsOp::Enter(cid));
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Core Right-to-Left Evaluation
// ---------------------------------------------------------------------------

fn match_complex_from_unit<T: DomTreeView>(
    tree: &T,
    node_id: NodeId,
    selector: &ComplexSelector,
    unit_idx: usize,
    ctx: &MatchContext<'_>,
) -> bool {
    let Some(el) = tree.element(node_id) else {
        return false;
    };
    let unit = &selector.units[unit_idx];
    if !unit.pseudo_compounds.is_empty() {
        return false;
    }
    if !match_compound(tree, el, &unit.compound, ctx) {
        return false;
    }
    if unit_idx == 0 {
        return true;
    }
    walk_combinator_left(tree, el, selector, unit_idx, ctx)
}

fn walk_combinator_left<T: DomTreeView>(
    tree: &T,
    el: &T::Element,
    selector: &ComplexSelector,
    unit_idx: usize,
    ctx: &MatchContext<'_>,
) -> bool {
    let comb = selector.combinators[unit_idx - 1];
    match comb {
        Combinator::Child => {
            let Some(pid) = el.parent_element() else {
                return false;
            };
            match_complex_from_unit(tree, pid, selector, unit_idx - 1, ctx)
        }
        Combinator::Descendant => {
            let mut cur = el.parent_element();
            while let Some(pid) = cur {
                if match_complex_from_unit(tree, pid, selector, unit_idx - 1, ctx) {
                    return true;
                }
                cur = tree.element(pid).and_then(DomElement::parent_element);
            }
            false
        }
        Combinator::NextSibling => {
            let Some(prev) = el.prev_sibling_element() else {
                return false;
            };
            match_complex_from_unit(tree, prev, selector, unit_idx - 1, ctx)
        }
        Combinator::SubsequentSibling => {
            let mut cur = el.prev_sibling_element();
            while let Some(prev) = cur {
                if match_complex_from_unit(tree, prev, selector, unit_idx - 1, ctx) {
                    return true;
                }
                cur = tree
                    .element(prev)
                    .and_then(DomElement::prev_sibling_element);
            }
            false
        }
    }
}

fn match_compound<T: DomTreeView>(
    tree: &T,
    el: &T::Element,
    compound: &CompoundSelector,
    ctx: &MatchContext<'_>,
) -> bool {
    // Fast-fail order: ID -> TypeSelector -> Class -> ElementState -> Attribute -> Structural -> Logical
    for sub in &compound.subclasses {
        if let SubclassSelector::Id(id) = sub
            && !match_id(tree, el, id)
        {
            return false;
        }
    }

    if let Some(ts) = &compound.type_selector
        && !match_type_selector(tree, el, ts, ctx)
    {
        return false;
    }

    for sub in &compound.subclasses {
        if let SubclassSelector::Class(cls) = sub
            && !match_class(tree, el, cls)
        {
            return false;
        }
    }

    for sub in &compound.subclasses {
        if let SubclassSelector::PseudoClass(pc) = sub
            && is_fast_state_pseudo(pc)
            && !match_pseudo_class(tree, el, pc, ctx)
        {
            return false;
        }
    }

    for sub in &compound.subclasses {
        if let SubclassSelector::Attribute(attr) = sub
            && !match_attribute(tree, el, attr)
        {
            return false;
        }
    }

    for sub in &compound.subclasses {
        if let SubclassSelector::PseudoClass(pc) = sub
            && !is_fast_state_pseudo(pc)
            && !match_pseudo_class(tree, el, pc, ctx)
        {
            return false;
        }
    }

    true
}

#[inline]
fn is_html_element(el: &impl DomElement) -> bool {
    el.namespace_uri() == Some(HTML_NAMESPACE)
}

#[inline]
fn match_id<T: DomTreeView>(tree: &T, el: &T::Element, expected: &str) -> bool {
    let Some(actual) = el.id() else {
        return false;
    };
    if tree.is_quirks_mode() {
        actual.eq_ignore_ascii_case(expected)
    } else {
        actual == expected
    }
}

#[inline]
fn match_class<T: DomTreeView>(tree: &T, el: &T::Element, expected: &str) -> bool {
    if tree.is_quirks_mode() {
        el.class_list()
            .into_iter()
            .any(|c| c.eq_ignore_ascii_case(expected))
    } else {
        el.has_class(expected)
    }
}

fn match_namespace(
    ns_constraint: &NamespaceConstraint,
    el_ns: Option<&str>,
    default_ns: Option<&str>,
) -> bool {
    match ns_constraint {
        NamespaceConstraint::Default => match default_ns {
            Some(def) => el_ns == Some(def),
            None => true,
        },
        NamespaceConstraint::None => matches!(el_ns, None | Some("")),
        NamespaceConstraint::Any => true,
        NamespaceConstraint::Specific { uri, .. } => el_ns == Some(uri.as_str()),
    }
}

fn match_type_selector<T: DomTreeView>(
    tree: &T,
    el: &T::Element,
    ts: &TypeSelector,
    ctx: &MatchContext<'_>,
) -> bool {
    match ts {
        TypeSelector::Universal(ns) => {
            match_namespace(ns, el.namespace_uri(), ctx.default_namespace)
        }
        TypeSelector::Tag(qname) => {
            if !match_namespace(&qname.namespace, el.namespace_uri(), ctx.default_namespace) {
                return false;
            }
            if tree.is_html_document() && is_html_element(el) {
                el.tag_name().eq_ignore_ascii_case(&qname.local_name)
            } else {
                el.tag_name() == qname.local_name
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Attribute Matching (§10)
// ---------------------------------------------------------------------------

fn match_attribute<T: DomTreeView>(tree: &T, el: &T::Element, attr: &AttributeSelector) -> bool {
    let html_el = tree.is_html_document() && is_html_element(el);
    let lookup_name = if html_el
        && matches!(
            attr.name.namespace,
            NamespaceConstraint::Default | NamespaceConstraint::None
        ) {
        attr.name.local_name.to_ascii_lowercase()
    } else {
        attr.name.local_name.clone()
    };

    let values: Vec<&str> = match &attr.name.namespace {
        NamespaceConstraint::Default | NamespaceConstraint::None => tree
            .attr_with_namespace(el.node_id(), None, &lookup_name)
            .into_iter()
            .collect(),
        NamespaceConstraint::Specific { uri, .. } => tree
            .attr_with_namespace(el.node_id(), Some(uri.as_str()), &attr.name.local_name)
            .into_iter()
            .collect(),
        NamespaceConstraint::Any => {
            let mut vals = tree.attr_values_any_namespace(el.node_id(), &attr.name.local_name);
            if html_el && lookup_name != attr.name.local_name {
                vals.extend(tree.attr_values_any_namespace(el.node_id(), &lookup_name));
            }
            vals
        }
    };

    if values.is_empty() {
        return false;
    }

    let Some(matcher) = &attr.matcher else {
        return true;
    };

    let case_insensitive = match matcher.case_modifier {
        Some(AttrCaseModifier::AsciiCaseInsensitive) => true,
        Some(AttrCaseModifier::CaseSensitive) => false,
        None => {
            html_el
                && matches!(
                    attr.name.namespace,
                    NamespaceConstraint::Default | NamespaceConstraint::None
                )
                && is_html_case_insensitive_attr(&lookup_name)
        }
    };

    values
        .into_iter()
        .any(|actual| match_attr_value(actual, matcher.op, &matcher.value, case_insensitive))
}

#[inline]
fn is_css_whitespace(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0C')
}

fn match_attr_value(
    actual: &str,
    op: AttrOperator,
    expected: &str,
    case_insensitive: bool,
) -> bool {
    let eq = |a: &str, b: &str| -> bool {
        if case_insensitive {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
    };

    match op {
        AttrOperator::Equal => eq(actual, expected),
        AttrOperator::Includes => {
            if expected.is_empty() || expected.chars().any(is_css_whitespace) {
                return false;
            }
            actual
                .split(is_css_whitespace)
                .filter(|w| !w.is_empty())
                .any(|w| eq(w, expected))
        }
        AttrOperator::DashMatch => {
            if eq(actual, expected) {
                return true;
            }
            let len = expected.len();
            actual.len() > len
                && actual.is_char_boundary(len)
                && actual.as_bytes()[len] == b'-'
                && eq(&actual[..len], expected)
        }
        AttrOperator::Prefix => {
            if expected.is_empty() || actual.len() < expected.len() {
                return false;
            }
            let len = expected.len();
            actual.is_char_boundary(len) && eq(&actual[..len], expected)
        }
        AttrOperator::Suffix => {
            if expected.is_empty() || actual.len() < expected.len() {
                return false;
            }
            let start = actual.len() - expected.len();
            actual.is_char_boundary(start) && eq(&actual[start..], expected)
        }
        AttrOperator::Substring => {
            if expected.is_empty() {
                return false;
            }
            if !case_insensitive {
                actual.contains(expected)
            } else {
                actual
                    .to_ascii_lowercase()
                    .contains(&expected.to_ascii_lowercase())
            }
        }
    }
}

fn is_html_case_insensitive_attr(lowercase_name: &str) -> bool {
    matches!(
        lowercase_name,
        "accept"
            | "accept-charset"
            | "align"
            | "alink"
            | "autocomplete"
            | "axis"
            | "bgcolor"
            | "charset"
            | "checked"
            | "clear"
            | "codetype"
            | "color"
            | "compact"
            | "declare"
            | "defer"
            | "dir"
            | "direction"
            | "disabled"
            | "enctype"
            | "face"
            | "frame"
            | "hreflang"
            | "http-equiv"
            | "lang"
            | "language"
            | "link"
            | "media"
            | "method"
            | "multiple"
            | "nohref"
            | "noresize"
            | "noshade"
            | "nowrap"
            | "readonly"
            | "rel"
            | "rev"
            | "rules"
            | "scope"
            | "scrolling"
            | "selected"
            | "shape"
            | "target"
            | "text"
            | "type"
            | "valign"
            | "valuetype"
            | "vlink"
    )
}

// ---------------------------------------------------------------------------
// Pseudo-Class Matching
// ---------------------------------------------------------------------------

#[inline]
const fn is_fast_state_pseudo(pc: &PseudoClass) -> bool {
    matches!(
        pc,
        PseudoClass::Hover
            | PseudoClass::Focus
            | PseudoClass::FocusVisible
            | PseudoClass::Active
            | PseudoClass::Disabled
            | PseudoClass::Enabled
            | PseudoClass::Checked
            | PseudoClass::Link
            | PseudoClass::Visited
            | PseudoClass::AnyLink
            | PseudoClass::Target
            | PseudoClass::ReadOnly
            | PseudoClass::ReadWrite
            | PseudoClass::Required
            | PseudoClass::Optional
            | PseudoClass::Invalid
            | PseudoClass::Valid
            | PseudoClass::Scope
            | PseudoClass::Root
            | PseudoClass::Empty
            | PseudoClass::FirstChild
            | PseudoClass::LastChild
            | PseudoClass::OnlyChild
    )
}

fn match_pseudo_class<T: DomTreeView>(
    tree: &T,
    el: &T::Element,
    pc: &PseudoClass,
    ctx: &MatchContext<'_>,
) -> bool {
    let state = el.element_state();
    match pc {
        PseudoClass::Hover => state.contains(ElementState::HOVER),
        PseudoClass::Focus => state.contains(ElementState::FOCUS),
        PseudoClass::FocusVisible => state.contains(ElementState::FOCUS_VISIBLE),
        PseudoClass::FocusWithin => has_focused_descendant_or_self(tree, el.node_id()),
        PseudoClass::Active => state.contains(ElementState::ACTIVE),
        PseudoClass::Disabled => state.contains(ElementState::DISABLED),
        PseudoClass::Enabled => {
            !state.contains(ElementState::DISABLED) && is_disableable_element(tree, el)
        }
        PseudoClass::Checked => state.contains(ElementState::CHECKED),
        PseudoClass::Link => match ctx.visited_handling {
            VisitedHandling::Normal => {
                state.contains(ElementState::LINK) && !state.contains(ElementState::VISITED)
            }
            VisitedHandling::IgnoreVisited => {
                state.intersects(ElementState::LINK | ElementState::VISITED)
            }
        },
        PseudoClass::Visited => match ctx.visited_handling {
            VisitedHandling::Normal => state.contains(ElementState::VISITED),
            VisitedHandling::IgnoreVisited => false,
        },
        PseudoClass::AnyLink => state.intersects(ElementState::LINK | ElementState::VISITED),
        PseudoClass::Target => state.contains(ElementState::TARGET),
        PseudoClass::ReadOnly => state.contains(ElementState::READ_ONLY),
        PseudoClass::ReadWrite => {
            !state.contains(ElementState::READ_ONLY) && is_editable_element(tree, el)
        }
        PseudoClass::Required => state.contains(ElementState::REQUIRED),
        PseudoClass::Optional => {
            !state.contains(ElementState::REQUIRED) && is_required_capable_element(tree, el)
        }
        PseudoClass::Invalid => state.contains(ElementState::INVALID),
        PseudoClass::Valid => {
            !state.contains(ElementState::INVALID) && is_validatable_element(tree, el)
        }
        PseudoClass::Scope => {
            if !ctx.scoping_roots.is_empty() {
                ctx.scoping_roots.contains(&el.node_id())
            } else {
                tree.document_element() == Some(el.node_id())
            }
        }
        PseudoClass::Root => tree.document_element() == Some(el.node_id()),
        PseudoClass::Empty => el.is_empty_element(),
        PseudoClass::FirstChild => el.prev_sibling_element().is_none(),
        PseudoClass::LastChild => el.next_sibling_element().is_none(),
        PseudoClass::OnlyChild => {
            el.prev_sibling_element().is_none() && el.next_sibling_element().is_none()
        }
        PseudoClass::FirstOfType => !has_sibling_of_same_type(tree, el, false),
        PseudoClass::LastOfType => !has_sibling_of_same_type(tree, el, true),
        PseudoClass::OnlyOfType => {
            !has_sibling_of_same_type(tree, el, false) && !has_sibling_of_same_type(tree, el, true)
        }
        PseudoClass::NthChild { anb, of_selector } => {
            match_nth_child(tree, el, *anb, of_selector.as_deref(), false, ctx)
        }
        PseudoClass::NthLastChild { anb, of_selector } => {
            match_nth_child(tree, el, *anb, of_selector.as_deref(), true, ctx)
        }
        PseudoClass::NthOfType(anb) => match_nth_of_type(tree, el, *anb, false),
        PseudoClass::NthLastOfType(anb) => match_nth_of_type(tree, el, *anb, true),
        PseudoClass::Not(list) => {
            let no_bloom = ctx.without_bloom();
            !list.selectors.iter().any(|s| {
                match_complex_from_unit(tree, el.node_id(), s, s.units.len() - 1, &no_bloom)
            })
        }
        PseudoClass::Is(flist) | PseudoClass::Where(flist) => {
            let no_bloom = ctx.without_bloom();
            flist.items.iter().any(|item| match item {
                ForgivingSelectorItem::Valid(s) => {
                    match_complex_from_unit(tree, el.node_id(), s, s.units.len() - 1, &no_bloom)
                }
                ForgivingSelectorItem::Invalid(_) => false,
            })
        }
        PseudoClass::Has(rels) => {
            let no_bloom = ctx.without_bloom();
            rels.iter()
                .any(|rel| match_has_relative(tree, el.node_id(), rel, &no_bloom))
        }
        PseudoClass::Host(_) => false,
        PseudoClass::Dir(dir) => match_dir(tree, el.node_id(), *dir),
        PseudoClass::Lang(langs) => match_lang(tree, el.node_id(), langs),
        PseudoClass::Defined => !el.tag_name().contains('-'),
        PseudoClass::Open => el.attr("open").is_some(),
    }
}

fn is_disableable_element<T: DomTreeView>(tree: &T, el: &T::Element) -> bool {
    if !tree.is_html_document() || !is_html_element(el) {
        return true;
    }
    let tag = el.tag_name();
    tag.eq_ignore_ascii_case("button")
        || tag.eq_ignore_ascii_case("input")
        || tag.eq_ignore_ascii_case("select")
        || tag.eq_ignore_ascii_case("textarea")
        || tag.eq_ignore_ascii_case("optgroup")
        || tag.eq_ignore_ascii_case("option")
        || tag.eq_ignore_ascii_case("fieldset")
}

fn is_editable_element<T: DomTreeView>(tree: &T, el: &T::Element) -> bool {
    if !tree.is_html_document() || !is_html_element(el) {
        return false;
    }
    let tag = el.tag_name();
    if tag.eq_ignore_ascii_case("input") || tag.eq_ignore_ascii_case("textarea") {
        return true;
    }
    matches!(
        el.attr("contenteditable"),
        Some("" | "true" | "plaintext-only")
    )
}

fn is_required_capable_element<T: DomTreeView>(tree: &T, el: &T::Element) -> bool {
    if !tree.is_html_document() || !is_html_element(el) {
        return true;
    }
    let tag = el.tag_name();
    tag.eq_ignore_ascii_case("input")
        || tag.eq_ignore_ascii_case("select")
        || tag.eq_ignore_ascii_case("textarea")
}

fn is_validatable_element<T: DomTreeView>(tree: &T, el: &T::Element) -> bool {
    if !tree.is_html_document() || !is_html_element(el) {
        return true;
    }
    let tag = el.tag_name();
    tag.eq_ignore_ascii_case("input")
        || tag.eq_ignore_ascii_case("select")
        || tag.eq_ignore_ascii_case("textarea")
        || tag.eq_ignore_ascii_case("button")
        || tag.eq_ignore_ascii_case("fieldset")
        || tag.eq_ignore_ascii_case("form")
}

fn has_focused_descendant_or_self<T: DomTreeView>(tree: &T, root_id: NodeId) -> bool {
    let mut stack = vec![root_id];
    while let Some(nid) = stack.pop() {
        let Some(el) = tree.element(nid) else {
            continue;
        };
        if el.element_state().contains(ElementState::FOCUS) {
            return true;
        }
        let mut c = el.first_child_element();
        while let Some(cid) = c {
            stack.push(cid);
            c = tree.element(cid).and_then(DomElement::next_sibling_element);
        }
    }
    false
}

#[inline]
fn same_element_type<T: DomTreeView>(tree: &T, a: &T::Element, b: &T::Element) -> bool {
    if a.namespace_uri() != b.namespace_uri() {
        return false;
    }
    if tree.is_html_document() && is_html_element(a) {
        a.tag_name().eq_ignore_ascii_case(b.tag_name())
    } else {
        a.tag_name() == b.tag_name()
    }
}

fn has_sibling_of_same_type<T: DomTreeView>(tree: &T, el: &T::Element, forward: bool) -> bool {
    let mut cur = if forward {
        el.next_sibling_element()
    } else {
        el.prev_sibling_element()
    };
    while let Some(sid) = cur {
        let Some(sib) = tree.element(sid) else {
            break;
        };
        if same_element_type(tree, el, sib) {
            return true;
        }
        cur = if forward {
            sib.next_sibling_element()
        } else {
            sib.prev_sibling_element()
        };
    }
    false
}

#[inline]
fn matches_anb(index_1_based: i64, anb: AnPlusB) -> bool {
    let a = i64::from(anb.a);
    let b = i64::from(anb.b);
    if a == 0 {
        index_1_based == b && b >= 1
    } else if a > 0 {
        index_1_based >= b && (index_1_based - b) % a == 0
    } else {
        index_1_based <= b && (b - index_1_based) % (-a) == 0
    }
}

fn match_nth_child<T: DomTreeView>(
    tree: &T,
    el: &T::Element,
    anb: AnPlusB,
    of_selector: Option<&SelectorList>,
    from_end: bool,
    ctx: &MatchContext<'_>,
) -> bool {
    let no_bloom = ctx.without_bloom();
    if let Some(sel) = of_selector
        && !matches(tree, el.node_id(), sel, &no_bloom)
    {
        return false;
    }

    let mut idx = 1i64;
    let mut cur = if from_end {
        el.next_sibling_element()
    } else {
        el.prev_sibling_element()
    };
    while let Some(sid) = cur {
        let Some(sib) = tree.element(sid) else {
            break;
        };
        let count_it = match of_selector {
            Some(sel) => matches(tree, sid, sel, &no_bloom),
            None => true,
        };
        if count_it {
            idx += 1;
        }
        cur = if from_end {
            sib.next_sibling_element()
        } else {
            sib.prev_sibling_element()
        };
    }
    matches_anb(idx, anb)
}

fn match_nth_of_type<T: DomTreeView>(
    tree: &T,
    el: &T::Element,
    anb: AnPlusB,
    from_end: bool,
) -> bool {
    let mut idx = 1i64;
    let mut cur = if from_end {
        el.next_sibling_element()
    } else {
        el.prev_sibling_element()
    };
    while let Some(sid) = cur {
        let Some(sib) = tree.element(sid) else {
            break;
        };
        if same_element_type(tree, el, sib) {
            idx += 1;
        }
        cur = if from_end {
            sib.next_sibling_element()
        } else {
            sib.prev_sibling_element()
        };
    }
    matches_anb(idx, anb)
}

fn match_dir<T: DomTreeView>(tree: &T, node_id: NodeId, expected: TextDirection) -> bool {
    let mut cur = Some(node_id);
    let mut resolved = TextDirection::Ltr;
    while let Some(nid) = cur {
        let Some(el) = tree.element(nid) else {
            break;
        };
        if let Some(dir_attr) = el.attr("dir") {
            if dir_attr.eq_ignore_ascii_case("ltr") {
                resolved = TextDirection::Ltr;
                break;
            } else if dir_attr.eq_ignore_ascii_case("rtl") {
                resolved = TextDirection::Rtl;
                break;
            }
        }
        cur = el.parent_element();
    }
    resolved == expected
}

fn match_lang<T: DomTreeView>(tree: &T, node_id: NodeId, targets: &[String]) -> bool {
    let mut cur = Some(node_id);
    let mut found_lang: Option<&str> = None;
    while let Some(nid) = cur {
        let Some(el) = tree.element(nid) else {
            break;
        };
        if let Some(l) = tree
            .attr_with_namespace(nid, Some("http://www.w3.org/XML/1998/namespace"), "lang")
            .or_else(|| el.attr("lang"))
            && !l.is_empty()
        {
            found_lang = Some(l);
            break;
        }
        cur = el.parent_element();
    }
    let Some(lang) = found_lang else {
        return false;
    };
    targets.iter().any(|target| {
        if target == "*" {
            return true;
        }
        if lang.eq_ignore_ascii_case(target) {
            return true;
        }
        lang.len() > target.len()
            && lang.is_char_boundary(target.len())
            && lang.as_bytes()[target.len()] == b'-'
            && lang[..target.len()].eq_ignore_ascii_case(target)
    })
}

// ---------------------------------------------------------------------------
// Relational `:has(<relative-selector-list>)` Forward Evaluation
// ---------------------------------------------------------------------------

fn match_has_relative<T: DomTreeView>(
    tree: &T,
    anchor_id: NodeId,
    rel: &RelativeSelector,
    ctx: &MatchContext<'_>,
) -> bool {
    if rel
        .selector
        .flags
        .contains(SelectorFlags::HAS_PSEUDO_ELEMENT)
    {
        return false;
    }
    let Some(anchor_el) = tree.element(anchor_id) else {
        return false;
    };
    let single_unit = rel.selector.units.len() == 1;

    match rel.combinator {
        None | Some(Combinator::Descendant) => {
            let mut stack = Vec::new();
            push_children_rev(tree, anchor_el, &mut stack);
            while let Some(cand) = stack.pop() {
                if match_relative_complex_at(
                    tree,
                    cand,
                    &rel.selector,
                    rel.selector.units.len() - 1,
                    anchor_id,
                    rel.combinator,
                    ctx,
                ) {
                    return true;
                }
                if let Some(cel) = tree.element(cand) {
                    push_children_rev(tree, cel, &mut stack);
                }
            }
            false
        }
        Some(Combinator::Child) => {
            if single_unit {
                let mut c = anchor_el.first_child_element();
                while let Some(cid) = c {
                    if match_relative_complex_at(
                        tree,
                        cid,
                        &rel.selector,
                        0,
                        anchor_id,
                        rel.combinator,
                        ctx,
                    ) {
                        return true;
                    }
                    c = tree.element(cid).and_then(DomElement::next_sibling_element);
                }
                false
            } else {
                let mut stack = Vec::new();
                push_children_rev(tree, anchor_el, &mut stack);
                while let Some(cand) = stack.pop() {
                    if match_relative_complex_at(
                        tree,
                        cand,
                        &rel.selector,
                        rel.selector.units.len() - 1,
                        anchor_id,
                        rel.combinator,
                        ctx,
                    ) {
                        return true;
                    }
                    if let Some(cel) = tree.element(cand) {
                        push_children_rev(tree, cel, &mut stack);
                    }
                }
                false
            }
        }
        Some(Combinator::NextSibling) => {
            let Some(next) = anchor_el.next_sibling_element() else {
                return false;
            };
            if single_unit {
                return match_relative_complex_at(
                    tree,
                    next,
                    &rel.selector,
                    0,
                    anchor_id,
                    rel.combinator,
                    ctx,
                );
            }
            // Multi-unit relative selector after `+`: check `next` and its descendants (or following siblings).
            let mut sib = Some(next);
            let mut stack = Vec::new();
            while let Some(sid) = sib {
                stack.push(sid);
                sib = tree.element(sid).and_then(DomElement::next_sibling_element);
            }
            while let Some(cand) = stack.pop() {
                if match_relative_complex_at(
                    tree,
                    cand,
                    &rel.selector,
                    rel.selector.units.len() - 1,
                    anchor_id,
                    rel.combinator,
                    ctx,
                ) {
                    return true;
                }
                if let Some(cel) = tree.element(cand) {
                    push_children_rev(tree, cel, &mut stack);
                }
            }
            false
        }
        Some(Combinator::SubsequentSibling) => {
            let mut sib = anchor_el.next_sibling_element();
            if single_unit {
                while let Some(sid) = sib {
                    if match_relative_complex_at(
                        tree,
                        sid,
                        &rel.selector,
                        0,
                        anchor_id,
                        rel.combinator,
                        ctx,
                    ) {
                        return true;
                    }
                    sib = tree.element(sid).and_then(DomElement::next_sibling_element);
                }
                return false;
            }
            let mut stack = Vec::new();
            let mut sibs = Vec::new();
            while let Some(sid) = sib {
                sibs.push(sid);
                sib = tree.element(sid).and_then(DomElement::next_sibling_element);
            }
            for sid in sibs.into_iter().rev() {
                stack.push(sid);
            }
            while let Some(cand) = stack.pop() {
                if match_relative_complex_at(
                    tree,
                    cand,
                    &rel.selector,
                    rel.selector.units.len() - 1,
                    anchor_id,
                    rel.combinator,
                    ctx,
                ) {
                    return true;
                }
                if let Some(cel) = tree.element(cand) {
                    push_children_rev(tree, cel, &mut stack);
                }
            }
            false
        }
    }
}

fn push_children_rev<T: DomTreeView>(tree: &T, el: &T::Element, stack: &mut Vec<NodeId>) {
    let mut children = Vec::new();
    let mut c = el.first_child_element();
    while let Some(cid) = c {
        children.push(cid);
        c = tree.element(cid).and_then(DomElement::next_sibling_element);
    }
    for cid in children.into_iter().rev() {
        stack.push(cid);
    }
}

fn match_relative_complex_at<T: DomTreeView>(
    tree: &T,
    node_id: NodeId,
    selector: &ComplexSelector,
    unit_idx: usize,
    anchor_id: NodeId,
    anchor_comb: Option<Combinator>,
    ctx: &MatchContext<'_>,
) -> bool {
    let Some(el) = tree.element(node_id) else {
        return false;
    };
    let unit = &selector.units[unit_idx];
    if !unit.pseudo_compounds.is_empty() {
        return false;
    }
    if !match_compound(tree, el, &unit.compound, ctx) {
        return false;
    }
    if unit_idx == 0 {
        return satisfies_anchor_relation(tree, node_id, anchor_id, anchor_comb);
    }
    let comb = selector.combinators[unit_idx - 1];
    match comb {
        Combinator::Child => {
            let Some(pid) = el.parent_element() else {
                return false;
            };
            match_relative_complex_at(
                tree,
                pid,
                selector,
                unit_idx - 1,
                anchor_id,
                anchor_comb,
                ctx,
            )
        }
        Combinator::Descendant => {
            let mut cur = el.parent_element();
            while let Some(pid) = cur {
                if pid == anchor_id {
                    // Do not walk past the `:has()` anchor when matching relative descendant combinators.
                    break;
                }
                if match_relative_complex_at(
                    tree,
                    pid,
                    selector,
                    unit_idx - 1,
                    anchor_id,
                    anchor_comb,
                    ctx,
                ) {
                    return true;
                }
                cur = tree.element(pid).and_then(DomElement::parent_element);
            }
            false
        }
        Combinator::NextSibling => {
            let Some(prev) = el.prev_sibling_element() else {
                return false;
            };
            match_relative_complex_at(
                tree,
                prev,
                selector,
                unit_idx - 1,
                anchor_id,
                anchor_comb,
                ctx,
            )
        }
        Combinator::SubsequentSibling => {
            let mut cur = el.prev_sibling_element();
            while let Some(prev) = cur {
                if match_relative_complex_at(
                    tree,
                    prev,
                    selector,
                    unit_idx - 1,
                    anchor_id,
                    anchor_comb,
                    ctx,
                ) {
                    return true;
                }
                cur = tree
                    .element(prev)
                    .and_then(DomElement::prev_sibling_element);
            }
            false
        }
    }
}

fn satisfies_anchor_relation<T: DomTreeView>(
    tree: &T,
    leftmost_id: NodeId,
    anchor_id: NodeId,
    anchor_comb: Option<Combinator>,
) -> bool {
    match anchor_comb {
        None | Some(Combinator::Descendant) => {
            let mut cur = tree
                .element(leftmost_id)
                .and_then(DomElement::parent_element);
            while let Some(pid) = cur {
                if pid == anchor_id {
                    return true;
                }
                cur = tree.element(pid).and_then(DomElement::parent_element);
            }
            false
        }
        Some(Combinator::Child) => {
            tree.element(leftmost_id)
                .and_then(DomElement::parent_element)
                == Some(anchor_id)
        }
        Some(Combinator::NextSibling) => {
            tree.element(leftmost_id)
                .and_then(DomElement::prev_sibling_element)
                == Some(anchor_id)
        }
        Some(Combinator::SubsequentSibling) => {
            let mut cur = tree
                .element(leftmost_id)
                .and_then(DomElement::prev_sibling_element);
            while let Some(prev) = cur {
                if prev == anchor_id {
                    return true;
                }
                cur = tree
                    .element(prev)
                    .and_then(DomElement::prev_sibling_element);
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_selector_list;
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    struct UnitEl {
        id_num: NodeId,
        tag: String,
        ns: Option<String>,
        dom_id: Option<String>,
        classes: Vec<String>,
        attrs: BTreeMap<(Option<String>, String), String>,
        parent: Option<NodeId>,
        prev: Option<NodeId>,
        next: Option<NodeId>,
        first_child: Option<NodeId>,
        last_child: Option<NodeId>,
        empty: bool,
        state: ElementState,
    }

    impl DomElement for UnitEl {
        fn node_id(&self) -> NodeId {
            self.id_num
        }
        fn tag_name(&self) -> &str {
            &self.tag
        }
        fn namespace_uri(&self) -> Option<&str> {
            self.ns.as_deref()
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
            self.attrs
                .get(&(None, name.to_string()))
                .map(String::as_str)
        }
        fn parent_element(&self) -> Option<NodeId> {
            self.parent
        }
        fn prev_sibling_element(&self) -> Option<NodeId> {
            self.prev
        }
        fn next_sibling_element(&self) -> Option<NodeId> {
            self.next
        }
        fn first_child_element(&self) -> Option<NodeId> {
            self.first_child
        }
        fn last_child_element(&self) -> Option<NodeId> {
            self.last_child
        }
        fn is_empty_element(&self) -> bool {
            self.empty
        }
        fn element_state(&self) -> ElementState {
            self.state
        }
    }

    struct UnitTree {
        nodes: Vec<UnitEl>,
        doc_el: Option<NodeId>,
        is_html: bool,
        is_quirks: bool,
    }

    impl UnitTree {
        fn new(is_html: bool, is_quirks: bool) -> Self {
            Self {
                nodes: Vec::new(),
                doc_el: None,
                is_html,
                is_quirks,
            }
        }

        fn add(&mut self, parent: Option<NodeId>, tag: &str) -> NodeId {
            let id = NodeId(self.nodes.len() as u64);
            let mut el = UnitEl {
                id_num: id,
                tag: tag.to_string(),
                ns: Some(HTML_NAMESPACE.to_string()),
                dom_id: None,
                classes: Vec::new(),
                attrs: BTreeMap::new(),
                parent,
                prev: None,
                next: None,
                first_child: None,
                last_child: None,
                empty: true,
                state: ElementState::empty(),
            };
            if let Some(pid) = parent {
                let prev_last = self.nodes[pid.0 as usize].last_child;
                el.prev = prev_last;
                if let Some(prev) = prev_last {
                    self.nodes[prev.0 as usize].next = Some(id);
                } else {
                    self.nodes[pid.0 as usize].first_child = Some(id);
                }
                self.nodes[pid.0 as usize].last_child = Some(id);
                self.nodes[pid.0 as usize].empty = false;
            } else if self.doc_el.is_none() {
                self.doc_el = Some(id);
            }
            self.nodes.push(el);
            id
        }
    }

    impl DomTreeView for UnitTree {
        type Element = UnitEl;
        fn element(&self, id: NodeId) -> Option<&Self::Element> {
            self.nodes.get(id.0 as usize)
        }
        fn document_element(&self) -> Option<NodeId> {
            self.doc_el
        }
        fn is_html_document(&self) -> bool {
            self.is_html
        }
        fn is_quirks_mode(&self) -> bool {
            self.is_quirks
        }
        fn attr_with_namespace(
            &self,
            id: NodeId,
            ns: Option<&str>,
            local_name: &str,
        ) -> Option<&str> {
            self.element(id)?
                .attrs
                .get(&(ns.map(str::to_string), local_name.to_string()))
                .map(String::as_str)
        }
    }

    fn m(tree: &UnitTree, nid: NodeId, sel: &str) -> bool {
        let parsed = parse_selector_list(sel).unwrap();
        let ctx = MatchContext::new();
        let bloom = AncestorBloomFilter::from_ancestors(tree, nid);
        let bctx = ctx.with_bloom(&bloom);
        let r1 = matches(tree, nid, &parsed, &ctx);
        let r2 = matches(tree, nid, &parsed, &bctx);
        assert_eq!(r1, r2, "Bloom mismatch for {sel:?} on {nid:?}");
        r1
    }

    #[test]
    fn slice1_state_and_structural_pseudos() {
        let mut t = UnitTree::new(true, false);
        let html = t.add(None, "html");
        let form = t.add(Some(html), "form");
        let btn = t.add(Some(form), "button");
        let inp = t.add(Some(form), "input");
        let link = t.add(Some(form), "a");
        let visited_link = t.add(Some(form), "a");
        let empty_div = t.add(Some(form), "div");

        t.nodes[btn.0 as usize].state =
            ElementState::HOVER | ElementState::ACTIVE | ElementState::DISABLED;
        t.nodes[inp.0 as usize].state = ElementState::FOCUS
            | ElementState::FOCUS_VISIBLE
            | ElementState::CHECKED
            | ElementState::READ_ONLY
            | ElementState::REQUIRED
            | ElementState::INVALID;
        t.nodes[link.0 as usize].state = ElementState::LINK | ElementState::TARGET;
        t.nodes[visited_link.0 as usize].state = ElementState::LINK | ElementState::VISITED;
        t.nodes[empty_div.0 as usize].empty = true;

        assert!(m(&t, html, ":root"));
        assert!(!m(&t, form, ":root"));
        assert!(m(&t, form, ":focus-within"));
        assert!(m(&t, btn, ":hover:active:disabled"));
        assert!(!m(&t, btn, ":enabled"));
        assert!(m(
            &t,
            inp,
            ":enabled:focus:focus-visible:checked:read-only:required:invalid"
        ));
        assert!(!m(&t, inp, ":optional"));
        assert!(!m(&t, inp, ":valid"));
        assert!(m(&t, link, ":link:any-link:target:not(:visited)"));
        assert!(m(&t, visited_link, ":visited:any-link:not(:link)"));
        assert!(m(&t, empty_div, "div:empty:last-child:only-of-type"));
        assert!(m(&t, btn, ":first-child:first-of-type:only-of-type"));
        assert!(m(&t, link, "a:first-of-type"));
        assert!(m(&t, visited_link, "a:last-of-type"));

        // `IgnoreVisited` privacy check
        let priv_ctx = MatchContext {
            visited_handling: VisitedHandling::IgnoreVisited,
            ..MatchContext::new()
        };
        assert!(!matches(
            &t,
            visited_link,
            &parse_selector_list(":visited").unwrap(),
            &priv_ctx
        ));
        assert!(matches(
            &t,
            visited_link,
            &parse_selector_list(":link").unwrap(),
            &priv_ctx
        ));
    }

    #[test]
    fn all_attribute_operators_modifiers_and_combinators() {
        let mut t = UnitTree::new(true, false);
        let root = t.add(None, "main");
        let d1 = t.add(Some(root), "div");
        let d2 = t.add(Some(root), "div");
        let s1 = t.add(Some(d2), "span");
        let s2 = t.add(Some(d2), "span");

        t.nodes[d1.0 as usize].dom_id = Some("first".into());
        t.nodes[d1.0 as usize].classes = vec!["alpha".into(), "beta".into()];
        t.nodes[d1.0 as usize]
            .attrs
            .insert((None, "data-tags".into()), "one TWO three".into());
        t.nodes[d1.0 as usize]
            .attrs
            .insert((None, "lang".into()), "en-US".into());
        t.nodes[d1.0 as usize]
            .attrs
            .insert((None, "type".into()), "SUBMIT".into());

        assert!(m(&t, d1, r#"[data-tags~="TWO"]"#));
        assert!(!m(&t, d1, r#"[data-tags~="two"]"#));
        assert!(m(&t, d1, r#"[data-tags~="two" i]"#));
        assert!(m(&t, d1, r#"[data-tags^="one"]"#));
        assert!(m(&t, d1, r#"[data-tags$="THREE" i]"#));
        assert!(m(&t, d1, r#"[data-tags*="TWO"]"#));
        assert!(m(&t, d1, r#"[lang|="en"]"#));
        assert!(m(&t, d1, r#"[type="submit"]"#));
        assert!(!m(&t, d1, r#"[type="submit" s]"#));
        assert!(!m(&t, d1, r#"[data-tags^=""]"#));
        assert!(!m(&t, d1, r#"[data-tags~="one TWO"]"#));

        assert!(m(&t, s2, "main > div + div > span + span"));
        assert!(m(&t, s2, "#first ~ div span"));
        assert!(m(
            &t,
            s1,
            ":is(.missing, main) :where(div.nope, div) > span:first-child"
        ));
        assert!(m(&t, d1, "div:has(~ div > span)"));
        assert!(m(&t, root, ":has(> div + div > span:last-child)"));

        let sel_of = parse_selector_list("span:nth-child(1 of span)").unwrap();
        assert!(matches(&t, s1, &sel_of, &MatchContext::new()));
        assert!(!matches(&t, s2, &sel_of, &MatchContext::new()));

        assert_eq!(
            query_selector(
                &t,
                root,
                &parse_selector_list(":scope > div + div").unwrap(),
                &MatchContext::new()
            ),
            Some(d2)
        );
        assert_eq!(
            query_selector_all(
                &t,
                root,
                &parse_selector_list("span").unwrap(),
                &MatchContext::new()
            ),
            vec![s1, s2]
        );
        assert_eq!(
            closest(
                &t,
                s2,
                &parse_selector_list("main").unwrap(),
                &MatchContext::new()
            ),
            Some(root)
        );
    }

    #[test]
    fn quirks_mode_and_xml_case_sensitivity() {
        let mut quirks = UnitTree::new(true, true);
        let qroot = quirks.add(None, "HTML");
        let qdiv = quirks.add(Some(qroot), "DIV");
        quirks.nodes[qdiv.0 as usize].dom_id = Some("MyId".into());
        quirks.nodes[qdiv.0 as usize].classes = vec!["Card".into()];
        assert!(m(&quirks, qdiv, "#myid.card"));

        let mut xml = UnitTree::new(false, false);
        let xroot = xml.add(None, "Root");
        xml.nodes[xroot.0 as usize].ns = Some("urn:example".into());
        assert!(m(&xml, xroot, "Root"));
        assert!(!m(&xml, xroot, "root"));
    }
}
