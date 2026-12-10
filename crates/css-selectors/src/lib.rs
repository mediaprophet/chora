#![forbid(unsafe_code)]
//! Clean-room W3C Selectors Level 4 AST, parser, specificity, Bloom filter, and right-to-left matcher.

pub mod ast;
pub mod bloom;
pub mod matcher;
pub mod parser;
pub mod serialize;
pub mod specificity;

pub use ast::{
    AttrCaseModifier, AttrMatcher, AttrOperator, AttributeSelector, Combinator, ComplexSelector,
    ComplexSelectorUnit, CompoundSelector, ForgivingSelectorItem, ForgivingSelectorList,
    NamespaceConstraint, PseudoClass, PseudoCompoundSelector, PseudoElement, QualifiedName,
    RelativeSelector, SelectorBloomHints, SelectorFlags, SelectorList, SubclassSelector,
    TypeSelector,
};
pub use bloom::{AncestorBloomFilter, BloomKeyKind, CountingAncestorBloom, extract_bloom_hints};
pub use matcher::{
    DomTreeView, MatchContext, VisitedHandling, closest, matches, matches_complex,
    matches_with_pseudo_element, query_selector, query_selector_all, query_selector_all_document,
    query_selector_document,
};
pub use parser::{
    parse_forgiving_selector_list, parse_forgiving_selector_list_with_namespaces,
    parse_relative_selector_list, parse_relative_selector_list_with_namespaces,
    parse_selector_from_component_values, parse_selector_from_component_values_with_namespaces,
    parse_selector_list, parse_selector_list_with_namespaces,
};
pub use serialize::{
    serialize_complex_selector, serialize_forgiving_selector_list, serialize_selector_list,
};
pub use specificity::{
    Specificity, compute_complex_specificity, compute_compound_specificity,
    compute_forgiving_list_specificity,
};

use css_syntax::Span;
use std::collections::BTreeMap;

/// Parse error emitted when a CSS selector violates Selectors Level 4 grammar or constraints.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectorParseError {
    pub kind: SelectorParseErrorKind,
    pub span: Span,
}

impl SelectorParseError {
    #[inline]
    pub const fn new(kind: SelectorParseErrorKind, span: Span) -> Self {
        Self { kind, span }
    }
}

/// Classification of selector parse failures.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SelectorParseErrorKind {
    EmptySelector,
    UnexpectedToken,
    UnexpectedTrailingTokens,
    InvalidNamespacePrefix,
    InvalidCombinator,
    InvalidAttributeSelector,
    InvalidAnPlusB,
    UnknownPseudoClass,
    UnknownPseudoElement,
    InvalidPseudoElementPosition,
    DisallowedNestedHas,
    DisallowedPseudoElementInLogicalPseudo,
    InvalidSyntaxToken,
}

impl core::fmt::Display for SelectorParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "CSS selector parse error ({:?}) at {}..{}",
            self.kind, self.span.start, self.span.end
        )
    }
}

impl std::error::Error for SelectorParseError {}

/// Declared CSS `@namespace` bindings passed to selector parsing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NamespaceMap {
    pub default_namespace: Option<String>,
    pub prefixes: BTreeMap<String, String>,
}

impl NamespaceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_default(mut self, uri: impl Into<String>) -> Self {
        self.default_namespace = Some(uri.into());
        self
    }

    pub fn insert_prefix(&mut self, prefix: impl Into<String>, uri: impl Into<String>) {
        self.prefixes.insert(prefix.into(), uri.into());
    }

    pub fn resolve_prefix(&self, prefix: &str) -> Option<&str> {
        self.prefixes.get(prefix).map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_and_namespace_map_smoke() {
        let err = SelectorParseError::new(SelectorParseErrorKind::EmptySelector, Span::new(0, 0));
        assert!(err.to_string().contains("EmptySelector"));

        let mut ns = NamespaceMap::new().with_default("http://www.w3.org/1999/xhtml");
        ns.insert_prefix("svg", "http://www.w3.org/2000/svg");
        assert_eq!(
            ns.default_namespace.as_deref(),
            Some("http://www.w3.org/1999/xhtml")
        );
        assert_eq!(ns.resolve_prefix("svg"), Some("http://www.w3.org/2000/svg"));
        assert_eq!(ns.resolve_prefix("xlink"), None);
    }
}
