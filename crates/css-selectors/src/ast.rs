//! Clean-room W3C Selectors Level 4 AST with iterative `Drop`.

use browser_abi::style::TextDirection;
use css_syntax::AnPlusB;

use crate::specificity::Specificity;

/// Bloom filter hints extracted from guaranteed ancestor-spine units of a `ComplexSelector`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SelectorBloomHints {
    pub required_mask: u64,
}

/// Summary flags describing selector capabilities and evaluation hints.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SelectorFlags(u32);

impl SelectorFlags {
    pub const NONE: Self = Self(0);
    pub const HAS_PSEUDO_ELEMENT: Self = Self(1 << 0);
    pub const USES_STATE_PSEUDO: Self = Self(1 << 1);
    pub const USES_STRUCTURAL_PSEUDO: Self = Self(1 << 2);
    pub const USES_HAS: Self = Self(1 << 3);
    pub const USES_IS_OR_WHERE: Self = Self(1 << 4);
    pub const USES_SCOPE: Self = Self(1 << 5);
    pub const USES_ROOT: Self = Self(1 << 6);
    pub const USES_VISITED: Self = Self(1 << 7);

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Comma-separated list of complex selectors (`<selector-list>`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectorList {
    pub selectors: Vec<ComplexSelector>,
}

impl Drop for SelectorList {
    fn drop(&mut self) {
        let selectors = std::mem::take(&mut self.selectors);
        drain_complex_selectors(selectors);
    }
}

/// Single complex selector (`<complex-selector>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComplexSelector {
    /// Stored left-to-right; evaluator iterates right-to-left (subject at `units.last()`).
    pub units: Vec<ComplexSelectorUnit>,
    /// Combinator at `combinators[i]` connects `units[i]` (left) and `units[i + 1]` (right).
    pub combinators: Vec<Combinator>,
    pub specificity: Specificity,
    pub flags: SelectorFlags,
    pub bloom_hints: SelectorBloomHints,
}

impl Drop for ComplexSelector {
    fn drop(&mut self) {
        let units = std::mem::take(&mut self.units);
        drain_complex_units(units);
    }
}

/// Combinator between adjacent complex selector units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Combinator {
    Descendant,        // ' '
    Child,             // '>'
    NextSibling,       // '+'
    SubsequentSibling, // '~'
}

/// Compound selector plus optional trailing pseudo-element compounds (`<complex-selector-unit>`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComplexSelectorUnit {
    pub compound: CompoundSelector,
    /// Optional trailing pseudo-element + trailing pseudo-classes (e.g. `::before:hover`).
    pub pseudo_compounds: Vec<PseudoCompoundSelector>,
}

impl Drop for ComplexSelectorUnit {
    fn drop(&mut self) {
        let subclasses = std::mem::take(&mut self.compound.subclasses);
        let pseudo_compounds = std::mem::take(&mut self.pseudo_compounds);
        drain_subclasses_and_pseudos(subclasses, pseudo_compounds);
    }
}

/// Compound selector (`<compound-selector>`): optional type selector + zero or more subclass selectors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompoundSelector {
    pub type_selector: Option<TypeSelector>,
    pub subclasses: Vec<SubclassSelector>,
}

impl Drop for CompoundSelector {
    fn drop(&mut self) {
        let subclasses = std::mem::take(&mut self.subclasses);
        drain_subclasses(subclasses);
    }
}

/// Pseudo-element followed by zero or more trailing pseudo-classes (`<pseudo-compound-selector>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PseudoCompoundSelector {
    pub pseudo_element: PseudoElement,
    pub trailing_pseudo_classes: Vec<PseudoClass>,
}

impl Drop for PseudoCompoundSelector {
    fn drop(&mut self) {
        let trailing = std::mem::take(&mut self.trailing_pseudo_classes);
        drain_pseudo_classes(trailing);
    }
}

/// Namespace constraint for type and attribute selectors.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum NamespaceConstraint {
    /// No explicit prefix (`div`, `[attr]`).
    Default,
    /// Explicit empty namespace (`|div`, `[|attr]`).
    None,
    /// Wildcard namespace (`*|div`, `[*|attr]`).
    Any,
    /// Prefix resolved to namespace URI via `NamespaceMap`.
    Specific { prefix: String, uri: String },
}

/// Namespace-qualified local name (`<wq-name>`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct QualifiedName {
    pub namespace: NamespaceConstraint,
    pub local_name: String,
}

/// Type or universal selector (`<type-selector>`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TypeSelector {
    Tag(QualifiedName),
    Universal(NamespaceConstraint),
}

/// Subclass selector (`<subclass-selector>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubclassSelector {
    Id(String),
    Class(String),
    Attribute(AttributeSelector),
    PseudoClass(PseudoClass),
}

/// Attribute selector (`[name]` or `[name op value modifier?]`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AttributeSelector {
    pub name: QualifiedName,
    pub matcher: Option<AttrMatcher>,
}

/// Attribute value comparison operator and case modifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AttrMatcher {
    pub op: AttrOperator,
    pub value: String,
    pub case_modifier: Option<AttrCaseModifier>,
}

/// Attribute comparison operator (`=`, `~=`, `|=`, `^=`, `$=`, `*=`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrOperator {
    Equal,
    Includes,
    DashMatch,
    Prefix,
    Suffix,
    Substring,
}

/// Attribute value case sensitivity modifier (`i` / `s`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrCaseModifier {
    AsciiCaseInsensitive,
    CaseSensitive,
}

/// Supported W3C Selectors Level 4 pseudo-classes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PseudoClass {
    // Interactive / State (backed by browser_abi::dom::ElementState)
    Hover,
    Focus,
    FocusVisible,
    FocusWithin,
    Active,
    Disabled,
    Enabled,
    Checked,
    Link,
    Visited,
    AnyLink,
    Target,
    ReadOnly,
    ReadWrite,
    Required,
    Optional,
    Invalid,
    Valid,
    Scope,

    // Tree-Structural
    Root,
    Empty,
    FirstChild,
    LastChild,
    OnlyChild,
    FirstOfType,
    LastOfType,
    OnlyOfType,
    NthChild {
        anb: AnPlusB,
        of_selector: Option<Box<SelectorList>>,
    },
    NthLastChild {
        anb: AnPlusB,
        of_selector: Option<Box<SelectorList>>,
    },
    NthOfType(AnPlusB),
    NthLastOfType(AnPlusB),

    // Logical / Relational
    Not(SelectorList),
    Is(ForgivingSelectorList),
    Where(ForgivingSelectorList),
    Has(Vec<RelativeSelector>),

    // Shadow DOM / Linguistic / Extensible hooks
    Host(Option<Box<CompoundSelector>>),
    Dir(TextDirection),
    Lang(Vec<String>),
    Defined,
    Open,
}

impl Drop for PseudoClass {
    fn drop(&mut self) {
        match self {
            Self::Not(list) => {
                let selectors = std::mem::take(&mut list.selectors);
                drain_complex_selectors(selectors);
            }
            Self::Is(flist) | Self::Where(flist) => {
                let items = std::mem::take(&mut flist.items);
                drain_forgiving_items(items);
            }
            Self::Has(rel_list) => {
                let rels = std::mem::take(rel_list);
                drain_relative_selectors(rels);
            }
            Self::NthChild {
                of_selector: Some(list),
                ..
            }
            | Self::NthLastChild {
                of_selector: Some(list),
                ..
            } => {
                let selectors = std::mem::take(&mut list.selectors);
                drain_complex_selectors(selectors);
            }
            Self::Host(Some(comp)) => {
                let subclasses = std::mem::take(&mut comp.subclasses);
                drain_subclasses(subclasses);
            }
            _ => {}
        }
    }
}

/// Supported W3C Selectors Level 4 pseudo-elements.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum PseudoElement {
    Before,
    After,
    FirstLine,
    FirstLetter,
    Selection,
    Placeholder,
    Marker,
    Backdrop,
    FileSelectorButton,
    Part(Vec<String>),
}

impl PseudoElement {
    /// Returns `true` for tree-abiding pseudo-elements allowed after `::part()`.
    #[inline]
    pub const fn is_tree_abiding(&self) -> bool {
        matches!(
            self,
            Self::Before
                | Self::After
                | Self::Placeholder
                | Self::Marker
                | Self::FileSelectorButton
                | Self::FirstLine
                | Self::FirstLetter
        )
    }
}

/// Relative selector inside `:has(...)` (`<relative-selector>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelativeSelector {
    /// Leading combinator (`None` means implicit descendant combinator).
    pub combinator: Option<Combinator>,
    pub selector: ComplexSelector,
}

/// Forgiving selector list for `:is(...)` and `:where(...)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ForgivingSelectorList {
    pub items: Vec<ForgivingSelectorItem>,
}

impl Drop for ForgivingSelectorList {
    fn drop(&mut self) {
        let items = std::mem::take(&mut self.items);
        drain_forgiving_items(items);
    }
}

/// Individual item inside a `ForgivingSelectorList`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ForgivingSelectorItem {
    Valid(ComplexSelector),
    /// Preserved trimmed raw text for CSSOM serialization; matches nothing and contributes (0, 0, 0).
    Invalid(String),
}

// ---------------------------------------------------------------------------
// Iterative Heap-Stack Drain Helpers (Prevents Stack Overflow at 60K+ Depth)
// ---------------------------------------------------------------------------

enum DropWorkItem {
    Complex(ComplexSelector),
    Unit(ComplexSelectorUnit),
    Subclass(SubclassSelector),
    PseudoClass(PseudoClass),
    PseudoCompound(PseudoCompoundSelector),
    ForgivingItem(ForgivingSelectorItem),
    Relative(RelativeSelector),
}

fn run_drop_stack(mut stack: Vec<DropWorkItem>) {
    while let Some(item) = stack.pop() {
        match item {
            DropWorkItem::Complex(mut cs) => {
                for unit in std::mem::take(&mut cs.units) {
                    stack.push(DropWorkItem::Unit(unit));
                }
            }
            DropWorkItem::Unit(mut unit) => {
                for sub in std::mem::take(&mut unit.compound.subclasses) {
                    stack.push(DropWorkItem::Subclass(sub));
                }
                for pc in std::mem::take(&mut unit.pseudo_compounds) {
                    stack.push(DropWorkItem::PseudoCompound(pc));
                }
            }
            DropWorkItem::Subclass(sub) => {
                if let SubclassSelector::PseudoClass(pc) = sub {
                    stack.push(DropWorkItem::PseudoClass(pc));
                }
            }
            DropWorkItem::PseudoCompound(mut pc) => {
                for p in std::mem::take(&mut pc.trailing_pseudo_classes) {
                    stack.push(DropWorkItem::PseudoClass(p));
                }
            }
            DropWorkItem::ForgivingItem(fi) => {
                if let ForgivingSelectorItem::Valid(cs) = fi {
                    stack.push(DropWorkItem::Complex(cs));
                }
            }
            DropWorkItem::Relative(rel) => {
                stack.push(DropWorkItem::Complex(rel.selector));
            }
            DropWorkItem::PseudoClass(mut pc) => match &mut pc {
                PseudoClass::Not(list) => {
                    for cs in std::mem::take(&mut list.selectors) {
                        stack.push(DropWorkItem::Complex(cs));
                    }
                }
                PseudoClass::Is(flist) | PseudoClass::Where(flist) => {
                    for fi in std::mem::take(&mut flist.items) {
                        stack.push(DropWorkItem::ForgivingItem(fi));
                    }
                }
                PseudoClass::Has(rels) => {
                    for rel in std::mem::take(rels) {
                        stack.push(DropWorkItem::Relative(rel));
                    }
                }
                PseudoClass::NthChild {
                    of_selector: Some(list),
                    ..
                }
                | PseudoClass::NthLastChild {
                    of_selector: Some(list),
                    ..
                } => {
                    for cs in std::mem::take(&mut list.selectors) {
                        stack.push(DropWorkItem::Complex(cs));
                    }
                }
                PseudoClass::Host(Some(comp)) => {
                    for sub in std::mem::take(&mut comp.subclasses) {
                        stack.push(DropWorkItem::Subclass(sub));
                    }
                }
                _ => {}
            },
        }
    }
}

fn drain_complex_selectors(selectors: Vec<ComplexSelector>) {
    if selectors.is_empty() {
        return;
    }
    let stack = selectors.into_iter().map(DropWorkItem::Complex).collect();
    run_drop_stack(stack);
}

fn drain_complex_units(units: Vec<ComplexSelectorUnit>) {
    if units.is_empty() {
        return;
    }
    let stack = units.into_iter().map(DropWorkItem::Unit).collect();
    run_drop_stack(stack);
}

fn drain_subclasses(subclasses: Vec<SubclassSelector>) {
    if subclasses.is_empty() {
        return;
    }
    let stack = subclasses.into_iter().map(DropWorkItem::Subclass).collect();
    run_drop_stack(stack);
}

fn drain_pseudo_classes(pseudos: Vec<PseudoClass>) {
    if pseudos.is_empty() {
        return;
    }
    let stack = pseudos.into_iter().map(DropWorkItem::PseudoClass).collect();
    run_drop_stack(stack);
}

fn drain_subclasses_and_pseudos(
    subclasses: Vec<SubclassSelector>,
    pseudo_compounds: Vec<PseudoCompoundSelector>,
) {
    if subclasses.is_empty() && pseudo_compounds.is_empty() {
        return;
    }
    let mut stack = Vec::with_capacity(subclasses.len() + pseudo_compounds.len());
    for sub in subclasses {
        stack.push(DropWorkItem::Subclass(sub));
    }
    for pc in pseudo_compounds {
        stack.push(DropWorkItem::PseudoCompound(pc));
    }
    run_drop_stack(stack);
}

fn drain_forgiving_items(items: Vec<ForgivingSelectorItem>) {
    if items.is_empty() {
        return;
    }
    let stack = items.into_iter().map(DropWorkItem::ForgivingItem).collect();
    run_drop_stack(stack);
}

fn drain_relative_selectors(rels: Vec<RelativeSelector>) {
    if rels.is_empty() {
        return;
    }
    let stack = rels.into_iter().map(DropWorkItem::Relative).collect();
    run_drop_stack(stack);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_simple_complex(unit: ComplexSelectorUnit) -> ComplexSelector {
        ComplexSelector {
            units: vec![unit],
            combinators: Vec::new(),
            specificity: Specificity::default(),
            flags: SelectorFlags::empty(),
            bloom_hints: SelectorBloomHints::default(),
        }
    }

    #[test]
    fn deep_60k_nested_not_and_is_drop_without_stack_overflow() {
        let mut current = SelectorList {
            selectors: vec![make_simple_complex(ComplexSelectorUnit {
                compound: CompoundSelector {
                    type_selector: Some(TypeSelector::Tag(QualifiedName {
                        namespace: NamespaceConstraint::Default,
                        local_name: "div".to_string(),
                    })),
                    subclasses: Vec::new(),
                },
                pseudo_compounds: Vec::new(),
            })],
        };

        for i in 0..60_000 {
            let sub = if i % 2 == 0 {
                SubclassSelector::PseudoClass(PseudoClass::Not(current))
            } else {
                SubclassSelector::PseudoClass(PseudoClass::Is(ForgivingSelectorList {
                    items: std::mem::take(&mut current.selectors)
                        .into_iter()
                        .map(ForgivingSelectorItem::Valid)
                        .collect(),
                }))
            };
            current = SelectorList {
                selectors: vec![make_simple_complex(ComplexSelectorUnit {
                    compound: CompoundSelector {
                        type_selector: None,
                        subclasses: vec![sub],
                    },
                    pseudo_compounds: Vec::new(),
                })],
            };
        }

        drop(current);
    }

    #[test]
    fn deep_60k_nested_where_and_has_drop_without_stack_overflow() {
        let mut current = make_simple_complex(ComplexSelectorUnit {
            compound: CompoundSelector {
                type_selector: None,
                subclasses: vec![SubclassSelector::Class("leaf".to_string())],
            },
            pseudo_compounds: Vec::new(),
        });

        for i in 0..60_000 {
            let sub = if i % 2 == 0 {
                SubclassSelector::PseudoClass(PseudoClass::Where(ForgivingSelectorList {
                    items: vec![ForgivingSelectorItem::Valid(current)],
                }))
            } else {
                SubclassSelector::PseudoClass(PseudoClass::Has(vec![RelativeSelector {
                    combinator: Some(Combinator::Child),
                    selector: current,
                }]))
            };
            current = make_simple_complex(ComplexSelectorUnit {
                compound: CompoundSelector {
                    type_selector: None,
                    subclasses: vec![sub],
                },
                pseudo_compounds: Vec::new(),
            });
        }

        drop(current);
    }
}
