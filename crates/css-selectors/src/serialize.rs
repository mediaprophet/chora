//! W3C CSSOM / Selectors Level 4 Canonical Serialization.

use crate::ast::{
    AttrCaseModifier, AttrOperator, AttributeSelector, Combinator, ComplexSelector,
    ComplexSelectorUnit, CompoundSelector, ForgivingSelectorItem, ForgivingSelectorList,
    NamespaceConstraint, PseudoClass, PseudoCompoundSelector, PseudoElement, QualifiedName,
    RelativeSelector, SelectorList, SubclassSelector, TypeSelector,
};
use browser_abi::style::TextDirection;
use css_syntax::{serialize_anb, serialize_ident, serialize_string};

/// Serializes a `SelectorList` into canonical CSSOM text.
pub fn serialize_selector_list(list: &SelectorList) -> String {
    let mut out = String::new();
    write_selector_list(list, &mut out);
    out
}

/// Serializes a single `ComplexSelector` into canonical CSSOM text.
pub fn serialize_complex_selector(selector: &ComplexSelector) -> String {
    let mut out = String::new();
    write_complex_selector(selector, &mut out);
    out
}

/// Serializes a `ForgivingSelectorList` preserving invalid items verbatim.
pub fn serialize_forgiving_selector_list(list: &ForgivingSelectorList) -> String {
    let mut out = String::new();
    write_forgiving_selector_list(list, &mut out);
    out
}

pub fn write_selector_list(list: &SelectorList, out: &mut String) {
    for (idx, sel) in list.selectors.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_complex_selector(sel, out);
    }
}

pub fn write_complex_selector(selector: &ComplexSelector, out: &mut String) {
    for (idx, unit) in selector.units.iter().enumerate() {
        if idx > 0
            && let Some(comb) = selector.combinators.get(idx - 1)
        {
            write_combinator(*comb, out);
        }
        write_complex_selector_unit(unit, out);
    }
}

fn write_combinator(comb: Combinator, out: &mut String) {
    match comb {
        Combinator::Descendant => out.push(' '),
        Combinator::Child => out.push_str(" > "),
        Combinator::NextSibling => out.push_str(" + "),
        Combinator::SubsequentSibling => out.push_str(" ~ "),
    }
}

fn write_complex_selector_unit(unit: &ComplexSelectorUnit, out: &mut String) {
    write_compound_selector(&unit.compound, !unit.pseudo_compounds.is_empty(), out);
    for pc in &unit.pseudo_compounds {
        write_pseudo_compound(pc, out);
    }
}

pub fn write_compound_selector(
    compound: &CompoundSelector,
    has_trailing_pseudos: bool,
    out: &mut String,
) {
    let has_following = !compound.subclasses.is_empty() || has_trailing_pseudos;
    if let Some(ts) = &compound.type_selector {
        match ts {
            TypeSelector::Tag(qname) => write_type_qname(qname, out),
            TypeSelector::Universal(ns) => match ns {
                NamespaceConstraint::Default | NamespaceConstraint::Any => {
                    if !has_following {
                        out.push('*');
                    }
                }
                NamespaceConstraint::None => out.push_str("|*"),
                NamespaceConstraint::Specific { prefix, .. } => {
                    serialize_ident(prefix, out);
                    out.push_str("|*");
                }
            },
        }
    }
    for sub in &compound.subclasses {
        write_subclass_selector(sub, out);
    }
}

fn write_type_qname(qname: &QualifiedName, out: &mut String) {
    match &qname.namespace {
        NamespaceConstraint::Default => {}
        NamespaceConstraint::None => out.push('|'),
        NamespaceConstraint::Any => out.push_str("*|"),
        NamespaceConstraint::Specific { prefix, .. } => {
            serialize_ident(prefix, out);
            out.push('|');
        }
    }
    serialize_ident(&qname.local_name, out);
}

fn write_attr_qname(qname: &QualifiedName, out: &mut String) {
    match &qname.namespace {
        NamespaceConstraint::Default | NamespaceConstraint::None => {}
        NamespaceConstraint::Any => out.push_str("*|"),
        NamespaceConstraint::Specific { prefix, .. } => {
            serialize_ident(prefix, out);
            out.push('|');
        }
    }
    serialize_ident(&qname.local_name, out);
}

fn write_subclass_selector(sub: &SubclassSelector, out: &mut String) {
    match sub {
        SubclassSelector::Id(id) => {
            out.push('#');
            serialize_ident(id, out);
        }
        SubclassSelector::Class(cls) => {
            out.push('.');
            serialize_ident(cls, out);
        }
        SubclassSelector::Attribute(attr) => write_attribute_selector(attr, out),
        SubclassSelector::PseudoClass(pc) => write_pseudo_class(pc, out),
    }
}

fn write_attribute_selector(attr: &AttributeSelector, out: &mut String) {
    out.push('[');
    write_attr_qname(&attr.name, out);
    if let Some(m) = &attr.matcher {
        let op_str = match m.op {
            AttrOperator::Equal => "=",
            AttrOperator::Includes => "~=",
            AttrOperator::DashMatch => "|=",
            AttrOperator::Prefix => "^=",
            AttrOperator::Suffix => "$=",
            AttrOperator::Substring => "*=",
        };
        out.push_str(op_str);
        serialize_string(&m.value, out);
        if let Some(modif) = m.case_modifier {
            match modif {
                AttrCaseModifier::AsciiCaseInsensitive => out.push_str(" i"),
                AttrCaseModifier::CaseSensitive => out.push_str(" s"),
            }
        }
    }
    out.push(']');
}

fn write_pseudo_compound(pc: &PseudoCompoundSelector, out: &mut String) {
    write_pseudo_element(&pc.pseudo_element, out);
    for p in &pc.trailing_pseudo_classes {
        write_pseudo_class(p, out);
    }
}

fn write_pseudo_element(pe: &PseudoElement, out: &mut String) {
    out.push_str("::");
    match pe {
        PseudoElement::Before => out.push_str("before"),
        PseudoElement::After => out.push_str("after"),
        PseudoElement::FirstLine => out.push_str("first-line"),
        PseudoElement::FirstLetter => out.push_str("first-letter"),
        PseudoElement::Selection => out.push_str("selection"),
        PseudoElement::Placeholder => out.push_str("placeholder"),
        PseudoElement::Marker => out.push_str("marker"),
        PseudoElement::Backdrop => out.push_str("backdrop"),
        PseudoElement::FileSelectorButton => out.push_str("file-selector-button"),
        PseudoElement::Part(idents) => {
            out.push_str("part(");
            for (idx, id) in idents.iter().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                serialize_ident(id, out);
            }
            out.push(')');
        }
    }
}

fn write_pseudo_class(pc: &PseudoClass, out: &mut String) {
    out.push(':');
    match pc {
        PseudoClass::Hover => out.push_str("hover"),
        PseudoClass::Focus => out.push_str("focus"),
        PseudoClass::FocusVisible => out.push_str("focus-visible"),
        PseudoClass::FocusWithin => out.push_str("focus-within"),
        PseudoClass::Active => out.push_str("active"),
        PseudoClass::Disabled => out.push_str("disabled"),
        PseudoClass::Enabled => out.push_str("enabled"),
        PseudoClass::Checked => out.push_str("checked"),
        PseudoClass::Link => out.push_str("link"),
        PseudoClass::Visited => out.push_str("visited"),
        PseudoClass::AnyLink => out.push_str("any-link"),
        PseudoClass::Target => out.push_str("target"),
        PseudoClass::ReadOnly => out.push_str("read-only"),
        PseudoClass::ReadWrite => out.push_str("read-write"),
        PseudoClass::Required => out.push_str("required"),
        PseudoClass::Optional => out.push_str("optional"),
        PseudoClass::Invalid => out.push_str("invalid"),
        PseudoClass::Valid => out.push_str("valid"),
        PseudoClass::Scope => out.push_str("scope"),
        PseudoClass::Root => out.push_str("root"),
        PseudoClass::Empty => out.push_str("empty"),
        PseudoClass::FirstChild => out.push_str("first-child"),
        PseudoClass::LastChild => out.push_str("last-child"),
        PseudoClass::OnlyChild => out.push_str("only-child"),
        PseudoClass::FirstOfType => out.push_str("first-of-type"),
        PseudoClass::LastOfType => out.push_str("last-of-type"),
        PseudoClass::OnlyOfType => out.push_str("only-of-type"),
        PseudoClass::Defined => out.push_str("defined"),
        PseudoClass::Open => out.push_str("open"),
        PseudoClass::NthChild { anb, of_selector } => {
            out.push_str("nth-child(");
            out.push_str(&serialize_anb(*anb));
            if let Some(of_sel) = of_selector {
                out.push_str(" of ");
                write_selector_list(of_sel, out);
            }
            out.push(')');
        }
        PseudoClass::NthLastChild { anb, of_selector } => {
            out.push_str("nth-last-child(");
            out.push_str(&serialize_anb(*anb));
            if let Some(of_sel) = of_selector {
                out.push_str(" of ");
                write_selector_list(of_sel, out);
            }
            out.push(')');
        }
        PseudoClass::NthOfType(anb) => {
            out.push_str("nth-of-type(");
            out.push_str(&serialize_anb(*anb));
            out.push(')');
        }
        PseudoClass::NthLastOfType(anb) => {
            out.push_str("nth-last-of-type(");
            out.push_str(&serialize_anb(*anb));
            out.push(')');
        }
        PseudoClass::Not(list) => {
            out.push_str("not(");
            write_selector_list(list, out);
            out.push(')');
        }
        PseudoClass::Is(flist) => {
            out.push_str("is(");
            write_forgiving_selector_list(flist, out);
            out.push(')');
        }
        PseudoClass::Where(flist) => {
            out.push_str("where(");
            write_forgiving_selector_list(flist, out);
            out.push(')');
        }
        PseudoClass::Has(rels) => {
            out.push_str("has(");
            for (idx, rel) in rels.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write_relative_selector(rel, out);
            }
            out.push(')');
        }
        PseudoClass::Host(None) => out.push_str("host"),
        PseudoClass::Host(Some(comp)) => {
            out.push_str("host(");
            write_compound_selector(comp, false, out);
            out.push(')');
        }
        PseudoClass::Dir(dir) => {
            out.push_str("dir(");
            match dir {
                TextDirection::Ltr => out.push_str("ltr"),
                TextDirection::Rtl => out.push_str("rtl"),
            }
            out.push(')');
        }
        PseudoClass::Lang(langs) => {
            out.push_str("lang(");
            for (idx, l) in langs.iter().enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                serialize_ident(l, out);
            }
            out.push(')');
        }
    }
}

fn write_relative_selector(rel: &RelativeSelector, out: &mut String) {
    if let Some(comb) = rel.combinator {
        match comb {
            Combinator::Descendant => {}
            Combinator::Child => out.push_str("> "),
            Combinator::NextSibling => out.push_str("+ "),
            Combinator::SubsequentSibling => out.push_str("~ "),
        }
    }
    write_complex_selector(&rel.selector, out);
}

pub fn write_forgiving_selector_list(list: &ForgivingSelectorList, out: &mut String) {
    for (idx, item) in list.items.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        match item {
            ForgivingSelectorItem::Valid(cs) => write_complex_selector(cs, out),
            ForgivingSelectorItem::Invalid(raw) => out.push_str(raw),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{
        AttrCaseModifier, AttrMatcher, AttrOperator, AttributeSelector, SelectorBloomHints,
        SelectorFlags,
    };
    use crate::specificity::compute_complex_specificity;
    use css_syntax::AnPlusB;

    fn make_cs(units: Vec<ComplexSelectorUnit>, combinators: Vec<Combinator>) -> ComplexSelector {
        let mut cs = ComplexSelector {
            units,
            combinators,
            specificity: Default::default(),
            flags: SelectorFlags::empty(),
            bloom_hints: SelectorBloomHints::default(),
        };
        cs.specificity = compute_complex_specificity(&cs);
        cs
    }

    #[test]
    fn canonical_serialization_of_selectors_and_forgiving_lists() {
        let list = SelectorList {
            selectors: vec![
                make_cs(
                    vec![
                        ComplexSelectorUnit {
                            compound: CompoundSelector {
                                type_selector: Some(TypeSelector::Tag(QualifiedName {
                                    namespace: NamespaceConstraint::Default,
                                    local_name: "ul".into(),
                                })),
                                subclasses: Vec::new(),
                            },
                            pseudo_compounds: Vec::new(),
                        },
                        ComplexSelectorUnit {
                            compound: CompoundSelector {
                                type_selector: Some(TypeSelector::Universal(
                                    NamespaceConstraint::Any,
                                )),
                                subclasses: vec![SubclassSelector::Attribute(AttributeSelector {
                                    name: QualifiedName {
                                        namespace: NamespaceConstraint::None,
                                        local_name: "data-role".into(),
                                    },
                                    matcher: Some(AttrMatcher {
                                        op: AttrOperator::Equal,
                                        value: "nav".into(),
                                        case_modifier: Some(AttrCaseModifier::AsciiCaseInsensitive),
                                    }),
                                })],
                            },
                            pseudo_compounds: vec![PseudoCompoundSelector {
                                pseudo_element: PseudoElement::Before,
                                trailing_pseudo_classes: vec![PseudoClass::Hover],
                            }],
                        },
                    ],
                    vec![Combinator::Child],
                ),
                make_cs(
                    vec![ComplexSelectorUnit {
                        compound: CompoundSelector {
                            type_selector: None,
                            subclasses: vec![SubclassSelector::PseudoClass(PseudoClass::Is(
                                ForgivingSelectorList {
                                    items: vec![
                                        ForgivingSelectorItem::Invalid("::before:HOVER".into()),
                                        ForgivingSelectorItem::Valid(make_cs(
                                            vec![ComplexSelectorUnit {
                                                compound: CompoundSelector {
                                                    type_selector: None,
                                                    subclasses: vec![SubclassSelector::Class(
                                                        "a".into(),
                                                    )],
                                                },
                                                pseudo_compounds: Vec::new(),
                                            }],
                                            Vec::new(),
                                        )),
                                    ],
                                },
                            ))],
                        },
                        pseudo_compounds: Vec::new(),
                    }],
                    Vec::new(),
                ),
                make_cs(
                    vec![ComplexSelectorUnit {
                        compound: CompoundSelector {
                            type_selector: None,
                            subclasses: vec![SubclassSelector::PseudoClass(
                                PseudoClass::NthChild {
                                    anb: AnPlusB::new(2, 1),
                                    of_selector: Some(Box::new(SelectorList {
                                        selectors: vec![make_cs(
                                            vec![ComplexSelectorUnit {
                                                compound: CompoundSelector {
                                                    type_selector: None,
                                                    subclasses: vec![SubclassSelector::Class(
                                                        "item".into(),
                                                    )],
                                                },
                                                pseudo_compounds: Vec::new(),
                                            }],
                                            Vec::new(),
                                        )],
                                    })),
                                },
                            )],
                        },
                        pseudo_compounds: Vec::new(),
                    }],
                    Vec::new(),
                ),
            ],
        };

        assert_eq!(
            serialize_selector_list(&list),
            r#"ul > [data-role="nav" i]::before:hover, :is(::before:HOVER, .a), :nth-child(2n+1 of .item)"#
        );
    }

    #[test]
    fn universal_and_namespace_serialization_cases() {
        let star_only = SelectorList {
            selectors: vec![make_cs(
                vec![ComplexSelectorUnit {
                    compound: CompoundSelector {
                        type_selector: Some(TypeSelector::Universal(NamespaceConstraint::Default)),
                        subclasses: Vec::new(),
                    },
                    pseudo_compounds: Vec::new(),
                }],
                Vec::new(),
            )],
        };
        assert_eq!(serialize_selector_list(&star_only), "*");

        let any_star = SelectorList {
            selectors: vec![make_cs(
                vec![ComplexSelectorUnit {
                    compound: CompoundSelector {
                        type_selector: Some(TypeSelector::Universal(NamespaceConstraint::Any)),
                        subclasses: Vec::new(),
                    },
                    pseudo_compounds: Vec::new(),
                }],
                Vec::new(),
            )],
        };
        assert_eq!(serialize_selector_list(&any_star), "*");

        let none_star = SelectorList {
            selectors: vec![make_cs(
                vec![ComplexSelectorUnit {
                    compound: CompoundSelector {
                        type_selector: Some(TypeSelector::Universal(NamespaceConstraint::None)),
                        subclasses: vec![SubclassSelector::Class("foo".into())],
                    },
                    pseudo_compounds: Vec::new(),
                }],
                Vec::new(),
            )],
        };
        assert_eq!(serialize_selector_list(&none_star), "|*.foo");

        let spec_tag = SelectorList {
            selectors: vec![make_cs(
                vec![ComplexSelectorUnit {
                    compound: CompoundSelector {
                        type_selector: Some(TypeSelector::Tag(QualifiedName {
                            namespace: NamespaceConstraint::Specific {
                                prefix: "svg".into(),
                                uri: "http://www.w3.org/2000/svg".into(),
                            },
                            local_name: "rect".into(),
                        })),
                        subclasses: Vec::new(),
                    },
                    pseudo_compounds: Vec::new(),
                }],
                Vec::new(),
            )],
        };
        assert_eq!(serialize_selector_list(&spec_tag), "svg|rect");
    }
}
