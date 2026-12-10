//! W3C Selectors Level 4 §16 Specificity Calculation.

use crate::ast::{
    ComplexSelector, ComplexSelectorUnit, CompoundSelector, ForgivingSelectorItem,
    ForgivingSelectorList, PseudoClass, PseudoCompoundSelector, SelectorList, SubclassSelector,
    TypeSelector,
};

/// CSS selector specificity `(a, b, c)` with saturating arithmetic per §16.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Specificity {
    /// Count of ID selectors.
    pub a: u32,
    /// Count of class, attribute, and pseudo-class selectors.
    pub b: u32,
    /// Count of type selectors and pseudo-elements.
    pub c: u32,
}

impl Specificity {
    pub const ZERO: Self = Self { a: 0, b: 0, c: 0 };

    #[inline]
    pub const fn new(a: u32, b: u32, c: u32) -> Self {
        Self { a, b, c }
    }

    #[inline]
    pub const fn to_tuple(self) -> (u32, u32, u32) {
        (self.a, self.b, self.c)
    }

    /// Packs `(a, b, c)` into a 64-bit cascade key clamping each field to 20 bits (`0xF_FFFF`).
    #[inline]
    pub const fn packed_key(self) -> u64 {
        let a = if self.a > 0xF_FFFF {
            0xF_FFFF
        } else {
            self.a as u64
        };
        let b = if self.b > 0xF_FFFF {
            0xF_FFFF
        } else {
            self.b as u64
        };
        let c = if self.c > 0xF_FFFF {
            0xF_FFFF
        } else {
            self.c as u64
        };
        (a << 40) | (b << 20) | c
    }

    #[inline]
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            a: self.a.saturating_add(rhs.a),
            b: self.b.saturating_add(rhs.b),
            c: self.c.saturating_add(rhs.c),
        }
    }
}

impl SelectorList {
    /// Static maximum specificity across all complex selectors in this list.
    pub fn max_specificity(&self) -> Specificity {
        self.selectors
            .iter()
            .map(|s| s.specificity)
            .max()
            .unwrap_or(Specificity::ZERO)
    }
}

/// Computes the static specificity of a `ComplexSelector` per W3C Selectors Level 4 §16.
///
/// Uses an explicit iterative stack machine so deeply nested selectors never overflow the call stack.
pub fn compute_complex_specificity(selector: &ComplexSelector) -> Specificity {
    eval_specificity_step(Step::EvalComplex(selector))
}

/// Computes the static specificity of a `CompoundSelector`.
pub fn compute_compound_specificity(compound: &CompoundSelector) -> Specificity {
    eval_specificity_step(Step::EvalCompound(compound))
}

/// Computes the static specificity of a `ForgivingSelectorList` (`max` over `Valid` items).
pub fn compute_forgiving_list_specificity(list: &ForgivingSelectorList) -> Specificity {
    let mut best = Specificity::ZERO;
    for item in &list.items {
        if let ForgivingSelectorItem::Valid(cs) = item {
            let sp = compute_complex_specificity(cs);
            if sp > best {
                best = sp;
            }
        }
    }
    best
}

enum Step<'a> {
    EvalComplex(&'a ComplexSelector),
    EvalUnit(&'a ComplexSelectorUnit),
    EvalCompound(&'a CompoundSelector),
    EvalPseudoCompound(&'a PseudoCompoundSelector),
    EvalSubclass(&'a SubclassSelector),
    EvalPseudoClass(&'a PseudoClass),
    StartSum,
    FinishSumIntoParent,
    StartMax,
    FinishMaxIntoParent { base: Specificity },
}

enum Acc {
    Sum(Specificity),
    Max(Specificity),
}

fn eval_specificity_step(initial: Step<'_>) -> Specificity {
    let mut stack: Vec<Step<'_>> = vec![initial];
    let mut accs: Vec<Acc> = vec![Acc::Sum(Specificity::ZERO)];

    fn add_to_top(accs: &mut [Acc], sp: Specificity) {
        if let Some(top) = accs.last_mut() {
            match top {
                Acc::Sum(sum) => *sum = sum.saturating_add(sp),
                Acc::Max(best) => {
                    if sp > *best {
                        *best = sp;
                    }
                }
            }
        }
    }

    fn schedule_max<'a>(
        stack: &mut Vec<Step<'a>>,
        accs: &mut [Acc],
        base: Specificity,
        items: Vec<&'a ComplexSelector>,
    ) {
        if items.is_empty() {
            add_to_top(accs, base);
            return;
        }
        stack.push(Step::FinishMaxIntoParent { base });
        for cs in items.into_iter().rev() {
            stack.push(Step::FinishSumIntoParent);
            stack.push(Step::EvalComplex(cs));
            stack.push(Step::StartSum);
        }
        stack.push(Step::StartMax);
    }

    while let Some(step) = stack.pop() {
        match step {
            Step::StartSum => accs.push(Acc::Sum(Specificity::ZERO)),
            Step::FinishSumIntoParent => {
                if let Some(Acc::Sum(sp)) = accs.pop() {
                    add_to_top(&mut accs, sp);
                }
            }
            Step::StartMax => accs.push(Acc::Max(Specificity::ZERO)),
            Step::FinishMaxIntoParent { base } => {
                if let Some(Acc::Max(best)) = accs.pop() {
                    add_to_top(&mut accs, base.saturating_add(best));
                }
            }
            Step::EvalComplex(cs) => {
                for unit in &cs.units {
                    stack.push(Step::EvalUnit(unit));
                }
            }
            Step::EvalUnit(unit) => {
                stack.push(Step::EvalCompound(&unit.compound));
                for pc in &unit.pseudo_compounds {
                    stack.push(Step::EvalPseudoCompound(pc));
                }
            }
            Step::EvalCompound(comp) => {
                if let Some(TypeSelector::Tag(_)) = &comp.type_selector {
                    add_to_top(&mut accs, Specificity::new(0, 0, 1));
                }
                for sub in &comp.subclasses {
                    stack.push(Step::EvalSubclass(sub));
                }
            }
            Step::EvalPseudoCompound(pc) => {
                add_to_top(&mut accs, Specificity::new(0, 0, 1));
                for p in &pc.trailing_pseudo_classes {
                    stack.push(Step::EvalPseudoClass(p));
                }
            }
            Step::EvalSubclass(sub) => match sub {
                SubclassSelector::Id(_) => add_to_top(&mut accs, Specificity::new(1, 0, 0)),
                SubclassSelector::Class(_) | SubclassSelector::Attribute(_) => {
                    add_to_top(&mut accs, Specificity::new(0, 1, 0));
                }
                SubclassSelector::PseudoClass(pc) => stack.push(Step::EvalPseudoClass(pc)),
            },
            Step::EvalPseudoClass(pc) => match pc {
                PseudoClass::Where(_) => {
                    // `:where()` and all of its arguments always contribute (0, 0, 0).
                }
                PseudoClass::Is(flist) => {
                    let items: Vec<&ComplexSelector> = flist
                        .items
                        .iter()
                        .filter_map(|it| match it {
                            ForgivingSelectorItem::Valid(cs) => Some(cs),
                            ForgivingSelectorItem::Invalid(_) => None,
                        })
                        .collect();
                    schedule_max(&mut stack, &mut accs, Specificity::ZERO, items);
                }
                PseudoClass::Not(list) => {
                    let items: Vec<&ComplexSelector> = list.selectors.iter().collect();
                    schedule_max(&mut stack, &mut accs, Specificity::ZERO, items);
                }
                PseudoClass::Has(rels) => {
                    let items: Vec<&ComplexSelector> =
                        rels.iter().map(|rel| &rel.selector).collect();
                    schedule_max(&mut stack, &mut accs, Specificity::ZERO, items);
                }
                PseudoClass::NthChild { of_selector, .. }
                | PseudoClass::NthLastChild { of_selector, .. } => {
                    let base = Specificity::new(0, 1, 0);
                    if let Some(list) = of_selector {
                        let items: Vec<&ComplexSelector> = list.selectors.iter().collect();
                        schedule_max(&mut stack, &mut accs, base, items);
                    } else {
                        add_to_top(&mut accs, base);
                    }
                }
                PseudoClass::Host(comp) => {
                    add_to_top(&mut accs, Specificity::new(0, 1, 0));
                    if let Some(c) = comp {
                        stack.push(Step::EvalCompound(c));
                    }
                }
                _ => add_to_top(&mut accs, Specificity::new(0, 1, 0)),
            },
        }
    }

    match accs.pop() {
        Some(Acc::Sum(sp)) | Some(Acc::Max(sp)) => sp,
        None => Specificity::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{
        AttrCaseModifier, AttrMatcher, AttrOperator, AttributeSelector, Combinator,
        NamespaceConstraint, PseudoElement, QualifiedName, RelativeSelector, SelectorBloomHints,
        SelectorFlags,
    };
    use css_syntax::AnPlusB;

    fn tag(name: &str) -> TypeSelector {
        TypeSelector::Tag(QualifiedName {
            namespace: NamespaceConstraint::Default,
            local_name: name.to_string(),
        })
    }

    fn complex_single(comp: CompoundSelector) -> ComplexSelector {
        let mut cs = ComplexSelector {
            units: vec![ComplexSelectorUnit {
                compound: comp,
                pseudo_compounds: Vec::new(),
            }],
            combinators: Vec::new(),
            specificity: Specificity::ZERO,
            flags: SelectorFlags::empty(),
            bloom_hints: SelectorBloomHints::default(),
        };
        cs.specificity = compute_complex_specificity(&cs);
        cs
    }

    #[test]
    fn basic_and_saturating_specificity_rules() {
        let id_class_tag = complex_single(CompoundSelector {
            type_selector: Some(tag("div")),
            subclasses: vec![
                SubclassSelector::Id("main".into()),
                SubclassSelector::Class("card".into()),
                SubclassSelector::Attribute(AttributeSelector {
                    name: QualifiedName {
                        namespace: NamespaceConstraint::None,
                        local_name: "data-open".into(),
                    },
                    matcher: Some(AttrMatcher {
                        op: AttrOperator::Equal,
                        value: "1".into(),
                        case_modifier: Some(AttrCaseModifier::AsciiCaseInsensitive),
                    }),
                }),
                SubclassSelector::PseudoClass(PseudoClass::Hover),
            ],
        });
        assert_eq!(id_class_tag.specificity, Specificity::new(1, 3, 1));
        assert_eq!(id_class_tag.specificity.to_tuple(), (1, 3, 1));

        let univ = complex_single(CompoundSelector {
            type_selector: Some(TypeSelector::Universal(NamespaceConstraint::Default)),
            subclasses: Vec::new(),
        });
        assert_eq!(univ.specificity, Specificity::ZERO);

        let with_pseudo_el = ComplexSelector {
            units: vec![ComplexSelectorUnit {
                compound: CompoundSelector {
                    type_selector: Some(tag("p")),
                    subclasses: Vec::new(),
                },
                pseudo_compounds: vec![PseudoCompoundSelector {
                    pseudo_element: PseudoElement::Before,
                    trailing_pseudo_classes: vec![PseudoClass::Hover],
                }],
            }],
            combinators: Vec::new(),
            specificity: Specificity::ZERO,
            flags: SelectorFlags::empty(),
            bloom_hints: SelectorBloomHints::default(),
        };
        assert_eq!(
            compute_complex_specificity(&with_pseudo_el),
            Specificity::new(0, 1, 2)
        );

        let max_sp = Specificity::new(u32::MAX, 10, 0x0010_0000);
        let added = max_sp.saturating_add(Specificity::new(5, 1, 1));
        assert_eq!(added.a, u32::MAX);
        assert_eq!(added.b, 11);
        assert_eq!(
            Specificity::new(0x12_3456, 2, 3).packed_key(),
            (0xF_FFFF_u64 << 40) | (2_u64 << 20) | 3_u64
        );
    }

    #[test]
    fn logical_and_nth_of_specificity_rules() {
        let low = complex_single(CompoundSelector {
            type_selector: Some(tag("span")),
            subclasses: Vec::new(),
        });
        let high = complex_single(CompoundSelector {
            type_selector: Some(tag("div")),
            subclasses: vec![SubclassSelector::Id("hero".into())],
        });

        let is_sel = complex_single(CompoundSelector {
            type_selector: None,
            subclasses: vec![SubclassSelector::PseudoClass(PseudoClass::Is(
                ForgivingSelectorList {
                    items: vec![
                        ForgivingSelectorItem::Valid(low.clone()),
                        ForgivingSelectorItem::Invalid("??".into()),
                        ForgivingSelectorItem::Valid(high.clone()),
                    ],
                },
            ))],
        });
        assert_eq!(is_sel.specificity, Specificity::new(1, 0, 1));

        let where_sel = complex_single(CompoundSelector {
            type_selector: None,
            subclasses: vec![SubclassSelector::PseudoClass(PseudoClass::Where(
                ForgivingSelectorList {
                    items: vec![ForgivingSelectorItem::Valid(high.clone())],
                },
            ))],
        });
        assert_eq!(where_sel.specificity, Specificity::ZERO);

        let not_sel = complex_single(CompoundSelector {
            type_selector: None,
            subclasses: vec![SubclassSelector::PseudoClass(PseudoClass::Not(
                SelectorList {
                    selectors: vec![low.clone(), high.clone()],
                },
            ))],
        });
        assert_eq!(not_sel.specificity, Specificity::new(1, 0, 1));

        let has_sel = complex_single(CompoundSelector {
            type_selector: None,
            subclasses: vec![SubclassSelector::PseudoClass(PseudoClass::Has(vec![
                RelativeSelector {
                    combinator: Some(Combinator::Child),
                    selector: low,
                },
                RelativeSelector {
                    combinator: None,
                    selector: high.clone(),
                },
            ]))],
        });
        assert_eq!(has_sel.specificity, Specificity::new(1, 0, 1));

        let nth_of = complex_single(CompoundSelector {
            type_selector: None,
            subclasses: vec![SubclassSelector::PseudoClass(PseudoClass::NthChild {
                anb: AnPlusB::new(2, 1),
                of_selector: Some(Box::new(SelectorList {
                    selectors: vec![high],
                })),
            })],
        });
        assert_eq!(nth_of.specificity, Specificity::new(1, 1, 1));
    }
}
