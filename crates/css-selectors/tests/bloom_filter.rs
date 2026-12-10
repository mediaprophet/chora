#![forbid(unsafe_code)]

use browser_abi::dom::{DomElement, ElementState, NodeId};
use css_selectors::{
    AncestorBloomFilter, Combinator, ComplexSelector, ComplexSelectorUnit, CompoundSelector,
    CountingAncestorBloom, ForgivingSelectorItem, PseudoClass, SubclassSelector, TypeSelector,
    parse_selector_list,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }
}

#[derive(Clone, Debug)]
struct TestEl {
    id_num: NodeId,
    tag: String,
    dom_id: Option<String>,
    classes: Vec<String>,
    parent: Option<NodeId>,
    prev: Option<NodeId>,
    next: Option<NodeId>,
    first_child: Option<NodeId>,
    last_child: Option<NodeId>,
}

impl DomElement for TestEl {
    fn node_id(&self) -> NodeId {
        self.id_num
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
    fn attr(&self, _name: &str) -> Option<&str> {
        None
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
        self.first_child.is_none()
    }
    fn element_state(&self) -> ElementState {
        ElementState::empty()
    }
}

struct TestTree {
    nodes: Vec<TestEl>,
    is_html: bool,
    is_quirks: bool,
}

impl TestTree {
    fn get(&self, id: NodeId) -> Option<&TestEl> {
        self.nodes.get(id.0 as usize)
    }

    fn append_child(&mut self, parent: Option<NodeId>, mut el: TestEl) -> NodeId {
        let id = NodeId(self.nodes.len() as u64);
        el.id_num = id;
        el.parent = parent;
        if let Some(pid) = parent {
            let prev_last = self.nodes[pid.0 as usize].last_child;
            el.prev = prev_last;
            if let Some(prev_id) = prev_last {
                self.nodes[prev_id.0 as usize].next = Some(id);
            } else {
                self.nodes[pid.0 as usize].first_child = Some(id);
            }
            self.nodes[pid.0 as usize].last_child = Some(id);
        }
        self.nodes.push(el);
        id
    }
}

const TAGS: &[&str] = &[
    "div", "span", "p", "ul", "li", "section", "article", "header", "main", "nav", "a", "button",
];
const IDS: &[&str] = &[
    "app", "hero", "sidebar", "footer", "nav1", "card0", "itemA", "panel", "modal", "wrap",
];
const CLASSES: &[&str] = &[
    "box", "row", "col", "btn", "primary", "active", "card", "item", "header", "muted", "badge",
    "grid", "flex", "tag", "chip", "open",
];

fn random_tree(rng: &mut SplitMix64, count: usize, max_depth: usize) -> TestTree {
    let is_html = rng.gen_range(2) == 0;
    let is_quirks = is_html && rng.gen_range(2) == 0;
    let mut tree = TestTree {
        nodes: Vec::with_capacity(count),
        is_html,
        is_quirks,
    };
    let root = tree.append_child(
        None,
        TestEl {
            id_num: NodeId(0),
            tag: "html".into(),
            dom_id: Some("root".into()),
            classes: vec!["root".into()],
            parent: None,
            prev: None,
            next: None,
            first_child: None,
            last_child: None,
        },
    );
    let mut depths = vec![0usize];
    let mut pool = vec![root];

    while tree.nodes.len() < count {
        // Pick parent whose depth < max_depth
        let mut p_idx = rng.gen_range(pool.len());
        if depths[p_idx] >= max_depth {
            p_idx = 0;
        }
        let pid = pool[p_idx];
        let d = depths[p_idx] + 1;
        let mut tag = TAGS[rng.gen_range(TAGS.len())].to_string();
        if is_html && rng.gen_range(4) == 0 {
            tag = tag.to_ascii_uppercase();
        }
        let dom_id = if rng.gen_range(3) == 0 {
            let mut s = IDS[rng.gen_range(IDS.len())].to_string();
            if is_quirks && rng.gen_range(2) == 0 {
                s = s.to_ascii_uppercase();
            }
            Some(s)
        } else {
            None
        };
        let n_cls = rng.gen_range(3);
        let mut classes = Vec::with_capacity(n_cls);
        for _ in 0..n_cls {
            let mut c = CLASSES[rng.gen_range(CLASSES.len())].to_string();
            if is_quirks && rng.gen_range(2) == 0 {
                c = c.to_ascii_uppercase();
            }
            classes.push(c);
        }
        let id = tree.append_child(
            Some(pid),
            TestEl {
                id_num: NodeId(0),
                tag,
                dom_id,
                classes,
                parent: None,
                prev: None,
                next: None,
                first_child: None,
                last_child: None,
            },
        );
        depths.push(d);
        pool.push(id);
    }
    tree
}

fn random_selector_string(rng: &mut SplitMix64) -> String {
    let units = 1 + rng.gen_range(4);
    let mut out = String::new();
    for i in 0..units {
        if i > 0 {
            match rng.gen_range(4) {
                0 => out.push(' '),
                1 => out.push_str(" > "),
                2 => out.push_str(" + "),
                _ => out.push_str(" ~ "),
            }
        }
        match rng.gen_range(6) {
            0 => out.push_str(TAGS[rng.gen_range(TAGS.len())]),
            1 => {
                out.push(TAGS[rng.gen_range(TAGS.len())].chars().next().unwrap());
                out.clear();
                out.push_str(TAGS[rng.gen_range(TAGS.len())]);
                out.push('.');
                out.push_str(CLASSES[rng.gen_range(CLASSES.len())]);
            }
            2 => {
                out.push('#');
                out.push_str(IDS[rng.gen_range(IDS.len())]);
            }
            3 => {
                out.push('.');
                out.push_str(CLASSES[rng.gen_range(CLASSES.len())]);
            }
            4 => {
                out.push('*');
                if rng.gen_range(2) == 0 {
                    out.push('.');
                    out.push_str(CLASSES[rng.gen_range(CLASSES.len())]);
                }
            }
            _ => {
                let cls = CLASSES[rng.gen_range(CLASSES.len())];
                match rng.gen_range(4) {
                    0 => out.push_str(&format!(":not(.{cls})")),
                    1 => out.push_str(&format!(":is(.{cls}, #{})", IDS[rng.gen_range(IDS.len())])),
                    2 => out.push_str(&format!(":where(div .{cls})")),
                    _ => out.push_str(&format!(":nth-child({})", 1 + rng.gen_range(4))),
                }
            }
        }
    }
    out
}

/// Independent reference evaluator used in ATP-2-3 before `matcher.rs` exists in ATP-2-4.
fn ref_matches_complex(tree: &TestTree, node_id: NodeId, sel: &ComplexSelector) -> bool {
    ref_match_at(tree, node_id, sel, sel.units.len() - 1)
}

fn ref_match_at(tree: &TestTree, node_id: NodeId, sel: &ComplexSelector, unit_idx: usize) -> bool {
    let Some(el) = tree.get(node_id) else {
        return false;
    };
    if !ref_match_unit(tree, el, &sel.units[unit_idx]) {
        return false;
    }
    if unit_idx == 0 {
        return true;
    }
    let comb = sel.combinators[unit_idx - 1];
    match comb {
        Combinator::Child => {
            let Some(pid) = el.parent else {
                return false;
            };
            ref_match_at(tree, pid, sel, unit_idx - 1)
        }
        Combinator::Descendant => {
            let mut cur = el.parent;
            while let Some(pid) = cur {
                if ref_match_at(tree, pid, sel, unit_idx - 1) {
                    return true;
                }
                cur = tree.get(pid).and_then(|p| p.parent);
            }
            false
        }
        Combinator::NextSibling => {
            let Some(prev) = el.prev else {
                return false;
            };
            ref_match_at(tree, prev, sel, unit_idx - 1)
        }
        Combinator::SubsequentSibling => {
            let mut cur = el.prev;
            while let Some(prev) = cur {
                if ref_match_at(tree, prev, sel, unit_idx - 1) {
                    return true;
                }
                cur = tree.get(prev).and_then(|p| p.prev);
            }
            false
        }
    }
}

fn ref_match_unit(tree: &TestTree, el: &TestEl, unit: &ComplexSelectorUnit) -> bool {
    ref_match_compound(tree, el, &unit.compound)
}

fn ref_match_compound(tree: &TestTree, el: &TestEl, comp: &CompoundSelector) -> bool {
    if let Some(ts) = &comp.type_selector {
        match ts {
            TypeSelector::Tag(q) => {
                if tree.is_html {
                    if !el.tag.eq_ignore_ascii_case(&q.local_name) {
                        return false;
                    }
                } else if el.tag != q.local_name {
                    return false;
                }
            }
            TypeSelector::Universal(_) => {}
        }
    }
    for sub in &comp.subclasses {
        match sub {
            SubclassSelector::Id(id) => {
                let Some(el_id) = el.id() else {
                    return false;
                };
                if tree.is_quirks {
                    if !el_id.eq_ignore_ascii_case(id) {
                        return false;
                    }
                } else if el_id != id {
                    return false;
                }
            }
            SubclassSelector::Class(cls) => {
                let ok = if tree.is_quirks {
                    el.classes.iter().any(|c| c.eq_ignore_ascii_case(cls))
                } else {
                    el.has_class(cls)
                };
                if !ok {
                    return false;
                }
            }
            SubclassSelector::Attribute(_) => return false,
            SubclassSelector::PseudoClass(pc) => match pc {
                PseudoClass::Not(list) => {
                    if list
                        .selectors
                        .iter()
                        .any(|s| ref_matches_complex(tree, el.id_num, s))
                    {
                        return false;
                    }
                }
                PseudoClass::Is(flist) | PseudoClass::Where(flist) => {
                    let any = flist.items.iter().any(|it| match it {
                        ForgivingSelectorItem::Valid(s) => ref_matches_complex(tree, el.id_num, s),
                        ForgivingSelectorItem::Invalid(_) => false,
                    });
                    if !any {
                        return false;
                    }
                }
                PseudoClass::NthChild { anb, .. } => {
                    let mut idx = 1i64;
                    let mut prev = el.prev;
                    while let Some(pid) = prev {
                        idx += 1;
                        prev = tree.get(pid).and_then(|p| p.prev);
                    }
                    let a = i64::from(anb.a);
                    let b = i64::from(anb.b);
                    let matched = if a == 0 {
                        idx == b
                    } else if a > 0 {
                        idx >= b && (idx - b) % a == 0
                    } else {
                        idx <= b && (b - idx) % (-a) == 0
                    };
                    if !matched {
                        return false;
                    }
                }
                _ => return false,
            },
        }
    }
    true
}

#[test]
fn bloom_zero_false_negatives_across_10000_randomized_checks() {
    let mut rng = SplitMix64(0x2026_1210_cafe_babe);
    let mut total_checks = 0usize;
    let mut total_matches = 0usize;
    let mut total_rejected = 0usize;

    // 250 randomized trees x 45 randomized checks each = 11,250 checks
    for tree_idx in 0..250 {
        let depth_cap = if tree_idx % 10 == 0 { 280 } else { 20 };
        let node_count = if tree_idx % 10 == 0 { 300 } else { 40 };
        let tree = random_tree(&mut rng, node_count, depth_cap);

        for _ in 0..45 {
            let sel_str = random_selector_string(&mut rng);
            let list = parse_selector_list(&sel_str).unwrap();
            let cs = &list.selectors[0];
            let node_id = NodeId(rng.gen_range(tree.nodes.len()) as u64);

            let filter = AncestorBloomFilter::from_ancestors_with(node_id, |id| tree.get(id));
            let bloom_allows = filter.might_match_hints(cs.bloom_hints);
            let actual = ref_matches_complex(&tree, node_id, cs);

            if !bloom_allows {
                assert!(
                    !actual,
                    "FALSE NEGATIVE for selector {sel_str:?} on node {node_id:?}"
                );
                total_rejected += 1;
            }
            if actual {
                total_matches += 1;
            }
            total_checks += 1;
        }
    }

    assert!(total_checks >= 10_000);
    assert!(total_matches > 0);
    assert!(total_rejected > 0);
}

#[test]
fn counting_bloom_dfs_equivalence_and_depth_255_saturation() {
    // 1) Equivalence on arbitrary tree with depth <= 20
    let mut rng = SplitMix64(0xdead_beef_1234_5678);
    let tree = random_tree(&mut rng, 150, 18);

    fn dfs_verify(
        tree: &TestTree,
        node_id: NodeId,
        counting: &mut CountingAncestorBloom,
        visited: &mut usize,
    ) {
        let exact = AncestorBloomFilter::from_ancestors_with(node_id, |id| tree.get(id));
        assert_eq!(counting.as_filter(), exact);
        *visited += 1;

        let el = tree.get(node_id).unwrap();
        counting.push_element(el);
        let mut child = el.first_child;
        while let Some(cid) = child {
            dfs_verify(tree, cid, counting, visited);
            child = tree.get(cid).and_then(|c| c.next);
        }
        counting.pop_element(el);
    }

    let mut counting = CountingAncestorBloom::new();
    let mut visited = 0usize;
    dfs_verify(&tree, NodeId(0), &mut counting, &mut visited);
    assert_eq!(visited, tree.nodes.len());
    assert_eq!(counting.bits(), 0);
    assert_eq!(counting.counts(), &[0u8; 64]);

    // 2) Saturation test for depth > 255 (linear chain of 280 identical `div.same` nodes)
    let mut deep_tree = TestTree {
        nodes: Vec::with_capacity(280),
        is_html: true,
        is_quirks: false,
    };
    let mut parent = None;
    for i in 0..280 {
        parent = Some(deep_tree.append_child(
            parent,
            TestEl {
                id_num: NodeId(i as u64),
                tag: "div".into(),
                dom_id: None,
                classes: vec!["same".into()],
                parent: None,
                prev: None,
                next: None,
                first_child: None,
                last_child: None,
            },
        ));
    }

    let mut deep_counting = CountingAncestorBloom::new();
    for i in 0..270 {
        deep_counting.push_element(&deep_tree.nodes[i]);
    }
    let saturated_bits = deep_counting.bits();
    assert_ne!(saturated_bits, 0);
    assert!(deep_counting.counts().contains(&u8::MAX));

    // Pop all 270 elements; saturated slots MUST remain set (zero false negatives guarantee).
    for i in (0..270).rev() {
        deep_counting.pop_element(&deep_tree.nodes[i]);
    }
    assert_eq!(deep_counting.bits(), saturated_bits);
}

#[test]
fn bloom_rejection_rate_exceeds_70_percent_on_realistic_dom_and_rules() {
    let mut rng = SplitMix64(0x51a7_2026_0000_0042);
    let tree = random_tree(&mut rng, 500, 12);

    // 200 realistic multi-unit ancestor rules
    let mut rules = Vec::with_capacity(200);
    while rules.len() < 200 {
        let a = TAGS[rng.gen_range(TAGS.len())];
        let b = CLASSES[rng.gen_range(CLASSES.len())];
        let c = CLASSES[rng.gen_range(CLASSES.len())];
        let d = TAGS[rng.gen_range(TAGS.len())];
        let sel = format!("{a}.{b} > section.{c} {d}");
        let mut parsed = parse_selector_list(&sel).unwrap();
        rules.push(
            std::mem::take(&mut parsed.selectors)
                .into_iter()
                .next()
                .unwrap(),
        );
    }

    let mut non_matching = 0usize;
    let mut rejected = 0usize;

    for node in &tree.nodes {
        let filter = AncestorBloomFilter::from_ancestors_with(node.id_num, |id| tree.get(id));
        for rule in &rules {
            let bloom_allows = filter.might_match_hints(rule.bloom_hints);
            let actual = ref_matches_complex(&tree, node.id_num, rule);
            if !bloom_allows {
                assert!(!actual, "false negative in realistic benchmark");
            }
            if !actual {
                non_matching += 1;
                if !bloom_allows {
                    rejected += 1;
                }
            }
        }
    }

    let rejection_pct = (rejected as f64) * 100.0 / (non_matching as f64);
    assert!(
        rejection_pct >= 70.0,
        "expected >= 70% Bloom rejection rate on non-matching ancestor rules, got {rejection_pct:.2}%"
    );
}

#[test]
#[ignore]
fn bloom_throughput_stress_benchmark() {
    let mut rng = SplitMix64(0x9999_8888_7777_6666);
    let tree = random_tree(&mut rng, 500, 15);
    let rules: Vec<ComplexSelector> = (0..200)
        .map(|i| {
            let sel = format!(
                "{}.{} > {}.{} {}",
                TAGS[i % TAGS.len()],
                CLASSES[i % CLASSES.len()],
                TAGS[(i + 3) % TAGS.len()],
                CLASSES[(i + 5) % CLASSES.len()],
                TAGS[(i + 7) % TAGS.len()],
            );
            let mut parsed = parse_selector_list(&sel).unwrap();
            std::mem::take(&mut parsed.selectors)
                .into_iter()
                .next()
                .unwrap()
        })
        .collect();

    let filters: Vec<AncestorBloomFilter> = tree
        .nodes
        .iter()
        .map(|n| AncestorBloomFilter::from_ancestors_with(n.id_num, |id| tree.get(id)))
        .collect();

    let start = std::time::Instant::now();
    let mut hits = 0usize;
    for _ in 0..50 {
        for (idx, filter) in filters.iter().enumerate() {
            let nid = NodeId(idx as u64);
            for rule in &rules {
                if filter.might_match_hints(rule.bloom_hints)
                    && ref_matches_complex(&tree, nid, rule)
                {
                    hits += 1;
                }
            }
        }
    }
    let elapsed = start.elapsed();
    eprintln!("bloom stress: 5,000,000 checks, hits={hits}, elapsed={elapsed:?}");
}
