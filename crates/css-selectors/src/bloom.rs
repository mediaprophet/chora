//! Deterministic 64-bit Ancestor Bloom Filter for fast selector rejection.

use browser_abi::dom::{DomElement, NodeId};

use crate::ast::{Combinator, ComplexSelector, SelectorBloomHints, SubclassSelector, TypeSelector};

/// Key domain tag preventing collisions across tag, ID, and class namespaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BloomKeyKind {
    Tag = 0x01,
    Id = 0x02,
    Class = 0x03,
}

/// Deterministic 64-bit FNV-1a + SplitMix64 dual-bit Bloom filter over element ancestors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AncestorBloomFilter {
    bits: u64,
}

impl AncestorBloomFilter {
    #[inline]
    pub const fn new() -> Self {
        Self { bits: 0 }
    }

    #[inline]
    pub const fn from_bits(bits: u64) -> Self {
        Self { bits }
    }

    #[inline]
    pub const fn bits(self) -> u64 {
        self.bits
    }

    #[inline]
    pub fn insert_key(&mut self, kind: BloomKeyKind, raw: &str) {
        self.bits |= key_mask(kind, raw);
    }

    pub fn insert_element(&mut self, el: &impl DomElement) {
        self.insert_key(BloomKeyKind::Tag, el.tag_name());
        if let Some(id) = el.id() {
            self.insert_key(BloomKeyKind::Id, id);
        }
        for cls in el.class_list() {
            self.insert_key(BloomKeyKind::Class, cls);
        }
    }

    /// Populates a filter from all strict ancestors of `node_id` (excluding `node_id` itself).
    pub fn from_ancestors_with<'a, E: DomElement + 'a>(
        node_id: NodeId,
        mut lookup: impl FnMut(NodeId) -> Option<&'a E>,
    ) -> Self {
        let mut filter = Self::new();
        let Some(start) = lookup(node_id) else {
            return filter;
        };
        let mut cur = start.parent_element();
        while let Some(pid) = cur {
            let Some(parent) = lookup(pid) else {
                break;
            };
            filter.insert_element(parent);
            cur = parent.parent_element();
        }
        filter
    }

    /// Returns `true` if all bits in `required_mask` are set (zero false negatives).
    #[inline]
    pub const fn might_contain_mask(&self, required_mask: u64) -> bool {
        (self.bits & required_mask) == required_mask
    }

    #[inline]
    pub const fn might_match_hints(&self, hints: SelectorBloomHints) -> bool {
        self.might_contain_mask(hints.required_mask)
    }
}

/// Counting 64-bit ancestor Bloom filter for $O(1)$ push/pop during DOM DFS traversal.
///
/// Counts saturate at `u8::MAX` (255) and never decrement from saturation, ensuring
/// zero false negatives even at nesting depths exceeding 255.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CountingAncestorBloom {
    counts: [u8; 64],
    bits: u64,
}

impl Default for CountingAncestorBloom {
    fn default() -> Self {
        Self::new()
    }
}

impl CountingAncestorBloom {
    #[inline]
    pub const fn new() -> Self {
        Self {
            counts: [0; 64],
            bits: 0,
        }
    }

    #[inline]
    pub const fn as_filter(&self) -> AncestorBloomFilter {
        AncestorBloomFilter { bits: self.bits }
    }

    #[inline]
    pub const fn bits(&self) -> u64 {
        self.bits
    }

    #[inline]
    pub fn counts(&self) -> &[u8; 64] {
        &self.counts
    }

    #[inline]
    pub const fn might_contain_mask(&self, required_mask: u64) -> bool {
        (self.bits & required_mask) == required_mask
    }

    pub fn push_element(&mut self, el: &impl DomElement) {
        self.push_key(BloomKeyKind::Tag, el.tag_name());
        if let Some(id) = el.id() {
            self.push_key(BloomKeyKind::Id, id);
        }
        for cls in el.class_list() {
            self.push_key(BloomKeyKind::Class, cls);
        }
    }

    pub fn pop_element(&mut self, el: &impl DomElement) {
        self.pop_key(BloomKeyKind::Tag, el.tag_name());
        if let Some(id) = el.id() {
            self.pop_key(BloomKeyKind::Id, id);
        }
        for cls in el.class_list() {
            self.pop_key(BloomKeyKind::Class, cls);
        }
    }

    #[inline]
    fn push_key(&mut self, kind: BloomKeyKind, raw: &str) {
        let (b1, b2) = hash_bit_indices(kind, raw);
        self.inc_bit(b1);
        self.inc_bit(b2);
    }

    #[inline]
    fn pop_key(&mut self, kind: BloomKeyKind, raw: &str) {
        let (b1, b2) = hash_bit_indices(kind, raw);
        self.dec_bit(b1);
        self.dec_bit(b2);
    }

    #[inline]
    fn inc_bit(&mut self, bit: usize) {
        self.counts[bit] = self.counts[bit].saturating_add(1);
        self.bits |= 1u64 << bit;
    }

    #[inline]
    fn dec_bit(&mut self, bit: usize) {
        let count = self.counts[bit];
        if count > 0 && count < u8::MAX {
            let next = count - 1;
            self.counts[bit] = next;
            if next == 0 {
                self.bits &= !(1u64 << bit);
            }
        }
    }
}

/// Extracts sound ancestor Bloom hints from guaranteed strict-ancestor units of `selector`.
///
/// Skips:
/// - the subject compound (`units.last()`)
/// - any unit whose right-side combinator is `+` or `~` (sibling, not ancestor)
/// - universal `*` selectors
/// - logical / relational pseudo-classes (`:not`, `:is`, `:where`, `:has`).
pub fn extract_bloom_hints(selector: &ComplexSelector) -> SelectorBloomHints {
    if selector.units.len() <= 1 {
        return SelectorBloomHints { required_mask: 0 };
    }
    let mut mask = 0u64;
    for (idx, unit) in selector.units[..selector.units.len() - 1]
        .iter()
        .enumerate()
    {
        let Some(comb) = selector.combinators.get(idx) else {
            continue;
        };
        if !matches!(comb, Combinator::Descendant | Combinator::Child) {
            continue;
        }
        if let Some(TypeSelector::Tag(qname)) = &unit.compound.type_selector {
            mask |= key_mask(BloomKeyKind::Tag, &qname.local_name);
        }
        for sub in &unit.compound.subclasses {
            match sub {
                SubclassSelector::Id(id) => mask |= key_mask(BloomKeyKind::Id, id),
                SubclassSelector::Class(cls) => mask |= key_mask(BloomKeyKind::Class, cls),
                SubclassSelector::Attribute(_) | SubclassSelector::PseudoClass(_) => {}
            }
        }
    }
    SelectorBloomHints {
        required_mask: mask,
    }
}

/// Deterministic FNV-1a 64-bit hash + SplitMix64 finalizer over ASCII-lowercased bytes.
#[inline]
pub fn hash_key(kind: BloomKeyKind, raw: &str) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;

    let mut h = FNV_OFFSET ^ (kind as u64);
    h = h.wrapping_mul(FNV_PRIME);
    for &b in raw.as_bytes() {
        h ^= u64::from(b.to_ascii_lowercase());
        h = h.wrapping_mul(FNV_PRIME);
    }

    let mut z = h;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn hash_bit_indices(kind: BloomKeyKind, raw: &str) -> (usize, usize) {
    let z = hash_key(kind, raw);
    ((z & 63) as usize, ((z >> 6) & 63) as usize)
}

#[inline]
pub fn key_mask(kind: BloomKeyKind, raw: &str) -> u64 {
    let (b1, b2) = hash_bit_indices(kind, raw);
    (1u64 << b1) | (1u64 << b2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_selector_list;

    #[test]
    fn hints_ignore_subject_siblings_and_logical_pseudos() {
        let s1 = parse_selector_list("div.card > span.label").unwrap();
        let h1 = s1.selectors[0].bloom_hints;
        assert_ne!(h1.required_mask, 0);
        let mut f = AncestorBloomFilter::new();
        f.insert_key(BloomKeyKind::Tag, "DIV");
        f.insert_key(BloomKeyKind::Class, "CARD");
        assert!(f.might_match_hints(h1));

        let s2 = parse_selector_list("div.sib + p.target").unwrap();
        assert_eq!(s2.selectors[0].bloom_hints.required_mask, 0);

        let s3 = parse_selector_list("* > :is(.foo, #bar)").unwrap();
        assert_eq!(s3.selectors[0].bloom_hints.required_mask, 0);
    }
}
