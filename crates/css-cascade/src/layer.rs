//! Clean-room W3C CSS Cascade Level 5 §6.4 Cascade Layers (`@layer`).

use css_syntax::{ComponentValue, TokenKind};
use std::collections::BTreeMap;

/// Identifier for a cascade layer within a `LayerTree`.
/// `LayerId(0)` is the implicit document/root unlayered container.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerId(pub u32);

impl LayerId {
    pub const UNLAYERED: Self = Self(0);
}

/// Comparable layer sort key within a single `(Origin, is_inline_style)` bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerOrderKey {
    pub important: bool,
    pub rank: u32,
}

impl LayerOrderKey {
    #[inline]
    pub const fn new(important: bool, rank: u32) -> Self {
        Self { important, rank }
    }

    /// Key used when ordering cascade candidates ascending (higher key wins).
    #[inline]
    pub const fn sort_value(self) -> u32 {
        if self.important {
            u32::MAX - self.rank
        } else {
            self.rank
        }
    }
}

impl Ord for LayerOrderKey {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.sort_value().cmp(&other.sort_value())
    }
}

impl PartialOrd for LayerOrderKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
struct LayerNode {
    #[allow(dead_code)]
    id: LayerId,
    #[allow(dead_code)]
    name: Option<String>,
    #[allow(dead_code)]
    parent: Option<LayerId>,
    children: Vec<LayerId>,
    named_children: BTreeMap<String, LayerId>,
}

/// Tree of declared CSS cascade layers (`@layer`) supporting dotted names,
/// anonymous layers, forward-declared `@layer A, B;` statements, and post-order ranking.
#[derive(Clone, Debug)]
pub struct LayerTree {
    nodes: Vec<LayerNode>,
    cached_ranks: Vec<u32>,
    dirty: bool,
}

impl Default for LayerTree {
    fn default() -> Self {
        Self::new()
    }
}

impl LayerTree {
    pub fn new() -> Self {
        let root = LayerNode {
            id: LayerId::UNLAYERED,
            name: None,
            parent: None,
            children: Vec::new(),
            named_children: BTreeMap::new(),
        };
        Self {
            nodes: vec![root],
            cached_ranks: vec![u32::MAX],
            dirty: false,
        }
    }

    /// Declares or retrieves a named sublayer chain under `parent`.
    /// An empty slice allocates a fresh anonymous layer under `parent`.
    pub fn declare_layer(&mut self, parent: LayerId, path: &[&str]) -> LayerId {
        if path.is_empty() {
            return self.declare_anonymous(parent);
        }
        let mut cur = parent;
        for &segment in path {
            cur = self.get_or_create_named_child(cur, segment);
        }
        cur
    }

    /// Declares a new anonymous layer under `parent`.
    pub fn declare_anonymous(&mut self, parent: LayerId) -> LayerId {
        let idx = self.nodes.len() as u32;
        let id = LayerId(idx);
        self.nodes.push(LayerNode {
            id,
            name: None,
            parent: Some(parent),
            children: Vec::new(),
            named_children: BTreeMap::new(),
        });
        if let Some(p) = self.nodes.get_mut(parent.0 as usize) {
            p.children.push(id);
        }
        self.dirty = true;
        id
    }

    /// Declares or retrieves a dotted layer path (e.g. `"a.b.c"`) under `parent`.
    #[allow(clippy::result_unit_err)]
    pub fn declare_named_path(
        &mut self,
        parent: LayerId,
        dotted_name: &str,
    ) -> Result<LayerId, ()> {
        if dotted_name.is_empty() {
            return Err(());
        }
        let segments: Vec<&str> = dotted_name.split('.').collect();
        if segments
            .iter()
            .any(|s| s.is_empty() || is_reserved_layer_keyword(s))
        {
            return Err(());
        }
        Ok(self.declare_layer(parent, &segments))
    }

    fn get_or_create_named_child(&mut self, parent: LayerId, name: &str) -> LayerId {
        if let Some(p) = self.nodes.get(parent.0 as usize)
            && let Some(&existing) = p.named_children.get(name)
        {
            return existing;
        }
        let idx = self.nodes.len() as u32;
        let id = LayerId(idx);
        self.nodes.push(LayerNode {
            id,
            name: Some(name.to_string()),
            parent: Some(parent),
            children: Vec::new(),
            named_children: BTreeMap::new(),
        });
        if let Some(p) = self.nodes.get_mut(parent.0 as usize) {
            p.children.push(id);
            p.named_children.insert(name.to_string(), id);
        }
        self.dirty = true;
        id
    }

    /// Recomputes post-order cascade ranks for all explicit layers.
    /// Children precede their parent (`child_rank < parent_rank`), and unlayered root is `u32::MAX`.
    pub fn finalize_ranks(&mut self) {
        if !self.dirty {
            return;
        }
        self.cached_ranks.clear();
        self.cached_ranks.resize(self.nodes.len(), u32::MAX);

        // Iterative post-order traversal over children of root (LayerId(0)).
        let mut stack: Vec<(usize, bool)> = Vec::new();
        if let Some(root) = self.nodes.first() {
            for &child in root.children.iter().rev() {
                stack.push((child.0 as usize, false));
            }
        }

        let mut next_rank: u32 = 0;
        while let Some((idx, visited)) = stack.pop() {
            if visited {
                self.cached_ranks[idx] = next_rank;
                next_rank = next_rank.saturating_add(1);
            } else {
                stack.push((idx, true));
                if let Some(node) = self.nodes.get(idx) {
                    for &child in node.children.iter().rev() {
                        stack.push((child.0 as usize, false));
                    }
                }
            }
        }

        self.cached_ranks[0] = u32::MAX;
        self.dirty = false;
    }

    /// Returns the cascade rank for `layer` (`u32::MAX` for unlayered).
    pub fn rank_of(&mut self, layer: Option<LayerId>) -> u32 {
        self.finalize_ranks();
        match layer {
            None | Some(LayerId::UNLAYERED) => u32::MAX,
            Some(id) => self
                .cached_ranks
                .get(id.0 as usize)
                .copied()
                .unwrap_or(u32::MAX),
        }
    }

    /// Immutable rank lookup (call `finalize_ranks` before querying after mutations).
    #[inline]
    pub fn rank_of_finalized(&self, layer: Option<LayerId>) -> u32 {
        match layer {
            None | Some(LayerId::UNLAYERED) => u32::MAX,
            Some(id) => self
                .cached_ranks
                .get(id.0 as usize)
                .copied()
                .unwrap_or(u32::MAX),
        }
    }

    /// Number of explicit layers allocated (excluding the root unlayered sentinel).
    #[inline]
    pub fn explicit_layer_count(&self) -> usize {
        self.nodes.len().saturating_sub(1)
    }
}

/// Checks whether an identifier is a CSS-wide keyword forbidden as a `<layer-name>` segment.
#[inline]
pub fn is_reserved_layer_keyword(ident: &str) -> bool {
    ident.eq_ignore_ascii_case("initial")
        || ident.eq_ignore_ascii_case("inherit")
        || ident.eq_ignore_ascii_case("unset")
        || ident.eq_ignore_ascii_case("revert")
        || ident.eq_ignore_ascii_case("revert-layer")
        || ident.eq_ignore_ascii_case("default")
}

/// Parses a single `<layer-name>` (`<ident> [ '.' <ident> ]*` with no internal whitespace).
#[allow(clippy::result_unit_err)]
pub fn parse_layer_name(tokens: &[ComponentValue<'_>]) -> Result<Vec<String>, ()> {
    let trimmed = trim_whitespace(tokens);
    if trimmed.is_empty() {
        return Err(());
    }
    let mut segments = Vec::new();
    let mut expect_ident = true;
    for cv in trimmed {
        match cv {
            ComponentValue::PreservedToken(tok) => match &tok.kind {
                TokenKind::Ident(s) if expect_ident => {
                    if is_reserved_layer_keyword(s) {
                        return Err(());
                    }
                    segments.push(s.as_ref().to_string());
                    expect_ident = false;
                }
                TokenKind::Delim('.') if !expect_ident => {
                    expect_ident = true;
                }
                _ => return Err(()),
            },
            _ => return Err(()),
        }
    }
    if expect_ident || segments.is_empty() {
        return Err(());
    }
    Ok(segments)
}

/// Parses a comma-separated list of `<layer-name>`s from an `@layer A, B.C;` statement prelude.
#[allow(clippy::result_unit_err)]
pub fn parse_layer_name_list(tokens: &[ComponentValue<'_>]) -> Result<Vec<Vec<String>>, ()> {
    let trimmed = trim_whitespace(tokens);
    if trimmed.is_empty() {
        return Err(());
    }
    let mut list = Vec::new();
    let mut start = 0usize;
    for (idx, cv) in trimmed.iter().enumerate() {
        if let ComponentValue::PreservedToken(tok) = cv
            && matches!(tok.kind, TokenKind::Comma)
        {
            list.push(parse_layer_name(&trimmed[start..idx])?);
            start = idx + 1;
        }
    }
    list.push(parse_layer_name(&trimmed[start..])?);
    Ok(list)
}

fn trim_whitespace<'a, 'b>(tokens: &'b [ComponentValue<'a>]) -> &'b [ComponentValue<'a>] {
    let mut start = 0;
    let mut end = tokens.len();
    while start < end && is_ws(&tokens[start]) {
        start += 1;
    }
    while end > start && is_ws(&tokens[end - 1]) {
        end -= 1;
    }
    &tokens[start..end]
}

#[inline]
fn is_ws(cv: &ComponentValue<'_>) -> bool {
    matches!(
        cv,
        ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Whitespace)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use css_syntax::parse_list_of_component_values;

    #[test]
    fn layer_tree_ordering_anonymous_and_named() {
        let mut tree = LayerTree::new();
        let a = tree.declare_layer(LayerId::UNLAYERED, &["A"]);
        let b = tree.declare_layer(LayerId::UNLAYERED, &["B"]);
        let anon = tree.declare_anonymous(LayerId::UNLAYERED);
        let a_again = tree.declare_layer(LayerId::UNLAYERED, &["A"]);
        assert_eq!(a, a_again);

        let r_a = tree.rank_of(Some(a));
        let r_b = tree.rank_of(Some(b));
        let r_anon = tree.rank_of(Some(anon));
        let r_unlayered = tree.rank_of(None);

        assert!(r_a < r_b);
        assert!(r_b < r_anon);
        assert!(r_anon < r_unlayered);
        assert_eq!(r_unlayered, u32::MAX);
    }

    #[test]
    fn layer_tree_dotted_and_forward_statement_reordering() {
        let mut tree = LayerTree::new();
        // @layer B, A.B, A.A;
        let b = tree.declare_named_path(LayerId::UNLAYERED, "B").unwrap();
        let a_b = tree.declare_named_path(LayerId::UNLAYERED, "A.B").unwrap();
        let a_a = tree.declare_named_path(LayerId::UNLAYERED, "A.A").unwrap();
        let a = tree.declare_named_path(LayerId::UNLAYERED, "A").unwrap();

        let rb = tree.rank_of(Some(b));
        let rab = tree.rank_of(Some(a_b));
        let raa = tree.rank_of(Some(a_a));
        let ra = tree.rank_of(Some(a));

        assert!(rb < rab);
        assert!(rab < raa);
        // Parent layer beats all its sublayers
        assert!(raa < ra);
        assert!(ra < tree.rank_of(None));
    }

    #[test]
    fn layer_important_reverses_layer_precedence() {
        let mut tree = LayerTree::new();
        let first = tree.declare_anonymous(LayerId::UNLAYERED);
        let second = tree.declare_anonymous(LayerId::UNLAYERED);

        let r1 = tree.rank_of(Some(first));
        let r2 = tree.rank_of(Some(second));
        let ru = tree.rank_of(None);

        // Normal: unlayered > second > first
        assert!(LayerOrderKey::new(false, r1) < LayerOrderKey::new(false, r2));
        assert!(LayerOrderKey::new(false, r2) < LayerOrderKey::new(false, ru));

        // !important: first > second > unlayered
        assert!(LayerOrderKey::new(true, r1) > LayerOrderKey::new(true, r2));
        assert!(LayerOrderKey::new(true, r2) > LayerOrderKey::new(true, ru));
    }

    #[test]
    fn parse_layer_names_rejects_invalid_and_whitespace() {
        assert_eq!(
            parse_layer_name(&parse_list_of_component_values("foo.bar.baz")).unwrap(),
            vec!["foo", "bar", "baz"]
        );
        assert!(parse_layer_name(&parse_list_of_component_values("123")).is_err());
        assert!(parse_layer_name(&parse_list_of_component_values("foo.123")).is_err());
        assert!(parse_layer_name(&parse_list_of_component_values("-")).is_err());
        assert!(parse_layer_name(&parse_list_of_component_values("foo . bar")).is_err());
        assert!(parse_layer_name(&parse_list_of_component_values("initial")).is_err());
        assert!(parse_layer_name(&parse_list_of_component_values("revert-layer")).is_err());

        let list = parse_layer_name_list(&parse_list_of_component_values("A, B.C, D")).unwrap();
        assert_eq!(
            list,
            vec![
                vec!["A".to_string()],
                vec!["B".to_string(), "C".to_string()],
                vec!["D".to_string()]
            ]
        );
    }
}
