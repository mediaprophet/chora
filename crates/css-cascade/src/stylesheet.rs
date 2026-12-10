//! Clean-room W3C Stylesheet Collector, `@import`, `@namespace`, `@property`,
//! `@keyframes`, CSS Nesting (`&` desugaring), and inline `style=""` parser.

use crate::Origin;
use crate::animations::{
    KeyframeRegistry, KeyframeRule, KeyframeStop, collect_keyframe_declarations,
    parse_keyframe_selectors,
};
use crate::custom_props::{PropertyRegistry, PropertySyntax, RegisteredPropertyDescriptor};
use crate::layer::{LayerId, LayerTree, parse_layer_name, parse_layer_name_list};
use crate::media_supports::{
    ContainerCondition, MediaEnvironment, MediaQueryList, SupportsCondition, as_ident,
    cv_into_owned, is_ws, parse_container_condition, parse_import_supports_arg,
    parse_media_query_list, parse_supports_condition, trim_ws,
};
use crate::values::{
    CssWideKeyword, ParsedLonghand, parse_and_expand_declaration, parse_css_wide_keyword,
};
use css_selectors::{
    NamespaceMap, SelectorList, parse_selector_from_component_values_with_namespaces,
    parse_selector_list_with_namespaces, serialize_selector_list,
};
use css_syntax::{
    AtRule, BlockItem, ComponentValue, Declaration, QualifiedRule, Rule, SpannedToken, TokenKind,
    is_valid_declaration_value, parse_list_of_declarations, parse_stylesheet_from_str,
    serialize_component_values,
};

/// Maximum `@import` recursion depth.
pub const MAX_IMPORT_DEPTH: usize = 32;

/// Maximum nested at-rule / qualified-rule depth during stylesheet collection.
pub const MAX_RULE_DEPTH: usize = 64;

/// Imported stylesheet payload returned by `ImportResolver`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedStylesheet {
    pub url: String,
    pub css_text: String,
}

/// Host hook for resolving `@import` URLs.
pub trait ImportResolver {
    fn resolve_import(&mut self, url: &str) -> Option<ImportedStylesheet>;
}

/// Default `ImportResolver` that declines all external imports.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoImportResolver;

impl ImportResolver for NoImportResolver {
    #[inline]
    fn resolve_import(&mut self, _url: &str) -> Option<ImportedStylesheet> {
        None
    }
}

/// `ImportResolver` that decodes `data:text/css,...` URLs inline (used by WPT fixtures).
#[derive(Clone, Copy, Debug, Default)]
pub struct DataUrlImportResolver;

impl ImportResolver for DataUrlImportResolver {
    fn resolve_import(&mut self, url: &str) -> Option<ImportedStylesheet> {
        decode_data_css_url(url).map(|css_text| ImportedStylesheet {
            url: url.to_string(),
            css_text,
        })
    }
}

/// Decodes a `data:text/css[,charset=...][;base64],<payload>` URL into UTF-8 CSS text.
pub fn decode_data_css_url(url: &str) -> Option<String> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let media = meta.split(';').next().unwrap_or("").trim();
    if !media.is_empty() && !media.eq_ignore_ascii_case("text/css") {
        return None;
    }
    if meta
        .split(';')
        .any(|p| p.trim().eq_ignore_ascii_case("base64"))
    {
        return None;
    }
    Some(percent_decode(data))
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[inline]
fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Normalized declaration extracted from a style rule or inline `style=""` attribute.
#[derive(Clone, Debug, PartialEq)]
pub enum CollectedDeclaration {
    Property(Box<ParsedLonghand>),
    All {
        keyword: CssWideKeyword,
        important: bool,
    },
    Custom {
        name: String,
        value: Vec<ComponentValue<'static>>,
        original_text: Option<String>,
        important: bool,
    },
}

/// Style rule collected from a stylesheet (already filtered by `@media` / `@supports`,
/// with `@container` conditions retained for per-element resolution).
#[derive(Clone, Debug)]
pub struct CollectedRule {
    pub selectors: SelectorList,
    pub declarations: Vec<CollectedDeclaration>,
    pub origin: Origin,
    pub layer: Option<LayerId>,
    pub layer_rank: u32,
    pub container_conditions: Vec<ContainerCondition>,
    pub source_order: u64,
}

/// Registered `@property` candidate tagged with its cascade layer and source order.
#[derive(Clone, Debug)]
pub struct CollectedPropertyRegistration {
    pub descriptor: RegisteredPropertyDescriptor,
    pub origin: Origin,
    pub layer: Option<LayerId>,
    pub layer_rank: u32,
    pub source_order: u64,
}

/// `@keyframes` rule tagged with its `LayerId` so `finalize_ranks` updates `layer_rank`.
#[derive(Clone, Debug)]
pub struct CollectedKeyframes {
    pub rule: KeyframeRule,
    pub layer: Option<LayerId>,
}

/// Complete collected stylesheet ready for cascade matching and computed style resolution.
#[derive(Clone, Debug)]
pub struct CollectedStylesheet {
    pub origin: Origin,
    pub layers: LayerTree,
    pub rules: Vec<CollectedRule>,
    pub properties: Vec<CollectedPropertyRegistration>,
    pub keyframes: Vec<CollectedKeyframes>,
    pub next_source_order: u64,
}

impl CollectedStylesheet {
    pub fn new(origin: Origin) -> Self {
        Self {
            origin,
            layers: LayerTree::new(),
            rules: Vec::new(),
            properties: Vec::new(),
            keyframes: Vec::new(),
            next_source_order: 0,
        }
    }

    /// Parses and collects a single stylesheet string into a `CollectedStylesheet`.
    pub fn collect_from_str(
        css: &str,
        origin: Origin,
        media: &MediaEnvironment,
        resolver: &mut impl ImportResolver,
    ) -> Self {
        let mut out = Self::new(origin);
        out.append_stylesheet_str(css, None, media, resolver);
        out.finalize();
        out
    }

    /// Appends another stylesheet (e.g. a second `<style>` element in document order)
    /// sharing the same `LayerTree` and monotonic `source_order`.
    pub fn append_stylesheet_str(
        &mut self,
        css: &str,
        location: Option<String>,
        media: &MediaEnvironment,
        resolver: &mut impl ImportResolver,
    ) {
        let mut visited_urls = Vec::new();
        if let Some(loc) = &location {
            visited_urls.push(loc.clone());
        }
        let parsed = parse_stylesheet_from_str(css, location);
        let mut ns_map = NamespaceMap::default();
        self.collect_rule_slice(
            &parsed.rules,
            LayerId::UNLAYERED,
            &mut ns_map,
            None,
            &[],
            true,
            0,
            0,
            media,
            resolver,
            &mut visited_urls,
        );
    }

    /// Finalizes `LayerTree` post-order ranks and populates `layer_rank` on all collected items.
    pub fn finalize(&mut self) {
        self.layers.finalize_ranks();
        for rule in &mut self.rules {
            rule.layer_rank = self.layers.rank_of_finalized(rule.layer);
        }
        for prop in &mut self.properties {
            prop.layer_rank = self.layers.rank_of_finalized(prop.layer);
        }
        for kf in &mut self.keyframes {
            kf.rule.layer_rank = self.layers.rank_of_finalized(kf.layer);
        }
    }

    /// Builds a `PropertyRegistry` applying cascade layer / source-order precedence (`layer-property-override.html`).
    pub fn build_property_registry(&self) -> PropertyRegistry {
        let mut best: std::collections::BTreeMap<String, &CollectedPropertyRegistration> =
            std::collections::BTreeMap::new();
        for reg in &self.properties {
            let replace = match best.get(&reg.descriptor.name) {
                None => true,
                Some(prev) => {
                    (reg.origin, reg.layer_rank, reg.source_order)
                        >= (prev.origin, prev.layer_rank, prev.source_order)
                }
            };
            if replace {
                best.insert(reg.descriptor.name.clone(), reg);
            }
        }
        let mut registry = PropertyRegistry::default();
        for (name, reg) in best {
            registry.descriptors.insert(name, reg.descriptor.clone());
        }
        registry
    }

    /// Builds a `KeyframeRegistry` applying cascade layer / source-order precedence (`layer-keyframes-override.html`).
    pub fn build_keyframe_registry(&self) -> KeyframeRegistry {
        let mut reg = KeyframeRegistry::new();
        for kf in &self.keyframes {
            reg.register(kf.rule.clone());
        }
        reg
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_rule_slice(
        &mut self,
        rules: &[Rule<'_>],
        current_layer: LayerId,
        ns_map: &mut NamespaceMap,
        parent_selector: Option<&SelectorList>,
        container_conds: &[ContainerCondition],
        top_level: bool,
        import_depth: usize,
        rule_depth: usize,
        media: &MediaEnvironment,
        resolver: &mut impl ImportResolver,
        visited_urls: &mut Vec<String>,
    ) {
        if rule_depth >= MAX_RULE_DEPTH {
            return;
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum HeaderPhase {
            BeforeImport,
            AfterNamespace,
            Body,
        }

        let mut phase = if top_level {
            HeaderPhase::BeforeImport
        } else {
            HeaderPhase::Body
        };

        for rule in rules {
            match rule {
                Rule::AtRule(at) => {
                    let name = at.name.to_ascii_lowercase();
                    match name.as_str() {
                        "charset" => {}
                        "import" => {
                            if !top_level || phase != HeaderPhase::BeforeImport {
                                continue;
                            }
                            self.handle_import_rule(
                                at,
                                current_layer,
                                import_depth,
                                rule_depth,
                                media,
                                resolver,
                                visited_urls,
                            );
                        }
                        "namespace" => {
                            if !top_level || phase == HeaderPhase::Body {
                                continue;
                            }
                            phase = HeaderPhase::AfterNamespace;
                            handle_namespace_rule(at, ns_map);
                        }
                        "layer" => {
                            if at.block.is_none() {
                                // `@layer A, B;` statement rule (allowed before `@import`!).
                                if let Ok(list) = parse_layer_name_list(&at.prelude) {
                                    for segs in list {
                                        let refs: Vec<&str> =
                                            segs.iter().map(String::as_str).collect();
                                        self.layers.declare_layer(current_layer, &refs);
                                    }
                                }
                                continue;
                            }
                            phase = HeaderPhase::Body;
                            let target_layer = if trim_ws(&at.prelude).is_empty() {
                                self.layers.declare_anonymous(current_layer)
                            } else if let Ok(segs) = parse_layer_name(&at.prelude) {
                                let refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                                self.layers.declare_layer(current_layer, &refs)
                            } else {
                                // Invalid layer name -> drop rule (`layer-rule-invalid-name.html`).
                                continue;
                            };
                            if let Some(items) = &at.block {
                                self.collect_block_items(
                                    items,
                                    target_layer,
                                    ns_map,
                                    parent_selector,
                                    container_conds,
                                    import_depth,
                                    rule_depth + 1,
                                    media,
                                    resolver,
                                    visited_urls,
                                );
                            }
                        }
                        "media" => {
                            phase = HeaderPhase::Body;
                            let mq = parse_media_query_list(&at.prelude);
                            if mq.matches(media)
                                && let Some(items) = &at.block
                            {
                                self.collect_block_items(
                                    items,
                                    current_layer,
                                    ns_map,
                                    parent_selector,
                                    container_conds,
                                    import_depth,
                                    rule_depth + 1,
                                    media,
                                    resolver,
                                    visited_urls,
                                );
                            }
                        }
                        "supports" => {
                            phase = HeaderPhase::Body;
                            if let Ok(cond) = parse_supports_condition(&at.prelude)
                                && cond.evaluate()
                                && let Some(items) = &at.block
                            {
                                self.collect_block_items(
                                    items,
                                    current_layer,
                                    ns_map,
                                    parent_selector,
                                    container_conds,
                                    import_depth,
                                    rule_depth + 1,
                                    media,
                                    resolver,
                                    visited_urls,
                                );
                            }
                        }
                        "container" => {
                            phase = HeaderPhase::Body;
                            if let Ok(cond) = parse_container_condition(&at.prelude)
                                && let Some(items) = &at.block
                            {
                                let mut next_conds = container_conds.to_vec();
                                next_conds.push(cond);
                                self.collect_block_items(
                                    items,
                                    current_layer,
                                    ns_map,
                                    parent_selector,
                                    &next_conds,
                                    import_depth,
                                    rule_depth + 1,
                                    media,
                                    resolver,
                                    visited_urls,
                                );
                            }
                        }
                        "property" => {
                            phase = HeaderPhase::Body;
                            if let Some(desc) = parse_property_at_rule(at) {
                                let source_order = self.alloc_order();
                                let layer_opt = if current_layer == LayerId::UNLAYERED {
                                    None
                                } else {
                                    Some(current_layer)
                                };
                                self.properties.push(CollectedPropertyRegistration {
                                    descriptor: desc,
                                    origin: self.origin,
                                    layer: layer_opt,
                                    layer_rank: u32::MAX,
                                    source_order,
                                });
                            }
                        }
                        "keyframes" | "-webkit-keyframes" => {
                            phase = HeaderPhase::Body;
                            if let Some(kf) =
                                parse_keyframes_at_rule(at, self.origin, self.alloc_order())
                            {
                                let layer_opt = if current_layer == LayerId::UNLAYERED {
                                    None
                                } else {
                                    Some(current_layer)
                                };
                                self.keyframes.push(CollectedKeyframes {
                                    rule: kf,
                                    layer: layer_opt,
                                });
                            }
                        }
                        _ => {
                            phase = HeaderPhase::Body;
                        }
                    }
                }
                Rule::QualifiedRule(qr) => {
                    phase = HeaderPhase::Body;
                    self.collect_qualified_rule(
                        qr,
                        current_layer,
                        ns_map,
                        parent_selector,
                        container_conds,
                        import_depth,
                        rule_depth + 1,
                        media,
                        resolver,
                        visited_urls,
                    );
                }
                Rule::NestedDeclarations(nd) => {
                    phase = HeaderPhase::Body;
                    if let Some(parent) = parent_selector {
                        let decls = parse_declarations_list(&nd.declarations);
                        if !decls.is_empty() {
                            let source_order = self.alloc_order();
                            let layer_opt = if current_layer == LayerId::UNLAYERED {
                                None
                            } else {
                                Some(current_layer)
                            };
                            self.rules.push(CollectedRule {
                                selectors: parent.clone(),
                                declarations: decls,
                                origin: self.origin,
                                layer: layer_opt,
                                layer_rank: u32::MAX,
                                container_conditions: container_conds.to_vec(),
                                source_order,
                            });
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_block_items(
        &mut self,
        items: &[BlockItem<'_>],
        current_layer: LayerId,
        ns_map: &mut NamespaceMap,
        parent_selector: Option<&SelectorList>,
        container_conds: &[ContainerCondition],
        import_depth: usize,
        rule_depth: usize,
        media: &MediaEnvironment,
        resolver: &mut impl ImportResolver,
        visited_urls: &mut Vec<String>,
    ) {
        if rule_depth >= MAX_RULE_DEPTH {
            return;
        }
        for item in items {
            match item {
                BlockItem::Rule(r) => {
                    self.collect_rule_slice(
                        std::slice::from_ref(r),
                        current_layer,
                        ns_map,
                        parent_selector,
                        container_conds,
                        false,
                        import_depth,
                        rule_depth,
                        media,
                        resolver,
                        visited_urls,
                    );
                }
                BlockItem::Declarations(decls) => {
                    if let Some(parent) = parent_selector {
                        let parsed = parse_declarations_list(decls);
                        if !parsed.is_empty() {
                            let source_order = self.alloc_order();
                            let layer_opt = if current_layer == LayerId::UNLAYERED {
                                None
                            } else {
                                Some(current_layer)
                            };
                            self.rules.push(CollectedRule {
                                selectors: parent.clone(),
                                declarations: parsed,
                                origin: self.origin,
                                layer: layer_opt,
                                layer_rank: u32::MAX,
                                container_conditions: container_conds.to_vec(),
                                source_order,
                            });
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn collect_qualified_rule(
        &mut self,
        qr: &QualifiedRule<'_>,
        current_layer: LayerId,
        ns_map: &mut NamespaceMap,
        parent_selector: Option<&SelectorList>,
        container_conds: &[ContainerCondition],
        import_depth: usize,
        rule_depth: usize,
        media: &MediaEnvironment,
        resolver: &mut impl ImportResolver,
        visited_urls: &mut Vec<String>,
    ) {
        if rule_depth >= MAX_RULE_DEPTH {
            return;
        }
        let selectors = match parent_selector {
            None => parse_selector_from_component_values_with_namespaces(&qr.prelude, ns_map),
            Some(parent) => desugar_nested_selector(&qr.prelude, parent, ns_map),
        };
        let Ok(selectors) = selectors else {
            return;
        };

        let decls = parse_declarations_list(&qr.declarations);
        if !decls.is_empty() {
            let source_order = self.alloc_order();
            let layer_opt = if current_layer == LayerId::UNLAYERED {
                None
            } else {
                Some(current_layer)
            };
            self.rules.push(CollectedRule {
                selectors: selectors.clone(),
                declarations: decls,
                origin: self.origin,
                layer: layer_opt,
                layer_rank: u32::MAX,
                container_conditions: container_conds.to_vec(),
                source_order,
            });
        }

        if !qr.child_rules.is_empty() {
            self.collect_rule_slice(
                &qr.child_rules,
                current_layer,
                ns_map,
                Some(&selectors),
                container_conds,
                false,
                import_depth,
                rule_depth + 1,
                media,
                resolver,
                visited_urls,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_import_rule(
        &mut self,
        at: &AtRule<'_>,
        current_layer: LayerId,
        import_depth: usize,
        rule_depth: usize,
        media: &MediaEnvironment,
        resolver: &mut impl ImportResolver,
        visited_urls: &mut Vec<String>,
    ) {
        if at.block.is_some() {
            return;
        }
        let Ok(parsed_import) = parse_import_prelude(&at.prelude) else {
            return;
        };

        if let Some(supports_cond) = &parsed_import.supports
            && !supports_cond.evaluate()
        {
            return;
        }
        if let Some(mq) = &parsed_import.media
            && !mq.matches(media)
        {
            return;
        }

        // Establish `@layer` even if the import network fetch fails (`layer-import.html` E1).
        let target_layer = match &parsed_import.layer {
            ImportLayer::None => current_layer,
            ImportLayer::Anonymous => self.layers.declare_anonymous(current_layer),
            ImportLayer::Named(segs) => {
                let refs: Vec<&str> = segs.iter().map(String::as_str).collect();
                self.layers.declare_layer(current_layer, &refs)
            }
        };

        if import_depth >= MAX_IMPORT_DEPTH {
            return;
        }
        if visited_urls.iter().any(|u| u == &parsed_import.url) {
            return;
        }

        let Some(imported) = resolver.resolve_import(&parsed_import.url) else {
            return;
        };
        if visited_urls.iter().any(|u| u == &imported.url) {
            return;
        }

        visited_urls.push(imported.url.clone());
        let child_sheet = parse_stylesheet_from_str(&imported.css_text, Some(imported.url));
        let mut child_ns = NamespaceMap::default();
        self.collect_rule_slice(
            &child_sheet.rules,
            target_layer,
            &mut child_ns,
            None,
            &[],
            true,
            import_depth + 1,
            rule_depth + 1,
            media,
            resolver,
            visited_urls,
        );
        visited_urls.pop();
    }

    #[inline]
    fn alloc_order(&mut self) -> u64 {
        let id = self.next_source_order;
        self.next_source_order = self.next_source_order.saturating_add(1);
        id
    }
}

#[derive(Clone, Debug)]
enum ImportLayer {
    None,
    Anonymous,
    Named(Vec<String>),
}

#[derive(Clone, Debug)]
struct ParsedImport {
    url: String,
    layer: ImportLayer,
    supports: Option<SupportsCondition>,
    media: Option<MediaQueryList>,
}

fn parse_import_prelude(prelude: &[ComponentValue<'_>]) -> Result<ParsedImport, ()> {
    let trimmed = trim_ws(prelude);
    if trimmed.is_empty() {
        return Err(());
    }
    let url = extract_url_or_string(&trimmed[0]).ok_or(())?;
    let mut rest = trim_ws(&trimmed[1..]);

    // 1. Optional `layer` or `layer(<layer-name>)`
    let mut layer = ImportLayer::None;
    if let Some(first) = rest.first() {
        match first {
            ComponentValue::PreservedToken(t) if matches!(&t.kind, TokenKind::Ident(s) if s.eq_ignore_ascii_case("layer")) =>
            {
                layer = ImportLayer::Anonymous;
                rest = trim_ws(&rest[1..]);
            }
            ComponentValue::Function(f) if f.name.eq_ignore_ascii_case("layer") => {
                let segs = parse_layer_name(&f.value)?;
                layer = ImportLayer::Named(segs);
                rest = trim_ws(&rest[1..]);
            }
            _ => {}
        }
    }

    // 2. Optional `supports(...)`
    let mut supports = None;
    if let Some(ComponentValue::Function(f)) = rest.first()
        && f.name.eq_ignore_ascii_case("supports")
    {
        let cond = parse_import_supports_arg(&f.value)?;
        supports = Some(cond);
        rest = trim_ws(&rest[1..]);
    }

    // 3. Optional `<media-query-list>`
    // Reject if a late `supports(...)` or `layer` appears after media query tokens!
    for cv in rest {
        if let ComponentValue::Function(f) = cv
            && (f.name.eq_ignore_ascii_case("supports") || f.name.eq_ignore_ascii_case("layer"))
        {
            return Err(());
        }
    }
    let media = if rest.is_empty() {
        None
    } else {
        Some(parse_media_query_list(rest))
    };

    Ok(ParsedImport {
        url,
        layer,
        supports,
        media,
    })
}

fn extract_url_or_string(cv: &ComponentValue<'_>) -> Option<String> {
    match cv {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::String(s) | TokenKind::Url(s) => Some(s.as_ref().to_string()),
            _ => None,
        },
        ComponentValue::Function(f) if f.name.eq_ignore_ascii_case("url") => {
            let inner = trim_ws(&f.value);
            if inner.len() == 1
                && let ComponentValue::PreservedToken(t) = &inner[0]
                && let TokenKind::String(s) = &t.kind
            {
                return Some(s.as_ref().to_string());
            }
            None
        }
        _ => None,
    }
}

fn handle_namespace_rule(at: &AtRule<'_>, ns_map: &mut NamespaceMap) {
    if at.block.is_some() {
        return;
    }
    let non_ws: Vec<&ComponentValue<'_>> = at.prelude.iter().filter(|c| !is_ws(c)).collect();
    match non_ws.len() {
        1 => {
            if let Some(uri) = extract_url_or_string(non_ws[0]) {
                ns_map.default_namespace = Some(uri);
            }
        }
        2 => {
            if let Some(prefix) = as_ident(non_ws[0])
                && let Some(uri) = extract_url_or_string(non_ws[1])
            {
                ns_map.insert_prefix(prefix.to_string(), uri);
            }
        }
        _ => {}
    }
}

fn parse_property_at_rule(at: &AtRule<'_>) -> Option<RegisteredPropertyDescriptor> {
    let prelude = trim_ws(&at.prelude);
    if prelude.len() != 1 {
        return None;
    }
    let name = as_ident(&prelude[0])?;
    if !name.starts_with("--") || name.len() <= 2 {
        return None;
    }
    let items = at.block.as_ref()?;
    let mut syntax: Option<PropertySyntax> = None;
    let mut inherits: Option<bool> = None;
    let mut initial_value: Option<Vec<SpannedToken<'static>>> = None;

    for item in items {
        let BlockItem::Declarations(decls) = item else {
            continue;
        };
        for decl in decls {
            let val = trim_ws(&decl.value);
            match decl.name.to_ascii_lowercase().as_str() {
                "syntax" => {
                    if val.len() == 1
                        && let ComponentValue::PreservedToken(t) = &val[0]
                        && let TokenKind::String(s) = &t.kind
                    {
                        let s_trim = s.trim();
                        if s_trim == "*" {
                            syntax = Some(PropertySyntax::Universal);
                        } else if !s_trim.is_empty() {
                            syntax = Some(PropertySyntax::Typed(s_trim.to_string()));
                        }
                    }
                }
                "inherits" => {
                    if val.len() == 1
                        && let Some(id) = as_ident(&val[0])
                    {
                        if id.eq_ignore_ascii_case("true") {
                            inherits = Some(true);
                        } else if id.eq_ignore_ascii_case("false") {
                            inherits = Some(false);
                        }
                    }
                }
                "initial-value" if !val.is_empty() && is_valid_declaration_value(val) => {
                    let mut flat = Vec::new();
                    flatten_component_values_to_tokens(val, &mut flat);
                    initial_value = Some(flat);
                }
                _ => {}
            }
        }
    }

    let syntax = syntax?;
    let inherits = inherits?;
    if !matches!(syntax, PropertySyntax::Universal) && initial_value.is_none() {
        return None;
    }

    Some(RegisteredPropertyDescriptor {
        name: name.to_string(),
        syntax,
        inherits,
        initial_value,
    })
}

fn flatten_component_values_to_tokens(
    values: &[ComponentValue<'_>],
    out: &mut Vec<SpannedToken<'static>>,
) {
    for cv in values {
        match cv {
            ComponentValue::PreservedToken(t) => out.push(t.clone().into_owned()),
            ComponentValue::SimpleBlock(b) => {
                out.push(SpannedToken::new(b.kind.opening_token(), b.span));
                flatten_component_values_to_tokens(&b.value, out);
                out.push(SpannedToken::new(b.kind.closing_token(), b.span));
            }
            ComponentValue::Function(f) => {
                out.push(SpannedToken::new(
                    TokenKind::Function(std::borrow::Cow::Owned(f.name.as_ref().to_string())),
                    f.span,
                ));
                flatten_component_values_to_tokens(&f.value, out);
                out.push(SpannedToken::new(TokenKind::CloseParen, f.span));
            }
        }
    }
}

fn parse_keyframes_at_rule(
    at: &AtRule<'_>,
    origin: Origin,
    source_order: u64,
) -> Option<KeyframeRule> {
    let prelude = trim_ws(&at.prelude);
    if prelude.len() != 1 {
        return None;
    }
    let name = match &prelude[0] {
        ComponentValue::PreservedToken(t) => match &t.kind {
            TokenKind::Ident(s) => {
                if s.eq_ignore_ascii_case("none") {
                    return None;
                }
                s.as_ref().to_string()
            }
            TokenKind::String(s) => s.as_ref().to_string(),
            _ => return None,
        },
        _ => return None,
    };
    let items = at.block.as_ref()?;
    let mut stops = Vec::new();
    for item in items {
        let BlockItem::Rule(Rule::QualifiedRule(qr)) = item else {
            continue;
        };
        let Ok(offsets) = parse_keyframe_selectors(&qr.prelude) else {
            continue;
        };
        let declarations = collect_keyframe_declarations(&qr.declarations);
        stops.push(KeyframeStop {
            offsets,
            declarations,
        });
    }

    Some(KeyframeRule {
        name,
        origin,
        layer_rank: u32::MAX,
        source_order,
        stops,
    })
}

/// Desugars a nested selector prelude against its `parent` selector list per CSS Nesting Level 1.
fn desugar_nested_selector(
    prelude: &[ComponentValue<'_>],
    parent: &SelectorList,
    ns_map: &NamespaceMap,
) -> Result<SelectorList, css_selectors::SelectorParseError> {
    let parent_text = serialize_selector_list(parent);
    let wrapped_parent = format!(":is({})", parent_text);
    let has_amp = contains_ampersand(prelude);

    let mut out_text = String::new();
    let mut first = true;
    for part in split_top_level_commas_owned(prelude) {
        if !first {
            out_text.push_str(", ");
        }
        first = false;
        let part_trimmed = trim_ws(part);
        if has_amp {
            out_text.push_str(&replace_ampersand_in_tokens(part_trimmed, &wrapped_parent));
        } else {
            // Relative nested selector: prepend `:is(parent) ` (or `:is(parent)` directly if starting with combinator).
            out_text.push_str(&wrapped_parent);
            out_text.push(' ');
            out_text.push_str(&serialize_component_values(part_trimmed));
        }
    }

    parse_selector_list_with_namespaces(&out_text, ns_map)
}

fn contains_ampersand(tokens: &[ComponentValue<'_>]) -> bool {
    let mut stack: Vec<&ComponentValue<'_>> = tokens.iter().collect();
    while let Some(cv) = stack.pop() {
        match cv {
            ComponentValue::PreservedToken(t) => {
                if matches!(t.kind, TokenKind::Delim('&')) {
                    return true;
                }
            }
            ComponentValue::SimpleBlock(b) => stack.extend(b.value.iter()),
            ComponentValue::Function(f) => stack.extend(f.value.iter()),
        }
    }
    false
}

fn replace_ampersand_in_tokens(tokens: &[ComponentValue<'_>], replacement: &str) -> String {
    let mut out = String::new();
    for cv in tokens {
        match cv {
            ComponentValue::PreservedToken(t) => {
                if matches!(t.kind, TokenKind::Delim('&')) {
                    out.push_str(replacement);
                } else {
                    out.push_str(&css_syntax::serialize_component_value(cv));
                }
            }
            ComponentValue::SimpleBlock(b) => {
                let open = match b.kind {
                    css_syntax::BlockKind::Curly => '{',
                    css_syntax::BlockKind::Square => '[',
                    css_syntax::BlockKind::Paren => '(',
                };
                let close = match b.kind {
                    css_syntax::BlockKind::Curly => '}',
                    css_syntax::BlockKind::Square => ']',
                    css_syntax::BlockKind::Paren => ')',
                };
                out.push(open);
                out.push_str(&replace_ampersand_in_tokens(&b.value, replacement));
                out.push(close);
            }
            ComponentValue::Function(f) => {
                out.push_str(&f.name);
                out.push('(');
                out.push_str(&replace_ampersand_in_tokens(&f.value, replacement));
                out.push(')');
            }
        }
    }
    out
}

fn split_top_level_commas_owned<'a, 'b>(
    tokens: &'b [ComponentValue<'a>],
) -> Vec<&'b [ComponentValue<'a>]> {
    let mut parts = Vec::new();
    let mut start = 0;
    for (idx, cv) in tokens.iter().enumerate() {
        if matches!(
            cv,
            ComponentValue::PreservedToken(t) if matches!(t.kind, TokenKind::Comma)
        ) {
            parts.push(&tokens[start..idx]);
            start = idx + 1;
        }
    }
    parts.push(&tokens[start..]);
    parts
}

/// Parses a slice of `css_syntax::Declaration`s into normalized `CollectedDeclaration`s.
pub fn parse_declarations_list(decls: &[Declaration<'_>]) -> Vec<CollectedDeclaration> {
    let mut out = Vec::new();
    for decl in decls {
        if decl.name.starts_with("--") {
            if decl.name.len() > 2 && is_valid_declaration_value(&decl.value) {
                out.push(CollectedDeclaration::Custom {
                    name: decl.name.as_ref().to_string(),
                    value: decl.value.iter().map(cv_into_owned).collect(),
                    original_text: decl.original_text.as_ref().map(|s| s.as_ref().to_string()),
                    important: decl.important,
                });
            }
            continue;
        }
        if decl.name.eq_ignore_ascii_case("all") {
            if let Some(kw) = parse_css_wide_keyword(&decl.value) {
                out.push(CollectedDeclaration::All {
                    keyword: kw,
                    important: decl.important,
                });
            }
            continue;
        }
        if let Ok(expanded) = parse_and_expand_declaration(&decl.name, &decl.value, decl.important)
        {
            for item in expanded {
                out.push(CollectedDeclaration::Property(Box::new(item)));
            }
        }
    }
    out
}

/// Parses an inline `style=""` attribute string into `CollectedDeclaration`s.
pub fn parse_inline_style(style_attr: &str) -> Vec<CollectedDeclaration> {
    if style_attr.trim().is_empty() {
        return Vec::new();
    }
    let decls = parse_list_of_declarations(style_attr);
    parse_declarations_list(&decls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct MapImportResolver {
        files: BTreeMap<String, String>,
    }

    impl ImportResolver for MapImportResolver {
        fn resolve_import(&mut self, url: &str) -> Option<ImportedStylesheet> {
            self.files.get(url).map(|css| ImportedStylesheet {
                url: url.to_string(),
                css_text: css.clone(),
            })
        }
    }

    #[test]
    fn import_layer_statement_order_and_cycle_guard() {
        let mut files = BTreeMap::new();
        files.insert(
            "a.css".to_string(),
            "@import 'b.css'; @layer inner { .x { --v: 1; } }".to_string(),
        );
        files.insert(
            "b.css".to_string(),
            "@import 'a.css'; .y { --v: 2; }".to_string(),
        );
        let mut resolver = MapImportResolver { files };
        let css = r#"
            @layer first, second;
            @import url("a.css") layer(first);
            @import "missing.css" layer(third);
            @layer second { .z { --v: 3; } }
        "#;

        let sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut resolver,
        );
        // `first`, `first.inner`, `second`, `third` must all be established!
        assert!(sheet.layers.explicit_layer_count() >= 4);
        assert!(sheet.rules.len() >= 3);
        let first_rule = &sheet.rules[0];
        let third_rule = sheet.rules.last().unwrap();
        // `second` was declared after `first`, so `second`'s rank > `first`'s rank
        assert!(third_rule.layer_rank > first_rule.layer_rank);
    }

    #[test]
    fn import_conditions_ordering_and_data_url() {
        let mut resolver = DataUrlImportResolver;
        let css = r#"
            @import url(data:text/css,.ok{--a:1}) supports(selector(a)) (width >= 100px);
            @import url(data:text/css,.bad1{--b:1}) (width >= 100px) supports(selector(a));
            @import url(data:text/css,.bad2{--c:1}) supports(at-rule(@bogus));
            @import url(data:text/css,.bad3{--d:1}) supports(supports(--x: 1));
        "#;
        let sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut resolver,
        );
        assert_eq!(sheet.rules.len(), 1);
    }

    #[test]
    fn nesting_namespace_property_and_keyframes_collection() {
        let css = r#"
            @namespace svg "http://www.w3.org/2000/svg";
            @property --accent {
                syntax: "<color>";
                inherits: false;
                initial-value: #00ff00;
            }
            @keyframes fade {
                from { --k: 0; }
                to { --k: 1; }
            }
            .card {
                --base: 1;
                & .title { --child: 2; }
                &:hover { --hovered: 3; }
                > .direct { --dir: 4; }
            }
            svg|rect { --svg: 5; }
        "#;
        let sheet = CollectedStylesheet::collect_from_str(
            css,
            Origin::Author,
            &MediaEnvironment::default(),
            &mut NoImportResolver,
        );
        let prop_reg = sheet.build_property_registry();
        assert!(prop_reg.descriptors.contains_key("--accent"));
        let kf_reg = sheet.build_keyframe_registry();
        assert_eq!(kf_reg.get("fade").unwrap().stops.len(), 2);
        // .card, .card .title, .card:hover, .card > .direct, svg|rect
        assert_eq!(sheet.rules.len(), 5);
    }

    #[test]
    fn inline_style_and_all_shorthand_parsing() {
        let decls = parse_inline_style("--x: 42px; all: revert-layer !important;");
        assert_eq!(decls.len(), 2);
        assert!(matches!(
            decls[0],
            CollectedDeclaration::Custom { ref name, important: false, .. } if name == "--x"
        ));
        assert!(matches!(
            decls[1],
            CollectedDeclaration::All {
                keyword: CssWideKeyword::RevertLayer,
                important: true,
            }
        ));
    }
}
