#![forbid(unsafe_code)]
#![allow(dead_code)]

use css_selectors::{
    NamespaceMap, SelectorList, parse_selector_list_with_namespaces, serialize_selector_list,
};
use css_syntax::preprocess_utf16_units;
use std::path::{Path, PathBuf};

/// Returns the root `suites/wpt/css/selectors` directory relative to `CARGO_MANIFEST_DIR`.
pub fn wpt_selectors_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("suites")
        .join("wpt")
        .join("css")
        .join("selectors")
}

pub fn read_wpt_file(rel_path: &str) -> String {
    let path = wpt_selectors_dir().join(rel_path);
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read WPT fixture {}: {e}", path.display()))
}

/// Decodes a JavaScript string literal body (without outer quotes `'`, `"`, or `` ` ``),
/// converting `\uHHHH` / `\xHH` via `css_syntax::preprocess_utf16_units`.
pub fn unescape_js_string(body: &str) -> String {
    let mut out = String::with_capacity(body.len());
    let mut utf16_buf: Vec<u16> = Vec::new();
    let bytes = body.as_bytes();
    let mut i = 0;

    let flush_utf16 = |buf: &mut Vec<u16>, out: &mut String| {
        if !buf.is_empty() {
            out.push_str(&preprocess_utf16_units(buf));
            buf.clear();
        }
    };

    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('\t');
                    i += 1;
                }
                b'\\' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('\\');
                    i += 1;
                }
                b'\'' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('\'');
                    i += 1;
                }
                b'"' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('"');
                    i += 1;
                }
                b'`' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push('`');
                    i += 1;
                }
                b'x' if i + 2 < bytes.len() => {
                    if let Ok(v) = u16::from_str_radix(&body[i + 1..i + 3], 16) {
                        utf16_buf.push(v);
                        i += 3;
                    } else {
                        flush_utf16(&mut utf16_buf, &mut out);
                        out.push('x');
                        i += 1;
                    }
                }
                b'u' if i + 1 < bytes.len() && bytes[i + 1] == b'{' => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    if let Some(close) = body[i + 2..].find('}') {
                        let hex = &body[i + 2..i + 2 + close];
                        if let Ok(cp) = u32::from_str_radix(hex, 16)
                            && let Some(ch) = char::from_u32(cp)
                        {
                            out.push(ch);
                            i = i + 2 + close + 1;
                            continue;
                        }
                    }
                    out.push('u');
                    i += 1;
                }
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(v) = u16::from_str_radix(&body[i + 1..i + 5], 16) {
                        utf16_buf.push(v);
                        i += 5;
                    } else {
                        flush_utf16(&mut utf16_buf, &mut out);
                        out.push('u');
                        i += 1;
                    }
                }
                other => {
                    flush_utf16(&mut utf16_buf, &mut out);
                    out.push(other as char);
                    i += 1;
                }
            }
        } else {
            flush_utf16(&mut utf16_buf, &mut out);
            let ch = body[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    flush_utf16(&mut utf16_buf, &mut out);
    out
}

/// Extracts all `<script>...</script>` block contents from an HTML/XHTML WPT fixture.
pub fn extract_scripts(html: &str) -> String {
    let mut out = String::new();
    let mut rest = html;
    while let Some(start_tag) = rest.find("<script") {
        let after_tag = &rest[start_tag..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let body_start = &after_tag[gt + 1..];
        let Some(end_tag) = body_start.find("</script>") else {
            break;
        };
        let mut body = body_start[..end_tag].trim();
        if let Some(stripped) = body.strip_prefix("<![CDATA[") {
            body = stripped.strip_suffix("]]>").unwrap_or(stripped);
        }
        if !body.is_empty() {
            out.push_str(body);
            out.push('\n');
        }
        rest = &body_start[end_tag + "</script>".len()..];
    }
    out
}

/// Strip JS `// ...` and `/* ... */` comments outside string literals.
pub fn strip_js_comments(js: &str) -> String {
    let mut out = String::with_capacity(js.len());
    let chars: Vec<char> = js.chars().collect();
    let mut i = 0;
    let mut in_quote: Option<char> = None;
    while i < chars.len() {
        let ch = chars[i];
        if let Some(q) = in_quote {
            out.push(ch);
            if ch == '\\' && i + 1 < chars.len() {
                i += 1;
                out.push(chars[i]);
            } else if ch == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }
        if ch == '\'' || ch == '"' || ch == '`' {
            in_quote = Some(ch);
            out.push(ch);
            i += 1;
            continue;
        }
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            continue;
        }
        out.push(ch);
        i += 1;
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JsArg {
    Str(String),
    List(Vec<String>),
    Bool(bool),
    Null,
    Ident(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsCall {
    pub fn_name: String,
    pub args: Vec<JsArg>,
}

/// Extracts top-level `fn_name(...)` calls for any name in `target_fns` from JS text.
pub fn extract_js_calls(js: &str, target_fns: &[&str]) -> Vec<JsCall> {
    let clean = strip_js_comments(js);
    let chars: Vec<char> = clean.chars().collect();
    let mut calls = Vec::new();
    let mut i = 0;

    while i < chars.len() {
        if chars[i] == '\'' || chars[i] == '"' || chars[i] == '`' {
            i = skip_js_string(&chars, i);
            continue;
        }
        if is_js_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_js_ident_continue(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            let prev_is_dot = start > 0 && chars[start - 1] == '.';
            if !prev_is_dot && target_fns.contains(&ident.as_str()) {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '(' {
                    let (args, next_idx) = parse_js_arg_list(&chars, j + 1);
                    calls.push(JsCall {
                        fn_name: ident,
                        args,
                    });
                    i = next_idx;
                    continue;
                }
            }
        } else {
            i += 1;
        }
    }
    calls
}

/// Extracts `var array_name = [ ... ];` string arrays from JS text.
pub fn extract_js_string_array(js: &str, var_name: &str) -> Vec<String> {
    let clean = strip_js_comments(js);
    let chars: Vec<char> = clean.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\'' || chars[i] == '"' || chars[i] == '`' {
            i = skip_js_string(&chars, i);
            continue;
        }
        if is_js_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_js_ident_continue(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            if ident == var_name {
                let mut j = i;
                while j < chars.len() && chars[j].is_whitespace() {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '=' {
                    j += 1;
                    while j < chars.len() && chars[j].is_whitespace() {
                        j += 1;
                    }
                    if j < chars.len() && chars[j] == '[' {
                        let (items, _) = parse_js_array(&chars, j + 1);
                        return items;
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    Vec::new()
}

fn is_js_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_' || ch == '$'
}

fn is_js_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '$'
}

fn skip_js_string(chars: &[char], start: usize) -> usize {
    let q = chars[start];
    let mut i = start + 1;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if chars[i] == q {
            return i + 1;
        }
        i += 1;
    }
    chars.len()
}

fn read_js_string(chars: &[char], start: usize) -> (String, usize) {
    let q = chars[start];
    let mut raw = String::new();
    let mut i = start + 1;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            raw.push(chars[i]);
            raw.push(chars[i + 1]);
            i += 2;
            continue;
        }
        if chars[i] == q {
            return (unescape_js_string(&raw), i + 1);
        }
        raw.push(chars[i]);
        i += 1;
    }
    (unescape_js_string(&raw), chars.len())
}

fn parse_js_expr_string(chars: &[char], mut i: usize) -> (Option<String>, usize) {
    let mut acc = String::new();
    let mut any = false;
    loop {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == '\'' || chars[i] == '"' || chars[i] == '`' {
            let (s, next) = read_js_string(chars, i);
            acc.push_str(&s);
            any = true;
            i = next;
        } else {
            break;
        }
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i < chars.len() && chars[i] == '+' {
            i += 1;
            continue;
        }
        break;
    }
    (if any { Some(acc) } else { None }, i)
}

fn parse_js_array(chars: &[char], mut i: usize) -> (Vec<String>, usize) {
    let mut items = Vec::new();
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == ']' {
            return (items, i + 1);
        }
        if chars[i] == ',' {
            i += 1;
            continue;
        }
        if chars[i] == '\'' || chars[i] == '"' || chars[i] == '`' {
            let (s_opt, next) = parse_js_expr_string(chars, i);
            if let Some(s) = s_opt {
                items.push(s);
            }
            i = next;
        } else if is_js_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_js_ident_continue(chars[i]) {
                i += 1;
            }
            items.push(chars[start..i].iter().collect());
        } else {
            i += 1;
        }
    }
    (items, i)
}

fn parse_js_arg_list(chars: &[char], mut i: usize) -> (Vec<JsArg>, usize) {
    let mut args = Vec::new();
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == ')' {
            return (args, i + 1);
        }
        if chars[i] == ',' {
            i += 1;
            continue;
        }
        if chars[i] == '\'' || chars[i] == '"' || chars[i] == '`' {
            let (s_opt, next) = parse_js_expr_string(chars, i);
            if let Some(s) = s_opt {
                args.push(JsArg::Str(s));
            }
            i = next;
        } else if chars[i] == '[' {
            let (items, next) = parse_js_array(chars, i + 1);
            args.push(JsArg::List(items));
            i = next;
        } else if chars[i] == '{' {
            // Skip object literal
            let mut depth = 1;
            i += 1;
            while i < chars.len() && depth > 0 {
                if chars[i] == '\'' || chars[i] == '"' || chars[i] == '`' {
                    i = skip_js_string(chars, i);
                    continue;
                }
                if chars[i] == '{' {
                    depth += 1;
                } else if chars[i] == '}' {
                    depth -= 1;
                }
                i += 1;
            }
        } else if is_js_ident_start(chars[i]) {
            let start = i;
            i += 1;
            while i < chars.len() && is_js_ident_continue(chars[i]) {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            // Check for `ident + '...'`
            let mut look = i;
            while look < chars.len() && chars[look].is_whitespace() {
                look += 1;
            }
            if look < chars.len() && chars[look] == '+' {
                let (s_opt, next) = parse_js_expr_string(chars, look + 1);
                if let Some(suffix) = s_opt {
                    args.push(JsArg::Str(format!("{ident}{suffix}")));
                    i = next;
                    continue;
                }
            }
            match ident.as_str() {
                "true" => args.push(JsArg::Bool(true)),
                "false" => args.push(JsArg::Bool(false)),
                "null" | "undefined" => args.push(JsArg::Null),
                _ => args.push(JsArg::Ident(ident)),
            }
        } else {
            // Skip unknown token until comma or ')'
            while i < chars.len() && chars[i] != ',' && chars[i] != ')' {
                i += 1;
            }
        }
    }
    (args, i)
}

pub fn assert_valid_selector_case(
    selector: &str,
    expected: &[&str],
    namespaces: &NamespaceMap,
) -> SelectorList {
    let parsed = parse_selector_list_with_namespaces(selector, namespaces)
        .unwrap_or_else(|e| panic!("expected valid selector {selector:?}, got parse error: {e}"));
    let ser = serialize_selector_list(&parsed);
    assert!(
        expected.contains(&ser.as_str()),
        "serialization mismatch for {selector:?}: got {ser:?}, expected one of {expected:?}"
    );
    // Serialization round-trip check
    let reparsed = parse_selector_list_with_namespaces(&ser, namespaces).unwrap_or_else(|e| {
        panic!("expected serialized selector {ser:?} (from {selector:?}) to round-trip: {e}")
    });
    assert_eq!(
        serialize_selector_list(&reparsed),
        ser,
        "round-trip serialization mismatch for {selector:?}"
    );
    parsed
}

pub fn assert_invalid_selector_case(selector: &str, namespaces: &NamespaceMap) {
    if let Ok(parsed) = parse_selector_list_with_namespaces(selector, namespaces) {
        panic!(
            "expected invalid selector {selector:?}, but it parsed as {:?}",
            serialize_selector_list(&parsed)
        );
    }
}

use browser_abi::dom::{DomElement, ElementState, NodeId};
use css_selectors::{
    DomTreeView, MatchContext, Specificity, matches as sel_matches,
    parse_selector_from_component_values_with_namespaces,
};
use css_syntax::{
    ComponentValue, Rule, SpannedToken, TokenKind, parse_stylesheet_from_str,
    serialize_component_values,
};
use std::collections::BTreeMap;

pub const HTML_NS: &str = "http://www.w3.org/1999/xhtml";

#[derive(Clone, Debug)]
pub struct MockElement {
    pub id_num: NodeId,
    pub tag: String,
    pub namespace_uri: Option<String>,
    pub id: Option<String>,
    pub classes: Vec<String>,
    pub attrs: BTreeMap<(Option<String>, String), String>,
    pub parent: Option<NodeId>,
    pub prev_sibling: Option<NodeId>,
    pub next_sibling: Option<NodeId>,
    pub first_child: Option<NodeId>,
    pub last_child: Option<NodeId>,
    pub has_non_whitespace_text: bool,
    pub state: ElementState,
}

impl DomElement for MockElement {
    fn node_id(&self) -> NodeId {
        self.id_num
    }
    fn tag_name(&self) -> &str {
        &self.tag
    }
    fn namespace_uri(&self) -> Option<&str> {
        self.namespace_uri.as_deref()
    }
    fn id(&self) -> Option<&str> {
        self.id.as_deref()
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
        self.prev_sibling
    }
    fn next_sibling_element(&self) -> Option<NodeId> {
        self.next_sibling
    }
    fn first_child_element(&self) -> Option<NodeId> {
        self.first_child
    }
    fn last_child_element(&self) -> Option<NodeId> {
        self.last_child
    }
    fn is_empty_element(&self) -> bool {
        self.first_child.is_none() && !self.has_non_whitespace_text
    }
    fn element_state(&self) -> ElementState {
        self.state
    }
}

#[derive(Clone, Debug)]
pub struct MockDomTree {
    pub elements: Vec<MockElement>,
    pub document_element: Option<NodeId>,
    pub is_html: bool,
    pub is_quirks: bool,
}

impl MockDomTree {
    pub fn new(is_html: bool, is_quirks: bool) -> Self {
        Self {
            elements: Vec::new(),
            document_element: None,
            is_html,
            is_quirks,
        }
    }

    pub fn append_element(
        &mut self,
        parent: Option<NodeId>,
        tag: &str,
        ns: Option<&str>,
    ) -> NodeId {
        let id = NodeId(self.elements.len() as u64);
        let mut el = MockElement {
            id_num: id,
            tag: tag.to_string(),
            namespace_uri: ns.map(str::to_string),
            id: None,
            classes: Vec::new(),
            attrs: BTreeMap::new(),
            parent,
            prev_sibling: None,
            next_sibling: None,
            first_child: None,
            last_child: None,
            has_non_whitespace_text: false,
            state: ElementState::empty(),
        };
        if let Some(pid) = parent {
            let prev_last = self.elements[pid.0 as usize].last_child;
            el.prev_sibling = prev_last;
            if let Some(prev) = prev_last {
                self.elements[prev.0 as usize].next_sibling = Some(id);
            } else {
                self.elements[pid.0 as usize].first_child = Some(id);
            }
            self.elements[pid.0 as usize].last_child = Some(id);
        } else if self.document_element.is_none() {
            self.document_element = Some(id);
        }
        self.elements.push(el);
        id
    }

    pub fn set_attribute(&mut self, id: NodeId, ns: Option<&str>, name: &str, value: &str) {
        let el = &mut self.elements[id.0 as usize];
        let ns_key = ns.filter(|s| !s.is_empty()).map(str::to_string);
        if ns_key.is_none() {
            let attr_key = if self.is_html && el.namespace_uri.as_deref() == Some(HTML_NS) {
                name.to_ascii_lowercase()
            } else {
                name.to_string()
            };
            if attr_key == "id" {
                el.id = Some(value.to_string());
            } else if attr_key == "class" {
                el.classes = value
                    .split([' ', '\t', '\n', '\r', '\x0C'])
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
            } else if attr_key == "href"
                && (el.tag.eq_ignore_ascii_case("a") || el.tag.eq_ignore_ascii_case("area"))
            {
                el.state.insert(ElementState::LINK);
            } else if attr_key == "disabled" {
                el.state.insert(ElementState::DISABLED);
            } else if attr_key == "checked" {
                el.state.insert(ElementState::CHECKED);
            } else if attr_key == "readonly" {
                el.state.insert(ElementState::READ_ONLY);
            } else if attr_key == "required" {
                el.state.insert(ElementState::REQUIRED);
            }
            el.attrs.insert((None, name.to_string()), value.to_string());
        } else {
            el.attrs
                .insert((ns_key, name.to_string()), value.to_string());
        }
    }

    pub fn get_by_id(&self, id_str: &str) -> Option<NodeId> {
        self.elements
            .iter()
            .find(|el| el.id.as_deref() == Some(id_str))
            .map(|el| el.id_num)
    }

    pub fn ids_sorted(&self, ids: &[NodeId]) -> Vec<String> {
        let mut names: Vec<String> = ids
            .iter()
            .filter_map(|id| self.element(*id).and_then(|e| e.id.clone()))
            .collect();
        names.sort();
        names
    }
}

impl DomTreeView for MockDomTree {
    type Element = MockElement;

    fn element(&self, id: NodeId) -> Option<&Self::Element> {
        self.elements.get(id.0 as usize)
    }

    fn document_element(&self) -> Option<NodeId> {
        self.document_element
    }

    fn is_html_document(&self) -> bool {
        self.is_html
    }

    fn is_quirks_mode(&self) -> bool {
        self.is_quirks
    }

    fn attr_with_namespace(&self, id: NodeId, ns: Option<&str>, local_name: &str) -> Option<&str> {
        let ns_key = ns.filter(|s| !s.is_empty()).map(str::to_string);
        self.element(id)?
            .attrs
            .get(&(ns_key, local_name.to_string()))
            .map(String::as_str)
    }

    fn attr_values_any_namespace<'a>(&'a self, id: NodeId, local_name: &str) -> Vec<&'a str> {
        let Some(el) = self.element(id) else {
            return Vec::new();
        };
        el.attrs
            .iter()
            .filter(|((_, k), _)| k == local_name)
            .map(|(_, v)| v.as_str())
            .collect()
    }
}

pub fn extract_styles(html: &str) -> Vec<String> {
    let mut styles = Vec::new();
    let mut rest = html;
    while let Some(start_tag) = rest.find("<style") {
        let after = &rest[start_tag..];
        let Some(gt) = after.find('>') else {
            break;
        };
        let body_start = &after[gt + 1..];
        let Some(end_tag) = body_start.find("</style>") else {
            break;
        };
        let mut body = body_start[..end_tag].trim();
        if let Some(stripped) = body.strip_prefix("<![CDATA[") {
            body = stripped.strip_suffix("]]>").unwrap_or(stripped);
        }
        styles.push(body.to_string());
        rest = &body_start[end_tag + "</style>".len()..];
    }
    styles
}

fn decode_entities(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&apos;", "'")
}

fn is_void_html_tag(tag: &str) -> bool {
    matches!(
        tag.to_ascii_lowercase().as_str(),
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

/// Builds a `MockDomTree` from a WPT HTML or XHTML document string.
pub fn build_mock_dom_from_html(html: &str, is_html: bool, is_quirks: bool) -> MockDomTree {
    let mut tree = MockDomTree::new(is_html, is_quirks);
    let has_html_tag = html.contains("<html") || html.contains("<HTML");
    let mut stack: Vec<NodeId> = Vec::new();
    if !has_html_tag {
        let root = tree.append_element(None, "html", Some(HTML_NS));
        let body = tree.append_element(Some(root), "body", Some(HTML_NS));
        stack.push(root);
        stack.push(body);
    }

    let bytes = html.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if html[i..].starts_with("<!--") {
                if let Some(end) = html[i + 4..].find("-->") {
                    i += 4 + end + 3;
                    continue;
                }
                break;
            }
            if html[i..].starts_with("<!") || html[i..].starts_with("<?") {
                if let Some(end) = html[i..].find('>') {
                    i += end + 1;
                    continue;
                }
                break;
            }
            if html[i..].starts_with("</") {
                let Some(end) = html[i + 2..].find('>') else {
                    break;
                };
                let close_name = html[i + 2..i + 2 + end].trim();
                if let Some(pos) = stack.iter().rposition(|id| {
                    tree.elements[id.0 as usize]
                        .tag
                        .eq_ignore_ascii_case(close_name)
                }) {
                    stack.truncate(pos);
                }
                i += 2 + end + 1;
                continue;
            }
            // Start tag
            let Some((tag_name, attrs, self_closing, next_i)) = parse_open_tag(html, i) else {
                i += 1;
                continue;
            };
            i = next_i;

            // Skip raw text inside <script> and <style>
            if tag_name.eq_ignore_ascii_case("script") || tag_name.eq_ignore_ascii_case("style") {
                let close_pat = format!("</{}", tag_name.to_ascii_lowercase());
                if !self_closing
                    && let Some(rel) = html[i..].to_ascii_lowercase().find(&close_pat)
                    && let Some(gt) = html[i + rel..].find('>')
                {
                    i += rel + gt + 1;
                }
                continue;
            }

            // Ensure `<head>` / `<body>` exist if `<html>` is open and body content starts directly
            let parent = stack.last().copied();
            let ns: Option<String> = attrs
                .iter()
                .find(|(k, _)| k == "xmlns")
                .map(|(_, v)| v.clone())
                .or_else(|| {
                    parent
                        .and_then(|p| tree.elements[p.0 as usize].namespace_uri.clone())
                        .or_else(|| Some(HTML_NS.to_string()))
                });
            let nid = tree.append_element(parent, &tag_name, ns.as_deref());
            for (k, v) in attrs {
                let attr_name = if is_html && ns.as_deref() == Some(HTML_NS) {
                    k.to_ascii_lowercase()
                } else {
                    k
                };
                tree.set_attribute(nid, None, &attr_name, &decode_entities(&v));
            }
            let void_tag = self_closing || (is_html && is_void_html_tag(&tag_name));
            if !void_tag {
                stack.push(nid);
            }
        } else {
            let next_lt = html[i..].find('<').map_or(html.len(), |p| i + p);
            let text = &html[i..next_lt];
            if text.chars().any(|c| !c.is_whitespace())
                && let Some(&parent) = stack.last()
            {
                tree.elements[parent.0 as usize].has_non_whitespace_text = true;
            }
            i = next_lt;
        }
    }

    tree
}

type ParsedOpenTag = (String, Vec<(String, String)>, bool, usize);

fn parse_open_tag(html: &str, start: usize) -> Option<ParsedOpenTag> {
    let bytes = html.as_bytes();
    let mut i = start + 1;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    let name_start = i;
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' && bytes[i] != b'/'
    {
        i += 1;
    }
    if i == name_start {
        return None;
    }
    let tag_name = html[name_start..i].to_string();
    let mut attrs = Vec::new();
    let mut self_closing = false;

    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] == b'>' {
            i += 1;
            break;
        }
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'>' {
            self_closing = true;
            i += 2;
            break;
        }
        if bytes[i] == b'/' {
            i += 1;
            continue;
        }
        let k_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'>'
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let key = html[k_start..i].to_string();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val = if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let q = bytes[i];
                i += 1;
                let v_start = i;
                while i < bytes.len() && bytes[i] != q {
                    i += 1;
                }
                let v = html[v_start..i].to_string();
                if i < bytes.len() && bytes[i] == q {
                    i += 1;
                }
                v
            } else {
                let v_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                    i += 1;
                }
                html[v_start..i].to_string()
            }
        } else {
            String::new()
        };
        if !key.is_empty() {
            attrs.push((key, val));
        }
    }

    Some((tag_name, attrs, self_closing, i))
}

#[derive(Clone, Debug)]
struct WinningDecl {
    specificity: Specificity,
    order: usize,
    value: String,
}

/// Evaluates stylesheets against `tree` and resolves winning declarations by `(Specificity, source_order)`.
pub struct EvaluatedStyles {
    pub rules_parsed: usize,
    winners: BTreeMap<(NodeId, String), WinningDecl>,
}

impl EvaluatedStyles {
    pub fn evaluate(tree: &MockDomTree, stylesheets: &[String]) -> Self {
        let mut winners: BTreeMap<(NodeId, String), WinningDecl> = BTreeMap::new();
        let mut rules_parsed = 0usize;
        let mut order = 0usize;

        for css in stylesheets {
            let sheet = parse_stylesheet_from_str(css, None);
            let mut ns_map = NamespaceMap::default();

            for rule in &sheet.rules {
                match rule {
                    Rule::AtRule(at) if at.name.eq_ignore_ascii_case("namespace") => {
                        rules_parsed += 1;
                        apply_namespace_at_rule(&at.prelude, &mut ns_map);
                    }
                    Rule::QualifiedRule(qr) => {
                        let Ok(sel_list) = parse_selector_from_component_values_with_namespaces(
                            &qr.prelude,
                            &ns_map,
                        ) else {
                            continue;
                        };
                        rules_parsed += 1;
                        let ctx = MatchContext {
                            default_namespace: ns_map.default_namespace.as_deref(),
                            ..MatchContext::new()
                        };

                        for el in &tree.elements {
                            let Some(spec) = sel_list.specificity_for_match(tree, el.id_num, &ctx)
                            else {
                                continue;
                            };
                            for decl in &qr.declarations {
                                order += 1;
                                let prop = if decl.name.starts_with("--") {
                                    decl.name.to_string()
                                } else {
                                    decl.name.to_ascii_lowercase()
                                };
                                let val = normalize_css_value(
                                    &prop,
                                    serialize_component_values(&decl.value).trim(),
                                );
                                let key = (el.id_num, prop);
                                let replace = match winners.get(&key) {
                                    None => true,
                                    Some(prev) => (spec, order) >= (prev.specificity, prev.order),
                                };
                                if replace {
                                    winners.insert(
                                        key,
                                        WinningDecl {
                                            specificity: spec,
                                            order,
                                            value: val,
                                        },
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        Self {
            rules_parsed,
            winners,
        }
    }

    pub fn get_property(&self, id: NodeId, prop: &str) -> &str {
        let key = if prop.starts_with("--") {
            prop.to_string()
        } else {
            prop.to_ascii_lowercase()
        };
        if let Some(w) = self.winners.get(&(id, key)) {
            return &w.value;
        }
        match prop.to_ascii_lowercase().as_str() {
            "visibility" => "visible",
            _ => "",
        }
    }

    /// Resolves camelCase `getComputedStyle(el).foo` property names.
    pub fn get_computed_camel(&self, id: NodeId, camel: &str) -> &str {
        match camel {
            "backgroundColor" => self.get_property(id, "background-color"),
            "color" => self.get_property(id, "color"),
            "width" => self.get_property(id, "width"),
            "height" => self.get_property(id, "height"),
            "fontSize" => self.get_property(id, "font-size"),
            "visibility" => self.get_property(id, "visibility"),
            "borderLeftColor" => self.get_property(id, "border-left-color"),
            "borderLeftStyle" => self.get_property(id, "border-left-style"),
            other => self.get_property(id, other),
        }
    }
}

fn apply_namespace_at_rule(prelude: &[ComponentValue<'_>], ns_map: &mut NamespaceMap) {
    let mut parts: Vec<(bool, &str)> = Vec::new();
    for cv in prelude {
        if let ComponentValue::PreservedToken(SpannedToken { kind, .. }) = cv {
            match kind {
                TokenKind::Ident(s) => parts.push((true, s.as_ref())),
                TokenKind::String(s) | TokenKind::Url(s) => parts.push((false, s.as_ref())),
                _ => {}
            }
        }
    }
    match parts.as_slice() {
        [(false, uri)] => ns_map.default_namespace = Some((*uri).to_string()),
        [(true, prefix), (false, uri)] => ns_map.insert_prefix(*prefix, *uri),
        _ => {}
    }
}

fn normalize_css_value(prop: &str, raw: &str) -> String {
    if prop.ends_with("color") {
        match raw.to_ascii_lowercase().as_str() {
            "lime" => return "rgb(0, 255, 0)".to_string(),
            "green" => return "rgb(0, 128, 0)".to_string(),
            "red" => return "rgb(255, 0, 0)".to_string(),
            "blue" => return "rgb(0, 0, 255)".to_string(),
            "white" => return "rgb(255, 255, 255)".to_string(),
            "black" => return "rgb(0, 0, 0)".to_string(),
            _ => {}
        }
    }
    raw.to_string()
}

pub fn matches_str(tree: &MockDomTree, nid: NodeId, selector: &str) -> bool {
    let parsed = parse_selector_list_with_namespaces(selector, &NamespaceMap::default())
        .unwrap_or_else(|e| panic!("failed to parse selector {selector:?}: {e}"));
    sel_matches(tree, nid, &parsed, &MatchContext::new())
}
