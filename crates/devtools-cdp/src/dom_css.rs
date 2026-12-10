//! CDP `DOM.*` & `CSS.*` Inspector over `DomCssDebugPort` (`ATP-11B-2`).
//!
//! Enforces password-value redaction on `<input type="password">`, incremental
//! `requestChildNodes` expansion, CSS selector querying, live attribute/inline-style
//! mutations triggering restyle, and exact `BoxModel` quads.

use browser_abi::dom::NodeId as DomNodeId;
use browser_abi::layout::{LayoutBox, LayoutRect};
use browser_abi::style::{ComputedStyle, RgbaColor};
use chromiumoxide_cdp::cdp::browser_protocol::css::{
    AddRuleParams, AddRuleReturns, ComputedStyleExtraFields, CssComputedStyleProperty, CssProperty,
    CssRule, CssStyle, GetComputedStyleForNodeParams, GetComputedStyleForNodeReturns,
    GetInlineStylesForNodeParams, GetInlineStylesForNodeReturns, GetMatchedStylesForNodeParams,
    GetMatchedStylesForNodeReturns, RuleMatch, SelectorList, SetStyleTextsParams,
    SetStyleTextsReturns, StyleSheetOrigin, Value as CssSelectorValue,
};
use chromiumoxide_cdp::cdp::browser_protocol::dom::{
    BackendNodeId, BoxModel, EventSetChildNodes, GetBoxModelParams, GetBoxModelReturns,
    GetDocumentParams, GetDocumentReturns, GetOuterHtmlParams, GetOuterHtmlReturns,
    Node as CdpDomNode, NodeId as CdpNodeId, Quad, QuerySelectorAllParams, QuerySelectorAllReturns,
    QuerySelectorParams, QuerySelectorReturns, RemoveNodeParams, RequestChildNodesParams,
    SetAttributeValueParams, StyleSheetId,
};
use dom_core::{DocumentTree, NodeKind};

use crate::ports::{CssMatchedRule, CssStyleDeclarationProperty, DomCssDebugPort};
use crate::protocol::{CdpEvent, CdpHandlerResult, CdpHostBackend, CdpRpcError, CdpSessionState};

const REDACTED_PASSWORD_VALUE: &str = "••••••••";

pub fn handle_dom_method(
    op: &str,
    params: serde_json::Value,
    session: &mut CdpSessionState,
    backend: &mut CdpHostBackend<'_>,
    events: &mut Vec<CdpEvent>,
) -> CdpHandlerResult {
    match op {
        "enable" => {
            session.subscriptions.enable("DOM");
            return Ok(serde_json::json!({}));
        }
        "disable" => {
            session.subscriptions.disable("DOM");
            return Ok(serde_json::json!({}));
        }
        _ => {}
    }

    let port = backend
        .dom_css
        .as_deref_mut()
        .ok_or_else(|| CdpRpcError::internal("DomCssDebugPort is not attached"))?;

    match op {
        "getDocument" => {
            let parsed: GetDocumentParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let depth = parsed.depth.unwrap_or(2);
            let root_id = port.document_tree().root_node_id();
            let root = build_cdp_node(port, root_id, None, depth, &mut session.known_dom_nodes);
            serde_json::to_value(GetDocumentReturns::new(root))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "requestChildNodes" => {
            let parsed: RequestChildNodesParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let depth = parsed.depth.unwrap_or(1);
            let parent_raw = *parsed.node_id.inner();
            let parent_dom = cdp_to_dom_node(parent_raw)?;
            let child_ids: Vec<DomNodeId> = port.document_tree().children(parent_dom).to_vec();
            let nodes: Vec<CdpDomNode> = child_ids
                .into_iter()
                .map(|cid| {
                    build_cdp_node(
                        port,
                        cid,
                        Some(parsed.node_id),
                        depth,
                        &mut session.known_dom_nodes,
                    )
                })
                .collect();
            let ev_payload = EventSetChildNodes {
                parent_id: parsed.node_id,
                nodes,
            };
            if let Ok(val) = serde_json::to_value(ev_payload) {
                events.push(CdpEvent::new(
                    "DOM.setChildNodes",
                    val,
                    Some(session.session_id.clone()),
                ));
            }
            Ok(serde_json::json!({}))
        }
        "querySelector" => {
            let parsed: QuerySelectorParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let root = cdp_to_dom_node(*parsed.node_id.inner())?;
            let matches = query_selector_all_tree(port.document_tree(), root, &parsed.selector);
            let first = matches
                .into_iter()
                .next()
                .map(|id| CdpNodeId::new(id.0 as i64))
                .unwrap_or_else(|| CdpNodeId::new(0));
            serde_json::to_value(QuerySelectorReturns::new(first))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "querySelectorAll" => {
            let parsed: QuerySelectorAllParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let root = cdp_to_dom_node(*parsed.node_id.inner())?;
            let matches = query_selector_all_tree(port.document_tree(), root, &parsed.selector);
            let node_ids: Vec<CdpNodeId> = matches
                .into_iter()
                .map(|id| CdpNodeId::new(id.0 as i64))
                .collect();
            serde_json::to_value(QuerySelectorAllReturns::new(node_ids))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "setAttributeValue" => {
            let parsed: SetAttributeValueParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = cdp_to_dom_node(*parsed.node_id.inner())?;
            port.set_attribute(dom_id, &parsed.name, &parsed.value)
                .map_err(CdpRpcError::from_port_error)?;
            let display_val = if port.is_sensitive_password_node(dom_id)
                && parsed.name.eq_ignore_ascii_case("value")
            {
                REDACTED_PASSWORD_VALUE.to_string()
            } else {
                parsed.value
            };
            events.push(CdpEvent::new(
                "DOM.attributeModified",
                serde_json::json!({
                    "nodeId": parsed.node_id,
                    "name": parsed.name,
                    "value": display_val,
                }),
                Some(session.session_id.clone()),
            ));
            Ok(serde_json::json!({}))
        }
        "removeNode" => {
            let parsed: RemoveNodeParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = cdp_to_dom_node(*parsed.node_id.inner())?;
            let parent_id = port
                .document_tree()
                .parent(dom_id)
                .map(|p| p.0 as i64)
                .unwrap_or(0);
            port.remove_node(dom_id)
                .map_err(CdpRpcError::from_port_error)?;
            events.push(CdpEvent::new(
                "DOM.childNodeRemoved",
                serde_json::json!({
                    "parentNodeId": parent_id,
                    "nodeId": parsed.node_id,
                }),
                Some(session.session_id.clone()),
            ));
            Ok(serde_json::json!({}))
        }
        "getOuterHTML" => {
            let parsed: GetOuterHtmlParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = parsed
                .node_id
                .map(|id| cdp_to_dom_node(*id.inner()))
                .transpose()?
                .unwrap_or_else(|| port.document_tree().root_node_id());
            let html = serialize_outer_html(port, dom_id);
            serde_json::to_value(GetOuterHtmlReturns::new(html))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "getBoxModel" => {
            let parsed: GetBoxModelParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = parsed
                .node_id
                .map(|id| cdp_to_dom_node(*id.inner()))
                .transpose()?
                .ok_or_else(|| CdpRpcError::invalid_params("nodeId is required for getBoxModel"))?;
            let lbox = port.layout_box(dom_id).ok_or_else(|| {
                CdpRpcError::internal(format!("no LayoutBox for node {dom_id:?}"))
            })?;
            let model = layout_box_to_cdp_box_model(&lbox);
            serde_json::to_value(GetBoxModelReturns::new(model))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "highlightNode" => {
            let node_raw = params.get("nodeId").and_then(|v| v.as_i64());
            let dom_id = node_raw.map(cdp_to_dom_node).transpose()?;
            let rect = dom_id
                .and_then(|id| port.layout_box(id))
                .map(|b| b.border_box);
            port.highlight_node(dom_id, rect, Some(RgbaColor::new(111, 168, 220, 168)));
            Ok(serde_json::json!({}))
        }
        "hideHighlight" => {
            port.highlight_node(None, None, None);
            Ok(serde_json::json!({}))
        }
        _ => Err(CdpRpcError::method_not_found(&format!("DOM.{op}"))),
    }
}

pub fn handle_css_method(
    op: &str,
    params: serde_json::Value,
    session: &mut CdpSessionState,
    backend: &mut CdpHostBackend<'_>,
    events: &mut Vec<CdpEvent>,
) -> CdpHandlerResult {
    match op {
        "enable" => {
            session.subscriptions.enable("CSS");
            return Ok(serde_json::json!({}));
        }
        "disable" => {
            session.subscriptions.disable("CSS");
            return Ok(serde_json::json!({}));
        }
        _ => {}
    }

    let port = backend
        .dom_css
        .as_deref_mut()
        .ok_or_else(|| CdpRpcError::internal("DomCssDebugPort is not attached"))?;

    match op {
        "getMatchedStylesForNode" => {
            let parsed: GetMatchedStylesForNodeParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = cdp_to_dom_node(*parsed.node_id.inner())?;
            let inline = port.inline_style(dom_id);
            let matched = port.matched_rules(dom_id);
            let returns = GetMatchedStylesForNodeReturns {
                inline_style: Some(to_cdp_css_style(
                    Some(format!("inline-{}", dom_id.0)),
                    &inline,
                )),
                matched_css_rules: Some(matched.iter().map(to_cdp_rule_match).collect()),
                ..Default::default()
            };
            serde_json::to_value(returns).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "getComputedStyleForNode" => {
            let parsed: GetComputedStyleForNodeParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = cdp_to_dom_node(*parsed.node_id.inner())?;
            let computed = port
                .computed_style(dom_id)
                .ok_or_else(|| CdpRpcError::internal(format!("no ComputedStyle for {dom_id:?}")))?;
            let props = computed_style_to_cdp_properties(&computed);
            serde_json::to_value(GetComputedStyleForNodeReturns::new(
                props,
                ComputedStyleExtraFields::new(false),
            ))
            .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "getInlineStylesForNode" => {
            let parsed: GetInlineStylesForNodeParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let dom_id = cdp_to_dom_node(*parsed.node_id.inner())?;
            let inline = port.inline_style(dom_id);
            let returns = GetInlineStylesForNodeReturns {
                inline_style: Some(to_cdp_css_style(
                    Some(format!("inline-{}", dom_id.0)),
                    &inline,
                )),
                ..Default::default()
            };
            serde_json::to_value(returns).map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "setStyleTexts" => {
            let parsed: SetStyleTextsParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let mut updated_styles = Vec::with_capacity(parsed.edits.len());
            for edit in &parsed.edits {
                let sid: &str = edit.style_sheet_id.as_ref();
                let node_num = sid
                    .strip_prefix("inline-")
                    .and_then(|s| s.parse::<u64>().ok())
                    .or_else(|| {
                        parsed
                            .node_for_property_syntax_validation
                            .map(|id| *id.inner() as u64)
                    })
                    .ok_or_else(|| {
                        CdpRpcError::invalid_params(format!(
                            "cannot map styleSheetId '{sid}' to DOM NodeId (expected 'inline-<id>')"
                        ))
                    })?;
                let dom_id = DomNodeId(node_num);
                let decls = parse_style_declarations(&edit.text);
                if decls.is_empty() && !edit.text.trim().is_empty() {
                    return Err(CdpRpcError::invalid_params(format!(
                        "invalid CSS declaration text '{}'",
                        edit.text
                    )));
                }
                let mut latest = Vec::new();
                for (name, val) in decls {
                    latest = port
                        .set_inline_style(dom_id, &name, &val)
                        .map_err(CdpRpcError::from_port_error)?;
                }
                if latest.is_empty() {
                    latest = port.inline_style(dom_id);
                }
                updated_styles.push(to_cdp_css_style(Some(sid.to_string()), &latest));
                events.push(CdpEvent::new(
                    "CSS.styleSheetChanged",
                    serde_json::json!({ "styleSheetId": sid }),
                    Some(session.session_id.clone()),
                ));
            }
            serde_json::to_value(SetStyleTextsReturns::new(updated_styles))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        "addRule" => {
            let parsed: AddRuleParams = serde_json::from_value(params)
                .map_err(|e| CdpRpcError::invalid_params(e.to_string()))?;
            let sid: &str = parsed.style_sheet_id.as_ref();
            let added = port
                .add_stylesheet_rule(sid, &parsed.rule_text)
                .map_err(CdpRpcError::from_port_error)?;
            let cdp_rule = to_cdp_rule(&added);
            events.push(CdpEvent::new(
                "CSS.styleSheetChanged",
                serde_json::json!({ "styleSheetId": sid }),
                Some(session.session_id.clone()),
            ));
            serde_json::to_value(AddRuleReturns::new(cdp_rule))
                .map_err(|e| CdpRpcError::internal(e.to_string()))
        }
        _ => Err(CdpRpcError::method_not_found(&format!("CSS.{op}"))),
    }
}

/// Clean-room cubic-Bézier timing function sampler (`cubic-bezier(p1x, p1y, p2x, p2y)`)
/// for CSS transition/animation curve previews (avoids external yanked crate pins).
pub fn eval_css_cubic_bezier(p1x: f64, p1y: f64, p2x: f64, p2y: f64, x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }

    let sample_curve = |t: f64, p1: f64, p2: f64| -> f64 {
        let inv = 1.0 - t;
        3.0 * inv * inv * t * p1 + 3.0 * inv * t * t * p2 + t * t * t
    };
    let sample_deriv = |t: f64, p1: f64, p2: f64| -> f64 {
        let inv = 1.0 - t;
        3.0 * inv * inv * p1 + 6.0 * inv * t * (p2 - p1) + 3.0 * t * t * (1.0 - p2)
    };

    let mut t = x;
    for _ in 0..8 {
        let err = sample_curve(t, p1x, p2x) - x;
        if err.abs() < 1e-7 {
            return sample_curve(t, p1y, p2y);
        }
        let d = sample_deriv(t, p1x, p2x);
        if d.abs() < 1e-7 {
            break;
        }
        t = (t - err / d).clamp(0.0, 1.0);
    }

    let mut lo = 0.0;
    let mut hi = 1.0;
    t = x;
    for _ in 0..24 {
        let val = sample_curve(t, p1x, p2x);
        if (val - x).abs() < 1e-7 {
            break;
        }
        if val < x {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    sample_curve(t, p1y, p2y)
}

fn cdp_to_dom_node(raw: i64) -> Result<DomNodeId, CdpRpcError> {
    if raw <= 0 {
        return Err(CdpRpcError::invalid_params(format!(
            "invalid DOM nodeId {raw}"
        )));
    }
    Ok(DomNodeId(raw as u64))
}

fn build_cdp_node(
    port: &dyn DomCssDebugPort,
    id: DomNodeId,
    parent_id: Option<CdpNodeId>,
    depth: i64,
    known: &mut std::collections::BTreeSet<i64>,
) -> CdpDomNode {
    let tree = port.document_tree();
    let cdp_id = CdpNodeId::new(id.0 as i64);
    known.insert(id.0 as i64);

    let children_ids = tree.children(id);
    let sensitive_pw = port.is_sensitive_password_node(id);

    let mut builder = CdpDomNode::builder()
        .node_id(cdp_id)
        .backend_node_id(BackendNodeId::new(id.0 as i64));

    if let Some(pid) = parent_id {
        builder = builder.parent_id(pid);
    }

    match tree.node(id).map(|n| &n.kind) {
        Some(NodeKind::Document) => {
            builder = builder
                .node_type(9)
                .node_name("#document")
                .local_name("")
                .node_value("")
                .child_node_count(children_ids.len() as i64);
        }
        Some(NodeKind::Doctype {
            name,
            public_id,
            system_id,
        }) => {
            builder = builder
                .node_type(10)
                .node_name(name.clone())
                .local_name("")
                .node_value("")
                .public_id(public_id.clone())
                .system_id(system_id.clone());
        }
        Some(NodeKind::Element(data)) => {
            let mut attrs_flat = Vec::with_capacity(data.attrs.len() * 2);
            for attr in &data.attrs {
                attrs_flat.push(attr.local_name.clone());
                if sensitive_pw && attr.local_name.eq_ignore_ascii_case("value") {
                    attrs_flat.push(REDACTED_PASSWORD_VALUE.to_string());
                } else {
                    attrs_flat.push(attr.value.clone());
                }
            }
            builder = builder
                .node_type(1)
                .node_name(data.tag_name.to_ascii_uppercase())
                .local_name(data.tag_name.clone())
                .node_value("")
                .attributes(attrs_flat)
                .child_node_count(children_ids.len() as i64);
        }
        Some(NodeKind::Text(text)) => {
            builder = builder
                .node_type(3)
                .node_name("#text")
                .local_name("")
                .node_value(text.clone());
        }
        Some(NodeKind::Comment(text)) => {
            builder = builder
                .node_type(8)
                .node_name("#comment")
                .local_name("")
                .node_value(text.clone());
        }
        None => {
            builder = builder
                .node_type(1)
                .node_name("UNKNOWN")
                .local_name("unknown")
                .node_value("");
        }
    }

    let mut node = builder
        .build()
        .expect("all required CdpDomNode fields populated");
    if depth != 0 && !children_ids.is_empty() {
        let next_depth = if depth < 0 { -1 } else { depth - 1 };
        let children: Vec<CdpDomNode> = children_ids
            .iter()
            .map(|&cid| build_cdp_node(port, cid, Some(cdp_id), next_depth, known))
            .collect();
        node.children = Some(children);
    }

    node
}

fn serialize_outer_html(port: &dyn DomCssDebugPort, id: DomNodeId) -> String {
    let tree = port.document_tree();
    let Some(node) = tree.node(id) else {
        return String::new();
    };
    match &node.kind {
        NodeKind::Document => tree
            .children(id)
            .iter()
            .map(|&c| serialize_outer_html(port, c))
            .collect(),
        NodeKind::Doctype { name, .. } => format!("<!DOCTYPE {name}>"),
        NodeKind::Text(t) => t.clone(),
        NodeKind::Comment(c) => format!("<!--{c}-->"),
        NodeKind::Element(data) => {
            let sensitive_pw = port.is_sensitive_password_node(id);
            let mut out = format!("<{}", data.tag_name);
            for attr in &data.attrs {
                let val = if sensitive_pw && attr.local_name.eq_ignore_ascii_case("value") {
                    REDACTED_PASSWORD_VALUE
                } else {
                    attr.value.as_str()
                };
                out.push(' ');
                out.push_str(&attr.local_name);
                out.push_str("=\"");
                out.push_str(&val.replace('"', "&quot;"));
                out.push('"');
            }
            out.push('>');
            if !is_void_html_element(&data.tag_name) {
                for &cid in tree.children(id) {
                    out.push_str(&serialize_outer_html(port, cid));
                }
                out.push_str(&format!("</{}>", data.tag_name));
            }
            out
        }
    }
}

fn is_void_html_element(tag: &str) -> bool {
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
            | "source"
            | "track"
            | "wbr"
    )
}

pub fn layout_box_to_cdp_box_model(lbox: &LayoutBox) -> BoxModel {
    let border_rect = lbox.border_box;
    let padding_rect = LayoutRect::new(
        border_rect.origin.x + lbox.border.left,
        border_rect.origin.y + lbox.border.top,
        (border_rect.size.width - lbox.border.left - lbox.border.right).max(0.0),
        (border_rect.size.height - lbox.border.top - lbox.border.bottom).max(0.0),
    );
    let content_rect = LayoutRect::new(
        padding_rect.origin.x + lbox.padding.left,
        padding_rect.origin.y + lbox.padding.top,
        (padding_rect.size.width - lbox.padding.left - lbox.padding.right).max(0.0),
        (padding_rect.size.height - lbox.padding.top - lbox.padding.bottom).max(0.0),
    );
    let margin_rect = LayoutRect::new(
        border_rect.origin.x - lbox.margin.left,
        border_rect.origin.y - lbox.margin.top,
        border_rect.size.width + lbox.margin.left + lbox.margin.right,
        border_rect.size.height + lbox.margin.top + lbox.margin.bottom,
    );

    BoxModel::builder()
        .content(rect_to_quad(content_rect))
        .padding(rect_to_quad(padding_rect))
        .border(rect_to_quad(border_rect))
        .margin(rect_to_quad(margin_rect))
        .width(border_rect.size.width.round() as i64)
        .height(border_rect.size.height.round() as i64)
        .build()
        .expect("all required BoxModel fields populated")
}

fn rect_to_quad(rect: LayoutRect) -> Quad {
    let x1 = rect.origin.x as f64;
    let y1 = rect.origin.y as f64;
    let x2 = (rect.origin.x + rect.size.width) as f64;
    let y2 = (rect.origin.y + rect.size.height) as f64;
    Quad::new(vec![x1, y1, x2, y1, x2, y2, x1, y2])
}

fn to_cdp_css_style(sheet_id: Option<String>, props: &[CssStyleDeclarationProperty]) -> CssStyle {
    let css_props: Vec<CssProperty> = props
        .iter()
        .map(|p| {
            let mut prop = CssProperty::new(p.name.clone(), p.value.clone());
            prop.important = if p.important { Some(true) } else { None };
            prop.disabled = if p.disabled { Some(true) } else { None };
            prop
        })
        .collect();
    let css_text = props
        .iter()
        .map(|p| {
            if p.important {
                format!("{}: {} !important;", p.name, p.value)
            } else {
                format!("{}: {};", p.name, p.value)
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    let mut style = CssStyle::new(css_props, Vec::new());
    style.style_sheet_id = sheet_id.map(StyleSheetId::from);
    style.css_text = Some(css_text);
    style
}

fn to_cdp_rule(rule: &CssMatchedRule) -> CssRule {
    let origin = match rule.origin.as_str() {
        "user-agent" | "UserAgent" => StyleSheetOrigin::UserAgent,
        "inspector" | "Inspector" => StyleSheetOrigin::Inspector,
        "injected" | "Injected" => StyleSheetOrigin::Injected,
        _ => StyleSheetOrigin::Regular,
    };
    let selector_list = SelectorList::new(
        vec![CssSelectorValue::new(rule.selector_text.clone())],
        rule.selector_text.clone(),
    );
    let style = to_cdp_css_style(Some(rule.style_sheet_id.clone()), &rule.properties);
    let mut cdp_rule = CssRule::new(selector_list, origin, style);
    cdp_rule.style_sheet_id = Some(StyleSheetId::from(rule.style_sheet_id.clone()));
    cdp_rule
}

fn to_cdp_rule_match(rule: &CssMatchedRule) -> RuleMatch {
    RuleMatch::new(to_cdp_rule(rule), vec![0])
}

fn computed_style_to_cdp_properties(style: &ComputedStyle) -> Vec<CssComputedStyleProperty> {
    let mut props = vec![
        CssComputedStyleProperty::new(
            "display",
            format!("{:?}", style.display).to_ascii_lowercase(),
        ),
        CssComputedStyleProperty::new(
            "position",
            format!("{:?}", style.position).to_ascii_lowercase(),
        ),
        CssComputedStyleProperty::new("color", rgba_to_css(style.color)),
        CssComputedStyleProperty::new("background-color", rgba_to_css(style.background_color)),
        CssComputedStyleProperty::new("opacity", format!("{}", style.opacity)),
        CssComputedStyleProperty::new("font-size", format!("{}px", style.font_size_px)),
        CssComputedStyleProperty::new("line-height", format!("{}px", style.line_height_px)),
        CssComputedStyleProperty::new("padding-top", format!("{}px", style.padding.top)),
        CssComputedStyleProperty::new("padding-right", format!("{}px", style.padding.right)),
        CssComputedStyleProperty::new("padding-bottom", format!("{}px", style.padding.bottom)),
        CssComputedStyleProperty::new("padding-left", format!("{}px", style.padding.left)),
        CssComputedStyleProperty::new("border-top-width", format!("{}px", style.border_width.top)),
        CssComputedStyleProperty::new(
            "border-right-width",
            format!("{}px", style.border_width.right),
        ),
        CssComputedStyleProperty::new(
            "border-bottom-width",
            format!("{}px", style.border_width.bottom),
        ),
        CssComputedStyleProperty::new(
            "border-left-width",
            format!("{}px", style.border_width.left),
        ),
    ];
    for (k, v) in &style.custom_properties {
        props.push(CssComputedStyleProperty::new(k.clone(), v.clone()));
    }
    props
}

fn rgba_to_css(c: RgbaColor) -> String {
    if c.a == 255 {
        format!("rgb({}, {}, {})", c.r, c.g, c.b)
    } else {
        format!("rgba({}, {}, {}, {:.3})", c.r, c.g, c.b, c.a as f32 / 255.0)
    }
}

fn parse_style_declarations(text: &str) -> Vec<(String, String)> {
    text.split(';')
        .filter_map(|decl| {
            let trimmed = decl.trim();
            if trimmed.is_empty() {
                return None;
            }
            let (name, val) = trimmed.split_once(':')?;
            let n = name.trim().to_ascii_lowercase();
            let v = val.trim().to_string();
            if n.is_empty() { None } else { Some((n, v)) }
        })
        .collect()
}

fn query_selector_all_tree(
    tree: &DocumentTree,
    root: DomNodeId,
    selector_list: &str,
) -> Vec<DomNodeId> {
    let mut all_nodes = Vec::new();
    collect_elements_preorder(tree, root, root, &mut all_nodes);

    let selectors: Vec<&str> = selector_list
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if selectors.is_empty() {
        return Vec::new();
    }

    all_nodes
        .into_iter()
        .filter(|&node_id| {
            selectors
                .iter()
                .any(|sel| matches_complex_selector(tree, node_id, sel))
        })
        .collect()
}

fn collect_elements_preorder(
    tree: &DocumentTree,
    root: DomNodeId,
    cur: DomNodeId,
    out: &mut Vec<DomNodeId>,
) {
    if cur != root && tree.node(cur).is_some_and(|n| n.is_element()) {
        out.push(cur);
    }
    for &cid in tree.children(cur) {
        collect_elements_preorder(tree, root, cid, out);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Combinator {
    Descendant,
    Child,
}

fn matches_complex_selector(tree: &DocumentTree, node: DomNodeId, selector: &str) -> bool {
    let mut tokens: Vec<(Option<Combinator>, &str)> = Vec::new();
    let normalized = selector.replace('>', " > ");
    let parts: Vec<&str> = normalized.split_whitespace().collect();
    if parts.is_empty() {
        return false;
    }

    let mut pending_comb = None;
    for part in parts {
        if part == ">" {
            pending_comb = Some(Combinator::Child);
        } else {
            tokens.push((pending_comb.or(Some(Combinator::Descendant)), part));
            pending_comb = None;
        }
    }
    if tokens.is_empty() {
        return false;
    }

    let last = tokens.len() - 1;
    if !matches_compound_selector(tree, node, tokens[last].1) {
        return false;
    }

    let mut cur = node;
    for idx in (0..last).rev() {
        let comb = tokens[idx + 1].0.unwrap_or(Combinator::Descendant);
        let pat = tokens[idx].1;
        match comb {
            Combinator::Child => {
                let Some(parent) = tree.parent(cur) else {
                    return false;
                };
                if !matches_compound_selector(tree, parent, pat) {
                    return false;
                }
                cur = parent;
            }
            Combinator::Descendant => {
                let mut anc = tree.parent(cur);
                let mut found = None;
                while let Some(a) = anc {
                    if matches_compound_selector(tree, a, pat) {
                        found = Some(a);
                        break;
                    }
                    anc = tree.parent(a);
                }
                let Some(matched_anc) = found else {
                    return false;
                };
                cur = matched_anc;
            }
        }
    }
    true
}

fn matches_compound_selector(tree: &DocumentTree, node: DomNodeId, compound: &str) -> bool {
    let Some(dom_node) = tree.node(node) else {
        return false;
    };
    let Some(el) = dom_node.as_element_data() else {
        return false;
    };

    let mut rest = compound.trim();
    if rest.is_empty() {
        return false;
    }
    if rest == "*" {
        return true;
    }

    // Extract optional leading tag name before '.', '#', '['.
    let first_sep = rest.find(['.', '#', '[']).unwrap_or(rest.len());
    if first_sep > 0 {
        let tag = &rest[..first_sep];
        if tag != "*" && !el.tag_name.eq_ignore_ascii_case(tag) {
            return false;
        }
        rest = &rest[first_sep..];
    }

    while !rest.is_empty() {
        if let Some(after_hash) = rest.strip_prefix('#') {
            let end = after_hash.find(['.', '#', '[']).unwrap_or(after_hash.len());
            let id = &after_hash[..end];
            if el.id() != Some(id) {
                return false;
            }
            rest = &after_hash[end..];
        } else if let Some(after_dot) = rest.strip_prefix('.') {
            let end = after_dot.find(['.', '#', '[']).unwrap_or(after_dot.len());
            let cls = &after_dot[..end];
            if !el.classes().iter().any(|c| c == cls) {
                return false;
            }
            rest = &after_dot[end..];
        } else if let Some(after_open) = rest.strip_prefix('[') {
            let Some(close_idx) = after_open.find(']') else {
                return false;
            };
            let inner = &after_open[..close_idx];
            if let Some((attr_name, attr_val)) = inner.split_once('=') {
                let expected = attr_val.trim().trim_matches('"').trim_matches('\'');
                if el.attr(attr_name.trim()) != Some(expected) {
                    return false;
                }
            } else if el.attr(inner.trim()).is_none() {
                return false;
            }
            rest = &after_open[close_idx + 1..];
        } else {
            return false;
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use browser_abi::dom::DomMutationSink;
    use browser_abi::ipc::CallerContext;
    use browser_abi::layout::{BoxEdges, FormattingContextKind, LayoutPoint, LayoutSize};
    use dom_core::{DocumentStyleHost, parse_html_document};
    use std::collections::BTreeMap;

    use crate::ports::{NodeHighlightOverlay, PortError};

    struct TestDomCssPort {
        tree: DocumentTree,
        style_host: DocumentStyleHost,
        boxes: BTreeMap<DomNodeId, LayoutBox>,
        inline_styles: BTreeMap<DomNodeId, Vec<CssStyleDeclarationProperty>>,
        extra_rules: Vec<CssMatchedRule>,
        highlight: Option<NodeHighlightOverlay>,
    }

    impl TestDomCssPort {
        fn from_html(html: &str) -> Self {
            let mut tree = parse_html_document(html);
            let mut style_host = DocumentStyleHost::new();
            style_host.resolve_styles(&mut tree, &[]);
            Self {
                tree,
                style_host,
                boxes: BTreeMap::new(),
                inline_styles: BTreeMap::new(),
                extra_rules: Vec::new(),
                highlight: None,
            }
        }
    }

    impl DomCssDebugPort for TestDomCssPort {
        fn document_tree(&self) -> &DocumentTree {
            &self.tree
        }

        fn document_tree_mut(&mut self) -> &mut DocumentTree {
            &mut self.tree
        }

        fn style_host(&self) -> &DocumentStyleHost {
            &self.style_host
        }

        fn style_host_mut(&mut self) -> &mut DocumentStyleHost {
            &mut self.style_host
        }

        fn layout_box(&self, node: DomNodeId) -> Option<LayoutBox> {
            self.boxes.get(&node).cloned()
        }

        fn root_layout_box(&self) -> Option<&LayoutBox> {
            self.boxes.values().next()
        }

        fn matched_rules(&self, _node: DomNodeId) -> Vec<CssMatchedRule> {
            self.extra_rules.clone()
        }

        fn computed_style(&self, node: DomNodeId) -> Option<ComputedStyle> {
            self.style_host.resolved_style(node).map(|r| r.base.clone())
        }

        fn inline_style(&self, node: DomNodeId) -> Vec<CssStyleDeclarationProperty> {
            self.inline_styles.get(&node).cloned().unwrap_or_default()
        }

        fn set_inline_style(
            &mut self,
            node: DomNodeId,
            name: &str,
            value: &str,
        ) -> Result<Vec<CssStyleDeclarationProperty>, PortError> {
            let (out, style_attr) = {
                let entry = self.inline_styles.entry(node).or_default();
                if let Some(existing) = entry.iter_mut().find(|p| p.name == name) {
                    existing.value = value.to_string();
                } else {
                    entry.push(CssStyleDeclarationProperty {
                        name: name.to_string(),
                        value: value.to_string(),
                        important: false,
                        disabled: false,
                    });
                }
                let style_attr = entry
                    .iter()
                    .map(|p| format!("{}: {};", p.name, p.value))
                    .collect::<Vec<_>>()
                    .join(" ");
                (entry.clone(), style_attr)
            };
            self.set_attribute(node, "style", &style_attr)?;
            Ok(out)
        }

        fn add_stylesheet_rule(
            &mut self,
            style_sheet_id: &str,
            rule_text: &str,
        ) -> Result<CssMatchedRule, PortError> {
            let (sel, body) = rule_text
                .split_once('{')
                .ok_or_else(|| PortError::InvalidArgument("missing '{' in CSS rule".into()))?;
            let decl_text = body.trim_end_matches('}').trim();
            let props = parse_style_declarations(decl_text)
                .into_iter()
                .map(|(name, value)| CssStyleDeclarationProperty {
                    name,
                    value,
                    important: false,
                    disabled: false,
                })
                .collect();
            let rule = CssMatchedRule {
                style_sheet_id: style_sheet_id.to_string(),
                selector_text: sel.trim().to_string(),
                origin: "regular".to_string(),
                specificity: [0, 1, 0],
                properties: props,
            };
            self.extra_rules.push(rule.clone());
            Ok(rule)
        }

        fn set_attribute(
            &mut self,
            node: DomNodeId,
            name: &str,
            value: &str,
        ) -> Result<(), PortError> {
            if self.tree.node(node).is_none() {
                return Err(PortError::NotFound(format!("DOM node {node:?} not found")));
            }
            self.tree.set_attribute(node, name, None, Some(value));
            self.style_host.resolve_styles(&mut self.tree, &[]);
            Ok(())
        }

        fn remove_node(&mut self, node: DomNodeId) -> Result<(), PortError> {
            let parent = self
                .tree
                .parent(node)
                .ok_or_else(|| PortError::NotFound("root cannot be removed".into()))?;
            self.tree
                .remove_child(parent, node)
                .map_err(|e| PortError::NotFound(e.to_string()))?;
            let _ = self.tree.flush_mutations();
            self.style_host.resolve_styles(&mut self.tree, &[]);
            Ok(())
        }

        fn highlight_node(
            &mut self,
            node: Option<DomNodeId>,
            rect: Option<LayoutRect>,
            color: Option<RgbaColor>,
        ) {
            self.highlight = rect.map(|r| NodeHighlightOverlay {
                node,
                rect: r,
                content_color: color.unwrap_or(RgbaColor::new(111, 168, 220, 168)),
                padding_color: RgbaColor::new(147, 196, 125, 168),
                border_color: RgbaColor::new(255, 229, 153, 168),
                margin_color: RgbaColor::new(246, 178, 107, 168),
            });
        }

        fn current_highlight(&self) -> Option<NodeHighlightOverlay> {
            self.highlight.clone()
        }
    }

    #[test]
    fn dom_redacts_password_computes_box_model_and_applies_css_override() {
        let html = r#"<!DOCTYPE html><html><head><style>.card { color: #112233; }</style></head><body><div id="box" class="card">Hi</div><input id="pw" type="password" value="hunter2"></body></html>"#;
        let mut port = TestDomCssPort::from_html(html);
        let root_id = port.document_tree().root_node_id();
        let box_id = query_selector_all_tree(port.document_tree(), root_id, "#box")[0];
        port.boxes.insert(
            box_id,
            LayoutBox {
                node: box_id,
                fc_kind: FormattingContextKind::Block,
                border_box: LayoutRect::new(20.0, 30.0, 200.0, 100.0),
                padding: BoxEdges {
                    top: 5.0,
                    right: 10.0,
                    bottom: 5.0,
                    left: 10.0,
                },
                border: BoxEdges {
                    top: 2.0,
                    right: 2.0,
                    bottom: 2.0,
                    left: 2.0,
                },
                margin: BoxEdges {
                    top: 8.0,
                    right: 8.0,
                    bottom: 8.0,
                    left: 8.0,
                },
                content_size: LayoutSize {
                    width: 176.0,
                    height: 86.0,
                },
                baseline: None,
                children: Vec::new(),
            },
        );

        let mut session = CdpSessionState::new(
            "s-1".into(),
            "t-1".into(),
            "https://example.org".into(),
            "Test".into(),
        );
        let mut backend = CdpHostBackend::minimal(CallerContext {
            engine_instance: [0; 16],
            webview: "w".into(),
            pipeline: "p".into(),
            navigation_epoch: [0; 16],
            origin: "https://example.org".into(),
            private_browsing: false,
        });
        backend.dom_css = Some(&mut port);
        let mut events = Vec::new();

        // Password redaction in getOuterHTML.
        let html_val = handle_dom_method(
            "getOuterHTML",
            serde_json::json!({ "nodeId": root_id.0 }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        let outer = html_val["outerHTML"].as_str().unwrap();
        assert!(!outer.contains("hunter2"));
        assert!(outer.contains(REDACTED_PASSWORD_VALUE));

        // BoxModel quads.
        let box_val = handle_dom_method(
            "getBoxModel",
            serde_json::json!({ "nodeId": box_id.0 }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        let model: BoxModel = serde_json::from_value(box_val["model"].clone()).unwrap();
        assert_eq!(model.width, 200);
        assert_eq!(model.height, 100);
        // Content origin = (20 + 2 + 10, 30 + 2 + 5) = (32, 37)
        assert_eq!(model.content.inner()[0], 32.0);
        assert_eq!(model.content.inner()[1], 37.0);
        // Margin origin = (20 - 8, 30 - 8) = (12, 22)
        assert_eq!(model.margin.inner()[0], 12.0);
        assert_eq!(model.margin.inner()[1], 22.0);

        // CSS.setStyleTexts updates inline style and emits CSS.styleSheetChanged.
        let _ = handle_css_method(
            "setStyleTexts",
            serde_json::json!({
                "edits": [{
                    "styleSheetId": format!("inline-{}", box_id.0),
                    "range": { "startLine": 0, "startColumn": 0, "endLine": 0, "endColumn": 0 },
                    "text": "color: #ff0000; opacity: 0.5;"
                }]
            }),
            &mut session,
            &mut backend,
            &mut events,
        )
        .unwrap();
        assert!(events.iter().any(|e| e.method == "CSS.styleSheetChanged"));
        assert_eq!(
            backend
                .dom_css
                .as_ref()
                .unwrap()
                .document_tree()
                .node(box_id)
                .unwrap()
                .as_element_data()
                .unwrap()
                .attr("style"),
            Some("color: #ff0000; opacity: 0.5;")
        );

        // Clean-room cubic-bezier sanity check.
        let mid = eval_css_cubic_bezier(0.25, 0.1, 0.25, 1.0, 0.5);
        assert!(mid > 0.7 && mid < 0.9);
        let _ = LayoutPoint::default();
    }
}
