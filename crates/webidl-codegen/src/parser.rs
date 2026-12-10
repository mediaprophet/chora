use std::collections::BTreeSet;

use weedle::argument::{Argument, ArgumentList};
use weedle::attribute::{ExtendedAttribute, ExtendedAttributeList, IdentifierOrString};
use weedle::interface::{InterfaceMember, StringifierOrInheritOrStatic, StringifierOrStatic};
use weedle::literal::{ConstValue, DefaultValue, FloatLit, IntegerLit};
use weedle::{Definition, Definitions, Parse};

use crate::error::CodegenError;
use crate::ir::{
    IdlArgIr, IdlAttributeIr, IdlCallbackIr, IdlConstIr, IdlConstructorIr, IdlDictionaryFieldIr,
    IdlDictionaryIr, IdlEnumIr, IdlExtendedAttrs, IdlFileIr, IdlInterfaceIr, IdlNamespaceIr,
    IdlOperationIr, IdlTypedefIr,
};
use crate::type_map::{map_const_type, map_return_type, map_type};

const EXPOSED_WILDCARD_SENTINEL: &str = "WebidlExposedWildcard";

/// Parse a WebIDL source string into a normalized [`IdlFileIr`].
///
/// Handles standard W3C WebIDL 2 constructs including `[Exposed=*]`,
/// partial interfaces, partial dictionaries, mixins, `includes`, callbacks,
/// enums, and trailing line comments without panicking.
pub fn parse_webidl(source: &str) -> Result<IdlFileIr, CodegenError> {
    let preprocessed = preprocess_webidl(source);
    let (remaining, definitions) =
        Definitions::parse(&preprocessed).map_err(|err| CodegenError::ParseError {
            message: err.to_string(),
        })?;

    let leftover = remaining.trim();
    if !leftover.is_empty() {
        return Err(CodegenError::TrailingInput {
            remaining: leftover.to_string(),
        });
    }

    build_file_ir(&definitions)
}

/// Extract concatenated `<pre class=idl>...</pre>` blocks from a Bikeshed (`.bs`) specification.
pub fn extract_webidl_from_bikeshed(bikeshed: &str) -> String {
    let mut out = String::new();
    let mut rest = bikeshed;
    while let Some(start_idx) = rest.find("<pre") {
        let after_open = &rest[start_idx..];
        let Some(tag_end) = after_open.find('>') else {
            break;
        };
        let header = &after_open[..tag_end];
        let is_idl = header.contains("class=idl")
            || header.contains("class=\"idl\"")
            || header.contains("class='idl'");
        let body_start = &after_open[tag_end + 1..];
        let Some(close_idx) = body_start.find("</pre>") else {
            break;
        };
        if is_idl {
            let block = &body_start[..close_idx];
            let unescaped = block
                .replace("&lt;", "<")
                .replace("&gt;", ">")
                .replace("&amp;", "&");
            out.push_str(&unescaped);
            out.push('\n');
        }
        rest = &body_start[close_idx + "</pre>".len()..];
    }
    out
}

fn preprocess_webidl(source: &str) -> String {
    let mut out = String::with_capacity(source.len() + 1);
    let chars: Vec<char> = source.chars().collect();
    let mut i = 0;
    let mut in_string = false;
    let mut in_line_comment = false;
    let mut in_block_comment = false;

    while i < chars.len() {
        let ch = chars[i];
        if in_line_comment {
            out.push(ch);
            if ch == '\n' {
                in_line_comment = false;
            }
            i += 1;
            continue;
        }
        if in_block_comment {
            out.push(ch);
            if ch == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                out.push('/');
                i += 2;
                in_block_comment = false;
                continue;
            }
            i += 1;
            continue;
        }
        if in_string {
            out.push(ch);
            if ch == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }

        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            out.push('/');
            out.push('/');
            i += 2;
            in_line_comment = true;
            continue;
        }
        if ch == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            out.push('/');
            out.push('*');
            i += 2;
            in_block_comment = true;
            continue;
        }
        if ch == '"' {
            out.push(ch);
            in_string = true;
            i += 1;
            continue;
        }

        // Rewrite `Exposed=*` (with optional whitespace) to a valid weedle2 identifier sentinel.
        if ch == 'E' && starts_with_chars(&chars[i..], "Exposed") {
            let prev_is_ident = i > 0 && is_ident_char(chars[i - 1]);
            if !prev_is_ident {
                let mut j = i + "Exposed".len();
                while j < chars.len() && chars[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < chars.len() && chars[j] == '=' {
                    let mut k = j + 1;
                    while k < chars.len() && chars[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    if k < chars.len() && chars[k] == '*' {
                        out.push_str("Exposed=");
                        out.push_str(EXPOSED_WILDCARD_SENTINEL);
                        i = k + 1;
                        continue;
                    }
                }
            }
        }

        out.push(ch);
        i += 1;
    }

    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn starts_with_chars(slice: &[char], needle: &str) -> bool {
    let mut it = slice.iter();
    for expected in needle.chars() {
        if it.next().copied() != Some(expected) {
            return false;
        }
    }
    true
}

fn is_ident_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'
}

fn build_file_ir(definitions: &[Definition<'_>]) -> Result<IdlFileIr, CodegenError> {
    let mut ir = IdlFileIr::default();
    let mut seen_interfaces = BTreeSet::new();
    let mut seen_dictionaries = BTreeSet::new();
    let mut seen_enums = BTreeSet::new();

    for def in definitions {
        match def {
            Definition::Interface(iface) => {
                let name = iface.identifier.0.to_string();
                if !seen_interfaces.insert(name.clone()) {
                    return Err(CodegenError::DuplicateInterface(name));
                }
                let mut built = build_interface(
                    name,
                    iface
                        .inheritance
                        .as_ref()
                        .map(|i| i.identifier.0.to_string()),
                    false,
                    false,
                    iface.attributes.as_ref(),
                    &iface.members.body,
                )?;
                built.is_callback = false;
                ir.interfaces.push(built);
            }
            Definition::CallbackInterface(iface) => {
                let name = iface.identifier.0.to_string();
                if !seen_interfaces.insert(name.clone()) {
                    return Err(CodegenError::DuplicateInterface(name));
                }
                let built = build_interface(
                    name,
                    iface
                        .inheritance
                        .as_ref()
                        .map(|i| i.identifier.0.to_string()),
                    true,
                    false,
                    iface.attributes.as_ref(),
                    &iface.members.body,
                )?;
                ir.interfaces.push(built);
            }
            Definition::PartialInterface(iface) => {
                let built = build_interface(
                    iface.identifier.0.to_string(),
                    None,
                    false,
                    false,
                    iface.attributes.as_ref(),
                    &iface.members.body,
                )?;
                ir.partial_interfaces.push(built);
            }
            Definition::InterfaceMixin(mixin) => {
                let mut built = IdlInterfaceIr::empty(mixin.identifier.0);
                built.is_mixin = true;
                built.extended_attrs = extract_extended_attrs(mixin.attributes.as_ref());
                for member in &mixin.members.body {
                    match member {
                        weedle::mixin::MixinMember::Const(c) => {
                            built.consts.push(IdlConstIr {
                                name: c.identifier.0.to_string(),
                                ty: map_const_type(&c.const_type),
                                value: format_const_value(&c.const_value),
                            });
                        }
                        weedle::mixin::MixinMember::Attribute(a) => {
                            built.attributes.push(IdlAttributeIr {
                                name: a.identifier.0.to_string(),
                                ty: map_type(&a.type_.type_),
                                readonly: a.readonly.is_some(),
                                is_static: false,
                                is_inherit: false,
                                is_stringifier: a.stringifier.is_some(),
                                extended_attrs: extract_extended_attrs(a.attributes.as_ref()),
                            });
                        }
                        weedle::mixin::MixinMember::Operation(o) => {
                            built.operations.push(IdlOperationIr {
                                name: o.identifier.map(|id| id.0.to_string()),
                                return_type: map_return_type(&o.return_type),
                                args: extract_args(&o.args.body),
                                is_static: false,
                                special: None,
                                extended_attrs: extract_extended_attrs(o.attributes.as_ref()),
                            });
                        }
                        weedle::mixin::MixinMember::Stringifier(_) => {}
                    }
                }
                ir.interfaces.push(built);
            }
            Definition::PartialInterfaceMixin(mixin) => {
                let mut built = IdlInterfaceIr::empty(mixin.identifier.0);
                built.is_mixin = true;
                built.extended_attrs = extract_extended_attrs(mixin.attributes.as_ref());
                for member in &mixin.members.body {
                    match member {
                        weedle::mixin::MixinMember::Const(c) => {
                            built.consts.push(IdlConstIr {
                                name: c.identifier.0.to_string(),
                                ty: map_const_type(&c.const_type),
                                value: format_const_value(&c.const_value),
                            });
                        }
                        weedle::mixin::MixinMember::Attribute(a) => {
                            built.attributes.push(IdlAttributeIr {
                                name: a.identifier.0.to_string(),
                                ty: map_type(&a.type_.type_),
                                readonly: a.readonly.is_some(),
                                is_static: false,
                                is_inherit: false,
                                is_stringifier: a.stringifier.is_some(),
                                extended_attrs: extract_extended_attrs(a.attributes.as_ref()),
                            });
                        }
                        weedle::mixin::MixinMember::Operation(o) => {
                            built.operations.push(IdlOperationIr {
                                name: o.identifier.map(|id| id.0.to_string()),
                                return_type: map_return_type(&o.return_type),
                                args: extract_args(&o.args.body),
                                is_static: false,
                                special: None,
                                extended_attrs: extract_extended_attrs(o.attributes.as_ref()),
                            });
                        }
                        weedle::mixin::MixinMember::Stringifier(_) => {}
                    }
                }
                ir.partial_interfaces.push(built);
            }
            Definition::Dictionary(dict) => {
                let name = dict.identifier.0.to_string();
                if !seen_dictionaries.insert(name.clone()) {
                    return Err(CodegenError::DuplicateDictionary(name));
                }
                ir.dictionaries.push(IdlDictionaryIr {
                    name,
                    inherits: dict
                        .inheritance
                        .as_ref()
                        .map(|i| i.identifier.0.to_string()),
                    extended_attrs: extract_extended_attrs(dict.attributes.as_ref()),
                    fields: extract_dict_fields(&dict.members.body),
                });
            }
            Definition::PartialDictionary(dict) => {
                ir.partial_dictionaries.push(IdlDictionaryIr {
                    name: dict.identifier.0.to_string(),
                    inherits: None,
                    extended_attrs: extract_extended_attrs(dict.attributes.as_ref()),
                    fields: extract_dict_fields(&dict.members.body),
                });
            }
            Definition::Enum(enum_def) => {
                let name = enum_def.identifier.0.to_string();
                if !seen_enums.insert(name.clone()) {
                    return Err(CodegenError::DuplicateEnum(name));
                }
                let variants = enum_def
                    .values
                    .body
                    .list
                    .iter()
                    .map(|v| v.value.0.to_string())
                    .collect();
                ir.enums.push(IdlEnumIr {
                    name,
                    extended_attrs: extract_extended_attrs(enum_def.attributes.as_ref()),
                    variants,
                });
            }
            Definition::Typedef(td) => {
                ir.typedefs.push(IdlTypedefIr {
                    name: td.identifier.0.to_string(),
                    ty: map_type(&td.type_.type_),
                    extended_attrs: extract_extended_attrs(td.attributes.as_ref()),
                });
            }
            Definition::Callback(cb) => {
                ir.callbacks.push(IdlCallbackIr {
                    name: cb.identifier.0.to_string(),
                    return_type: map_return_type(&cb.return_type),
                    args: extract_args(&cb.arguments.body),
                    extended_attrs: extract_extended_attrs(cb.attributes.as_ref()),
                });
            }
            Definition::Namespace(ns) => {
                ir.namespaces.push(extract_namespace(
                    ns.identifier.0.to_string(),
                    ns.attributes.as_ref(),
                    &ns.members.body,
                ));
            }
            Definition::PartialNamespace(ns) => {
                ir.namespaces.push(extract_namespace(
                    ns.identifier.0.to_string(),
                    ns.attributes.as_ref(),
                    &ns.members.body,
                ));
            }
            Definition::IncludesStatement(inc) => {
                ir.includes.push((
                    inc.lhs_identifier.0.to_string(),
                    inc.rhs_identifier.0.to_string(),
                ));
            }
            Definition::Implements(imp) => {
                ir.includes.push((
                    imp.lhs_identifier.0.to_string(),
                    imp.rhs_identifier.0.to_string(),
                ));
            }
        }
    }

    Ok(ir)
}

fn build_interface(
    name: String,
    inherits: Option<String>,
    is_callback: bool,
    is_mixin: bool,
    attributes: Option<&ExtendedAttributeList<'_>>,
    members: &[InterfaceMember<'_>],
) -> Result<IdlInterfaceIr, CodegenError> {
    let mut iface = IdlInterfaceIr {
        name,
        inherits,
        is_callback,
        is_mixin,
        extended_attrs: extract_extended_attrs(attributes),
        constructors: Vec::new(),
        attributes: Vec::new(),
        operations: Vec::new(),
        consts: Vec::new(),
        includes: Vec::new(),
    };

    for member in members {
        match member {
            InterfaceMember::Const(c) => {
                iface.consts.push(IdlConstIr {
                    name: c.identifier.0.to_string(),
                    ty: map_const_type(&c.const_type),
                    value: format_const_value(&c.const_value),
                });
            }
            InterfaceMember::Attribute(a) => {
                let (is_stringifier, is_inherit, is_static) = match a.modifier {
                    Some(StringifierOrInheritOrStatic::Stringifier(_)) => (true, false, false),
                    Some(StringifierOrInheritOrStatic::Inherit(_)) => (false, true, false),
                    Some(StringifierOrInheritOrStatic::Static(_)) => (false, false, true),
                    None => (false, false, false),
                };
                iface.attributes.push(IdlAttributeIr {
                    name: a.identifier.0.to_string(),
                    ty: map_type(&a.type_.type_),
                    readonly: a.readonly.is_some(),
                    is_static,
                    is_inherit,
                    is_stringifier,
                    extended_attrs: extract_extended_attrs(a.attributes.as_ref()),
                });
            }
            InterfaceMember::Constructor(c) => {
                iface.constructors.push(IdlConstructorIr {
                    args: extract_args(&c.args.body),
                    extended_attrs: extract_extended_attrs(c.attributes.as_ref()),
                });
            }
            InterfaceMember::Operation(o) => {
                let is_static = matches!(o.modifier, Some(StringifierOrStatic::Static(_)));
                let special = o.special.map(|s| match s {
                    weedle::interface::Special::Getter(_) => "getter".to_string(),
                    weedle::interface::Special::Setter(_) => "setter".to_string(),
                    weedle::interface::Special::Deleter(_) => "deleter".to_string(),
                    weedle::interface::Special::LegacyCaller(_) => "legacycaller".to_string(),
                });
                iface.operations.push(IdlOperationIr {
                    name: o.identifier.map(|id| id.0.to_string()),
                    return_type: map_return_type(&o.return_type),
                    args: extract_args(&o.args.body),
                    is_static,
                    special,
                    extended_attrs: extract_extended_attrs(o.attributes.as_ref()),
                });
            }
            InterfaceMember::Iterable(_)
            | InterfaceMember::AsyncIterable(_)
            | InterfaceMember::Maplike(_)
            | InterfaceMember::Setlike(_)
            | InterfaceMember::Stringifier(_) => {}
        }
    }

    Ok(iface)
}

fn extract_namespace(
    name: String,
    attributes: Option<&ExtendedAttributeList<'_>>,
    members: &[weedle::namespace::NamespaceMember<'_>],
) -> IdlNamespaceIr {
    let mut ns = IdlNamespaceIr {
        name,
        extended_attrs: extract_extended_attrs(attributes),
        attributes: Vec::new(),
        operations: Vec::new(),
    };
    for member in members {
        match member {
            weedle::namespace::NamespaceMember::Attribute(a) => {
                ns.attributes.push(IdlAttributeIr {
                    name: a.identifier.0.to_string(),
                    ty: map_type(&a.type_.type_),
                    readonly: true,
                    is_static: true,
                    is_inherit: false,
                    is_stringifier: false,
                    extended_attrs: extract_extended_attrs(a.attributes.as_ref()),
                });
            }
            weedle::namespace::NamespaceMember::Operation(o) => {
                ns.operations.push(IdlOperationIr {
                    name: o.identifier.map(|id| id.0.to_string()),
                    return_type: map_return_type(&o.return_type),
                    args: extract_args(&o.args.body),
                    is_static: true,
                    special: None,
                    extended_attrs: extract_extended_attrs(o.attributes.as_ref()),
                });
            }
        }
    }
    ns
}

fn extract_dict_fields(
    members: &[weedle::dictionary::DictionaryMember<'_>],
) -> Vec<IdlDictionaryFieldIr> {
    members
        .iter()
        .map(|m| IdlDictionaryFieldIr {
            name: m.identifier.0.to_string(),
            ty: map_type(&m.type_),
            required: m.required.is_some(),
            default_value: m.default.as_ref().map(|d| format_default_value(&d.value)),
            extended_attrs: extract_extended_attrs(m.attributes.as_ref()),
        })
        .collect()
}

fn extract_args(list: &ArgumentList<'_>) -> Vec<IdlArgIr> {
    list.list
        .iter()
        .map(|arg| match arg {
            Argument::Single(s) => IdlArgIr {
                name: s.identifier.0.to_string(),
                ty: map_type(&s.type_.type_),
                optional: s.optional.is_some(),
                variadic: false,
                default_value: s.default.as_ref().map(|d| format_default_value(&d.value)),
            },
            Argument::Variadic(v) => IdlArgIr {
                name: v.identifier.0.to_string(),
                ty: map_type(&v.type_),
                optional: false,
                variadic: true,
                default_value: None,
            },
        })
        .collect()
}

fn extract_extended_attrs(attrs: Option<&ExtendedAttributeList<'_>>) -> IdlExtendedAttrs {
    let mut out = IdlExtendedAttrs::default();
    let Some(list) = attrs else {
        return out;
    };

    for attr in &list.body.list {
        match attr {
            ExtendedAttribute::NoArgs(no_args) => {
                let name = no_args.0.0;
                out.raw.push(name.to_string());
                match name {
                    "SameObject" => out.same_object = true,
                    "SecureContext" => out.secure_context = true,
                    "Unforgeable" => out.unforgeable = true,
                    _ => {}
                }
            }
            ExtendedAttribute::Ident(ident) => {
                let lhs = ident.lhs_identifier.0;
                let rhs = match ident.rhs {
                    IdentifierOrString::Identifier(id) => {
                        if id.0 == EXPOSED_WILDCARD_SENTINEL {
                            "*"
                        } else {
                            id.0
                        }
                    }
                    IdentifierOrString::String(s) => s.0,
                };
                out.raw.push(format!("{lhs}={rhs}"));
                if lhs == "Exposed" && !out.exposed.iter().any(|e| e == rhs) {
                    out.exposed.push(rhs.to_string());
                }
            }
            ExtendedAttribute::IdentList(ident_list) => {
                let lhs = ident_list.identifier.0;
                let items: Vec<&str> = ident_list.list.body.list.iter().map(|id| id.0).collect();
                out.raw.push(format!("{lhs}=({})", items.join(",")));
                if lhs == "Exposed" {
                    for item in items {
                        if !out.exposed.iter().any(|e| e == item) {
                            out.exposed.push(item.to_string());
                        }
                    }
                }
            }
            ExtendedAttribute::ArgList(arg_list) => {
                out.raw.push(format!("{}(...)", arg_list.identifier.0));
            }
            ExtendedAttribute::NamedArgList(named) => {
                out.raw.push(format!(
                    "{}={}(...)",
                    named.lhs_identifier.0, named.rhs_identifier.0
                ));
            }
        }
    }

    out
}

fn format_const_value(val: &ConstValue<'_>) -> String {
    match val {
        ConstValue::Boolean(b) => b.0.to_string(),
        ConstValue::Float(f) => format_float_lit(f),
        ConstValue::Integer(i) => format_integer_lit(i),
        ConstValue::Null(_) => "null".to_string(),
    }
}

fn format_default_value(val: &DefaultValue<'_>) -> String {
    match val {
        DefaultValue::Boolean(b) => b.0.to_string(),
        DefaultValue::EmptyArray(_) => "[]".to_string(),
        DefaultValue::EmptyDictionary(_) => "{}".to_string(),
        DefaultValue::Float(f) => format_float_lit(f),
        DefaultValue::Integer(i) => format_integer_lit(i),
        DefaultValue::Null(_) => "null".to_string(),
        DefaultValue::String(s) => format!("\"{}\"", s.0),
    }
}

fn format_integer_lit(i: &IntegerLit<'_>) -> String {
    match i {
        IntegerLit::Dec(d) => d.0.to_string(),
        IntegerLit::Hex(h) => h.0.to_string(),
        IntegerLit::Oct(o) => o.0.to_string(),
    }
}

fn format_float_lit(f: &FloatLit<'_>) -> String {
    match f {
        FloatLit::Value(v) => v.0.to_string(),
        FloatLit::NegInfinity(_) => "-Infinity".to_string(),
        FloatLit::Infinity(_) => "Infinity".to_string(),
        FloatLit::NaN(_) => "NaN".to_string(),
    }
}
