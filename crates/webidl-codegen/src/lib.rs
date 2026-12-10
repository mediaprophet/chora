#![forbid(unsafe_code)]

//! Clean-room W3C WebIDL parser, IR normalizer, and V8 Oilpan (`v8::cppgc`) code generator.
//!
//! The generator library itself forbids `unsafe` code (`#![forbid(unsafe_code)]`) and emits
//! wrapper modules targeting FFI-bridge crates (`dom-v8-bindings`, `js-v8-host`) with explicit
//! `#[allow(unsafe_code)]` + `// SAFETY:` invariants confined strictly to `v8::cppgc` FFI glue.

pub mod emitter;
pub mod error;
pub mod ir;
pub mod parser;
pub mod type_map;

use std::fs;
use std::path::{Path, PathBuf};

pub use emitter::generate_rust_module;
pub use error::CodegenError;
pub use ir::{
    CodegenConfig, GeneratedBundle, IdlArgIr, IdlAttributeIr, IdlCallbackIr, IdlConstIr,
    IdlConstructorIr, IdlDictionaryFieldIr, IdlDictionaryIr, IdlEnumIr, IdlExtendedAttrs,
    IdlFileIr, IdlInterfaceIr, IdlNamespaceIr, IdlOperationIr, IdlTypeIr, IdlTypedefIr,
};
pub use parser::{extract_webidl_from_bikeshed, parse_webidl};

/// Parse one or more `.webidl` (or `.bs` Bikeshed) files, merge into one IR, and emit Rust bindings.
pub fn generate_from_files(
    paths: &[&Path],
    cfg: &CodegenConfig,
) -> Result<GeneratedBundle, CodegenError> {
    let mut merged = IdlFileIr::default();
    let mut source_paths: Vec<PathBuf> = Vec::with_capacity(paths.len());

    for path in paths {
        let raw = fs::read_to_string(path)?;
        let idl_source = if path.extension().and_then(|e| e.to_str()) == Some("bs") {
            extract_webidl_from_bikeshed(&raw)
        } else {
            raw
        };
        let parsed = parse_webidl(&idl_source)?;
        merged.merge(parsed);
        source_paths.push((*path).to_path_buf());
    }

    let rust_source = generate_rust_module(&merged, cfg)?;
    Ok(GeneratedBundle {
        rust_source,
        ir: merged,
        source_paths,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_enums_dictionaries_typedefs_callbacks_and_mixins() {
        let idl = r#"
            typedef double DOMHighResTimeStamp;
            enum VisibilityState { "hidden", "visible", "" };
            callback OnReady = undefined (DOMString status);
            interface mixin TextDecoderCommon {
                readonly attribute DOMString encoding;
            };
            interface TextDecoder {
                constructor(optional DOMString label = "utf-8");
                DOMString decode(optional BufferSource input);
            };
            TextDecoder includes TextDecoderCommon;
            namespace console {
                undefined log(any... data);
            };
        "#;

        let ir = parse_webidl(idl).expect("WebIDL must parse");
        assert_eq!(ir.typedefs.len(), 1);
        assert_eq!(ir.enums.len(), 1);
        assert_eq!(ir.enums[0].variants, vec!["hidden", "visible", ""]);
        assert_eq!(ir.callbacks.len(), 1);
        assert_eq!(ir.namespaces.len(), 1);

        let resolved = ir.resolved_interfaces();
        let td = resolved
            .iter()
            .find(|i| i.name == "TextDecoder")
            .expect("TextDecoder");
        assert_eq!(td.includes, vec!["TextDecoderCommon".to_string()]);
        assert_eq!(td.attributes.len(), 1);
        assert_eq!(td.attributes[0].name, "encoding");

        let code = generate_rust_module(&ir, &CodegenConfig::default()).unwrap();
        assert!(code.contains("pub enum VisibilityState"));
        assert!(code.contains("pub struct TextDecoderWrapper"));
        assert!(!code.contains("pub struct TextDecoderCommonWrapper"));
    }

    #[test]
    fn maps_primitive_sequence_record_and_nullable_types() {
        let ir = parse_webidl(
            r#"
            interface Matrix {
                attribute unrestricted double determinant;
                readonly attribute sequence<long> dims;
                attribute record<DOMString, octet?> metadata;
                static boolean isIdentity(Matrix m);
            };
            "#,
        )
        .unwrap();

        let iface = &ir.interfaces[0];
        assert_eq!(iface.attributes[0].ty, IdlTypeIr::UnrestrictedDouble);
        assert_eq!(
            iface.attributes[1].ty,
            IdlTypeIr::Sequence(Box::new(IdlTypeIr::Long))
        );
        assert_eq!(
            iface.attributes[2].ty,
            IdlTypeIr::Record {
                key: Box::new(IdlTypeIr::DomString),
                value: Box::new(IdlTypeIr::Nullable(Box::new(IdlTypeIr::Octet))),
            }
        );
        assert!(iface.operations[0].is_static);

        let code = generate_rust_module(&ir, &CodegenConfig::default()).unwrap();
        assert!(code.contains("matrix_static_op_is_identity_callback"));
        assert!(code.contains("matrix_set_determinant_callback"));
    }

    #[test]
    fn omits_unused_proto_for_empty_interfaces_and_consumes_wrapper_in_fallback_setters() {
        let ir = parse_webidl(
            r#"
            interface EmptyMarker {};
            interface NodeLike {
                attribute DOMString? nodeValue;
            };
            "#,
        )
        .unwrap();

        let code = generate_rust_module(&ir, &CodegenConfig::default()).unwrap();
        let empty_fn_start = code
            .find("pub fn install_empty_marker_template")
            .expect("empty installer emitted");
        let empty_fn_end = code[empty_fn_start..].find("\n}\n").unwrap() + empty_fn_start;
        let empty_fn = &code[empty_fn_start..empty_fn_end];
        assert!(
            !empty_fn.contains("let proto ="),
            "empty interface should not emit unused `proto` binding:\n{empty_fn}"
        );
        assert!(
            code.contains("let _ = (wrapper, value);"),
            "fallback attribute setter should consume `wrapper` and `value`"
        );
    }
}
