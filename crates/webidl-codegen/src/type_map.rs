use std::collections::BTreeSet;

use crate::ir::IdlTypeIr;
use weedle::types::{
    ConstType, FloatingPointType, IntegerType, MayBeNull, NonAnyType, RecordKeyType, ReturnType,
    SingleType, Type, UnionMemberType,
};

/// Convert a `weedle2` return type into `IdlTypeIr`.
pub fn map_return_type(ret: &ReturnType<'_>) -> IdlTypeIr {
    match ret {
        ReturnType::Undefined(_) => IdlTypeIr::Undefined,
        ReturnType::Type(ty) => map_type(ty),
    }
}

/// Convert a `weedle2` const type into `IdlTypeIr`.
pub fn map_const_type(ty: &ConstType<'_>) -> IdlTypeIr {
    match ty {
        ConstType::Integer(m) => wrap_nullable(m, map_integer(&m.type_)),
        ConstType::FloatingPoint(m) => wrap_nullable(m, map_float(&m.type_)),
        ConstType::Boolean(m) => wrap_nullable(m, IdlTypeIr::Boolean),
        ConstType::Byte(m) => wrap_nullable(m, IdlTypeIr::Byte),
        ConstType::Octet(m) => wrap_nullable(m, IdlTypeIr::Octet),
        ConstType::Identifier(m) => wrap_nullable(m, IdlTypeIr::Interface(m.type_.0.to_string())),
    }
}

/// Convert a `weedle2` type into `IdlTypeIr`.
pub fn map_type(ty: &Type<'_>) -> IdlTypeIr {
    match ty {
        Type::Single(single) => match single {
            SingleType::Any(_) => IdlTypeIr::Any,
            SingleType::NonAny(non_any) => map_non_any_type(non_any),
        },
        Type::Union(union) => {
            let members = union.type_.body.list.iter().map(map_union_member).collect();
            wrap_nullable(union, IdlTypeIr::Union(members))
        }
    }
}

fn map_union_member(member: &UnionMemberType<'_>) -> IdlTypeIr {
    match member {
        UnionMemberType::Single(attr_non_any) => map_non_any_type(&attr_non_any.type_),
        UnionMemberType::Union(nested) => {
            let members = nested
                .type_
                .body
                .list
                .iter()
                .map(map_union_member)
                .collect();
            wrap_nullable(nested, IdlTypeIr::Union(members))
        }
    }
}

fn map_non_any_type(ty: &NonAnyType<'_>) -> IdlTypeIr {
    match ty {
        NonAnyType::Promise(promise) => {
            let inner = map_return_type(&promise.generics.body);
            IdlTypeIr::Promise(Box::new(inner))
        }
        NonAnyType::Integer(m) => wrap_nullable(m, map_integer(&m.type_)),
        NonAnyType::FloatingPoint(m) => wrap_nullable(m, map_float(&m.type_)),
        NonAnyType::Boolean(m) => wrap_nullable(m, IdlTypeIr::Boolean),
        NonAnyType::Byte(m) => wrap_nullable(m, IdlTypeIr::Byte),
        NonAnyType::Octet(m) => wrap_nullable(m, IdlTypeIr::Octet),
        NonAnyType::ByteString(m) => wrap_nullable(m, IdlTypeIr::ByteString),
        NonAnyType::DOMString(m) => wrap_nullable(m, IdlTypeIr::DomString),
        NonAnyType::USVString(m) => wrap_nullable(m, IdlTypeIr::UsvString),
        NonAnyType::Sequence(m) => {
            let inner = map_type(&m.type_.generics.body);
            wrap_nullable(m, IdlTypeIr::Sequence(Box::new(inner)))
        }
        NonAnyType::Object(m) => wrap_nullable(m, IdlTypeIr::Object),
        NonAnyType::Symbol(m) => wrap_nullable(m, IdlTypeIr::Symbol),
        NonAnyType::Error(m) => wrap_nullable(m, IdlTypeIr::Error),
        NonAnyType::ArrayBuffer(m) => wrap_nullable(m, IdlTypeIr::ArrayBuffer),
        NonAnyType::DataView(m) => wrap_nullable(m, IdlTypeIr::DataView),
        NonAnyType::Int8Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Int8Array".to_string()))
        }
        NonAnyType::Int16Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Int16Array".to_string()))
        }
        NonAnyType::Int32Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Int32Array".to_string()))
        }
        NonAnyType::Uint8Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Uint8Array".to_string()))
        }
        NonAnyType::Uint16Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Uint16Array".to_string()))
        }
        NonAnyType::Uint32Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Uint32Array".to_string()))
        }
        NonAnyType::Uint8ClampedArray(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Uint8ClampedArray".to_string()))
        }
        NonAnyType::Float32Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Float32Array".to_string()))
        }
        NonAnyType::Float64Array(m) => {
            wrap_nullable(m, IdlTypeIr::TypedArray("Float64Array".to_string()))
        }
        NonAnyType::ArrayBufferView(m) => wrap_nullable(m, IdlTypeIr::ArrayBufferView),
        NonAnyType::BufferSource(m) => wrap_nullable(m, IdlTypeIr::BufferSource),
        NonAnyType::FrozenArrayType(m) => {
            let inner = map_type(&m.type_.generics.body);
            wrap_nullable(m, IdlTypeIr::FrozenArray(Box::new(inner)))
        }
        NonAnyType::RecordType(m) => {
            let (key, _, value) = &m.type_.generics.body;
            let key_ir = match key.as_ref() {
                RecordKeyType::Byte(_) => IdlTypeIr::ByteString,
                RecordKeyType::DOM(_) => IdlTypeIr::DomString,
                RecordKeyType::USV(_) => IdlTypeIr::UsvString,
                RecordKeyType::NonAny(non_any) => map_non_any_type(non_any),
            };
            let val_ir = map_type(value);
            wrap_nullable(
                m,
                IdlTypeIr::Record {
                    key: Box::new(key_ir),
                    value: Box::new(val_ir),
                },
            )
        }
        NonAnyType::Identifier(m) => wrap_nullable(m, IdlTypeIr::Interface(m.type_.0.to_string())),
    }
}

fn wrap_nullable<T>(may_be_null: &MayBeNull<T>, inner: IdlTypeIr) -> IdlTypeIr {
    if may_be_null.q_mark.is_some() {
        IdlTypeIr::Nullable(Box::new(inner))
    } else {
        inner
    }
}

fn map_integer(int: &IntegerType) -> IdlTypeIr {
    match int {
        IntegerType::LongLong(t) => {
            if t.unsigned.is_some() {
                IdlTypeIr::UnsignedLongLong
            } else {
                IdlTypeIr::LongLong
            }
        }
        IntegerType::Long(t) => {
            if t.unsigned.is_some() {
                IdlTypeIr::UnsignedLong
            } else {
                IdlTypeIr::Long
            }
        }
        IntegerType::Short(t) => {
            if t.unsigned.is_some() {
                IdlTypeIr::UnsignedShort
            } else {
                IdlTypeIr::Short
            }
        }
    }
}

fn map_float(float: &FloatingPointType) -> IdlTypeIr {
    match float {
        FloatingPointType::Float(t) => {
            if t.unrestricted.is_some() {
                IdlTypeIr::UnrestrictedFloat
            } else {
                IdlTypeIr::Float
            }
        }
        FloatingPointType::Double(t) => {
            if t.unrestricted.is_some() {
                IdlTypeIr::UnrestrictedDouble
            } else {
                IdlTypeIr::Double
            }
        }
    }
}

/// Classification of how an attribute or field is stored in generated `<Interface>State`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RustFieldStorage {
    /// Pure Rust scalar/string/collection value (no GC tracing edge).
    Plain { rust_type: String },
    /// Strong Oilpan edge (`v8::cppgc::Member<TargetWrapper>`).
    CppgcMember { target_interface: String },
    /// V8 traced JS handle (`v8::TracedReference<v8::Value>`).
    V8TracedRef,
}

/// Determine Rust field storage for an `IdlTypeIr` given the set of emitted wrapper interfaces.
pub fn classify_field_storage(
    ty: &IdlTypeIr,
    known_wrappers: &BTreeSet<String>,
    emit_v8_bindings: bool,
) -> RustFieldStorage {
    match ty {
        IdlTypeIr::Nullable(inner) => match inner.unwrap_nullable() {
            IdlTypeIr::Interface(name) if known_wrappers.contains(name) && emit_v8_bindings => {
                RustFieldStorage::CppgcMember {
                    target_interface: name.clone(),
                }
            }
            IdlTypeIr::Interface(_) | IdlTypeIr::Object | IdlTypeIr::Any if emit_v8_bindings => {
                RustFieldStorage::V8TracedRef
            }
            _ => {
                let inner_ty = rust_plain_type(inner);
                RustFieldStorage::Plain {
                    rust_type: format!("Option<{inner_ty}>"),
                }
            }
        },
        IdlTypeIr::Interface(name) if known_wrappers.contains(name) && emit_v8_bindings => {
            RustFieldStorage::CppgcMember {
                target_interface: name.clone(),
            }
        }
        IdlTypeIr::Interface(_) | IdlTypeIr::Object | IdlTypeIr::Any if emit_v8_bindings => {
            RustFieldStorage::V8TracedRef
        }
        other => RustFieldStorage::Plain {
            rust_type: rust_plain_type(other),
        },
    }
}

/// Map a non-GC-managed `IdlTypeIr` to a plain safe Rust type (for dictionaries and non-V8 fields).
pub fn rust_plain_type(ty: &IdlTypeIr) -> String {
    match ty {
        IdlTypeIr::Undefined => "()".to_string(),
        IdlTypeIr::Any | IdlTypeIr::Object | IdlTypeIr::Symbol | IdlTypeIr::Error => {
            "String".to_string()
        }
        IdlTypeIr::Boolean => "bool".to_string(),
        IdlTypeIr::Byte => "i8".to_string(),
        IdlTypeIr::Octet => "u8".to_string(),
        IdlTypeIr::Short => "i16".to_string(),
        IdlTypeIr::UnsignedShort => "u16".to_string(),
        IdlTypeIr::Long => "i32".to_string(),
        IdlTypeIr::UnsignedLong => "u32".to_string(),
        IdlTypeIr::LongLong => "i64".to_string(),
        IdlTypeIr::UnsignedLongLong => "u64".to_string(),
        IdlTypeIr::Float | IdlTypeIr::UnrestrictedFloat => "f32".to_string(),
        IdlTypeIr::Double | IdlTypeIr::UnrestrictedDouble => "f64".to_string(),
        IdlTypeIr::DomString | IdlTypeIr::UsvString | IdlTypeIr::ByteString => "String".to_string(),
        IdlTypeIr::ArrayBuffer
        | IdlTypeIr::DataView
        | IdlTypeIr::ArrayBufferView
        | IdlTypeIr::BufferSource
        | IdlTypeIr::TypedArray(_) => "Vec<u8>".to_string(),
        IdlTypeIr::Promise(inner) => format!("Option<{}>", rust_plain_type(inner)),
        IdlTypeIr::Sequence(inner) | IdlTypeIr::FrozenArray(inner) => {
            format!("Vec<{}>", rust_plain_type(inner))
        }
        IdlTypeIr::Record { key, value } => format!(
            "std::collections::BTreeMap<{}, {}>",
            rust_plain_type(key),
            rust_plain_type(value)
        ),
        IdlTypeIr::Union(_) => "String".to_string(),
        IdlTypeIr::Nullable(inner) => format!("Option<{}>", rust_plain_type(inner)),
        IdlTypeIr::Interface(name) => format!("Option<String> /* {name} */"),
    }
}
