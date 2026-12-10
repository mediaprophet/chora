use std::collections::BTreeMap;
use std::path::PathBuf;

/// Configuration controlling Rust and V8 Oilpan (`v8::cppgc`) code generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodegenConfig {
    /// Rust crate path importing `browser-abi` (default: `"browser_abi"`).
    pub crate_import: String,
    /// Starting `u16` tag assigned to generated `v8::Object::wrap::<TAG, T>` wrappers.
    pub gc_tag_start: u16,
    /// Whether to emit `v8::cppgc` wrapper structs and `v8::FunctionTemplate` installers.
    pub emit_v8_bindings: bool,
}

impl Default for CodegenConfig {
    fn default() -> Self {
        Self {
            crate_import: "browser_abi".to_string(),
            gc_tag_start: 1,
            emit_v8_bindings: true,
        }
    }
}

/// Normalized WebIDL extended attributes attached to a definition or member.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdlExtendedAttrs {
    pub exposed: Vec<String>,
    pub same_object: bool,
    pub secure_context: bool,
    pub unforgeable: bool,
    pub raw: Vec<String>,
}

impl IdlExtendedAttrs {
    pub fn merge_from(&mut self, other: &Self) {
        for realm in &other.exposed {
            if !self.exposed.contains(realm) {
                self.exposed.push(realm.clone());
            }
        }
        self.same_object |= other.same_object;
        self.secure_context |= other.secure_context;
        self.unforgeable |= other.unforgeable;
        for entry in &other.raw {
            if !self.raw.contains(entry) {
                self.raw.push(entry.clone());
            }
        }
    }
}

/// Normalized WebIDL type IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IdlTypeIr {
    Undefined,
    Any,
    Boolean,
    Byte,
    Octet,
    Short,
    UnsignedShort,
    Long,
    UnsignedLong,
    LongLong,
    UnsignedLongLong,
    Float,
    UnrestrictedFloat,
    Double,
    UnrestrictedDouble,
    DomString,
    UsvString,
    ByteString,
    Object,
    Symbol,
    Error,
    ArrayBuffer,
    DataView,
    ArrayBufferView,
    BufferSource,
    TypedArray(String),
    Promise(Box<IdlTypeIr>),
    Sequence(Box<IdlTypeIr>),
    FrozenArray(Box<IdlTypeIr>),
    Record {
        key: Box<IdlTypeIr>,
        value: Box<IdlTypeIr>,
    },
    Union(Vec<IdlTypeIr>),
    Nullable(Box<IdlTypeIr>),
    Interface(String),
}

impl IdlTypeIr {
    pub fn is_nullable(&self) -> bool {
        matches!(self, Self::Nullable(_))
    }

    pub fn unwrap_nullable(&self) -> &Self {
        match self {
            Self::Nullable(inner) => inner.unwrap_nullable(),
            other => other,
        }
    }

    pub fn interface_name(&self) -> Option<&str> {
        match self.unwrap_nullable() {
            Self::Interface(name) => Some(name.as_str()),
            _ => None,
        }
    }
}

/// Operation or constructor parameter IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlArgIr {
    pub name: String,
    pub ty: IdlTypeIr,
    pub optional: bool,
    pub variadic: bool,
    pub default_value: Option<String>,
}

/// Interface or namespace attribute IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlAttributeIr {
    pub name: String,
    pub ty: IdlTypeIr,
    pub readonly: bool,
    pub is_static: bool,
    pub is_inherit: bool,
    pub is_stringifier: bool,
    pub extended_attrs: IdlExtendedAttrs,
}

/// Interface or namespace operation IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlOperationIr {
    pub name: Option<String>,
    pub return_type: IdlTypeIr,
    pub args: Vec<IdlArgIr>,
    pub is_static: bool,
    pub special: Option<String>,
    pub extended_attrs: IdlExtendedAttrs,
}

/// Interface constructor IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlConstructorIr {
    pub args: Vec<IdlArgIr>,
    pub extended_attrs: IdlExtendedAttrs,
}

/// Interface constant IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlConstIr {
    pub name: String,
    pub ty: IdlTypeIr,
    pub value: String,
}

/// Normalized WebIDL interface (or partial interface / mixin / callback interface) IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlInterfaceIr {
    pub name: String,
    pub inherits: Option<String>,
    pub is_callback: bool,
    pub is_mixin: bool,
    pub extended_attrs: IdlExtendedAttrs,
    pub constructors: Vec<IdlConstructorIr>,
    pub attributes: Vec<IdlAttributeIr>,
    pub operations: Vec<IdlOperationIr>,
    pub consts: Vec<IdlConstIr>,
    pub includes: Vec<String>,
}

impl IdlInterfaceIr {
    pub fn empty(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            inherits: None,
            is_callback: false,
            is_mixin: false,
            extended_attrs: IdlExtendedAttrs::default(),
            constructors: Vec::new(),
            attributes: Vec::new(),
            operations: Vec::new(),
            consts: Vec::new(),
            includes: Vec::new(),
        }
    }

    pub fn merge_members_from(&mut self, other: &Self) {
        self.extended_attrs.merge_from(&other.extended_attrs);
        if self.inherits.is_none() {
            self.inherits = other.inherits.clone();
        }
        self.constructors.extend(other.constructors.iter().cloned());
        self.attributes.extend(other.attributes.iter().cloned());
        self.operations.extend(other.operations.iter().cloned());
        self.consts.extend(other.consts.iter().cloned());
        for inc in &other.includes {
            if !self.includes.contains(inc) {
                self.includes.push(inc.clone());
            }
        }
    }
}

/// Dictionary field IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlDictionaryFieldIr {
    pub name: String,
    pub ty: IdlTypeIr,
    pub required: bool,
    pub default_value: Option<String>,
    pub extended_attrs: IdlExtendedAttrs,
}

/// Dictionary IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlDictionaryIr {
    pub name: String,
    pub inherits: Option<String>,
    pub extended_attrs: IdlExtendedAttrs,
    pub fields: Vec<IdlDictionaryFieldIr>,
}

/// Enum IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlEnumIr {
    pub name: String,
    pub extended_attrs: IdlExtendedAttrs,
    pub variants: Vec<String>,
}

/// Typedef IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlTypedefIr {
    pub name: String,
    pub ty: IdlTypeIr,
    pub extended_attrs: IdlExtendedAttrs,
}

/// Callback function IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlCallbackIr {
    pub name: String,
    pub return_type: IdlTypeIr,
    pub args: Vec<IdlArgIr>,
    pub extended_attrs: IdlExtendedAttrs,
}

/// Namespace IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IdlNamespaceIr {
    pub name: String,
    pub extended_attrs: IdlExtendedAttrs,
    pub attributes: Vec<IdlAttributeIr>,
    pub operations: Vec<IdlOperationIr>,
}

/// Complete normalized IR for one or more WebIDL files.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdlFileIr {
    pub interfaces: Vec<IdlInterfaceIr>,
    pub partial_interfaces: Vec<IdlInterfaceIr>,
    pub dictionaries: Vec<IdlDictionaryIr>,
    pub partial_dictionaries: Vec<IdlDictionaryIr>,
    pub enums: Vec<IdlEnumIr>,
    pub typedefs: Vec<IdlTypedefIr>,
    pub callbacks: Vec<IdlCallbackIr>,
    pub namespaces: Vec<IdlNamespaceIr>,
    pub includes: Vec<(String, String)>,
}

impl IdlFileIr {
    /// Merge another parsed `IdlFileIr` into `self`.
    pub fn merge(&mut self, other: Self) {
        self.interfaces.extend(other.interfaces);
        self.partial_interfaces.extend(other.partial_interfaces);
        self.dictionaries.extend(other.dictionaries);
        self.partial_dictionaries.extend(other.partial_dictionaries);
        self.enums.extend(other.enums);
        self.typedefs.extend(other.typedefs);
        self.callbacks.extend(other.callbacks);
        self.namespaces.extend(other.namespaces);
        self.includes.extend(other.includes);
    }

    /// Return interfaces with all `partial interface` definitions and `includes` mixins resolved.
    ///
    /// If a `partial interface` targets an interface without a base declaration in this IR
    /// (for example `partial interface Navigator` in `HostMessaging.webidl`), a synthetic
    /// base `IdlInterfaceIr` is promoted so its bindings are still emitted.
    pub fn resolved_interfaces(&self) -> Vec<IdlInterfaceIr> {
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        let mut result: Vec<IdlInterfaceIr> = Vec::new();

        for iface in &self.interfaces {
            if let Some(&idx) = by_name.get(&iface.name) {
                result[idx].merge_members_from(iface);
            } else {
                let idx = result.len();
                by_name.insert(iface.name.clone(), idx);
                result.push(iface.clone());
            }
        }

        for partial in &self.partial_interfaces {
            if let Some(&idx) = by_name.get(&partial.name) {
                result[idx].merge_members_from(partial);
            } else {
                let idx = result.len();
                by_name.insert(partial.name.clone(), idx);
                result.push(partial.clone());
            }
        }

        let mixins: BTreeMap<String, IdlInterfaceIr> = result
            .iter()
            .filter(|i| i.is_mixin)
            .map(|i| (i.name.clone(), i.clone()))
            .collect();

        for (lhs, rhs) in &self.includes {
            if let Some(&idx) = by_name.get(lhs) {
                if !result[idx].includes.contains(rhs) {
                    result[idx].includes.push(rhs.clone());
                }
                if let Some(mixin) = mixins.get(rhs) {
                    result[idx].merge_members_from(mixin);
                }
            } else if let Some(mixin) = mixins.get(rhs) {
                let mut synthesized = IdlInterfaceIr::empty(lhs);
                synthesized.includes.push(rhs.clone());
                synthesized.merge_members_from(mixin);
                let idx = result.len();
                by_name.insert(lhs.clone(), idx);
                result.push(synthesized);
            }
        }

        result
    }

    /// Return dictionaries with `partial dictionary` declarations merged.
    pub fn resolved_dictionaries(&self) -> Vec<IdlDictionaryIr> {
        let mut by_name: BTreeMap<String, usize> = BTreeMap::new();
        let mut result: Vec<IdlDictionaryIr> = Vec::new();

        for dict in &self.dictionaries {
            let idx = result.len();
            by_name.insert(dict.name.clone(), idx);
            result.push(dict.clone());
        }

        for partial in &self.partial_dictionaries {
            if let Some(&idx) = by_name.get(&partial.name) {
                result[idx]
                    .extended_attrs
                    .merge_from(&partial.extended_attrs);
                result[idx].fields.extend(partial.fields.iter().cloned());
            } else {
                let idx = result.len();
                by_name.insert(partial.name.clone(), idx);
                result.push(partial.clone());
            }
        }

        result
    }
}

/// Output produced by [`crate::generate_from_files`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratedBundle {
    pub rust_source: String,
    pub ir: IdlFileIr,
    pub source_paths: Vec<PathBuf>,
}
