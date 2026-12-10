use thiserror::Error;

/// Errors returned while parsing WebIDL inputs, normalizing IR, or emitting Rust/V8 bindings.
#[derive(Debug, Error)]
pub enum CodegenError {
    #[error("WebIDL parse error: {message}")]
    ParseError { message: String },

    #[error("Trailing unparsed WebIDL input: {remaining}")]
    TrailingInput { remaining: String },

    #[error("Duplicate interface definition: {0}")]
    DuplicateInterface(String),

    #[error("Duplicate dictionary definition: {0}")]
    DuplicateDictionary(String),

    #[error("Duplicate enum definition: {0}")]
    DuplicateEnum(String),

    #[error("Unsupported WebIDL construct: {0}")]
    UnsupportedConstruct(String),

    #[error("Invalid codegen configuration: {0}")]
    InvalidConfig(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
