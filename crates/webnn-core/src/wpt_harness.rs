//! Pure-Rust WPT `webnn` JS/JSON test parser and exact `utils.js` ULP / `atol`+`rtol` oracle.

use crate::builder::{MlGraphBuilder, MlOperandHandle};
use crate::context::MlContext;
use crate::dtype::{decode_to_f64_values, encode_f64_values, f16_bits_to_f32, f64_to_f16_bits};
use crate::types::{
    ArgMinMaxOptions, BatchNormalizationOptions, Conv2dOptions, ConvTranspose2dOptions, EluOptions,
    GatherOptions, GemmOptions, GruCellOptions, GruOptions, HardSigmoidOptions,
    InstanceNormalizationOptions, LayerNormalizationOptions, LeakyReluOptions, LinearOptions,
    LstmCellOptions, LstmOptions, MlConv2dFilterOperandLayout,
    MlConvTranspose2dFilterOperandLayout, MlGruWeightLayout, MlInputOperandLayout,
    MlInterpolationMode, MlLstmWeightLayout, MlOpSupportLimits, MlOperandDataType,
    MlOperandDescriptor, MlPaddingMode, MlRankRange, MlRecurrentNetworkActivation,
    MlRecurrentNetworkDirection, MlRoundingType, MlTensorLimits, PadOptions, Pool2dOptions,
    ReduceOptions, Resample2dOptions, ReverseOptions, ScatterOptions, SliceOptions, SplitOptions,
    TransposeOptions, TriangularOptions,
};
use hashbrown::HashMap;
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum WptError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("JS parse error at byte {offset}: {message}")]
    Parse { offset: usize, message: String },
    #[error("WPT graph build error: {0}")]
    Build(String),
    #[error("WPT assertion failed: {0}")]
    Assertion(String),
}

/// Minimal JS value AST for WPT `webnn` test files.
#[derive(Clone, Debug, PartialEq)]
pub enum JsVal {
    Null,
    Bool(bool),
    Number(f64),
    BigInt(i128),
    Str(String),
    Array(Vec<JsVal>),
    Object(Vec<(String, JsVal)>),
}

impl JsVal {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            Self::BigInt(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Number(n) => Some(*n as i64),
            Self::BigInt(i) => Some(*i as i64),
            _ => None,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Number(n) => Some(*n as u32),
            Self::BigInt(i) => Some(*i as u32),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsVal]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, JsVal)]> {
        match self {
            Self::Object(o) => Some(o.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsVal> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }
}

/// Parsed WPT conformance test case.
#[derive(Clone, Debug)]
pub struct WptTestCase {
    pub name: String,
    pub inputs: Vec<(String, WptTensorResource)>,
    pub operators: Vec<WptOperatorCall>,
    pub expected_outputs: Vec<(String, WptTensorResource)>,
}

#[derive(Clone, Debug)]
pub struct WptTensorResource {
    pub data: WptDataValues,
    pub data_type: MlOperandDataType,
    pub shape: Vec<u32>,
    pub constant: bool,
}

#[derive(Clone, Debug)]
pub enum WptDataValues {
    Scalar(f64),
    ScalarBigInt(i128),
    Array(Vec<JsVal>),
}

impl WptDataValues {
    pub fn to_bytes(&self, data_type: MlOperandDataType, shape: &[u32]) -> Vec<u8> {
        let count: usize = shape.iter().map(|&d| d as usize).product::<usize>().max(1);
        match self {
            Self::Scalar(v) => {
                let vals = vec![*v; count];
                encode_f64_values(data_type, &vals)
            }
            Self::ScalarBigInt(v) => encode_bigint_slice(data_type, &vec![*v; count]),
            Self::Array(arr) => {
                if matches!(
                    data_type,
                    MlOperandDataType::Int64 | MlOperandDataType::Uint64
                ) {
                    let bigs: Vec<i128> = arr
                        .iter()
                        .map(|x| match x {
                            JsVal::BigInt(i) => *i,
                            JsVal::Number(n) => *n as i128,
                            JsVal::Str(s) => s.trim().parse::<i128>().unwrap_or(0),
                            _ => 0,
                        })
                        .collect();
                    encode_bigint_slice(data_type, &bigs)
                } else {
                    let vals: Vec<f64> = arr.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect();
                    encode_f64_values(data_type, &vals)
                }
            }
        }
    }

    pub fn to_expected_f64(&self, shape: &[u32]) -> Vec<f64> {
        let count: usize = shape.iter().map(|&d| d as usize).product::<usize>().max(1);
        match self {
            Self::Scalar(v) => vec![*v; count.min(1000)],
            Self::ScalarBigInt(v) => vec![*v as f64; count.min(1000)],
            Self::Array(arr) => arr.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect(),
        }
    }

    pub fn to_expected_i128(&self, shape: &[u32]) -> Vec<i128> {
        let count: usize = shape.iter().map(|&d| d as usize).product::<usize>().max(1);
        match self {
            Self::Scalar(v) => vec![*v as i128; count.min(1000)],
            Self::ScalarBigInt(v) => vec![*v; count.min(1000)],
            Self::Array(arr) => arr
                .iter()
                .map(|x| match x {
                    JsVal::BigInt(i) => *i,
                    JsVal::Number(n) => *n as i128,
                    JsVal::Str(s) => s.trim().parse::<i128>().unwrap_or(0),
                    _ => 0,
                })
                .collect(),
        }
    }
}

fn encode_bigint_slice(dt: MlOperandDataType, vals: &[i128]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    match dt {
        MlOperandDataType::Int64 => {
            for &v in vals {
                let clamped = v.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                out.extend_from_slice(&clamped.to_le_bytes());
            }
        }
        MlOperandDataType::Uint64 => {
            for &v in vals {
                let clamped = v.clamp(0, u64::MAX as i128) as u64;
                out.extend_from_slice(&clamped.to_le_bytes());
            }
        }
        _ => {
            let fvals: Vec<f64> = vals.iter().map(|&v| v as f64).collect();
            return encode_f64_values(dt, &fvals);
        }
    }
    out
}

#[derive(Clone, Debug)]
pub struct WptOperatorCall {
    pub name: String,
    pub arguments: Vec<(String, JsVal)>,
    pub outputs: Vec<String>,
}

/// Parsed WPT suite file.
#[derive(Clone, Debug)]
pub struct WptConformanceFile {
    pub file_name: String,
    pub tests: Vec<WptTestCase>,
    pub tolerance_kind: WptFileToleranceKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WptFileToleranceKind {
    StandardPrecision,
    ZeroUlp,
    InstanceNorm,
    LayerNorm,
    Gru,
    Lstm,
    Underflow,
    ErfAtol,
}

/// Strip JS comments (`//...` and `/*...*/`) preserving string literals.
pub fn strip_js_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\'' || b == b'"' {
            let quote = b;
            out.push(b as char);
            i += 1;
            while i < bytes.len() {
                let c = bytes[i];
                out.push(c as char);
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    out.push(bytes[i] as char);
                    i += 1;
                } else if c == quote {
                    break;
                }
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            // Preserve UTF-8 characters safely
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Parse `suites/wpt/webnn/resources/required_datatypes_ranks.json`.
pub fn parse_required_datatypes_ranks(
    json_with_comments: &str,
) -> Result<HashMap<String, HashMap<String, MlTensorLimits>>, WptError> {
    let clean = strip_js_comments(json_with_comments);
    let raw: serde_json::Value = serde_json::from_str(&clean)?;
    let mut out = HashMap::new();
    let obj = raw
        .as_object()
        .ok_or_else(|| WptError::Build("required_datatypes_ranks root not an object".into()))?;
    for (op_name, op_val) in obj {
        let mut op_map = HashMap::new();
        if let Some(op_obj) = op_val.as_object() {
            for (operand_name, lim_val) in op_obj {
                let dts: Vec<MlOperandDataType> = lim_val["dataTypes"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str().and_then(MlOperandDataType::from_w3c_name))
                    .collect();
                let min_r = lim_val["rankRange"]["min"].as_u64().unwrap_or(0) as u32;
                let max_r = lim_val["rankRange"]["max"].as_u64().unwrap_or(8) as u32;
                op_map.insert(
                    operand_name.clone(),
                    MlTensorLimits {
                        data_types: dts,
                        rank_range: MlRankRange::new(min_r, max_r),
                    },
                );
            }
        }
        out.insert(op_name.clone(), op_map);
    }
    Ok(out)
}

/// Pure-Rust recursive-descent parser for JS object/array literals and numeric expressions.
struct JsParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> JsParser<'a> {
    fn new(src: &'a str, pos: usize) -> Self {
        Self { src, pos }
    }

    fn skip_ws_and_comments(&mut self) {
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else if b == b'/' && self.pos + 1 < bytes.len() && bytes[self.pos + 1] == b'/' {
                self.pos += 2;
                while self.pos < bytes.len() && bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else if b == b'/' && self.pos + 1 < bytes.len() && bytes[self.pos + 1] == b'*' {
                self.pos += 2;
                while self.pos + 1 < bytes.len()
                    && !(bytes[self.pos] == b'*' && bytes[self.pos + 1] == b'/')
                {
                    self.pos += 1;
                }
                self.pos = (self.pos + 2).min(bytes.len());
            } else {
                break;
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws_and_comments();
        self.src.as_bytes().get(self.pos).copied()
    }

    fn err(&self, msg: impl Into<String>) -> WptError {
        WptError::Parse {
            offset: self.pos,
            message: msg.into(),
        }
    }

    fn parse_value(&mut self) -> Result<JsVal, WptError> {
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'\'' | b'"' => Ok(JsVal::Str(self.parse_string()?)),
            _ => self.parse_expr(),
        }
    }

    fn parse_string(&mut self) -> Result<String, WptError> {
        let bytes = self.src.as_bytes();
        let quote = bytes[self.pos];
        self.pos += 1;
        let mut out = String::new();
        while self.pos < bytes.len() {
            let b = bytes[self.pos];
            if b == quote {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= bytes.len() {
                    return Err(self.err("unterminated escape"));
                }
                let esc = bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'0' => out.push('\0'),
                    b'\\' => out.push('\\'),
                    b'\'' => out.push('\''),
                    b'"' => out.push('"'),
                    b'x' => {
                        let hex = self
                            .src
                            .get(self.pos..self.pos + 2)
                            .ok_or_else(|| self.err("bad \\x escape"))?;
                        let code = u8::from_str_radix(hex, 16)
                            .map_err(|_| self.err("invalid hex escape"))?;
                        out.push(code as char);
                        self.pos += 2;
                    }
                    other => out.push(other as char),
                }
            } else {
                let ch = self.src[self.pos..].chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_array(&mut self) -> Result<JsVal, WptError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        loop {
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(JsVal::Array(items));
            }
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsVal::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsVal, WptError> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        loop {
            match self.peek() {
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsVal::Object(entries));
                }
                Some(b'\'' | b'"') => {
                    let key = self.parse_string()?;
                    if self.peek() != Some(b':') {
                        return Err(self.err("expected ':' after string key"));
                    }
                    self.pos += 1;
                    let val = self.parse_value()?;
                    entries.push((key, val));
                }
                Some(c) if c.is_ascii_alphabetic() || c == b'_' || c == b'$' => {
                    let key = self.parse_ident();
                    if self.peek() == Some(b':') {
                        self.pos += 1;
                        let val = self.parse_value()?;
                        entries.push((key, val));
                    } else {
                        // Shorthand `{a}` -> `{a: a}`
                        entries.push((key.clone(), JsVal::Str(key)));
                    }
                }
                _ => return Err(self.err("unexpected token in object")),
            }
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsVal::Object(entries));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }

    fn parse_ident(&mut self) -> String {
        let start = self.pos;
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len()
            && (bytes[self.pos].is_ascii_alphanumeric()
                || bytes[self.pos] == b'_'
                || bytes[self.pos] == b'$')
        {
            self.pos += 1;
        }
        self.src[start..self.pos].to_string()
    }

    fn parse_expr(&mut self) -> Result<JsVal, WptError> {
        self.parse_add_sub()
    }

    fn parse_add_sub(&mut self) -> Result<JsVal, WptError> {
        let mut lhs = self.parse_mul_div()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    let rhs = self.parse_mul_div()?;
                    lhs = match (lhs, rhs) {
                        (JsVal::Number(a), JsVal::Number(b)) => JsVal::Number(a + b),
                        (JsVal::Str(a), JsVal::Str(b)) => JsVal::Str(format!("{a}{b}")),
                        _ => return Err(self.err("invalid '+' operands")),
                    };
                }
                Some(b'-') => {
                    self.pos += 1;
                    let rhs = self.parse_mul_div()?;
                    lhs = match (lhs, rhs) {
                        (JsVal::Number(a), JsVal::Number(b)) => JsVal::Number(a - b),
                        _ => return Err(self.err("invalid '-' operands")),
                    };
                }
                _ => return Ok(lhs),
            }
        }
    }

    fn parse_mul_div(&mut self) -> Result<JsVal, WptError> {
        let mut lhs = self.parse_pow()?;
        loop {
            self.skip_ws_and_comments();
            let bytes = self.src.as_bytes();
            if self.pos < bytes.len()
                && bytes[self.pos] == b'*'
                && bytes.get(self.pos + 1) != Some(&b'*')
            {
                self.pos += 1;
                let rhs = self.parse_pow()?;
                lhs = JsVal::Number(
                    lhs.as_f64().ok_or_else(|| self.err("bad lhs '*'"))?
                        * rhs.as_f64().ok_or_else(|| self.err("bad rhs '*'"))?,
                );
            } else if self.pos < bytes.len() && bytes[self.pos] == b'/' {
                self.pos += 1;
                let rhs = self.parse_pow()?;
                lhs = JsVal::Number(
                    lhs.as_f64().ok_or_else(|| self.err("bad lhs '/'"))?
                        / rhs.as_f64().ok_or_else(|| self.err("bad rhs '/'"))?,
                );
            } else {
                return Ok(lhs);
            }
        }
    }

    fn parse_pow(&mut self) -> Result<JsVal, WptError> {
        let base = self.parse_unary()?;
        self.skip_ws_and_comments();
        if self.src[self.pos..].starts_with("**") {
            self.pos += 2;
            let exp = self.parse_unary()?;
            let b = base.as_f64().ok_or_else(|| self.err("bad '**' base"))?;
            let e = exp.as_f64().ok_or_else(|| self.err("bad '**' exp"))?;
            return Ok(JsVal::Number(b.powf(e)));
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<JsVal, WptError> {
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                match self.parse_unary()? {
                    JsVal::Number(n) => Ok(JsVal::Number(-n)),
                    JsVal::BigInt(i) => Ok(JsVal::BigInt(-i)),
                    _ => Err(self.err("bad unary '-'")),
                }
            }
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'(') => {
                self.pos += 1;
                let val = self.parse_value()?;
                if self.peek() != Some(b')') {
                    return Err(self.err("expected ')'"));
                }
                self.pos += 1;
                Ok(val)
            }
            _ => self.parse_atom(),
        }
    }

    fn parse_atom(&mut self) -> Result<JsVal, WptError> {
        let b = self
            .peek()
            .ok_or_else(|| self.err("unexpected EOF in atom"))?;
        if b.is_ascii_digit() || b == b'.' {
            return self.parse_number();
        }
        let ident = self.parse_ident();
        match ident.as_str() {
            "true" => Ok(JsVal::Bool(true)),
            "false" => Ok(JsVal::Bool(false)),
            "null" | "undefined" => Ok(JsVal::Null),
            "NaN" => Ok(JsVal::Number(f64::NAN)),
            "Infinity" => Ok(JsVal::Number(f64::INFINITY)),
            "Math" => {
                if self.peek() == Some(b'.') {
                    self.pos += 1;
                    let method = self.parse_ident();
                    if self.peek() == Some(b'(') {
                        self.pos += 1;
                        let arg = self.parse_value()?;
                        if self.peek() != Some(b')') {
                            return Err(self.err("expected ')' after Math call"));
                        }
                        self.pos += 1;
                        let x = arg.as_f64().unwrap_or(0.0);
                        return Ok(JsVal::Number(match method.as_str() {
                            "fround" => (x as f32) as f64,
                            "abs" => x.abs(),
                            "floor" => x.floor(),
                            "ceil" => x.ceil(),
                            "sqrt" => x.sqrt(),
                            _ => x,
                        }));
                    }
                }
                Err(self.err("unsupported Math expression"))
            }
            other => Err(self.err(format!("unexpected identifier '{other}'"))),
        }
    }

    fn parse_number(&mut self) -> Result<JsVal, WptError> {
        let start = self.pos;
        let bytes = self.src.as_bytes();
        if self.src[self.pos..].starts_with("0x") || self.src[self.pos..].starts_with("0X") {
            self.pos += 2;
            while self.pos < bytes.len() && bytes[self.pos].is_ascii_hexdigit() {
                self.pos += 1;
            }
            let val = u64::from_str_radix(&self.src[start + 2..self.pos], 16)
                .map_err(|_| self.err("invalid hex literal"))?;
            return Ok(JsVal::Number(val as f64));
        }
        while self.pos < bytes.len()
            && (bytes[self.pos].is_ascii_digit()
                || bytes[self.pos] == b'.'
                || bytes[self.pos] == b'e'
                || bytes[self.pos] == b'E'
                || ((bytes[self.pos] == b'+' || bytes[self.pos] == b'-')
                    && self.pos > start
                    && (bytes[self.pos - 1] == b'e' || bytes[self.pos - 1] == b'E')))
        {
            self.pos += 1;
        }
        if bytes.get(self.pos) == Some(&b'n') {
            let txt = &self.src[start..self.pos];
            self.pos += 1;
            let v: i128 = txt
                .parse()
                .map_err(|_| self.err("invalid BigInt literal"))?;
            return Ok(JsVal::BigInt(v));
        }
        let txt = &self.src[start..self.pos];
        let v: f64 = txt
            .parse()
            .map_err(|_| self.err(format!("invalid number '{txt}'")))?;
        Ok(JsVal::Number(v))
    }
}

/// Parse a WPT conformance `.https.any.js` file into structured [`WptTestCase`] entries.
pub fn parse_conformance_file(path: &Path) -> Result<WptConformanceFile, WptError> {
    let src = std::fs::read_to_string(path)?;
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();
    parse_conformance_source(&file_name, &src)
}

pub fn parse_conformance_source(
    file_name: &str,
    src: &str,
) -> Result<WptConformanceFile, WptError> {
    let tolerance_kind = if src.contains("getZeroULPTolerance") {
        WptFileToleranceKind::ZeroUlp
    } else if src.contains("getInstanceNormPrecisionTolerance") {
        WptFileToleranceKind::InstanceNorm
    } else if src.contains("getLayerNormPrecisionTolerance") {
        WptFileToleranceKind::LayerNorm
    } else if src.contains("getGruPrecisionTolerance") {
        WptFileToleranceKind::Gru
    } else if src.contains("getLstmPrecisionTolerance") {
        WptFileToleranceKind::Lstm
    } else if src.contains("getUnderflowTolerance") {
        WptFileToleranceKind::Underflow
    } else if src.contains("getErfPrecisionTolerance") {
        WptFileToleranceKind::ErfAtol
    } else {
        WptFileToleranceKind::StandardPrecision
    };

    let mut tests = Vec::new();
    // Locate top-level `const <name>Tests = [` (non-empty static array)
    if let Some(arr_start) = find_tests_array_start(src) {
        let mut parser = JsParser::new(src, arr_start);
        if let Ok(JsVal::Array(items)) = parser.parse_array() {
            for item in items {
                if let Some(tc) = decode_test_case(&item) {
                    tests.push(tc);
                }
            }
        }
    }

    Ok(WptConformanceFile {
        file_name: file_name.to_string(),
        tests,
        tolerance_kind,
    })
}

fn find_tests_array_start(src: &str) -> Option<usize> {
    for line_start in line_starts(src) {
        let line = &src[line_start..];
        let trimmed = line.trim_start();
        if trimmed.starts_with("const ")
            && trimmed.contains("Tests")
            && let Some(eq_off) = line.find('=')
        {
            let after = &line[eq_off + 1..];
            let ws = after.len() - after.trim_start().len();
            let idx = line_start + eq_off + 1 + ws;
            if src.as_bytes().get(idx) == Some(&b'[') && !src[idx..].starts_with("[]") {
                return Some(idx);
            }
        }
    }
    None
}

fn line_starts(src: &str) -> Vec<usize> {
    let mut out = vec![0];
    for (idx, b) in src.bytes().enumerate() {
        if b == b'\n' {
            out.push(idx + 1);
        }
    }
    out
}

fn decode_test_case(val: &JsVal) -> Option<WptTestCase> {
    let name = val.get("name")?.as_str()?.to_string();
    let graph = val.get("graph")?;
    let inputs_obj = graph.get("inputs")?.as_object()?;
    let mut inputs = Vec::with_capacity(inputs_obj.len());
    for (iname, ival) in inputs_obj {
        inputs.push((iname.clone(), decode_tensor_resource(ival)?));
    }
    let ops_arr = graph.get("operators")?.as_array()?;
    let mut operators = Vec::with_capacity(ops_arr.len());
    for oval in ops_arr {
        let op_name = oval.get("name")?.as_str()?.to_string();
        let mut arguments = Vec::new();
        if let Some(args_arr) = oval.get("arguments").and_then(JsVal::as_array) {
            for arg_obj in args_arr {
                if let Some(entries) = arg_obj.as_object() {
                    for (k, v) in entries {
                        arguments.push((k.clone(), v.clone()));
                    }
                }
            }
        }
        let outputs = match oval.get("outputs")? {
            JsVal::Str(s) => vec![s.clone()],
            JsVal::Array(arr) => arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
            _ => return None,
        };
        operators.push(WptOperatorCall {
            name: op_name,
            arguments,
            outputs,
        });
    }
    let exp_obj = graph.get("expectedOutputs")?.as_object()?;
    let mut expected_outputs = Vec::with_capacity(exp_obj.len());
    for (oname, oval) in exp_obj {
        expected_outputs.push((oname.clone(), decode_tensor_resource(oval)?));
    }
    Some(WptTestCase {
        name,
        inputs,
        operators,
        expected_outputs,
    })
}

fn decode_tensor_resource(val: &JsVal) -> Option<WptTensorResource> {
    let desc = val.get("descriptor")?;
    let dt_str = desc.get("dataType")?.as_str()?;
    let data_type = MlOperandDataType::from_w3c_name(dt_str)?;
    let shape: Vec<u32> = desc
        .get("shape")?
        .as_array()?
        .iter()
        .filter_map(JsVal::as_u32)
        .collect();
    let constant = val
        .get("constant")
        .and_then(JsVal::as_bool)
        .unwrap_or(false);
    let data = match val.get("data")? {
        JsVal::Number(n) => WptDataValues::Scalar(*n),
        JsVal::BigInt(i) => WptDataValues::ScalarBigInt(*i),
        JsVal::Array(arr) => WptDataValues::Array(arr.clone()),
        _ => return None,
    };
    Some(WptTensorResource {
        data,
        data_type,
        shape,
        constant,
    })
}

/// Parse all `suites/wpt/webnn/conformance_tests/*.https.any.js` files in a directory (including `subgraphs/`).
pub fn parse_all_conformance_dir(dir: &Path) -> Result<Vec<WptConformanceFile>, WptError> {
    let mut files = Vec::new();
    collect_conformance_dir(dir, &mut files)?;
    files.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    Ok(files)
}

fn collect_conformance_dir(
    dir: &Path,
    files: &mut Vec<WptConformanceFile>,
) -> Result<(), WptError> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_conformance_dir(&path, files)?;
        } else if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with(".https.any.js"))
        {
            files.push(parse_conformance_file(&path)?);
        }
    }
    Ok(())
}

/// Summary of a parsed `suites/wpt/webnn/validation_tests/*.https.any.js` file.
#[derive(Clone, Debug)]
pub struct WptValidationFile {
    pub file_name: String,
    pub test_cases: Vec<JsVal>,
    pub has_multi_builder_checks: bool,
}

pub fn parse_all_validation_dir(dir: &Path) -> Result<Vec<WptValidationFile>, WptError> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with(".https.any.js"))
        {
            let src = std::fs::read_to_string(&path)?;
            let file_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
            let mut test_cases = Vec::new();
            for line_start in line_starts(&src) {
                let line = src[line_start..].trim_start();
                if line.starts_with("const tests = [")
                    && let Some(eq) = src[line_start..].find('[')
                {
                    let mut p = JsParser::new(&src, line_start + eq);
                    if let Ok(JsVal::Array(arr)) = p.parse_array() {
                        test_cases = arr;
                        break;
                    }
                }
            }
            files.push(WptValidationFile {
                file_name,
                test_cases,
                has_multi_builder_checks: src.contains("multi_builder_test")
                    || src.contains("validateTwoInputsFromMultipleBuilders"),
            });
        }
    }
    files.sort_by(|a, b| a.file_name.cmp(&b.file_name));
    Ok(files)
}

// ============================================================================
// Exact WPT `utils.js` precision oracle & `atol`/`rtol` cross-backend parity
// ============================================================================

#[inline]
fn f32_signed_order(v: f32) -> i64 {
    let mag = v.abs().to_bits() as i64;
    if v < 0.0 { -mag } else { mag }
}

#[inline]
fn f16_signed_order(v: f64) -> i64 {
    let bits = f64_to_f16_bits(v.abs()) as i64;
    if v < 0.0 { -bits } else { bits }
}

/// Compute exact `utils.js` ULP distance between `actual_bits_or_val` and `expected`.
pub fn ulp_distance_f64(actual: f64, expected: f64, data_type: MlOperandDataType) -> u64 {
    match data_type {
        MlOperandDataType::Float32 => {
            let a = f32_signed_order(actual as f32);
            let b = f32_signed_order(expected as f32);
            a.abs_diff(b)
        }
        MlOperandDataType::Float16 => {
            let a = f16_signed_order(actual);
            let b = f16_signed_order(expected);
            a.abs_diff(b)
        }
        MlOperandDataType::BFloat16 => {
            let a_bits = half::bf16::from_f64(actual.abs()).to_bits() as i64;
            let b_bits = half::bf16::from_f64(expected.abs()).to_bits() as i64;
            let a = if actual < 0.0 { -a_bits } else { a_bits };
            let b = if expected < 0.0 { -b_bits } else { b_bits };
            a.abs_diff(b)
        }
        MlOperandDataType::Int8
        | MlOperandDataType::Uint8
        | MlOperandDataType::Int32
        | MlOperandDataType::Uint32
        | MlOperandDataType::Int4
        | MlOperandDataType::Uint4
        | MlOperandDataType::Float8E4M3 => (actual as i64).abs_diff(expected as i64),
        MlOperandDataType::Int64 | MlOperandDataType::Uint64 => {
            (actual as i128).abs_diff(expected as i128) as u64
        }
    }
}

/// Compute WPT `utils.js` ULP tolerance budget for a parsed [`WptTestCase`].
pub fn wpt_tolerance_ulp(tc: &WptTestCase, kind: WptFileToleranceKind) -> u64 {
    if kind == WptFileToleranceKind::ZeroUlp {
        return 0;
    }
    let expected_dt = tc
        .expected_outputs
        .first()
        .map(|(_, r)| r.data_type)
        .unwrap_or(MlOperandDataType::Float32);

    match kind {
        WptFileToleranceKind::InstanceNorm => {
            return if expected_dt == MlOperandDataType::Float16 {
                8400
            } else {
                840
            };
        }
        WptFileToleranceKind::LayerNorm => {
            return if expected_dt == MlOperandDataType::Float16 {
                30
            } else {
                14
            };
        }
        WptFileToleranceKind::Gru => return 6,
        WptFileToleranceKind::Lstm => {
            return if expected_dt == MlOperandDataType::Float16 {
                10
            } else {
                3
            };
        }
        WptFileToleranceKind::Underflow => {
            if let Some(op) = tc.operators.first() {
                return match op.name.as_str() {
                    "exp" => 32,
                    "sqrt" | "mul" => 1,
                    "div" => 2,
                    _ => 0,
                };
            }
        }
        _ => {}
    }

    let mut shapes: HashMap<&str, &[u32]> = HashMap::new();
    for (name, res) in &tc.inputs {
        shapes.insert(name.as_str(), res.shape.as_slice());
    }

    let mut total: u64 = 0;
    for op in &tc.operators {
        total += match op.name.as_str() {
            "argMin" | "argMax" | "clamp" | "max" | "min" | "relu" | "concat" | "expand"
            | "gather" | "gatherElements" | "gatherND" | "identity" | "pad" | "reshape"
            | "reverse" | "scatterElements" | "scatterND" | "slice" | "split" | "tile"
            | "transpose" | "triangular" | "equal" | "notEqual" | "greater" | "greaterOrEqual"
            | "lesser" | "lesserOrEqual" | "logicalNot" | "logicalAnd" | "logicalOr"
            | "logicalXor" | "isNaN" | "isInfinite" | "where" | "maxPool2d" | "reduceMax"
            | "reduceMin" | "cast" | "quantizeLinear" | "dequantizeLinear" => 0,
            "add" | "sub" | "mul" | "prelu" => 1,
            "div" => 2,
            "pow" => 18,
            "hardSigmoid" | "linear" => 2,
            "leakyRelu" => {
                if expected_dt == MlOperandDataType::Float16 {
                    2
                } else {
                    1
                }
            }
            "softsign" => 3,
            "hardSwish" => 4,
            "batchNormalization" => 6,
            "tanh" => 16,
            "elu" | "gelu" | "softplus" | "erf" | "exp" | "log" | "sin" | "cos" | "tan" => 18,
            "sigmoid" => {
                if expected_dt == MlOperandDataType::Float16 {
                    10
                } else {
                    34
                }
            }
            "sqrt" | "reciprocal" => 1,
            "roundEven" | "ceil" | "floor" | "abs" | "neg" | "sign" => 0,
            "cumulativeSum" => {
                let in_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let shape = shapes.get(in_name).copied().unwrap_or(&[]);
                let axis = op_opt_u32(op, "axis").unwrap_or(0) as usize;
                shape.get(axis).copied().unwrap_or(1) as u64
            }
            "matmul" => {
                let a_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let shape = shapes.get(a_name).copied().unwrap_or(&[]);
                (shape.last().copied().unwrap_or(1) as u64) * 2
            }
            "gemm" => {
                let a_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let shape = shapes.get(a_name).copied().unwrap_or(&[]);
                let a_tr = op_opt_bool(op, "aTranspose").unwrap_or(false);
                let width = if a_tr {
                    shape.first().copied().unwrap_or(1)
                } else {
                    shape.get(1).copied().unwrap_or(1)
                };
                (width as u64) * 2 + 4
            }
            "conv2d" | "convTranspose2d" => {
                let in_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let f_name = op
                    .arguments
                    .get(1)
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let in_s = shapes.get(in_name).copied().unwrap_or(&[1, 1, 1, 1]);
                let f_s = shapes.get(f_name).copied().unwrap_or(&[1, 1, 1, 1]);
                let in_ch = if op_opt_str(op, "inputLayout") == Some("nhwc") {
                    in_s.get(3).copied().unwrap_or(1)
                } else {
                    in_s.get(1).copied().unwrap_or(1)
                };
                let (kh, kw) = match op_opt_str(op, "filterLayout") {
                    Some("hwio") | Some("hwoi") => (f_s[0], f_s[1]),
                    Some("ohwi") | Some("ihwo") => (f_s[1], f_s[2]),
                    _ => (f_s[2], f_s[3]),
                };
                let groups = op_opt_u32(op, "groups").unwrap_or(1).max(1);
                (kw as u64) * (kh as u64) * ((in_ch / groups) as u64) * 2
            }
            "softmax" => {
                let in_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let shape = shapes.get(in_name).copied().unwrap_or(&[]);
                let axis = op
                    .arguments
                    .get(1)
                    .and_then(|(_, v)| v.as_u32())
                    .unwrap_or(1) as usize;
                (shape.get(axis).copied().unwrap_or(1) as u64) * 3 + 3
            }
            "averagePool2d" | "l2Pool2d" => {
                let in_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let in_s = shapes.get(in_name).copied().unwrap_or(&[1, 1, 1, 1]);
                let (wh, ww) = if let Some(arr) =
                    op_opt_val(op, "windowDimensions").and_then(JsVal::as_array)
                {
                    (arr[0].as_u32().unwrap_or(1), arr[1].as_u32().unwrap_or(1))
                } else if op_opt_str(op, "layout") == Some("nhwc") {
                    (
                        in_s.get(1).copied().unwrap_or(1),
                        in_s.get(2).copied().unwrap_or(1),
                    )
                } else {
                    (
                        in_s.get(2).copied().unwrap_or(1),
                        in_s.get(3).copied().unwrap_or(1),
                    )
                };
                (wh as u64) * (ww as u64) + 2
            }
            "reduceL1" | "reduceL2" | "reduceLogSum" | "reduceLogSumExp" | "reduceMean"
            | "reduceProduct" | "reduceSum" | "reduceSumSquare" => {
                let in_name = op
                    .arguments
                    .first()
                    .and_then(|(_, v)| v.as_str())
                    .unwrap_or("");
                let in_s = shapes.get(in_name).copied().unwrap_or(&[]);
                let elems: u64 =
                    if let Some(axes) = op_opt_val(op, "axes").and_then(JsVal::as_array) {
                        axes.iter()
                            .filter_map(JsVal::as_u32)
                            .map(|ax| in_s.get(ax as usize).copied().unwrap_or(1) as u64)
                            .product()
                    } else {
                        in_s.iter().map(|&d| d as u64).product()
                    };
                match op.name.as_str() {
                    "reduceL2" => elems * 2 + 2,
                    "reduceLogSum" => elems + 18,
                    "reduceLogSumExp" => elems * 2 + 18,
                    "reduceMean" => elems + 2,
                    "reduceSumSquare" => elems * 2,
                    _ => elems,
                }
            }
            "resample2d" => {
                if op_opt_str(op, "mode") == Some("linear") {
                    if expected_dt == MlOperandDataType::Float16 {
                        10
                    } else {
                        84
                    }
                } else {
                    0
                }
            }
            _ => 16,
        };
    }
    total
}

/// Assert WPT expected outputs against actual backend byte buffers using the suite's tolerance kind
/// (supports both ULP metrics and `getErfPrecisionTolerance` ATOL metrics).
pub fn assert_wpt_results_with_kind(
    tc: &WptTestCase,
    actual_outputs: &[(String, Vec<u8>)],
    kind: WptFileToleranceKind,
) -> Result<(), WptError> {
    if kind == WptFileToleranceKind::ErfAtol {
        for (out_name, expected) in &tc.expected_outputs {
            let actual_bytes = actual_outputs
                .iter()
                .find(|(n, _)| n == out_name)
                .map(|(_, b)| b.as_slice())
                .ok_or_else(|| WptError::Assertion(format!("missing output '{out_name}'")))?;
            let elem_count: usize = expected
                .shape
                .iter()
                .map(|&d| d as usize)
                .product::<usize>()
                .max(1);
            let expected_byte_len = expected
                .data_type
                .byte_len_for_elements(elem_count)
                .unwrap_or(0);
            if actual_bytes.len() < expected_byte_len {
                return Err(WptError::Assertion(format!(
                    "[{}] output '{out_name}' byte length {} < expected {expected_byte_len}",
                    tc.name,
                    actual_bytes.len(),
                )));
            }
            let actual_vals = decode_to_f64_values(expected.data_type, actual_bytes, elem_count);
            let exp_vals = expected.data.to_expected_f64(&expected.shape);
            let atol = if expected.data_type == MlOperandDataType::Float16 {
                1.0 / 512.0
            } else {
                1.0 / 1024.0
            };
            for (i, (&a, &e)) in actual_vals.iter().zip(exp_vals.iter()).enumerate() {
                if a.is_nan() && e.is_nan() {
                    continue;
                }
                if a.is_infinite() && e.is_infinite() && a.signum() == e.signum() {
                    continue;
                }
                let diff = (a - e).abs();
                if !diff.is_finite() || diff > atol {
                    return Err(WptError::Assertion(format!(
                        "[{}] output '{out_name}'[{i}] actual={a} expected={e} diff={diff} > atol={atol}",
                        tc.name
                    )));
                }
            }
        }
        return Ok(());
    }
    let tol = wpt_tolerance_ulp(tc, kind);
    assert_wpt_results_equal(tc, actual_outputs, tol)
}

/// Assert WPT expected outputs against actual backend byte buffers using exact `utils.js` rules.
pub fn assert_wpt_results_equal(
    tc: &WptTestCase,
    actual_outputs: &[(String, Vec<u8>)],
    tolerance_ulp: u64,
) -> Result<(), WptError> {
    for (out_name, expected) in &tc.expected_outputs {
        let actual_bytes = actual_outputs
            .iter()
            .find(|(n, _)| n == out_name)
            .map(|(_, b)| b.as_slice())
            .ok_or_else(|| WptError::Assertion(format!("missing output '{out_name}'")))?;

        let elem_count: usize = expected
            .shape
            .iter()
            .map(|&d| d as usize)
            .product::<usize>()
            .max(1);
        let expected_byte_len = expected
            .data_type
            .byte_len_for_elements(elem_count)
            .unwrap_or(0);
        if actual_bytes.len() < expected_byte_len {
            return Err(WptError::Assertion(format!(
                "[{}] output '{out_name}' byte length {} < expected {expected_byte_len} ({:?}, shape={:?})",
                tc.name,
                actual_bytes.len(),
                expected.data_type,
                expected.shape
            )));
        }

        if matches!(
            expected.data_type,
            MlOperandDataType::Int64 | MlOperandDataType::Uint64
        ) {
            let exp_i = expected.data.to_expected_i128(&expected.shape);
            let actual_i: Vec<i128> = (0..elem_count.min(exp_i.len()))
                .map(|i| {
                    let off = i * 8;
                    if expected.data_type == MlOperandDataType::Int64 {
                        i64::from_le_bytes(actual_bytes[off..off + 8].try_into().unwrap()) as i128
                    } else {
                        u64::from_le_bytes(actual_bytes[off..off + 8].try_into().unwrap()) as i128
                    }
                })
                .collect();
            for (i, (&a, &e)) in actual_i.iter().zip(exp_i.iter()).enumerate() {
                let dist = a.abs_diff(e) as u64;
                if dist > tolerance_ulp {
                    return Err(WptError::Assertion(format!(
                        "[{}] output '{out_name}'[{i}] actual {a} vs expected {e} (dist {dist} > {tolerance_ulp})",
                        tc.name
                    )));
                }
            }
            continue;
        }

        let mut actual_vals = decode_to_f64_values(expected.data_type, actual_bytes, elem_count);
        let exp_vals = expected.data.to_expected_f64(&expected.shape);
        if actual_vals.len() > exp_vals.len() {
            actual_vals.truncate(exp_vals.len());
        }
        if actual_vals.len() != exp_vals.len() {
            return Err(WptError::Assertion(format!(
                "[{}] output '{out_name}' length mismatch: {} vs {}",
                tc.name,
                actual_vals.len(),
                exp_vals.len()
            )));
        }

        for (i, (&a_raw, &e_raw)) in actual_vals.iter().zip(exp_vals.iter()).enumerate() {
            let a = if expected.data_type == MlOperandDataType::Float16 {
                f16_bits_to_f32(f64_to_f16_bits(a_raw)) as f64
            } else {
                a_raw
            };
            if a.is_nan() || e_raw.is_nan() {
                if a.is_nan() != e_raw.is_nan() {
                    return Err(WptError::Assertion(format!(
                        "[{}] output '{out_name}'[{i}] NaN mismatch: actual={a} expected={e_raw}",
                        tc.name
                    )));
                }
                continue;
            }
            if expected.data_type == MlOperandDataType::Float32
                || expected.data_type == MlOperandDataType::Float16
            {
                let e_rounded = if expected.data_type == MlOperandDataType::Float32 {
                    (e_raw as f32) as f64
                } else {
                    f16_bits_to_f32(f64_to_f16_bits(e_raw)) as f64
                };
                if a.is_finite() != e_rounded.is_finite() {
                    return Err(WptError::Assertion(format!(
                        "[{}] output '{out_name}'[{i}] finite/infinite mismatch: actual={a} expected={e_raw}",
                        tc.name
                    )));
                }
            }
            let dist = ulp_distance_f64(a, e_raw, expected.data_type);
            if dist > tolerance_ulp {
                return Err(WptError::Assertion(format!(
                    "[{}] output '{out_name}'[{i}] actual={a} expected={e_raw} ulp={dist} > tol={tolerance_ulp}",
                    tc.name
                )));
            }
        }
    }
    Ok(())
}

/// Cross-backend `atol`/`rtol` parity check (`webnn-cpu` vs `webnn-etalon`).
pub fn assert_parity_atol_rtol(
    cpu_bytes: &[u8],
    gpu_bytes: &[u8],
    data_type: MlOperandDataType,
    element_count: usize,
    atol: f64,
    rtol: f64,
) -> Result<(), WptError> {
    if cpu_bytes.len() != gpu_bytes.len() {
        return Err(WptError::Assertion(format!(
            "parity byte length mismatch: cpu={} gpu={}",
            cpu_bytes.len(),
            gpu_bytes.len()
        )));
    }
    if data_type.is_integer() {
        if cpu_bytes != gpu_bytes {
            return Err(WptError::Assertion(format!(
                "integer parity mismatch for {data_type:?}"
            )));
        }
        return Ok(());
    }
    let cpu = decode_to_f64_values(data_type, cpu_bytes, element_count);
    let gpu = decode_to_f64_values(data_type, gpu_bytes, element_count);
    for (i, (&c, &g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        if c.is_nan() && g.is_nan() {
            continue;
        }
        if c.is_infinite() && g.is_infinite() && c.signum() == g.signum() {
            continue;
        }
        let diff = (c - g).abs();
        let bound = atol + rtol * g.abs();
        if !diff.is_finite() || diff > bound {
            return Err(WptError::Assertion(format!(
                "parity mismatch at [{i}]: cpu={c} gpu={g} diff={diff} > bound={bound}"
            )));
        }
    }
    Ok(())
}

/// Check if `limits` supports running `tc` (mirrors `utils.js:validateContextSupportsGraph`).
pub fn test_supported_by_limits(tc: &WptTestCase, limits: &MlOpSupportLimits) -> bool {
    for (_, res) in &tc.inputs {
        let desc = MlOperandDescriptor::new(res.data_type, res.shape.clone());
        let ok = if res.constant {
            limits.constant.supports(&desc)
        } else {
            limits.input.supports(&desc)
        };
        if !ok {
            return false;
        }
    }
    for (_, res) in &tc.expected_outputs {
        let desc = MlOperandDescriptor::new(res.data_type, res.shape.clone());
        if !limits.output.supports(&desc) {
            return false;
        }
    }
    true
}

pub type BuiltWptGraph = (crate::builder::MlGraph, Vec<(String, Vec<u8>)>);

/// Construct an [`MlGraphBuilder`] graph from a parsed [`WptTestCase`] and return built graph + input byte pairs.
pub fn build_wpt_graph(
    ctx: &std::sync::Arc<MlContext>,
    tc: &WptTestCase,
) -> Result<BuiltWptGraph, WptError> {
    let mut builder = MlGraphBuilder::new(std::sync::Arc::clone(ctx));
    let mut operands: HashMap<String, MlOperandHandle> = HashMap::new();
    let mut runtime_inputs: Vec<(String, Vec<u8>)> = Vec::new();

    // Create inputs/constants lazily in order of appearance, or up front:
    // Note: in WPT some unused constants don't exist; inputs in tc.inputs are all used or referenced.
    for (name, res) in &tc.inputs {
        let desc = MlOperandDescriptor::new(res.data_type, res.shape.clone());
        let bytes = res.data.to_bytes(res.data_type, &res.shape);
        if res.constant {
            let h = builder
                .constant(desc, &bytes)
                .map_err(|e| WptError::Build(format!("[{}] const {name}: {e}", tc.name)))?;
            operands.insert(name.clone(), h);
        } else {
            let h = builder
                .input(name, desc)
                .map_err(|e| WptError::Build(format!("[{}] input {name}: {e}", tc.name)))?;
            operands.insert(name.clone(), h);
            runtime_inputs.push((name.clone(), bytes));
        }
    }

    for op in &tc.operators {
        let res = apply_wpt_operator(&mut builder, &operands, op, &tc.name)?;
        if res.len() != op.outputs.len() {
            return Err(WptError::Build(format!(
                "[{}] op '{}' produced {} outputs, expected {}",
                tc.name,
                op.name,
                res.len(),
                op.outputs.len()
            )));
        }
        for (out_name, handle) in op.outputs.iter().zip(res) {
            operands.insert(out_name.clone(), handle);
        }
    }

    let mut out_refs: Vec<(&str, &MlOperandHandle)> = Vec::with_capacity(tc.expected_outputs.len());
    for (name, _) in &tc.expected_outputs {
        let h = operands.get(name.as_str()).ok_or_else(|| {
            WptError::Build(format!("[{}] missing output operand '{name}'", tc.name))
        })?;
        out_refs.push((name.as_str(), h));
    }

    let graph = builder
        .build(&out_refs)
        .map_err(|e| WptError::Build(format!("[{}] build: {e}", tc.name)))?;
    Ok((graph, runtime_inputs))
}

fn op_arg_operand<'a>(
    operands: &'a HashMap<String, MlOperandHandle>,
    op: &WptOperatorCall,
    idx: usize,
    tc_name: &str,
) -> Result<&'a MlOperandHandle, WptError> {
    let (_, val) = op
        .arguments
        .get(idx)
        .ok_or_else(|| WptError::Build(format!("[{tc_name}] missing arg {idx} for {}", op.name)))?;
    let name = val.as_str().ok_or_else(|| {
        WptError::Build(format!("[{tc_name}] arg {idx} not string for {}", op.name))
    })?;
    operands
        .get(name)
        .ok_or_else(|| WptError::Build(format!("[{tc_name}] unknown operand '{name}'")))
}

fn op_opt_val<'a>(op: &'a WptOperatorCall, key: &str) -> Option<&'a JsVal> {
    for (k, v) in &op.arguments {
        if k == "options" {
            if let Some(found) = v.get(key) {
                return Some(found);
            }
        } else if k == key {
            return Some(v);
        }
    }
    None
}

fn op_opt_u32(op: &WptOperatorCall, key: &str) -> Option<u32> {
    op_opt_val(op, key).and_then(JsVal::as_u32)
}

fn op_opt_f32(op: &WptOperatorCall, key: &str) -> Option<f32> {
    op_opt_val(op, key)
        .and_then(JsVal::as_f64)
        .map(|v| v as f32)
}

fn op_opt_bool(op: &WptOperatorCall, key: &str) -> Option<bool> {
    op_opt_val(op, key).and_then(JsVal::as_bool)
}

fn op_opt_str<'a>(op: &'a WptOperatorCall, key: &str) -> Option<&'a str> {
    op_opt_val(op, key).and_then(JsVal::as_str)
}

fn op_opt_operand<'a>(
    operands: &'a HashMap<String, MlOperandHandle>,
    op: &WptOperatorCall,
    key: &str,
) -> Option<&'a MlOperandHandle> {
    op_opt_str(op, key).and_then(|name| operands.get(name))
}

fn op_opt_u32_vec(op: &WptOperatorCall, key: &str) -> Option<Vec<u32>> {
    op_opt_val(op, key)
        .and_then(JsVal::as_array)
        .map(|arr| arr.iter().filter_map(JsVal::as_u32).collect())
}

fn parse_activation(s: &str) -> MlRecurrentNetworkActivation {
    match s {
        "relu" => MlRecurrentNetworkActivation::Relu,
        "sigmoid" => MlRecurrentNetworkActivation::Sigmoid,
        _ => MlRecurrentNetworkActivation::Tanh,
    }
}

fn apply_wpt_operator(
    b: &mut MlGraphBuilder,
    operands: &HashMap<String, MlOperandHandle>,
    op: &WptOperatorCall,
    tc_name: &str,
) -> Result<Vec<MlOperandHandle>, WptError> {
    let lbl = op.name.as_str();
    let map_err = |e| WptError::Build(format!("[{tc_name}] {lbl}: {e}"));

    let one = |r: Result<MlOperandHandle, _>| r.map(|h| vec![h]).map_err(map_err);

    match op.name.as_str() {
        "add" => one(b.add(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "sub" => one(b.sub(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "mul" => one(b.mul(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "div" => one(b.div(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "max" => one(b.max(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "min" => one(b.min(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "pow" => one(b.pow(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "equal" => one(b.equal(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "notEqual" => one(b.not_equal(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "greater" => one(b.greater(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "greaterOrEqual" => one(b.greater_or_equal(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "lesser" => one(b.lesser(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "lesserOrEqual" => one(b.lesser_or_equal(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "logicalNot" => one(b.logical_not(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "logicalAnd" => one(b.logical_and(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "logicalOr" => one(b.logical_or(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "logicalXor" => one(b.logical_xor(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "isNaN" => one(b.is_nan(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "isInfinite" => one(b.is_infinite(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "where" => one(b.where_op(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            op_arg_operand(operands, op, 2, tc_name)?,
            lbl,
        )),
        "abs" => one(b.abs(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "ceil" => one(b.ceil(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "cos" => one(b.cos(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "erf" => one(b.erf(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "exp" => one(b.exp(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "floor" => one(b.floor(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "identity" => one(b.identity(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "log" => one(b.log(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "neg" => one(b.neg(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "reciprocal" => one(b.reciprocal(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "roundEven" => one(b.round_even(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "sign" => one(b.sign(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "sin" => one(b.sin(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "sqrt" => one(b.sqrt(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "tan" => one(b.tan(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "clamp" => {
            let x = op_arg_operand(operands, op, 0, tc_name)?;
            let mut min_f64 = None;
            let mut min_bi = None;
            if let Some(v) = op_opt_val(op, "minValue") {
                match v {
                    JsVal::BigInt(i) => min_bi = Some(*i),
                    _ => min_f64 = v.as_f64(),
                }
            }
            let mut max_f64 = None;
            let mut max_bi = None;
            if let Some(v) = op_opt_val(op, "maxValue") {
                match v {
                    JsVal::BigInt(i) => max_bi = Some(*i),
                    _ => max_f64 = v.as_f64(),
                }
            }
            one(b.clamp_ml_number(x, min_f64, max_f64, min_bi, max_bi, lbl))
        }
        "elu" => {
            let x = op_arg_operand(operands, op, 0, tc_name)?;
            let opts = EluOptions {
                alpha: op_opt_f32(op, "alpha").unwrap_or(1.0),
            };
            one(b.elu(x, opts, lbl))
        }
        "gelu" => one(b.gelu(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "hardSigmoid" => {
            let x = op_arg_operand(operands, op, 0, tc_name)?;
            let opts = HardSigmoidOptions {
                alpha: op_opt_f32(op, "alpha").unwrap_or(0.2),
                beta: op_opt_f32(op, "beta").unwrap_or(0.5),
            };
            one(b.hard_sigmoid(x, opts, lbl))
        }
        "hardSwish" => one(b.hard_swish(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "leakyRelu" => {
            let x = op_arg_operand(operands, op, 0, tc_name)?;
            let opts = LeakyReluOptions {
                alpha: op_opt_f32(op, "alpha").unwrap_or(0.01),
            };
            one(b.leaky_relu(x, opts, lbl))
        }
        "linear" => {
            let x = op_arg_operand(operands, op, 0, tc_name)?;
            let opts = LinearOptions {
                alpha: op_opt_f32(op, "alpha").unwrap_or(1.0),
                beta: op_opt_f32(op, "beta").unwrap_or(0.0),
            };
            one(b.linear(x, opts, lbl))
        }
        "prelu" => one(b.prelu(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "relu" => one(b.relu(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "sigmoid" => one(b.sigmoid(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "softplus" => one(b.softplus(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "softsign" => one(b.softsign(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "tanh" => one(b.tanh(op_arg_operand(operands, op, 0, tc_name)?, lbl)),
        "matmul" => one(b.matmul(
            op_arg_operand(operands, op, 0, tc_name)?,
            op_arg_operand(operands, op, 1, tc_name)?,
            lbl,
        )),
        "gemm" => {
            let a_op = op_arg_operand(operands, op, 0, tc_name)?;
            let b_op = op_arg_operand(operands, op, 1, tc_name)?;
            let c_op = op_opt_operand(operands, op, "c");
            let opts = GemmOptions {
                alpha: op_opt_f32(op, "alpha").unwrap_or(1.0),
                beta: op_opt_f32(op, "beta").unwrap_or(1.0),
                a_transpose: op_opt_bool(op, "aTranspose").unwrap_or(false),
                b_transpose: op_opt_bool(op, "bTranspose").unwrap_or(false),
                has_c: c_op.is_some(),
            };
            one(b.gemm(a_op, b_op, c_op, opts, lbl))
        }
        "conv2d" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let flt = op_arg_operand(operands, op, 1, tc_name)?;
            let bias = op_opt_operand(operands, op, "bias");
            let mut opts = Conv2dOptions::default();
            if let Some(p) = op_opt_u32_vec(op, "padding")
                && p.len() == 4
            {
                opts.padding = [p[0], p[1], p[2], p[3]];
            }
            if let Some(s) = op_opt_u32_vec(op, "strides")
                && s.len() == 2
            {
                opts.strides = [s[0], s[1]];
            }
            if let Some(d) = op_opt_u32_vec(op, "dilations")
                && d.len() == 2
            {
                opts.dilations = [d[0], d[1]];
            }
            if let Some(g) = op_opt_u32(op, "groups") {
                opts.groups = g;
            }
            if op_opt_str(op, "inputLayout") == Some("nhwc") {
                opts.input_layout = MlInputOperandLayout::Nhwc;
            }
            opts.filter_layout = match op_opt_str(op, "filterLayout") {
                Some("hwio") => MlConv2dFilterOperandLayout::Hwio,
                Some("ohwi") => MlConv2dFilterOperandLayout::Ohwi,
                Some("ihwo") => MlConv2dFilterOperandLayout::Ihwo,
                _ => MlConv2dFilterOperandLayout::Oihw,
            };
            one(b.conv2d(inp, flt, bias, opts, lbl))
        }
        "convTranspose2d" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let flt = op_arg_operand(operands, op, 1, tc_name)?;
            let bias = op_opt_operand(operands, op, "bias");
            let mut opts = ConvTranspose2dOptions::default();
            if let Some(p) = op_opt_u32_vec(op, "padding")
                && p.len() == 4
            {
                opts.padding = [p[0], p[1], p[2], p[3]];
            }
            if let Some(s) = op_opt_u32_vec(op, "strides")
                && s.len() == 2
            {
                opts.strides = [s[0], s[1]];
            }
            if let Some(d) = op_opt_u32_vec(op, "dilations")
                && d.len() == 2
            {
                opts.dilations = [d[0], d[1]];
            }
            if let Some(opad) = op_opt_u32_vec(op, "outputPadding")
                && opad.len() == 2
            {
                opts.output_padding = [opad[0], opad[1]];
            }
            if let Some(os) = op_opt_u32_vec(op, "outputSizes")
                && os.len() == 2
            {
                opts.output_sizes = Some([os[0], os[1]]);
            }
            if let Some(g) = op_opt_u32(op, "groups") {
                opts.groups = g;
            }
            if op_opt_str(op, "inputLayout") == Some("nhwc") {
                opts.input_layout = MlInputOperandLayout::Nhwc;
            }
            opts.filter_layout = match op_opt_str(op, "filterLayout") {
                Some("hwoi") => MlConvTranspose2dFilterOperandLayout::Hwoi,
                Some("ohwi") => MlConvTranspose2dFilterOperandLayout::Ohwi,
                _ => MlConvTranspose2dFilterOperandLayout::Iohw,
            };
            one(b.conv_transpose2d(inp, flt, bias, opts, lbl))
        }
        "averagePool2d" | "l2Pool2d" | "maxPool2d" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let mut opts = Pool2dOptions::default();
            if let Some(w) = op_opt_u32_vec(op, "windowDimensions")
                && w.len() == 2
            {
                opts.window_dimensions = Some([w[0], w[1]]);
            }
            if let Some(p) = op_opt_u32_vec(op, "padding")
                && p.len() == 4
            {
                opts.padding = [p[0], p[1], p[2], p[3]];
            }
            if let Some(s) = op_opt_u32_vec(op, "strides")
                && s.len() == 2
            {
                opts.strides = [s[0], s[1]];
            }
            if let Some(d) = op_opt_u32_vec(op, "dilations")
                && d.len() == 2
            {
                opts.dilations = [d[0], d[1]];
            }
            if op_opt_str(op, "layout") == Some("nhwc") {
                opts.layout = MlInputOperandLayout::Nhwc;
            }
            if op_opt_str(op, "roundingType") == Some("ceil")
                || op_opt_str(op, "outputShapeRounding") == Some("ceil")
            {
                opts.rounding_type = MlRoundingType::Ceil;
            }
            if let Some(os) = op_opt_u32_vec(op, "outputSizes")
                && os.len() == 2
            {
                opts.output_sizes = Some([os[0], os[1]]);
            }
            match op.name.as_str() {
                "averagePool2d" => one(b.average_pool2d(inp, opts, lbl)),
                "l2Pool2d" => one(b.l2_pool2d(inp, opts, lbl)),
                _ => one(b.max_pool2d(inp, opts, lbl)),
            }
        }
        "batchNormalization" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let mean = op_arg_operand(operands, op, 1, tc_name)?;
            let var = op_arg_operand(operands, op, 2, tc_name)?;
            let scale = op_opt_operand(operands, op, "scale");
            let bias = op_opt_operand(operands, op, "bias");
            let opts = BatchNormalizationOptions {
                axis: op_opt_u32(op, "axis").unwrap_or(1),
                epsilon: op_opt_f32(op, "epsilon").unwrap_or(1e-5),
                has_scale: scale.is_some(),
                has_bias: bias.is_some(),
            };
            one(b.batch_normalization(inp, mean, var, scale, bias, opts, lbl))
        }
        "instanceNormalization" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let scale = op_opt_operand(operands, op, "scale");
            let bias = op_opt_operand(operands, op, "bias");
            let opts = InstanceNormalizationOptions {
                layout: if op_opt_str(op, "layout") == Some("nhwc") {
                    MlInputOperandLayout::Nhwc
                } else {
                    MlInputOperandLayout::Nchw
                },
                epsilon: op_opt_f32(op, "epsilon").unwrap_or(1e-5),
                has_scale: scale.is_some(),
                has_bias: bias.is_some(),
            };
            one(b.instance_normalization(inp, scale, bias, opts, lbl))
        }
        "layerNormalization" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let scale = op_opt_operand(operands, op, "scale");
            let bias = op_opt_operand(operands, op, "bias");
            let axes = op_opt_u32_vec(op, "axes").unwrap_or_else(|| {
                if inp.rank() > 1 {
                    (1..inp.rank() as u32).collect()
                } else {
                    vec![]
                }
            });
            let opts = LayerNormalizationOptions {
                axes,
                epsilon: op_opt_f32(op, "epsilon").unwrap_or(1e-5),
                has_scale: scale.is_some(),
                has_bias: bias.is_some(),
            };
            one(b.layer_normalization(inp, scale, bias, opts, lbl))
        }
        "softmax" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let axis = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            one(b.softmax(inp, axis, lbl))
        }
        "argMin" | "argMax" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let axis = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(0);
            let keep_dimensions = op_opt_bool(op, "keepDimensions").unwrap_or(false);
            let output_data_type = op_opt_str(op, "outputDataType")
                .and_then(MlOperandDataType::from_w3c_name)
                .unwrap_or(MlOperandDataType::Int32);
            let opts = ArgMinMaxOptions {
                axis,
                keep_dimensions,
                output_data_type,
            };
            if op.name == "argMin" {
                one(b.arg_min(inp, axis, opts, lbl))
            } else {
                one(b.arg_max(inp, axis, opts, lbl))
            }
        }
        "cumulativeSum" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let axis = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(0);
            let exclusive = op_opt_bool(op, "exclusive").unwrap_or(false);
            let reversed = op_opt_bool(op, "reversed").unwrap_or(false);
            one(b.cumulative_sum(inp, axis, exclusive, reversed, lbl))
        }
        "reduceL1" | "reduceL2" | "reduceLogSum" | "reduceLogSumExp" | "reduceMax"
        | "reduceMean" | "reduceMin" | "reduceProduct" | "reduceSum" | "reduceSumSquare" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let axes =
                op_opt_u32_vec(op, "axes").unwrap_or_else(|| (0..inp.rank() as u32).collect());
            let keep_dimensions = op_opt_bool(op, "keepDimensions").unwrap_or(false);
            let opts = ReduceOptions {
                axes,
                keep_dimensions,
            };
            match op.name.as_str() {
                "reduceL1" => one(b.reduce_l1(inp, opts, lbl)),
                "reduceL2" => one(b.reduce_l2(inp, opts, lbl)),
                "reduceLogSum" => one(b.reduce_log_sum(inp, opts, lbl)),
                "reduceLogSumExp" => one(b.reduce_log_sum_exp(inp, opts, lbl)),
                "reduceMax" => one(b.reduce_max(inp, opts, lbl)),
                "reduceMean" => one(b.reduce_mean(inp, opts, lbl)),
                "reduceMin" => one(b.reduce_min(inp, opts, lbl)),
                "reduceProduct" => one(b.reduce_product(inp, opts, lbl)),
                "reduceSum" => one(b.reduce_sum(inp, opts, lbl)),
                _ => one(b.reduce_sum_square(inp, opts, lbl)),
            }
        }
        "cast" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let dt_str = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_str())
                .ok_or_else(|| WptError::Build(format!("[{tc_name}] cast missing target type")))?;
            let to = MlOperandDataType::from_w3c_name(dt_str).ok_or_else(|| {
                WptError::Build(format!("[{tc_name}] cast unknown type {dt_str}"))
            })?;
            one(b.cast(inp, to, lbl))
        }
        "concat" => {
            let names = op
                .arguments
                .first()
                .and_then(|(_, v)| v.as_array())
                .ok_or_else(|| WptError::Build(format!("[{tc_name}] concat missing inputs")))?;
            let mut hs = Vec::with_capacity(names.len());
            for n in names {
                let s = n
                    .as_str()
                    .ok_or_else(|| WptError::Build("concat name not str".into()))?;
                hs.push(
                    operands
                        .get(s)
                        .ok_or_else(|| WptError::Build(format!("unknown concat input {s}")))?,
                );
            }
            let axis = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(0);
            one(b.concat(&hs, axis, lbl))
        }
        "expand" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let new_shape: Vec<u32> = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            one(b.expand(inp, &new_shape, lbl))
        }
        "gather" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let idx = op_arg_operand(operands, op, 1, tc_name)?;
            let opts = GatherOptions {
                axis: op_opt_u32(op, "axis").unwrap_or(0),
            };
            one(b.gather(inp, idx, opts, lbl))
        }
        "gatherElements" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let idx = op_arg_operand(operands, op, 1, tc_name)?;
            let opts = GatherOptions {
                axis: op_opt_u32(op, "axis").unwrap_or(0),
            };
            one(b.gather_elements(inp, idx, opts, lbl))
        }
        "gatherND" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let idx = op_arg_operand(operands, op, 1, tc_name)?;
            one(b.gather_nd(inp, idx, lbl))
        }
        "pad" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let beg: Vec<u32> = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            let end: Vec<u32> = op
                .arguments
                .get(2)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            let mode = match op_opt_str(op, "mode") {
                Some("edge") => MlPaddingMode::Edge,
                Some("reflection") => MlPaddingMode::Reflection,
                Some("symmetric") => MlPaddingMode::Symmetric,
                _ => MlPaddingMode::Constant,
            };
            let value = op_opt_val(op, "value")
                .and_then(JsVal::as_f64)
                .unwrap_or(0.0);
            one(b.pad(
                inp,
                PadOptions {
                    beginning_padding: beg,
                    ending_padding: end,
                    mode,
                    value,
                },
                lbl,
            ))
        }
        "resample2d" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let mode = if op_opt_str(op, "mode") == Some("linear") {
                MlInterpolationMode::Linear
            } else {
                MlInterpolationMode::NearestNeighbor
            };
            let scales = op_opt_val(op, "scales")
                .and_then(JsVal::as_array)
                .and_then(|a| Some([a.first()?.as_f64()? as f32, a.get(1)?.as_f64()? as f32]));
            let sizes = op_opt_u32_vec(op, "sizes").and_then(|v| {
                if v.len() == 2 {
                    Some([v[0], v[1]])
                } else {
                    None
                }
            });
            let axes = op_opt_u32_vec(op, "axes")
                .and_then(|v| {
                    if v.len() == 2 {
                        Some([v[0], v[1]])
                    } else {
                        None
                    }
                })
                .unwrap_or([2, 3]);
            one(b.resample2d(
                inp,
                Resample2dOptions {
                    mode,
                    scales,
                    sizes,
                    axes,
                },
                lbl,
            ))
        }
        "reshape" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let new_shape: Vec<u32> = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            one(b.reshape(inp, &new_shape, lbl))
        }
        "reverse" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let axes =
                op_opt_u32_vec(op, "axes").unwrap_or_else(|| (0..inp.rank() as u32).collect());
            one(b.reverse(inp, ReverseOptions { axes }, lbl))
        }
        "scatterElements" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let idx = op_arg_operand(operands, op, 1, tc_name)?;
            let upd = op_arg_operand(operands, op, 2, tc_name)?;
            let opts = ScatterOptions {
                axis: op_opt_u32(op, "axis").unwrap_or(0),
            };
            one(b.scatter_elements(inp, idx, upd, opts, lbl))
        }
        "scatterND" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let idx = op_arg_operand(operands, op, 1, tc_name)?;
            let upd = op_arg_operand(operands, op, 2, tc_name)?;
            one(b.scatter_nd(inp, idx, upd, lbl))
        }
        "slice" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let starts: Vec<u32> = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            let sizes: Vec<u32> = op
                .arguments
                .get(2)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            let strides = op_opt_u32_vec(op, "strides").unwrap_or_else(|| vec![1u32; starts.len()]);
            one(b.slice(
                inp,
                SliceOptions {
                    starts,
                    sizes,
                    strides,
                },
                lbl,
            ))
        }
        "split" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let splits = match op.arguments.get(1).map(|(_, v)| v) {
                Some(JsVal::Array(arr)) => arr.iter().filter_map(JsVal::as_u32).collect(),
                Some(v) => vec![v.as_u32().unwrap_or(1)],
                None => vec![1],
            };
            let axis = op_opt_u32(op, "axis").unwrap_or(0);
            b.split(inp, SplitOptions { splits, axis }, lbl)
                .map_err(map_err)
        }
        "tile" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let reps: Vec<u32> = op
                .arguments
                .get(1)
                .and_then(|(_, v)| v.as_array())
                .map(|a| a.iter().filter_map(JsVal::as_u32).collect())
                .unwrap_or_default();
            one(b.tile(inp, reps, lbl))
        }
        "transpose" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let opts =
                op_opt_u32_vec(op, "permutation").map(|p| TransposeOptions { permutation: p });
            one(b.transpose(inp, opts, lbl))
        }
        "triangular" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let upper = op_opt_bool(op, "upper").unwrap_or(true);
            let diagonal = op_opt_val(op, "diagonal")
                .and_then(JsVal::as_i64)
                .unwrap_or(0) as i32;
            one(b.triangular(inp, TriangularOptions { upper, diagonal }, lbl))
        }
        "quantizeLinear" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let scale = op_arg_operand(operands, op, 1, tc_name)?;
            let zp = op_arg_operand(operands, op, 2, tc_name)?;
            one(b.quantize_linear(inp, scale, zp, lbl))
        }
        "dequantizeLinear" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let scale = op_arg_operand(operands, op, 1, tc_name)?;
            let zp = op_arg_operand(operands, op, 2, tc_name)?;
            one(b.dequantize_linear(inp, scale, zp, lbl))
        }
        "gru" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let w = op_arg_operand(operands, op, 1, tc_name)?;
            let rw = op_arg_operand(operands, op, 2, tc_name)?;
            let steps = op
                .arguments
                .get(3)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            let hidden_size = op
                .arguments
                .get(4)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            let bias = op_opt_operand(operands, op, "bias");
            let rbias = op_opt_operand(operands, op, "recurrentBias");
            let h0 = op_opt_operand(operands, op, "initialHiddenState");
            let acts = op_opt_val(op, "activations")
                .and_then(JsVal::as_array)
                .map(|a| {
                    [
                        a.first()
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Sigmoid),
                        a.get(1)
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Tanh),
                    ]
                })
                .unwrap_or([
                    MlRecurrentNetworkActivation::Sigmoid,
                    MlRecurrentNetworkActivation::Tanh,
                ]);
            let opts = GruOptions {
                steps,
                hidden_size,
                has_bias: bias.is_some(),
                has_recurrent_bias: rbias.is_some(),
                has_initial_hidden_state: h0.is_some(),
                reset_after: op_opt_bool(op, "resetAfter").unwrap_or(true),
                return_sequence: op_opt_bool(op, "returnSequence").unwrap_or(false),
                direction: match op_opt_str(op, "direction") {
                    Some("backward") => MlRecurrentNetworkDirection::Backward,
                    Some("both") => MlRecurrentNetworkDirection::Both,
                    _ => MlRecurrentNetworkDirection::Forward,
                },
                layout: if op_opt_str(op, "layout") == Some("rzn") {
                    MlGruWeightLayout::Rzn
                } else {
                    MlGruWeightLayout::Zrn
                },
                activations: acts,
            };
            b.gru(inp, w, rw, bias, rbias, h0, opts, lbl)
                .map_err(map_err)
        }
        "gruCell" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let w = op_arg_operand(operands, op, 1, tc_name)?;
            let rw = op_arg_operand(operands, op, 2, tc_name)?;
            let h = op_arg_operand(operands, op, 3, tc_name)?;
            let hidden_size = op
                .arguments
                .get(4)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            let bias = op_opt_operand(operands, op, "bias");
            let rbias = op_opt_operand(operands, op, "recurrentBias");
            let acts = op_opt_val(op, "activations")
                .and_then(JsVal::as_array)
                .map(|a| {
                    [
                        a.first()
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Sigmoid),
                        a.get(1)
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Tanh),
                    ]
                })
                .unwrap_or([
                    MlRecurrentNetworkActivation::Sigmoid,
                    MlRecurrentNetworkActivation::Tanh,
                ]);
            let opts = GruCellOptions {
                hidden_size,
                has_bias: bias.is_some(),
                has_recurrent_bias: rbias.is_some(),
                reset_after: op_opt_bool(op, "resetAfter").unwrap_or(true),
                layout: if op_opt_str(op, "layout") == Some("rzn") {
                    MlGruWeightLayout::Rzn
                } else {
                    MlGruWeightLayout::Zrn
                },
                activations: acts,
            };
            one(b.gru_cell(inp, w, rw, h, bias, rbias, opts, lbl))
        }
        "lstm" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let w = op_arg_operand(operands, op, 1, tc_name)?;
            let rw = op_arg_operand(operands, op, 2, tc_name)?;
            let steps = op
                .arguments
                .get(3)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            let hidden_size = op
                .arguments
                .get(4)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            let bias = op_opt_operand(operands, op, "bias");
            let rbias = op_opt_operand(operands, op, "recurrentBias");
            let pw = op_opt_operand(operands, op, "peepholeWeight");
            let h0 = op_opt_operand(operands, op, "initialHiddenState");
            let c0 = op_opt_operand(operands, op, "initialCellState");
            let acts = op_opt_val(op, "activations")
                .and_then(JsVal::as_array)
                .map(|a| {
                    [
                        a.first()
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Sigmoid),
                        a.get(1)
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Tanh),
                        a.get(2)
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Tanh),
                    ]
                })
                .unwrap_or([
                    MlRecurrentNetworkActivation::Sigmoid,
                    MlRecurrentNetworkActivation::Tanh,
                    MlRecurrentNetworkActivation::Tanh,
                ]);
            let opts = LstmOptions {
                steps,
                hidden_size,
                has_bias: bias.is_some(),
                has_recurrent_bias: rbias.is_some(),
                has_peephole_weight: pw.is_some(),
                has_initial_hidden_state: h0.is_some(),
                has_initial_cell_state: c0.is_some(),
                return_sequence: op_opt_bool(op, "returnSequence").unwrap_or(false),
                direction: match op_opt_str(op, "direction") {
                    Some("backward") => MlRecurrentNetworkDirection::Backward,
                    Some("both") => MlRecurrentNetworkDirection::Both,
                    _ => MlRecurrentNetworkDirection::Forward,
                },
                layout: if op_opt_str(op, "layout") == Some("ifgo") {
                    MlLstmWeightLayout::Ifgo
                } else {
                    MlLstmWeightLayout::Iofg
                },
                activations: acts,
            };
            b.lstm(inp, w, rw, bias, rbias, pw, h0, c0, opts, lbl)
                .map_err(map_err)
        }
        "lstmCell" => {
            let inp = op_arg_operand(operands, op, 0, tc_name)?;
            let w = op_arg_operand(operands, op, 1, tc_name)?;
            let rw = op_arg_operand(operands, op, 2, tc_name)?;
            let h = op_arg_operand(operands, op, 3, tc_name)?;
            let c = op_arg_operand(operands, op, 4, tc_name)?;
            let hidden_size = op
                .arguments
                .get(5)
                .and_then(|(_, v)| v.as_u32())
                .unwrap_or(1);
            let bias = op_opt_operand(operands, op, "bias");
            let rbias = op_opt_operand(operands, op, "recurrentBias");
            let pw = op_opt_operand(operands, op, "peepholeWeight");
            let acts = op_opt_val(op, "activations")
                .and_then(JsVal::as_array)
                .map(|a| {
                    [
                        a.first()
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Sigmoid),
                        a.get(1)
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Tanh),
                        a.get(2)
                            .and_then(JsVal::as_str)
                            .map(parse_activation)
                            .unwrap_or(MlRecurrentNetworkActivation::Tanh),
                    ]
                })
                .unwrap_or([
                    MlRecurrentNetworkActivation::Sigmoid,
                    MlRecurrentNetworkActivation::Tanh,
                    MlRecurrentNetworkActivation::Tanh,
                ]);
            let opts = LstmCellOptions {
                hidden_size,
                has_bias: bias.is_some(),
                has_recurrent_bias: rbias.is_some(),
                has_peephole_weight: pw.is_some(),
                layout: if op_opt_str(op, "layout") == Some("ifgo") {
                    MlLstmWeightLayout::Ifgo
                } else {
                    MlLstmWeightLayout::Iofg
                },
                activations: acts,
            };
            b.lstm_cell(inp, w, rw, h, c, bias, rbias, pw, opts, lbl)
                .map_err(map_err)
        }
        other => Err(WptError::Build(format!(
            "[{tc_name}] unsupported WPT op '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn ingests_all_128_wpt_conformance_and_64_validation_and_required_ranks() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let req_path = root.join("suites/wpt/webnn/resources/required_datatypes_ranks.json");
        let req_raw = std::fs::read_to_string(&req_path).unwrap();
        let req = parse_required_datatypes_ranks(&req_raw).unwrap();
        assert!(req.contains_key("conv2d"));
        assert!(req.contains_key("lstm"));

        let conf_files =
            parse_all_conformance_dir(&root.join("suites/wpt/webnn/conformance_tests")).unwrap();
        // 124 top-level `.https.any.js` + `subgraphs/decoder_layer.https.any.js` = 125 test suites (plus 3 `.headers` files = 128 total files on disk)
        assert_eq!(conf_files.len(), 125);
        let total_cases: usize = conf_files.iter().map(|f| f.tests.len()).sum();
        assert!(
            total_cases > 1000,
            "expected >1000 WPT cases, got {total_cases}"
        );

        let val_files =
            parse_all_validation_dir(&root.join("suites/wpt/webnn/validation_tests")).unwrap();
        // 63 `.https.any.js` files (plus 1 `.headers` file = 64 total files on disk)
        assert_eq!(val_files.len(), 63);
    }

    #[test]
    fn ulp_nan_inf_and_f16_edge_cases_match_utils_js() {
        assert_eq!(ulp_distance_f64(1.0, 1.0, MlOperandDataType::Float32), 0);
        assert_eq!(ulp_distance_f64(0.0, -0.0, MlOperandDataType::Float32), 0);
        assert_eq!(ulp_distance_f64(0.0, -0.0, MlOperandDataType::Float16), 0);
        assert_eq!(
            ulp_distance_f64(1.0, 1.0 + f32::EPSILON as f64, MlOperandDataType::Float32),
            1
        );

        let tc = WptTestCase {
            name: "nan_guard".into(),
            inputs: vec![],
            operators: vec![],
            expected_outputs: vec![(
                "out".into(),
                WptTensorResource {
                    data: WptDataValues::Array(vec![
                        JsVal::Number(f64::NAN),
                        JsVal::Number(f64::INFINITY),
                    ]),
                    data_type: MlOperandDataType::Float32,
                    shape: vec![2],
                    constant: false,
                },
            )],
        };
        let mut ok_bytes = Vec::new();
        ok_bytes.extend_from_slice(&f32::NAN.to_le_bytes());
        ok_bytes.extend_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(assert_wpt_results_equal(&tc, &[("out".into(), ok_bytes)], 0).is_ok());

        let mut bad_nan = Vec::new();
        bad_nan.extend_from_slice(&1.0f32.to_le_bytes());
        bad_nan.extend_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(assert_wpt_results_equal(&tc, &[("out".into(), bad_nan)], 0).is_err());

        // Overflow guard: 65504 (max f16 finite) vs Infinity (from 65520 rounded to f16) must fail even at ULP=1!
        let tc_inf = WptTestCase {
            name: "f16_inf_guard".into(),
            inputs: vec![],
            operators: vec![],
            expected_outputs: vec![(
                "out".into(),
                WptTensorResource {
                    data: WptDataValues::Array(vec![JsVal::Number(65520.0)]),
                    data_type: MlOperandDataType::Float16,
                    shape: vec![1],
                    constant: false,
                },
            )],
        };
        let max_f16 = encode_f64_values(MlOperandDataType::Float16, &[65504.0]);
        assert!(assert_wpt_results_equal(&tc_inf, &[("out".into(), max_f16)], 1).is_err());
    }
}
