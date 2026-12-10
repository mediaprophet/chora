#![forbid(unsafe_code)]
//! Clean-room text shaping, UAX #9 bidirectional reordering, and font fallback engine
//! built on `parley`, `fontique`, `harfrust`, and `unicode-bidi`.

pub mod bidi;
pub mod fallback;
pub mod shaper;

pub use bidi::{BidiParagraph, BidiVisualRun, resolve_bidi_runs, resolve_bidi_runs_auto};
pub use fallback::{FallbackResolution, FontFallbackResolver, parse_query_family};
pub use shaper::{ParleyShapeEngine, ShapedGlyph, ShapedGlyphRun, ShapedLine, ShapedText};
