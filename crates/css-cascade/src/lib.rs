#![forbid(unsafe_code)]
//! Clean-room W3C CSS Cascade, Values, Units, Color, Math, Custom Properties, and Conditionals.

pub mod animations;
pub mod cascade;
pub mod color;
pub mod computed;
pub mod custom_props;
pub mod layer;
pub mod math;
pub mod media_supports;
pub mod stylesheet;
pub mod values;

use browser_abi::style::{TextDirection, WritingMode};

/// Cascade origin per W3C CSS Cascade Level 5 §6.1 & §6.5.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Origin {
    UserAgent = 0,
    User = 1,
    AuthorPresentationalHint = 2,
    Author = 3,
    Animation = 4,
    Transition = 5,
}

/// Evaluation context passed from computed-style resolution into unit/math/color resolvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueEvalContext {
    pub viewport_width_px: f32,
    pub viewport_height_px: f32,
    pub root_font_size_px: f32,
    pub element_font_size_px: f32,
    pub parent_font_size_px: f32,
    pub root_line_height_px: f32,
    pub element_line_height_px: f32,
    pub ch_advance_px: f32,
    pub ex_height_px: f32,
    pub cap_height_px: f32,
    pub ic_advance_px: f32,
    pub writing_mode: WritingMode,
    pub direction: TextDirection,
    pub current_color: browser_abi::style::RgbaColor,
    pub is_visited_link: bool,
    pub is_dark_color_scheme: bool,
}

impl Default for ValueEvalContext {
    fn default() -> Self {
        Self {
            viewport_width_px: 1280.0,
            viewport_height_px: 720.0,
            root_font_size_px: 16.0,
            element_font_size_px: 16.0,
            parent_font_size_px: 16.0,
            root_line_height_px: 19.2,
            element_line_height_px: 19.2,
            ch_advance_px: 8.0,
            ex_height_px: 8.0,
            cap_height_px: 11.2,
            ic_advance_px: 16.0,
            writing_mode: WritingMode::HorizontalTb,
            direction: TextDirection::Ltr,
            current_color: browser_abi::style::RgbaColor::BLACK,
            is_visited_link: false,
            is_dark_color_scheme: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CascadeError {
    InvalidPropertyName(String),
    InvalidPropertyValue { property: String, reason: String },
    CustomPropertyCycle(String),
    TokenExpansionLimitExceeded,
    ImportDepthExceeded(usize),
    UnsupportedSyntax(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_ordering_and_default_context_smoke() {
        assert!(Origin::UserAgent < Origin::User);
        assert!(Origin::User < Origin::AuthorPresentationalHint);
        assert!(Origin::AuthorPresentationalHint < Origin::Author);
        assert!(Origin::Author < Origin::Animation);
        assert!(Origin::Animation < Origin::Transition);

        let ctx = ValueEvalContext::default();
        assert_eq!(ctx.viewport_width_px, 1280.0);
        assert_eq!(ctx.viewport_height_px, 720.0);
        assert_eq!(ctx.root_font_size_px, 16.0);
        assert_eq!(ctx.current_color, browser_abi::style::RgbaColor::BLACK);
    }
}
