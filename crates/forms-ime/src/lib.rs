#![forbid(unsafe_code)]
//! Clean-room HTML5 form controls, UAX #29 selection/caret, clipboard,
//! drag-and-drop, and CJK/dead-key IME (`WP-11`).

pub use accesskit;

pub mod clipboard;
pub mod controls;
pub mod dnd;
pub mod ime;
pub mod selection;

pub use clipboard::{
    ArboardClipboard, ClipboardBackend, ClipboardController, ClipboardError, ClipboardImageRgba,
    InMemoryClipboard,
};
pub use controls::{
    ButtonKind, ControlKind, FormControlError, FormControlRegistry, FormControlState, InputKind,
    SelectOption, SelectedFile, ValidityState,
};
pub use dnd::{
    DragDropController, DragDropError, DragPayload, DragSession, DropEffect, DropOutcome,
    DroppedFileInfo,
};
pub use ime::{
    ActiveComposition, DeadKeyComposer, DeadKeyKind, DeadKeyStep, ImeCompositionController,
    ImeError, compose_dead_key,
};
pub use selection::{
    TextPosition, TextSelectionRange, TextSelectionState, WrappedLineSlice,
    clamp_to_grapheme_boundary, compute_wrapped_lines, grapheme_boundaries, hit_test_control_text,
    hit_test_inline_runs, next_grapheme_offset, next_word_offset, prev_grapheme_offset,
    prev_word_offset, word_boundaries,
};
