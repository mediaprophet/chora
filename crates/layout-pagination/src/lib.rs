#![forbid(unsafe_code)]
//! Clean-room CSS Paged Media (`@page`), CSS Fragmentation Level 3, multi-column balancing,
//! Print-to-PDF export (`pdf-writer 0.15.0`), and RGBA8 visual diff crate (`WP-10` Worker 10B).

pub mod fragmenter;
pub mod page_display;
pub mod page_style;
pub mod pdf_export;
pub mod raster_diff;

pub use fragmenter::{PageLayout, PaginateOptions, PaginatedDocument, paginate_layout};
pub use page_display::{
    PageDisplayOptions, build_page_display_list, evaluate_margin_content, render_page_display_lists,
};
pub use page_style::{
    ColumnFillMode, ColumnSpanMode, FragmentationStyleMap, MarginBoxAlign, MarginBoxKind,
    MarginContentItem, NodeFragmentationProps, PageEdgeValue, PageMarginBoxStyle, PageMarks,
    PageOrientation, PageSelector, PageSizePreset, PageSizeSpec, PageStyleSheet, ParsedPageRule,
    ResolvedPageBox,
};
pub use pdf_export::{PdfExportOptions, PdfExporter};
pub use raster_diff::{
    PixelDiffReport, RasterizeOptions, RgbaImage, diff_rgba, rasterize_display_list,
    rasterize_display_list_sized,
};
