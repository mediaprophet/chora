//! Multi-page `%PDF-1.7` Print-to-PDF exporter backed directly by `pdf-writer 0.15.0` (`10B-4`).
//!
//! Zero cross-wave dependency on `WP-5` (`pdf-vello` / `render-vello-etalon`).

use crate::fragmenter::PaginatedDocument;
use crate::page_display::{PageDisplayOptions, build_page_display_list};
use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect};
use browser_abi::style::RgbaColor;
use dom_core::{DocumentStyleHost, DocumentTree};
use layout_floats_tables::ExtendedStyleMap;
use pdf_writer::{Content, Name, Pdf, Rect, Ref, Str, TextStr};

/// Options controlling multi-page `%PDF-1.7` export.
#[derive(Clone, Debug, PartialEq)]
pub struct PdfExportOptions {
    /// Document title written to `/Info` dictionary.
    pub title: Option<String>,
    /// Producer string written to `/Info` dictionary.
    pub producer: Option<String>,
    /// When `true`, scales CSS pixels (`96 dpi`) to PDF points (`72 dpi`) by `0.75`.
    /// When `false`, writes `1 CSS px = 1 PDF pt`.
    pub css_px_to_pt: bool,
}

impl Default for PdfExportOptions {
    fn default() -> Self {
        Self {
            title: Some("Clean-Room Paginated Print Export".to_string()),
            producer: Some("layout-pagination (pdf-writer 0.15.0)".to_string()),
            css_px_to_pt: true,
        }
    }
}

/// Multi-page `%PDF-1.7` exporter over [`DisplayList`] pages and [`PaginatedDocument`].
pub struct PdfExporter;

impl PdfExporter {
    /// Exports a [`PaginatedDocument`] into `%PDF-1.7` bytes.
    pub fn export_paginated(
        paginated: &PaginatedDocument,
        tree: Option<&DocumentTree>,
        styles: Option<&DocumentStyleHost>,
        ext: &ExtendedStyleMap,
        display_options: &PageDisplayOptions,
        pdf_options: &PdfExportOptions,
    ) -> Vec<u8> {
        let mut page_inputs = Vec::with_capacity(paginated.pages.len());
        for page in &paginated.pages {
            let dl = build_page_display_list(page, tree, styles, ext, display_options);
            let crop_box = if page.page_box.bleed_px > 0.0 {
                Some(LayoutRect::new(
                    page.page_box.bleed_px,
                    page.page_box.bleed_px,
                    page.page_box.page_size.width,
                    page.page_box.page_size.height,
                ))
            } else {
                None
            };
            page_inputs.push((dl, crop_box));
        }
        Self::export_display_lists_with_crop(&page_inputs, pdf_options)
    }

    /// Exports one [`DisplayList`] per page into a valid multi-page `%PDF-1.7` byte vector.
    pub fn export_display_lists(pages: &[DisplayList], options: &PdfExportOptions) -> Vec<u8> {
        let wrapped: Vec<(DisplayList, Option<LayoutRect>)> =
            pages.iter().map(|dl| (dl.clone(), None)).collect();
        Self::export_display_lists_with_crop(&wrapped, options)
    }

    fn export_display_lists_with_crop(
        pages: &[(DisplayList, Option<LayoutRect>)],
        options: &PdfExportOptions,
    ) -> Vec<u8> {
        let scale = if options.css_px_to_pt {
            72.0 / 96.0
        } else {
            1.0
        };

        let mut next_id = 1_i32;
        let mut alloc_ref = || -> Ref {
            let r = Ref::new(next_id);
            next_id += 1;
            r
        };

        let catalog_id = alloc_ref();
        let page_tree_id = alloc_ref();
        let font_id = alloc_ref();
        let info_id = alloc_ref();

        struct BuiltPage {
            page_ref: Ref,
            content_ref: Ref,
            page_w_pt: f32,
            page_h_pt: f32,
            crop_box_pt: Option<Rect>,
            content_bytes: Vec<u8>,
            gs_entries: Vec<(String, Ref, f32)>,
        }

        let mut built_pages = Vec::with_capacity(pages.len().max(1));
        let fallback_pages;
        let page_slice = if pages.is_empty() {
            fallback_pages = vec![(
                DisplayList {
                    items: Vec::new(),
                    viewport: browser_abi::layout::LayoutSize {
                        width: 595.0,
                        height: 842.0,
                    },
                },
                None,
            )];
            fallback_pages.as_slice()
        } else {
            pages
        };

        for (dl, crop_opt) in page_slice {
            let page_ref = alloc_ref();
            let content_ref = alloc_ref();
            let page_w_pt = (dl.viewport.width.max(1.0)) * scale;
            let page_h_pt = (dl.viewport.height.max(1.0)) * scale;

            let mut gs_entries: Vec<(String, Ref, f32)> = Vec::new();
            let mut register_alpha = |alpha: f32| -> String {
                let clamped = alpha.clamp(0.0, 1.0);
                let name = format!("GS{}", gs_entries.len() + 1);
                let r = alloc_ref();
                gs_entries.push((name.clone(), r, clamped));
                name
            };

            let mut content = Content::new();
            let to_pdf_y = |css_y: f32, css_h: f32| -> f32 { page_h_pt - (css_y + css_h) * scale };
            let set_fill_rgba = |c: RgbaColor, content: &mut Content| {
                content.set_fill_rgb(
                    f32::from(c.r) / 255.0,
                    f32::from(c.g) / 255.0,
                    f32::from(c.b) / 255.0,
                );
            };

            for item in &dl.items {
                match item {
                    DisplayItem::SolidRect { rect, color } => {
                        if color.a == 0 || rect.size.width <= 0.0 || rect.size.height <= 0.0 {
                            continue;
                        }
                        let need_gs = color.a < 255;
                        if need_gs {
                            let gs_name = register_alpha(f32::from(color.a) / 255.0);
                            content.save_state();
                            content.set_parameters(Name(gs_name.as_bytes()));
                        }
                        set_fill_rgba(*color, &mut content);
                        content.rect(
                            rect.origin.x * scale,
                            to_pdf_y(rect.origin.y, rect.size.height),
                            rect.size.width * scale,
                            rect.size.height * scale,
                        );
                        content.fill_nonzero();
                        if need_gs {
                            content.restore_state();
                        }
                    }
                    DisplayItem::Border {
                        rect,
                        widths,
                        color,
                    } => {
                        if color.a == 0 || rect.size.width <= 0.0 || rect.size.height <= 0.0 {
                            continue;
                        }
                        let need_gs = color.a < 255;
                        if need_gs {
                            let gs_name = register_alpha(f32::from(color.a) / 255.0);
                            content.save_state();
                            content.set_parameters(Name(gs_name.as_bytes()));
                        }
                        set_fill_rgba(*color, &mut content);
                        let x = rect.origin.x;
                        let w = rect.size.width;
                        let h = rect.size.height;
                        let top = widths.top.max(0.0).min(h);
                        let bottom = widths.bottom.max(0.0).min((h - top).max(0.0));
                        let left = widths.left.max(0.0).min(w);
                        let right = widths.right.max(0.0).min((w - left).max(0.0));
                        let mid_h = (h - top - bottom).max(0.0);

                        if top > 0.0 {
                            content.rect(
                                x * scale,
                                to_pdf_y(rect.origin.y, top),
                                w * scale,
                                top * scale,
                            );
                            content.fill_nonzero();
                        }
                        if bottom > 0.0 {
                            content.rect(
                                x * scale,
                                to_pdf_y(rect.origin.y + h - bottom, bottom),
                                w * scale,
                                bottom * scale,
                            );
                            content.fill_nonzero();
                        }
                        if left > 0.0 && mid_h > 0.0 {
                            content.rect(
                                x * scale,
                                to_pdf_y(rect.origin.y + top, mid_h),
                                left * scale,
                                mid_h * scale,
                            );
                            content.fill_nonzero();
                        }
                        if right > 0.0 && mid_h > 0.0 {
                            content.rect(
                                (x + w - right) * scale,
                                to_pdf_y(rect.origin.y + top, mid_h),
                                right * scale,
                                mid_h * scale,
                            );
                            content.fill_nonzero();
                        }
                        if need_gs {
                            content.restore_state();
                        }
                    }
                    DisplayItem::GlyphRun {
                        origin,
                        text,
                        font_size_px,
                        color,
                    } => {
                        if text.is_empty() || color.a == 0 {
                            continue;
                        }
                        let size_pt = (font_size_px.max(1.0)) * scale;
                        let pdf_x = origin.x * scale;
                        let pdf_y = page_h_pt - (origin.y + font_size_px * 0.8) * scale;
                        let need_gs = color.a < 255;
                        if need_gs {
                            let gs_name = register_alpha(f32::from(color.a) / 255.0);
                            content.save_state();
                            content.set_parameters(Name(gs_name.as_bytes()));
                        }
                        set_fill_rgba(*color, &mut content);
                        content.begin_text();
                        content.set_font(Name(b"F1"), size_pt);
                        content.next_line(pdf_x, pdf_y);
                        let latin_bytes: Vec<u8> = text
                            .chars()
                            .map(|ch| {
                                if ch.is_ascii() && !ch.is_ascii_control() {
                                    ch as u8
                                } else {
                                    b'?'
                                }
                            })
                            .collect();
                        content.show(Str(&latin_bytes));
                        content.end_text();
                        if need_gs {
                            content.restore_state();
                        }
                    }
                    DisplayItem::ClipPush { rect } => {
                        content.save_state();
                        content.rect(
                            rect.origin.x * scale,
                            to_pdf_y(rect.origin.y, rect.size.height),
                            rect.size.width.max(0.0) * scale,
                            rect.size.height.max(0.0) * scale,
                        );
                        content.clip_nonzero();
                        content.end_path();
                    }
                    DisplayItem::ClipPop | DisplayItem::StackingContextPop => {
                        content.restore_state();
                    }
                    DisplayItem::StackingContextPush { opacity, .. } => {
                        content.save_state();
                        if *opacity < 0.999 {
                            let gs_name = register_alpha(*opacity);
                            content.set_parameters(Name(gs_name.as_bytes()));
                        }
                    }
                    DisplayItem::GpuCanvasLayer { .. } => {}
                }
            }

            let crop_box_pt = crop_opt.map(|cb| {
                Rect::new(
                    cb.origin.x * scale,
                    to_pdf_y(cb.origin.y, cb.size.height),
                    (cb.origin.x + cb.size.width) * scale,
                    page_h_pt - cb.origin.y * scale,
                )
            });

            built_pages.push(BuiltPage {
                page_ref,
                content_ref,
                page_w_pt,
                page_h_pt,
                crop_box_pt,
                content_bytes: content.finish().to_vec(),
                gs_entries,
            });
        }

        let mut pdf = Pdf::new();
        pdf.set_version(1, 7);
        pdf.catalog(catalog_id).pages(page_tree_id);

        let kid_refs: Vec<Ref> = built_pages.iter().map(|p| p.page_ref).collect();
        pdf.pages(page_tree_id)
            .kids(kid_refs)
            .count(built_pages.len() as i32);

        {
            let mut info = pdf.document_info(info_id);
            if let Some(ref title) = options.title {
                info.title(TextStr(title));
            }
            if let Some(ref producer) = options.producer {
                info.producer(TextStr(producer));
            }
        }

        pdf.type1_font(font_id)
            .base_font(Name(b"Helvetica"))
            .encoding_predefined(Name(b"WinAnsiEncoding"));

        for bp in built_pages {
            {
                let mut page = pdf.page(bp.page_ref);
                page.parent(page_tree_id);
                page.media_box(Rect::new(0.0, 0.0, bp.page_w_pt, bp.page_h_pt));
                if let Some(crop) = bp.crop_box_pt {
                    page.crop_box(crop);
                }
                page.contents(bp.content_ref);
                let mut resources = page.resources();
                resources.fonts().pair(Name(b"F1"), font_id);
                if !bp.gs_entries.is_empty() {
                    let mut gs_dict = resources.ext_g_states();
                    for (name, gs_ref, _) in &bp.gs_entries {
                        gs_dict.pair(Name(name.as_bytes()), *gs_ref);
                    }
                }
            }
            for (_, gs_ref, alpha) in bp.gs_entries {
                pdf.ext_graphics(gs_ref)
                    .non_stroking_alpha(alpha)
                    .stroking_alpha(alpha);
            }
            pdf.stream(bp.content_ref, &bp.content_bytes);
        }

        pdf.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fragmenter::{PaginateOptions, paginate_layout};
    use crate::page_style::{FragmentationStyleMap, PageStyleSheet};
    use browser_abi::dom::NodeId;
    use browser_abi::layout::{
        BoxEdges, FormattingContextKind, LayoutBox, LayoutPoint, LayoutSize,
    };
    use layout_floats_tables::{ExtendedLayoutOutput, ExtendedRunPlacement};
    use std::collections::BTreeMap;

    #[test]
    fn exports_valid_multipage_pdf_1_7_with_count_mediabox_and_text_ops() {
        let mut root = LayoutBox {
            node: NodeId(1),
            fc_kind: FormattingContextKind::Block,
            border_box: LayoutRect::new(0.0, 0.0, 400.0, 300.0),
            padding: BoxEdges::default(),
            border: BoxEdges::default(),
            margin: BoxEdges::default(),
            content_size: LayoutSize {
                width: 400.0,
                height: 300.0,
            },
            baseline: None,
            children: Vec::new(),
        };
        let mut runs = BTreeMap::new();
        runs.insert(
            NodeId(1),
            vec![
                ExtendedRunPlacement {
                    node: NodeId(1),
                    origin: LayoutPoint { x: 0.0, y: 0.0 },
                    size: LayoutSize {
                        width: 160.0,
                        height: 60.0,
                    },
                    baseline_y: 14.0,
                    text: "Chapter One".to_string(),
                    font_size_px: 14.0,
                    color: RgbaColor::BLACK,
                    bidi_level: 0,
                    vertical: false,
                },
                ExtendedRunPlacement {
                    node: NodeId(1),
                    origin: LayoutPoint { x: 0.0, y: 120.0 },
                    size: LayoutSize {
                        width: 160.0,
                        height: 60.0,
                    },
                    baseline_y: 134.0,
                    text: "Chapter Two".to_string(),
                    font_size_px: 14.0,
                    color: RgbaColor::BLACK,
                    bidi_level: 0,
                    vertical: false,
                },
            ],
        );
        root.border_box.size.height = 180.0;

        let output = ExtendedLayoutOutput {
            root_box: root,
            runs_by_container: runs,
            math_items: Vec::new(),
            display_list: DisplayList::default(),
        };
        let sheet = PageStyleSheet::parse_from_strs(&[r#"@page {
                size: 400px 200px;
                margin: 40px;
                @bottom-center { content: "Page " counter(page) " of " counter(pages); }
            }"#]);
        let mut frag = FragmentationStyleMap::new();
        frag.insert(
            NodeId(1),
            crate::page_style::NodeFragmentationProps {
                widows: 1,
                orphans: 1,
                ..Default::default()
            },
        );
        let paginated = paginate_layout(
            &output,
            None,
            None,
            &ExtendedStyleMap::new(),
            &frag,
            &sheet,
            &PaginateOptions::default(),
        );
        assert_eq!(paginated.pages.len(), 2);

        let pdf_bytes = PdfExporter::export_paginated(
            &paginated,
            None,
            None,
            &ExtendedStyleMap::new(),
            &PageDisplayOptions::default(),
            &PdfExportOptions::default(),
        );
        assert!(pdf_bytes.starts_with(b"%PDF-1.7"));
        let ascii = String::from_utf8_lossy(&pdf_bytes);
        assert!(ascii.contains("/Type /Pages"));
        assert!(ascii.contains("/Count 2"));
        assert!(ascii.contains("/MediaBox"));
        assert!(ascii.contains("/BaseFont /Helvetica"));
        assert!(ascii.contains("Chapter One"));
        assert!(ascii.contains("Chapter Two"));
        assert!(ascii.contains("Page 1 of 2"));
        assert!(ascii.contains("Page 2 of 2"));
    }
}
