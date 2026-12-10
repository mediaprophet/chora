use browser_abi::layout::{DisplayItem, DisplayList, LayoutRect};
use browser_abi::style::RgbaColor;
use pdf_writer::{Content, Name, Pdf, Rect, Ref, Str, TextStr};

/// Options controlling Print-to-PDF export from a [`DisplayList`].
#[derive(Clone, Debug, PartialEq)]
pub struct PdfPrintOptions {
    /// Page dimensions in PDF points (`1 pt = 1/72 in`). Default matches `DisplayList` viewport or A4.
    pub page_size_pt: Option<(f32, f32)>,
    /// Optional document title embedded in the PDF `/Info` dictionary.
    pub title: Option<String>,
    /// Uniform page margin in PDF points.
    pub margins_pt: f32,
}

impl Default for PdfPrintOptions {
    fn default() -> Self {
        Self {
            page_size_pt: None,
            title: Some("Clean-Room Print Export".to_string()),
            margins_pt: 0.0,
        }
    }
}

/// Optional embedded RGB image XObject placed into the exported PDF page.
#[derive(Clone, Debug)]
pub struct PdfEmbeddedImage {
    pub rect: LayoutRect,
    pub width: u32,
    pub height: u32,
    pub rgb_bytes: Vec<u8>,
}

/// Exports a [`DisplayList`] (plus optional raster images) into a valid `%PDF-1.7` document using `pdf-writer 0.15.0`.
pub struct DisplayListPdfWriter;

impl DisplayListPdfWriter {
    pub fn write_display_list(dl: &DisplayList, options: &PdfPrintOptions) -> Vec<u8> {
        Self::write_display_list_with_images(dl, &[], options)
    }

    pub fn write_display_list_with_images(
        dl: &DisplayList,
        images: &[PdfEmbeddedImage],
        options: &PdfPrintOptions,
    ) -> Vec<u8> {
        let (page_w, page_h) = options
            .page_size_pt
            .unwrap_or((dl.viewport.width.max(1.0), dl.viewport.height.max(1.0)));
        let margin = options.margins_pt.max(0.0);

        let mut next_ref_id = 1_i32;
        let next_ref = |counter: &mut i32| -> Ref {
            let r = Ref::new(*counter);
            *counter += 1;
            r
        };

        let catalog_id = next_ref(&mut next_ref_id);
        let page_tree_id = next_ref(&mut next_ref_id);
        let page_id = next_ref(&mut next_ref_id);
        let content_id = next_ref(&mut next_ref_id);
        let font_id = next_ref(&mut next_ref_id);
        let info_id = next_ref(&mut next_ref_id);

        let mut image_entries: Vec<(String, Ref, &PdfEmbeddedImage)> = Vec::new();
        for img in images {
            let name = format!("Im{}", image_entries.len() + 1);
            let r = next_ref(&mut next_ref_id);
            image_entries.push((name, r, img));
        }

        // Pre-allocate ExtGState refs for any semi-transparent stacking contexts / alpha fills.
        let mut gs_entries: Vec<(String, Ref, f32)> = Vec::new();
        let mut register_alpha = |alpha: f32| -> String {
            let clamped = alpha.clamp(0.0, 1.0);
            let name = format!("GS{}", gs_entries.len() + 1);
            let r = next_ref(&mut next_ref_id);
            gs_entries.push((name.clone(), r, clamped));
            name
        };

        let mut content = Content::new();
        let to_pdf_y = |css_y: f32, h: f32| -> f32 { page_h - margin - css_y - h };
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
                        margin + rect.origin.x,
                        to_pdf_y(rect.origin.y, rect.size.height),
                        rect.size.width,
                        rect.size.height,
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
                    set_fill_rgba(*color, &mut content);
                    let x = margin + rect.origin.x;
                    let w = rect.size.width;
                    let h = rect.size.height;
                    let top = widths.top.max(0.0).min(h);
                    let bottom = widths.bottom.max(0.0).min((h - top).max(0.0));
                    let left = widths.left.max(0.0).min(w);
                    let right = widths.right.max(0.0).min((w - left).max(0.0));
                    let mid_h = (h - top - bottom).max(0.0);

                    if top > 0.0 {
                        content.rect(x, to_pdf_y(rect.origin.y, top), w, top);
                        content.fill_nonzero();
                    }
                    if bottom > 0.0 {
                        content.rect(x, to_pdf_y(rect.origin.y + h - bottom, bottom), w, bottom);
                        content.fill_nonzero();
                    }
                    if left > 0.0 && mid_h > 0.0 {
                        content.rect(x, to_pdf_y(rect.origin.y + top, mid_h), left, mid_h);
                        content.fill_nonzero();
                    }
                    if right > 0.0 && mid_h > 0.0 {
                        content.rect(
                            x + w - right,
                            to_pdf_y(rect.origin.y + top, mid_h),
                            right,
                            mid_h,
                        );
                        content.fill_nonzero();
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
                    let size = font_size_px.max(1.0);
                    let pdf_x = margin + origin.x;
                    let pdf_y = page_h - margin - origin.y;
                    set_fill_rgba(*color, &mut content);
                    content.begin_text();
                    content.set_font(Name(b"F1"), size);
                    content.next_line(pdf_x, pdf_y);
                    // PDF WinAnsi / Latin-safe byte mapping for Type1 Helvetica
                    let latin_bytes: Vec<u8> = text
                        .chars()
                        .map(|ch| if ch.is_ascii() { ch as u8 } else { b'?' })
                        .collect();
                    content.show(Str(&latin_bytes));
                    content.end_text();
                }
                DisplayItem::ClipPush { rect } => {
                    content.save_state();
                    content.rect(
                        margin + rect.origin.x,
                        to_pdf_y(rect.origin.y, rect.size.height),
                        rect.size.width.max(0.0),
                        rect.size.height.max(0.0),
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

        for (name, _, img) in &image_entries {
            if img.width > 0 && img.height > 0 {
                content.save_state();
                content.transform([
                    img.rect.size.width,
                    0.0,
                    0.0,
                    img.rect.size.height,
                    margin + img.rect.origin.x,
                    to_pdf_y(img.rect.origin.y, img.rect.size.height),
                ]);
                content.x_object(Name(name.as_bytes()));
                content.restore_state();
            }
        }

        let mut pdf = Pdf::new();
        pdf.set_version(1, 7);
        pdf.catalog(catalog_id).pages(page_tree_id);
        pdf.pages(page_tree_id).kids([page_id]).count(1);
        if let Some(ref title) = options.title {
            pdf.document_info(info_id).title(TextStr(title));
        }

        {
            let mut page = pdf.page(page_id);
            page.parent(page_tree_id);
            page.media_box(Rect::new(0.0, 0.0, page_w, page_h));
            page.contents(content_id);
            let mut resources = page.resources();
            resources.fonts().pair(Name(b"F1"), font_id);
            if !gs_entries.is_empty() {
                let mut gs_dict = resources.ext_g_states();
                for (name, gs_ref, _) in &gs_entries {
                    gs_dict.pair(Name(name.as_bytes()), *gs_ref);
                }
            }
            if !image_entries.is_empty() {
                let mut xobj_dict = resources.x_objects();
                for (name, im_ref, _) in &image_entries {
                    xobj_dict.pair(Name(name.as_bytes()), *im_ref);
                }
            }
        }

        pdf.type1_font(font_id)
            .base_font(Name(b"Helvetica"))
            .encoding_predefined(Name(b"WinAnsiEncoding"));

        for (_, gs_ref, alpha) in gs_entries {
            pdf.ext_graphics(gs_ref)
                .non_stroking_alpha(alpha)
                .stroking_alpha(alpha);
        }

        for (_, im_ref, img) in image_entries {
            let mut xobj = pdf.image_xobject(im_ref, &img.rgb_bytes);
            xobj.width(img.width as i32);
            xobj.height(img.height as i32);
            xobj.color_space().device_rgb();
            xobj.bits_per_component(8);
        }

        pdf.stream(content_id, &content.finish());
        pdf.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpret::{PdfInterpretLimits, interpret_pdf_page};
    use browser_abi::layout::{BoxEdges, LayoutPoint, LayoutSize};

    #[test]
    fn pdf_export_and_hayro_interpret_roundtrip_preserves_geometry_and_text() {
        let dl = DisplayList {
            viewport: LayoutSize {
                width: 200.0,
                height: 150.0,
            },
            items: vec![
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(0.0, 0.0, 200.0, 150.0),
                    color: RgbaColor::WHITE,
                },
                DisplayItem::SolidRect {
                    rect: LayoutRect::new(20.0, 20.0, 80.0, 50.0),
                    color: RgbaColor::new(30, 100, 220, 255),
                },
                DisplayItem::Border {
                    rect: LayoutRect::new(110.0, 20.0, 60.0, 40.0),
                    widths: BoxEdges {
                        top: 3.0,
                        right: 3.0,
                        bottom: 3.0,
                        left: 3.0,
                    },
                    color: RgbaColor::new(200, 40, 40, 255),
                },
                DisplayItem::GlyphRun {
                    origin: LayoutPoint { x: 24.0, y: 110.0 },
                    text: "Clean-room PDF".to_string(),
                    font_size_px: 14.0,
                    color: RgbaColor::BLACK,
                },
            ],
        };

        let pdf_bytes = DisplayListPdfWriter::write_display_list(&dl, &PdfPrintOptions::default());
        assert!(pdf_bytes.starts_with(b"%PDF-1.7"));

        let parsed = interpret_pdf_page(&pdf_bytes, 0, PdfInterpretLimits::default()).unwrap();
        assert!((parsed.width - 200.0).abs() < 0.01);
        assert!((parsed.height - 150.0).abs() < 0.01);
        assert!(
            parsed
                .display_list
                .items
                .iter()
                .any(|i| matches!(i, DisplayItem::SolidRect { .. }))
        );
        assert!(parsed.display_list.items.iter().any(
            |i| matches!(i, DisplayItem::GlyphRun { text, .. } if text.contains("Clean-room"))
        ));
    }
}
