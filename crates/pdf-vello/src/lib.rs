#![forbid(unsafe_code)]
//! Clean-room vector PDF interpretation (`hayro-interpret`) and Print-to-PDF export (`pdf-writer`).

pub mod interpret;
pub mod writer;

pub use interpret::{
    PdfInterpretError, PdfInterpretLimits, PdfPageScene, PdfVectorInterpreter, interpret_pdf_page,
};
pub use writer::{DisplayListPdfWriter, PdfEmbeddedImage, PdfPrintOptions};
