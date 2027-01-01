//! pdfexplore in Rust: a file tree and a viewer for PDF files with
//! highlights, notes, view tabs and search. PDF files are never written.

pub mod app;
pub mod bidi;
pub mod cmap;
pub mod comments;
pub mod doc;
pub mod font;
pub mod fontdata;
pub mod fontfile;
pub mod geometry;
pub mod marks;
#[cfg(test)]
mod sample;
pub mod pagetext;
pub mod render;
pub mod searchtext;
pub mod state;
pub mod textcache;
pub mod textlayer;
pub mod textwork;
pub mod viewer;
