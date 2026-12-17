//! Reproducible theory computations for the PRE Letter (2026-12-17).
//! Fields use site-major indexing `p * L + coordinate`; class indices are zero based.
#![forbid(unsafe_code)]

pub mod binary;
pub mod cert;
pub mod checks;
pub mod csv;
pub mod curvature;
pub mod example3;
pub mod fliplaw;
pub mod grad;
pub mod grid;
pub mod map;
pub mod quant;
pub mod rng;
