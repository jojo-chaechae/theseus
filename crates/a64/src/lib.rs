//! The AArch64 CPU front end: decoder, function discovery and the lift to GIR.

pub mod decode;
pub mod jumptab;
pub mod lift;
pub mod simd;

use std::collections::BTreeSet;

pub use lift::{Code, Traversal, lift_function, traverse};

/// Function starts: the entry, the image's function symbols, and every direct call target
/// reachable from them (to a fixed point).
pub fn discover(img: &image::Image, extra: &[u64]) -> BTreeSet<u64> {
    let mut starts: BTreeSet<u64> = img.function_symbols().map(|s| s.addr).collect();
    starts.insert(img.entry);
    starts.extend(extra.iter().copied());
    let mut pending: Vec<u64> = starts.iter().copied().collect();
    while let Some(f) = pending.pop() {
        let t = traverse(img, f, &starts);
        for c in t.calls {
            if img.is_exec(c) && starts.insert(c) {
                pending.push(c);
            }
        }
    }
    starts
}

pub fn function_name(img: &image::Image, addr: u64) -> String {
    match img.symbol_at(addr) {
        Some(s) if !s.name.is_empty() => s.name.clone(),
        _ => format!("sub_{addr:x}"),
    }
}

/// Lift every function discovered from the image's own roots plus `extra`.
pub fn lift_program(img: &image::Image, extra: &[u64]) -> Vec<gir::Function> {
    let starts = discover(img, extra);
    starts.iter().map(|&a| lift_function(img, a, &function_name(img, a), &starts)).collect()
}
