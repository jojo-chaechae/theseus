//! The AArch64 CPU front end: decoder, function discovery and the lift to GIR.

pub mod decode;
pub mod helpers;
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

/// AAPCS64: X19-X29, SP and the low halves of V8-V15 are preserved across calls (the high
/// halves are not, so a caller that keeps a whole Q register only keeps what it may rely on);
/// NZCV is undefined after a call and is not an argument. The preserved registers are still
/// written before a call: setjmp and unwinders read them (a longjmp hands them back through the
/// context, and the code it lands in reloads everything).
pub fn aapcs64_sync() -> gir::SyncPolicy {
    use gir::Loc;
    let flags = [Loc::N, Loc::Z, Loc::C, Loc::V];
    let saved = (19..=28).map(Loc::X).chain((8..=15).map(Loc::Q));
    gir::SyncPolicy {
        call_unread: flags.into_iter().collect(),
        call_kept: saved.chain([Loc::X(29), Loc::Sp]).chain(flags).collect(),
        ret_dead: flags.into_iter().collect(),
    }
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
