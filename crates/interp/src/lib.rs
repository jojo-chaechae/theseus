//! A GIR interpreter: runs a lifted function directly, with the same semantics the LLVM back end
//! gives it. The runtime uses it for guest code that discovery missed at build time; the
//! differential tests also run whole programs through it.
//!
//! Everything outside the function (guest state, memory, calls, supervisor calls, system
//! registers, traps) goes through a [`Host`].

pub mod fp;

use gir::{BinOp, Cast, Function, Loc, Op, Ord, Pred, RmwOp, Term, Ty, UnOp};

pub trait Host {
    /// A guest location; flags are 0 or 1.
    fn get(&mut self, l: Loc) -> u128;
    fn set(&mut self, l: Loc, v: u128);
    /// Little-endian load of `size` (1 to 16) bytes at a guest address.
    fn load(&mut self, addr: u64, size: u32) -> u128;
    fn store(&mut self, addr: u64, size: u32, v: u128);
    /// Atomic accesses of `size` (1 to 8; 16 for `cmpxchg`) bytes at an aligned address. A host
    /// may implement any order with a stronger one.
    fn atomic_load(&mut self, addr: u64, size: u32, ord: Ord) -> u128;
    fn atomic_store(&mut self, addr: u64, size: u32, v: u128, ord: Ord);
    /// Atomically replace the value `old` with `op(old, v)` (computed by [`rmw_apply`]); returns `old`.
    fn rmw(&mut self, op: RmwOp, addr: u64, size: u32, v: u128, ord: Ord) -> u128;
    /// Atomically store `new` if memory holds `expected`; returns what memory held.
    fn cmpxchg(&mut self, addr: u64, size: u32, expected: u128, new: u128, ord: Ord) -> u128;
    fn fence(&mut self);
    /// Call the guest function at `target` and return when it returns; false if it returned
    /// somewhere other than `ret` (see [`gir::Op::Call`]).
    fn call(&mut self, target: u64, ret: u64) -> bool;
    fn svc(&mut self, imm: u32, pc: u64);
    fn sys_read(&mut self, reg: u32) -> u64;
    fn sys_write(&mut self, reg: u32, v: u64);
    /// The front end's helper `id` (see [`gir::Op::Helper`]); operands zero-extended.
    fn helper(&mut self, id: u32, args: &[u128]) -> u128;
    fn trap(&mut self, pc: u64, why: &str) -> !;
}

/// How a function left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// Return to this guest address.
    Return(u64),
    /// A callee returned somewhere other than where this function's call expected: leave
    /// without touching guest state (the host's `pc` already says where the guest went).
    Unwind,
    /// Continue at this guest address as a tail call: the caller of this function is the caller
    /// of the target.
    Tail(u64),
}

fn sext(v: u128, ty: Ty) -> i128 {
    let s = 128 - ty.bits();
    ((v << s) as i128) >> s
}

fn fshr(a: u128, b: u128, c: u128, ty: Ty) -> u128 {
    let w = ty.bits();
    let s = (c % w as u128) as u32;
    if s == 0 { b } else { ((b >> s) | (a << (w - s))) & ty.mask() }
}

/// The new value of an atomic read-modify-write at type `ty`.
pub fn rmw_apply(op: RmwOp, old: u128, v: u128, ty: Ty) -> u128 {
    match op {
        RmwOp::Xchg => v,
        RmwOp::Add => old.wrapping_add(v) & ty.mask(),
        RmwOp::And => old & v,
        RmwOp::Or => old | v,
        RmwOp::Xor => old ^ v,
        RmwOp::Smax => {
            if sext(old, ty) >= sext(v, ty) {
                old
            } else {
                v
            }
        }
        RmwOp::Smin => {
            if sext(old, ty) <= sext(v, ty) {
                old
            } else {
                v
            }
        }
        RmwOp::Umax => old.max(v),
        RmwOp::Umin => old.min(v),
    }
}

fn bin(op: BinOp, a: u128, b: u128, ty: Ty) -> u128 {
    let w = ty.bits();
    let shift = |b: u128| -> u32 {
        assert!(b < w as u128, "GIR shift by {b} at width {w}: the front end must mask shift amounts");
        b as u32
    };
    let r = match op {
        BinOp::Add => a.wrapping_add(b),
        BinOp::Sub => a.wrapping_sub(b),
        BinOp::Mul => a.wrapping_mul(b),
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        BinOp::Shl => a << shift(b),
        BinOp::Lshr => a >> shift(b),
        BinOp::Ashr => (sext(a, ty) >> shift(b)) as u128,
        BinOp::UDiv => a.checked_div(b).unwrap_or(0),
        BinOp::SDiv => {
            let (sa, sb) = (sext(a, ty), sext(b, ty));
            if sb == 0 {
                0
            } else if sb == -1 {
                // MIN / -1 = MIN, which is what wrapping negation gives at every width.
                (sa as u128).wrapping_neg()
            } else {
                (sa / sb) as u128
            }
        }
        BinOp::Smin => sext(a, ty).min(sext(b, ty)) as u128,
        BinOp::Smax => sext(a, ty).max(sext(b, ty)) as u128,
        BinOp::Umin => a.min(b),
        BinOp::Umax => a.max(b),
        BinOp::SaddSat | BinOp::SsubSat => {
            assert!(w < 128, "saturating i128 arithmetic");
            let (lo, hi) = (-(1i128 << (w - 1)), (1i128 << (w - 1)) - 1);
            let r = if op == BinOp::SaddSat { sext(a, ty) + sext(b, ty) } else { sext(a, ty) - sext(b, ty) };
            r.clamp(lo, hi) as u128
        }
        BinOp::UaddSat => (a + b).min(ty.mask()),
        BinOp::UsubSat => a.saturating_sub(b),
    };
    r & ty.mask()
}

/// Lane `i` of a vector with `eb`-bit lanes.
fn lane(v: u128, i: u32, eb: u32) -> u128 {
    let m = if eb == 128 { u128::MAX } else { (1u128 << eb) - 1 };
    (v >> (i * eb)) & m
}

/// Apply `f` to each lane (scalars are one lane); `f` gets the lane type and returns `rb` bits.
fn lanewise(ty: Ty, rb: u32, f: impl Fn(u32, Ty) -> u128) -> u128 {
    let mut r = 0u128;
    for i in 0..ty.lanes() {
        let x = f(i, ty.scalar());
        r |= (x & if rb == 128 { u128::MAX } else { (1u128 << rb) - 1 }) << (i * rb);
    }
    r
}

fn un(op: UnOp, a: u128, ty: Ty) -> u128 {
    let pad = 128 - ty.bits();
    match op {
        UnOp::Not => !a & ty.mask(),
        UnOp::Clz => (a.leading_zeros() - pad) as u128,
        UnOp::Rbit => a.reverse_bits() >> pad,
        UnOp::Bswap => {
            assert!(ty.bits().is_multiple_of(8), "bswap of {ty}");
            a.swap_bytes() >> pad
        }
        UnOp::Popcnt => a.count_ones() as u128,
    }
}

fn cmp(p: Pred, a: u128, b: u128, ty: Ty) -> bool {
    let (sa, sb) = (sext(a, ty), sext(b, ty));
    match p {
        Pred::Eq => a == b,
        Pred::Ne => a != b,
        Pred::Ult => a < b,
        Pred::Ule => a <= b,
        Pred::Ugt => a > b,
        Pred::Uge => a >= b,
        Pred::Slt => sa < sb,
        Pred::Sle => sa <= sb,
        Pred::Sgt => sa > sb,
        Pred::Sge => sa >= sb,
    }
}

/// Run `f` from its entry block until it returns or tail-calls.
pub fn run(f: &Function, h: &mut dyn Host) -> Exit {
    let mut v = vec![0u128; f.vals.len()];
    let mut blk = 0usize;
    loop {
        let b = &f.blocks[blk];
        for inst in &b.insts {
            let r = match &inst.op {
                Op::Const(k) => *k,
                Op::Get(l) => h.get(*l),
                Op::Set(l, x) => {
                    h.set(*l, v[x.0 as usize]);
                    continue;
                }
                Op::Bin(op, a, b) => {
                    let (ty, x, y) = (f.ty(*a), v[a.0 as usize], v[b.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, eb, |i, t| bin(*op, lane(x, i, eb), lane(y, i, eb), t))
                }
                Op::Un(op, a) => {
                    let (ty, x) = (f.ty(*a), v[a.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, eb, |i, t| un(*op, lane(x, i, eb), t))
                }
                Op::Cmp(p, a, b) => {
                    let (ty, x, y) = (f.ty(*a), v[a.0 as usize], v[b.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, 1, |i, t| cmp(*p, lane(x, i, eb), lane(y, i, eb), t) as u128)
                }
                Op::Select(c, a, b) => {
                    let (x, y, cv) = (v[a.0 as usize], v[b.0 as usize], v[c.0 as usize]);
                    let ty = f.ty(*a);
                    if f.ty(*c) == Ty::I1 {
                        if cv & 1 == 1 { x } else { y }
                    } else {
                        let eb = ty.scalar().bits();
                        lanewise(ty, eb, |i, _| if lane(cv, i, 1) == 1 { lane(x, i, eb) } else { lane(y, i, eb) })
                    }
                }
                Op::Cast(k, x) => {
                    let to = f.ty(inst.dst.expect("cast without a result"));
                    let (from, x_) = (f.ty(*x), v[x.0 as usize]);
                    let (fb, tb) = (from.scalar().bits(), to.scalar().bits());
                    let (fs, ts) = (from.scalar(), to.scalar());
                    match k {
                        Cast::Bitcast => x_,
                        Cast::Zext => lanewise(to, tb, |i, _| lane(x_, i, fb)),
                        Cast::Sext => lanewise(to, tb, |i, _| sext(lane(x_, i, fb), fs) as u128),
                        Cast::Trunc => lanewise(to, tb, |i, _| lane(x_, i, fb)),
                        _ => lanewise(to, tb, |i, _| fp::cast(*k, lane(x_, i, fb), fs, ts)),
                    }
                }
                Op::FBin(op, a, b) => {
                    let (ty, x, y) = (f.ty(*a), v[a.0 as usize], v[b.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, eb, |i, t| fp::fbin(*op, lane(x, i, eb), lane(y, i, eb), t))
                }
                Op::FUn(op, a) => {
                    let (ty, x) = (f.ty(*a), v[a.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, eb, |i, t| fp::fun(*op, lane(x, i, eb), t))
                }
                Op::Fma(a, b, c) => {
                    let (ty, x, y, z) = (f.ty(*a), v[a.0 as usize], v[b.0 as usize], v[c.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, eb, |i, t| fp::fma(lane(x, i, eb), lane(y, i, eb), lane(z, i, eb), t))
                }
                Op::FCmp(p, a, b) => {
                    let (ty, x, y) = (f.ty(*a), v[a.0 as usize], v[b.0 as usize]);
                    let eb = ty.scalar().bits();
                    lanewise(ty, 1, |i, t| fp::fcmp(*p, lane(x, i, eb), lane(y, i, eb), t) as u128)
                }
                Op::Splat(x) => {
                    let to = f.ty(inst.dst.expect("splat without a result"));
                    let eb = to.scalar().bits();
                    lanewise(to, eb, |_, _| v[x.0 as usize])
                }
                Op::Extract(x, l) => {
                    let eb = f.ty(*x).scalar().bits();
                    lane(v[x.0 as usize], *l as u32, eb)
                }
                Op::Insert(vec, x, l) => {
                    let eb = f.ty(*vec).scalar().bits();
                    let m = f.ty(*x).mask() << (*l as u32 * eb);
                    (v[vec.0 as usize] & !m) | (v[x.0 as usize] << (*l as u32 * eb))
                }
                Op::Shuffle(a, b, idx) => {
                    let ty = f.ty(*a);
                    let (eb, n) = (ty.scalar().bits(), ty.lanes());
                    let (x, y) = (v[a.0 as usize], v[b.0 as usize]);
                    let to = f.ty(inst.dst.expect("shuffle without a result"));
                    lanewise(to, eb, |i, _| {
                        let k = idx[i as usize] as u32;
                        if k < n { lane(x, k, eb) } else { lane(y, k - n, eb) }
                    })
                }
                Op::Fshr(a, b, c) => {
                    assert!(f.ty(*a).lanes() == 1, "fshr of a vector");
                    fshr(v[a.0 as usize], v[b.0 as usize], v[c.0 as usize], f.ty(*a))
                }
                Op::Load(a) => {
                    let ty = f.ty(inst.dst.expect("load without a result"));
                    h.load(v[a.0 as usize] as u64, ty.bits().div_ceil(8))
                }
                Op::Store(a, x) => {
                    let ty = f.ty(*x);
                    h.store(v[a.0 as usize] as u64, ty.bits().div_ceil(8), v[x.0 as usize]);
                    continue;
                }
                Op::AtomicLoad(a, o) => {
                    let ty = f.ty(inst.dst.expect("load without a result"));
                    h.atomic_load(v[a.0 as usize] as u64, ty.bits() / 8, *o)
                }
                Op::AtomicStore(a, x, o) => {
                    let ty = f.ty(*x);
                    h.atomic_store(v[a.0 as usize] as u64, ty.bits() / 8, v[x.0 as usize], *o);
                    continue;
                }
                Op::Rmw(op, a, x, o) => h.rmw(*op, v[a.0 as usize] as u64, f.ty(*x).bits() / 8, v[x.0 as usize], *o),
                Op::Cmpxchg(a, e, n, o) => {
                    let size = f.ty(*e).bits() / 8;
                    h.cmpxchg(v[a.0 as usize] as u64, size, v[e.0 as usize], v[n.0 as usize], *o)
                }
                Op::Fence => {
                    h.fence();
                    continue;
                }
                Op::Call(t, r) => {
                    if !h.call(*t, *r) {
                        return Exit::Unwind;
                    }
                    continue;
                }
                Op::CallIndirect(t, r) => {
                    if !h.call(v[t.0 as usize] as u64, *r) {
                        return Exit::Unwind;
                    }
                    continue;
                }
                Op::Svc { imm, pc } => {
                    h.svc(*imm, *pc);
                    continue;
                }
                Op::SysRead(r) => h.sys_read(*r) as u128,
                Op::Helper(id, args) => {
                    let a: Vec<u128> = args.iter().map(|x| v[x.0 as usize]).collect();
                    h.helper(*id, &a) & f.ty(inst.dst.unwrap()).mask()
                }
                Op::SysWrite(r, x) => {
                    h.sys_write(*r, v[x.0 as usize] as u64);
                    continue;
                }
            };
            if let Some(d) = inst.dst {
                v[d.0 as usize] = r;
            }
        }
        blk = match &b.term {
            Term::Open => panic!("unterminated block in {}", f.name),
            Term::Br(t) => t.0 as usize,
            Term::CondBr(c, t, e) => {
                if v[c.0 as usize] & 1 == 1 {
                    t.0 as usize
                } else {
                    e.0 as usize
                }
            }
            Term::Ret(x) => return Exit::Return(v[x.0 as usize] as u64),
            Term::TailCall(a) => return Exit::Tail(*a),
            Term::TailIndirect(x) => return Exit::Tail(v[x.0 as usize] as u64),
            Term::Switch(x, cases) => {
                let a = v[x.0 as usize] as u64;
                match cases.iter().find(|(k, _)| *k == a) {
                    Some((_, t)) => t.0 as usize,
                    None => return Exit::Tail(a),
                }
            }
            Term::Trap { pc, why } => h.trap(*pc, why),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gir::abi::Ctx;
    use gir::{Builder, Term};
    use std::collections::BTreeMap;

    #[derive(Default)]
    struct Mock {
        ctx: Ctx,
        mem: BTreeMap<u64, u8>,
        calls: Vec<u64>,
        /// A call expecting this return address finds the callee returned elsewhere.
        bad_ret: u64,
    }

    impl Host for Mock {
        fn get(&mut self, l: Loc) -> u128 {
            self.ctx.get(l)
        }
        fn set(&mut self, l: Loc, v: u128) {
            self.ctx.set(l, v)
        }
        fn atomic_load(&mut self, addr: u64, size: u32, _: Ord) -> u128 {
            self.load(addr, size)
        }
        fn atomic_store(&mut self, addr: u64, size: u32, v: u128, _: Ord) {
            self.store(addr, size, v)
        }
        fn rmw(&mut self, op: RmwOp, addr: u64, size: u32, v: u128, _: Ord) -> u128 {
            let old = self.load(addr, size);
            self.store(addr, size, rmw_apply(op, old, v, Ty::from_bytes(size)));
            old
        }
        fn cmpxchg(&mut self, addr: u64, size: u32, expected: u128, new: u128, _: Ord) -> u128 {
            let old = self.load(addr, size);
            if old == expected {
                self.store(addr, size, new);
            }
            old
        }
        fn load(&mut self, addr: u64, size: u32) -> u128 {
            (0..size as u64).map(|i| (*self.mem.get(&(addr + i)).unwrap_or(&0) as u128) << (8 * i)).sum()
        }
        fn store(&mut self, addr: u64, size: u32, v: u128) {
            for i in 0..size as u64 {
                self.mem.insert(addr + i, (v >> (8 * i)) as u8);
            }
        }
        fn fence(&mut self) {}
        fn helper(&mut self, id: u32, _: &[u128]) -> u128 {
            panic!("helper {id:#x} in a test without helpers")
        }
        fn call(&mut self, target: u64, ret: u64) -> bool {
            self.calls.push(target);
            ret != self.bad_ret
        }
        fn svc(&mut self, _: u32, _: u64) {}
        fn sys_read(&mut self, _: u32) -> u64 {
            0
        }
        fn sys_write(&mut self, _: u32, _: u64) {}
        fn trap(&mut self, pc: u64, why: &str) -> ! {
            panic!("trap at {pc:#x}: {why}")
        }
    }

    #[test]
    fn arithmetic_edges() {
        let t32 = Ty::I32;
        assert_eq!(bin(BinOp::SDiv, 0x8000_0000, 0xffff_ffff, t32), 0x8000_0000);
        assert_eq!(bin(BinOp::SDiv, 7, 0, t32), 0);
        assert_eq!(bin(BinOp::SDiv, (-7i32) as u32 as u128, 2, t32), (-3i32) as u32 as u128);
        assert_eq!(bin(BinOp::UDiv, 7, 0, t32), 0);
        assert_eq!(bin(BinOp::Ashr, 0x8000_0000, 31, t32), 0xffff_ffff);
        assert_eq!(bin(BinOp::Sub, 0, 1, Ty::I64), u64::MAX as u128);
        assert_eq!(bin(BinOp::SDiv, 1u128 << 127, u128::MAX, Ty::I128), 1u128 << 127);
        assert_eq!(un(UnOp::Clz, 0, t32), 32);
        assert_eq!(un(UnOp::Clz, 1, Ty::I64), 63);
        assert_eq!(un(UnOp::Rbit, 1, t32), 0x8000_0000);
        assert_eq!(un(UnOp::Bswap, 0x1122_3344, t32), 0x4433_2211);
        assert_eq!(fshr(0x1, 0x0, 4, t32), 0x1000_0000);
        assert_eq!(fshr(0xdead, 0xbeef, 32, t32), 0xbeef);
        assert!(cmp(Pred::Slt, 0xff, 0x01, Ty::I8));
        assert!(!cmp(Pred::Ult, 0xff, 0x01, Ty::I8));
        assert_eq!(rmw_apply(RmwOp::Smax, 0xff, 0x01, Ty::I8), 0x01);
        assert_eq!(rmw_apply(RmwOp::Umax, 0xff, 0x01, Ty::I8), 0xff);
        assert_eq!(rmw_apply(RmwOp::Smin, 0x8000, 0x7fff, Ty::I16), 0x8000);
        assert_eq!(rmw_apply(RmwOp::Add, 0xff, 0x02, Ty::I8), 0x01);
    }

    /// x0 = sum of 1..=x0 with a loop, store it at x1, call 0x1000, return.
    #[test]
    fn loop_memory_and_calls() {
        let mut b = Builder::new(Function::new(0x100, "t"));
        let entry = b.f.add_block(0x100);
        let head = b.f.add_block(0x104);
        let body = b.f.add_block(0x108);
        let done = b.f.add_block(0x10c);
        b.switch_to(entry);
        let z = b.konst(Ty::I64, 0);
        b.set(Loc::X(2), z);
        b.terminate(Term::Br(head));
        b.switch_to(head);
        let n = b.get(Loc::X(0));
        let c = b.cmp_k(Pred::Eq, n, 0);
        b.terminate(Term::CondBr(c, done, body));
        b.switch_to(body);
        let n = b.get(Loc::X(0));
        let s = b.get(Loc::X(2));
        let s = b.add(s, n);
        b.set(Loc::X(2), s);
        let n = b.bin_k(BinOp::Sub, n, 1);
        b.set(Loc::X(0), n);
        b.terminate(Term::Br(head));
        b.switch_to(done);
        let p = b.get(Loc::X(1));
        let s = b.get(Loc::X(2));
        let s32 = b.trunc(s, Ty::I32);
        b.store(p, s32);
        b.call(0x1000, 0x2000);
        let lr = b.get(Loc::X(30));
        b.terminate(Term::Ret(lr));
        let f = b.finish();

        let mut h = Mock::default();
        h.ctx.x[0] = 10;
        h.ctx.x[1] = 0x5000;
        h.ctx.x[30] = 0x7777;
        assert_eq!(run(&f, &mut h), Exit::Return(0x7777));
        assert_eq!(h.load(0x5000, 4), 55);
        assert_eq!(h.load(0x5004, 4), 0);
        assert_eq!(h.calls, vec![0x1000]);
    }

    #[test]
    fn call_returning_elsewhere_unwinds() {
        let mut b = Builder::new(Function::new(0x300, "u"));
        let entry = b.f.add_block(0x300);
        b.switch_to(entry);
        b.call(0x1000, 0x304);
        let one = b.konst(Ty::I64, 1);
        b.set(Loc::X(0), one);
        let lr = b.get(Loc::X(30));
        b.terminate(Term::Ret(lr));
        let f = b.finish();
        let mut h = Mock { bad_ret: 0x304, ..Mock::default() };
        assert_eq!(run(&f, &mut h), Exit::Unwind);
        assert_eq!(h.ctx.x[0], 0, "nothing after the call ran");
    }

    #[test]
    fn switch_falls_back_to_tail() {
        let mut b = Builder::new(Function::new(0x200, "s"));
        let entry = b.f.add_block(0x200);
        let case = b.f.add_block(0x210);
        b.switch_to(entry);
        let x = b.get(Loc::X(0));
        b.terminate(Term::Switch(x, vec![(0x210, case)]));
        b.switch_to(case);
        b.terminate(Term::Ret(x));
        let f = b.finish();
        let mut h = Mock::default();
        h.ctx.x[0] = 0x210;
        assert_eq!(run(&f, &mut h), Exit::Return(0x210));
        h.ctx.x[0] = 0x9999;
        assert_eq!(run(&f, &mut h), Exit::Tail(0x9999));
    }
}
