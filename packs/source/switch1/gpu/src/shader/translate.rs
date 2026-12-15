//! Maxwell to SPIR-V. Registers (R0-R254, RZ reads 0) and predicates (P0-P6, PT is true) are
//! function variables. The program becomes one loop around a switch on the address of the next
//! basic block (`pc`); each block runs its instructions, stores the next address and goes round
//! again, until EXIT stores [`DONE`]. Instructions under a predicate are wrapped in a selection.
//! SSY/PBK/PCNT push their target on a stack of their own, SYNC/BRK/CONT pop it.
//!
//! Arithmetic rounds to nearest whatever mode an instruction asks for, and denormals are what
//! the host does (docs/dev/debt.md).
//!
//! Instruction semantics follow Eden's translator (yuzu Emulator Project) where its comments and
//! code describe the hardware; anything not handled is an error naming the instruction.

use std::collections::{BTreeSet, HashMap};

use super::spirv::*;
use super::{
    AttribType, CBUFS, Op, Options, OutputType, STORAGE, Shader, Stage, TEXTURE_CBUF, TEXTURES, Texture, TextureKind,
    decode,
};

const DONE: u32 = u32::MAX;
const RZ: u32 = 255;
const PT: u32 = 7;
const STACK: u32 = 16;

fn bits(insn: u64, lo: u32, n: u32) -> u32 {
    ((insn >> lo) & ((1u64 << n) - 1)) as u32
}
fn bit(insn: u64, n: u32) -> bool {
    insn >> n & 1 != 0
}
fn sext(v: u32, n: u32) -> i32 {
    ((v << (32 - n)) as i32) >> (32 - n)
}

/// The address of the instruction after the one at `a` (scheduling words skipped).
/// A bindless handle's constant buffer words: (buffer, byte offset, a second word ORed in).
type HandleSource = (u32, u32, Option<(u32, u32)>);

fn next(a: u32) -> u32 {
    if (a + 8).is_multiple_of(32) { a + 16 } else { a + 8 }
}

/// A relative branch's target: the offset counts from the word after the branch, scheduling
/// word or not. A target on a scheduling word is the instruction after it (Eden's
/// `Location::Align`).
fn branch_target(a: u32, insn: u64) -> u32 {
    let t = (a as i32 + 8 + sext(bits(insn, 20, 24), 24)) as u32;
    if t.is_multiple_of(32) { t + 8 } else { t }
}

/// Translates a program (header and code, as read from memory) for a stage.
pub fn translate(stage: Stage, program: &[u8], opts: &Options) -> Result<Shader, String> {
    if program.len() < 0x58 || !program.len().is_multiple_of(8) {
        return Err(format!("a shader program of {:#x} bytes", program.len()));
    }
    let sph: Vec<u32> = program[..0x50].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let words: Vec<u64> = program[0x50..].chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut t = T::new(stage, sph, words, opts);
    t.storage = storage_candidates(&t.code);
    // Only compute programs write global memory (the other stages' stores are dropped).
    t.writes =
        stage == Stage::Compute && t.code.iter().any(|&i| matches!(decode(i), Some(Op::STG | Op::RED | Op::ATOM)));
    if stage == Stage::Fragment {
        let written = t.sph[18];
        let mask = (0..8).fold(0u8, |mask, rt| {
            let enabled = written >> (rt * 4) & 0xf != 0;
            if enabled && opts.outputs[rt as usize] == OutputType::Unorm16 { mask | (1 << rt) } else { mask }
        });
        if mask != 0 {
            t.m.module_processed(&format!("theseus.unorm16={mask:02x}"));
        }
    }
    t.run()?;
    Ok(t.finish())
}

/// Where NVN puts storage buffer descriptors in constant buffer 0 (Eden's `nvn_bias`): 16-byte
/// entries from 0x100 to 0x700.
const NVN_STORAGE: std::ops::Range<u32> = 0x100..0x700;

/// The storage buffers a program's global memory reads may go to: the NVN descriptor slots it
/// reads from constant buffer 0 (an address is built from a slot's words). None if it does not
/// read global memory.
fn storage_candidates(code: &[u64]) -> Vec<u32> {
    if !code.iter().any(|&i| matches!(decode(i), Some(Op::LDG | Op::STG | Op::RED | Op::ATOM))) {
        return vec![];
    }
    let mut slots = BTreeSet::new();
    for (i, &insn) in code.iter().enumerate() {
        if i % 4 == 0 {
            continue;
        }
        let Some(op) = decode(insn) else { continue };
        let name = format!("{op:?}");
        if !(name.ends_with("_cbuf") || name.ends_with("_rc") || name.ends_with("_cr")) {
            continue;
        }
        let (index, byte) = (bits(insn, 34, 5), bits(insn, 20, 14) * 4);
        if index == 0 && NVN_STORAGE.contains(&byte) && byte.is_multiple_of(16) {
            slots.insert(byte);
        }
    }
    slots.into_iter().collect()
}

#[derive(Clone, Copy)]
enum Stack {
    Sync = 0,
    Break = 1,
    Cont = 2,
}

struct T<'o> {
    m: Module,
    stage: Stage,
    sph: Vec<u32>,
    code: Vec<u64>,
    opts: &'o Options,
    u: Id,
    f: Id,
    b: Id,
    v4: Id,
    regs: HashMap<u32, Id>,
    /// Registers holding a known constant at this point of the block.
    known: HashMap<u32, u32>,
    preds: HashMap<u32, Id>,
    inputs: HashMap<u32, Id>,
    outputs: HashMap<u32, Id>,
    builtins: HashMap<u32, Id>,
    frag_out: HashMap<u32, Id>,
    cbufs: HashMap<u32, Id>,
    /// Bytes from the start of each constant buffer the program can read (`u32::MAX`: any).
    cbuf_reach: [u32; CBUFS as usize],
    textures: Vec<(Texture, Id)>,
    /// Condition code flags: zero, sign, carry, overflow.
    cc: [Option<Id>; 4],
    /// Constant buffer 0 offsets of the storage buffers global memory reads may go to.
    storage: Vec<u32>,
    storage_vars: HashMap<usize, Id>,
    /// The storage buffers are written.
    writes: bool,
    /// The workgroup's shared memory (LDS, STS), made on first use.
    shared: Option<Id>,
    /// The thread's local memory (LDL, STL), made on first use.
    local_mem: Option<Id>,
    interface: Vec<Id>,
    pc: Id,
    stacks: [Option<(Id, Id)>; 3],
    sw_merge: Id,
    func: Id,
    /// The address of the instruction being translated.
    at: u32,
}

impl<'o> T<'o> {
    fn new(stage: Stage, sph: Vec<u32>, code: Vec<u64>, opts: &'o Options) -> T<'o> {
        let mut m = Module::new();
        m.capability(1); // Shader
        let (u, f, b) = (m.u32(), m.f32(), m.bool());
        let v4 = m.vec(f, 4);
        let pc = 0;
        let (sw_merge, func) = (m.id(), m.id());
        T {
            m,
            stage,
            sph,
            code,
            opts,
            u,
            f,
            b,
            v4,
            regs: HashMap::new(),
            known: HashMap::new(),
            preds: HashMap::new(),
            inputs: HashMap::new(),
            outputs: HashMap::new(),
            builtins: HashMap::new(),
            frag_out: HashMap::new(),
            cbufs: HashMap::new(),
            cbuf_reach: [0; CBUFS as usize],
            textures: Vec::new(),
            cc: [None; 4],
            storage: Vec::new(),
            storage_vars: HashMap::new(),
            writes: false,
            shared: None,
            local_mem: None,
            interface: Vec::new(),
            pc,
            stacks: [None; 3],
            sw_merge,
            func,
            at: 0,
        }
    }

    fn insn(&self, a: u32) -> u64 {
        self.code[(a / 8) as usize]
    }

    fn err(&self, what: impl std::fmt::Display) -> String {
        format!("shader instruction at {:#x} ({:#018x}): {what}", self.at, self.insn(self.at))
    }

    // Constants and variables.

    fn cu(&mut self, v: u32) -> Id {
        self.m.const_u32(v)
    }
    fn cf(&mut self, v: f32) -> Id {
        self.m.const_f32(v)
    }

    /// A function variable starting out as `init`.
    fn var(&mut self, ty: Id, init: Id) -> Id {
        let p = self.m.ptr(SC_FUNCTION, ty);
        let id = self.m.id();
        self.m.locals.extend([(5 << 16) | OP_VARIABLE as u32, p, id, SC_FUNCTION, init]);
        id
    }

    fn reg_var(&mut self, r: u32) -> Id {
        if let Some(&v) = self.regs.get(&r) {
            return v;
        }
        let zero = self.cu(0);
        let id = self.var(self.u, zero);
        self.regs.insert(r, id);
        id
    }

    fn x(&mut self, r: u32) -> Id {
        if r == RZ {
            return self.cu(0);
        }
        let v = self.reg_var(r);
        self.m.op(OP_LOAD, self.u, &[v])
    }

    fn fx(&mut self, r: u32) -> Id {
        let v = self.x(r);
        self.m.op(OP_BITCAST, self.f, &[v])
    }

    fn set_x(&mut self, r: u32, v: Id) {
        self.known.remove(&r);
        if r != RZ {
            let var = self.reg_var(r);
            self.m.emit(OP_STORE, &[var, v]);
        }
    }

    fn set_f(&mut self, r: u32, v: Id) {
        let u = self.m.op(OP_BITCAST, self.u, &[v]);
        self.set_x(r, u);
    }

    fn pred_var(&mut self, p: u32) -> Id {
        if let Some(&v) = self.preds.get(&p) {
            return v;
        }
        let f = self.m.const_bool(false);
        let v = self.var(self.b, f);
        self.preds.insert(p, v);
        v
    }

    fn pred(&mut self, p: u32, neg: bool) -> Id {
        let v = if p == PT {
            self.m.const_bool(true)
        } else {
            let var = self.pred_var(p);
            self.m.op(OP_LOAD, self.b, &[var])
        };
        if neg { self.m.op(OP_LOGICAL_NOT, self.b, &[v]) } else { v }
    }

    fn set_pred(&mut self, p: u32, v: Id) {
        if p != PT {
            let var = self.pred_var(p);
            self.m.emit(OP_STORE, &[var, v]);
        }
    }

    fn cc_var(&mut self, flag: usize) -> Id {
        if let Some(v) = self.cc[flag] {
            return v;
        }
        let f = self.m.const_bool(false);
        let v = self.var(self.b, f);
        self.cc[flag] = Some(v);
        v
    }

    /// A condition-code test (the 5-bit code of CSETP and flow control). The flags carry no
    /// NaN state, so the unordered variants test like the ordered ones.
    fn cc_test(&mut self, code: u32) -> Result<Id, String> {
        let b = self.b;
        let t = self.m.const_bool(true);
        let f = self.m.const_bool(false);
        let flag = |s: &mut Self, i: usize| {
            let var = s.cc_var(i);
            s.m.op(OP_LOAD, b, &[var])
        };
        let not = |s: &mut Self, v: Id| s.m.op(OP_LOGICAL_NOT, b, &[v]);
        let or = |s: &mut Self, x: Id, y: Id| s.m.op(OP_LOGICAL_OR, b, &[x, y]);
        let and = |s: &mut Self, x: Id, y: Id| s.m.op(OP_LOGICAL_AND, b, &[x, y]);
        Ok(match code {
            0 => f,
            15 => t,
            1 | 9 => {
                let (z, s) = (flag(self, 0), flag(self, 1));
                let nz = not(self, z);
                and(self, s, nz)
            }
            2 | 10 => {
                let (z, s) = (flag(self, 0), flag(self, 1));
                let ns = not(self, s);
                and(self, z, ns)
            }
            3 | 11 => {
                let (z, s) = (flag(self, 0), flag(self, 1));
                or(self, s, z)
            }
            4 | 12 => {
                let (z, s) = (flag(self, 0), flag(self, 1));
                let r = or(self, s, z);
                not(self, r)
            }
            5 | 13 => {
                let z = flag(self, 0);
                not(self, z)
            }
            6 | 14 => {
                let (z, s) = (flag(self, 0), flag(self, 1));
                let ns = not(self, s);
                or(self, ns, z)
            }
            16 => {
                let o = flag(self, 3);
                not(self, o)
            }
            17 => flag(self, 2),
            19 => {
                let (z, c) = (flag(self, 0), flag(self, 2));
                or(self, c, z)
            }
            20 => {
                let (z, c) = (flag(self, 0), flag(self, 2));
                let r = or(self, c, z);
                not(self, r)
            }
            22 => {
                let c = flag(self, 2);
                not(self, c)
            }
            23 => flag(self, 3),
            n => return Err(self.err(format!("condition code test {n:#x}"))),
        })
    }

    /// Sets the zero, sign, carry and overflow flags.
    fn set_cc(&mut self, flags: [Id; 4]) {
        for (i, v) in flags.into_iter().enumerate() {
            let var = self.cc_var(i);
            self.m.emit(OP_STORE, &[var, v]);
        }
    }

    /// The zero and sign flags of a result, the carry and overflow flags cleared.
    fn set_cc_zs(&mut self, v: Id) {
        let (zero, f) = (self.cu(0), self.m.const_bool(false));
        let z = self.m.op(OP_I_EQUAL, self.b, &[v, zero]);
        let s = self.m.op(OP_S_LESS_THAN, self.b, &[v, zero]);
        self.set_cc([z, s, f, f]);
    }

    fn carry(&mut self) -> Id {
        let var = self.cc_var(2);
        self.m.op(OP_LOAD, self.b, &[var])
    }

    fn stack(&mut self, s: Stack) -> (Id, Id) {
        if let Some(v) = self.stacks[s as usize] {
            return v;
        }
        let arr = self.m.array(self.u, STACK);
        let zero = self.cu(0);
        let v = (self.m.local(arr), self.var(self.u, zero));
        self.stacks[s as usize] = Some(v);
        v
    }

    fn cbuf_var(&mut self, index: u32) -> Id {
        if let Some(&v) = self.cbufs.get(&index) {
            return v;
        }
        let u = self.u;
        let arr = self.m.distinct_type(OP_TYPE_RUNTIME_ARRAY, &[u]);
        self.m.decorate(arr, &[DEC_ARRAY_STRIDE, 4]);
        let st = self.m.distinct_type(OP_TYPE_STRUCT, &[arr]);
        self.m.decorate(st, &[DEC_BLOCK]);
        self.m.member_decorate(st, 0, &[DEC_OFFSET, 0]);
        self.m.member_decorate(st, 0, &[DEC_NON_WRITABLE]);
        let v = self.m.global(SC_STORAGE_BUFFER, st);
        self.m.decorate(v, &[DEC_DESCRIPTOR_SET, self.opts.descriptor_set]);
        self.m.decorate(v, &[DEC_BINDING, index]);
        self.cbufs.insert(index, v);
        v
    }

    /// Storage buffer `j` (of [`Shader::storage`]): a runtime array of words.
    fn storage_var(&mut self, j: usize) -> Id {
        if let Some(&v) = self.storage_vars.get(&j) {
            return v;
        }
        let u = self.u;
        let arr = self.m.distinct_type(OP_TYPE_RUNTIME_ARRAY, &[u]);
        self.m.decorate(arr, &[DEC_ARRAY_STRIDE, 4]);
        let st = self.m.distinct_type(OP_TYPE_STRUCT, &[arr]);
        self.m.decorate(st, &[DEC_BLOCK]);
        self.m.member_decorate(st, 0, &[DEC_OFFSET, 0]);
        if !self.writes {
            self.m.member_decorate(st, 0, &[DEC_NON_WRITABLE]);
        }
        let v = self.m.global(SC_STORAGE_BUFFER, st);
        self.m.decorate(v, &[DEC_DESCRIPTOR_SET, self.opts.descriptor_set]);
        self.m.decorate(v, &[DEC_BINDING, CBUFS + TEXTURES + j as u32]);
        self.storage_vars.insert(j, v);
        v
    }

    /// The 32-bit word at word index `word` (an id) of constant buffer `index`.
    fn cbuf_word(&mut self, index: u32, word: Id) -> Id {
        self.cbuf_reach[index as usize] = u32::MAX;
        self.cbuf_load(index, word)
    }

    /// The 32-bit word at constant word index `word` of constant buffer `index`.
    fn cbuf_const(&mut self, index: u32, word: u32) -> Id {
        let r = &mut self.cbuf_reach[index as usize];
        *r = (*r).max((word + 1) * 4);
        let w = self.cu(word);
        self.cbuf_load(index, w)
    }

    fn cbuf_load(&mut self, index: u32, word: Id) -> Id {
        let var = self.cbuf_var(index);
        let zero = self.cu(0);
        let p = self.m.ptr(SC_STORAGE_BUFFER, self.u);
        let ptr = self.m.op(OP_ACCESS_CHAIN, p, &[var, zero, word]);
        self.m.op(OP_LOAD, self.u, &[ptr])
    }

    fn io_var(&mut self, class: u32, ty: Id, decorations: &[&[u32]]) -> Id {
        let v = self.m.global(class, ty);
        for d in decorations {
            self.m.decorate(v, d);
        }
        self.interface.push(v);
        v
    }

    /// A flat `u32` input built-in of the fragment stage.
    fn builtin_flat_u32(&mut self, which: u32) -> Id {
        if let Some(&v) = self.builtins.get(&which) {
            return v;
        }
        let u = self.u;
        let v = self.io_var(SC_INPUT, u, &[&[DEC_BUILT_IN, which], &[DEC_FLAT]]);
        self.builtins.insert(which, v);
        v
    }

    fn builtin(&mut self, class: u32, ty: Id, which: u32) -> Id {
        if let Some(&v) = self.builtins.get(&which) {
            return v;
        }
        let v = if which == BUILTIN_POSITION && class == SC_OUTPUT {
            // Components a vertex shader never writes read as (0, 0, 0, 1) on the hardware.
            let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
            let init = self.m.const_vec(ty, &[z, z, z, o]);
            let v = self.m.global_init(class, ty, init);
            self.m.decorate(v, &[DEC_BUILT_IN, which]);
            // The same position math in two programs must give the same depth (depth prepasses
            // tested with EQUAL, shadow and decal passes).
            self.m.decorate(v, &[DEC_INVARIANT]);
            self.interface.push(v);
            v
        } else {
            self.io_var(class, ty, &[&[DEC_BUILT_IN, which]])
        };
        self.builtins.insert(which, v);
        v
    }

    /// Component `c` of a vec4 variable, as a pointer.
    fn component(&mut self, class: u32, var: Id, c: u32) -> Id {
        let p = self.m.ptr(class, self.f);
        let ci = self.cu(c);
        self.m.op(OP_ACCESS_CHAIN, p, &[var, ci])
    }

    // Operands.

    fn reg8(&mut self, insn: u64) -> Id {
        self.x(bits(insn, 8, 8))
    }
    fn reg20(&mut self, insn: u64) -> Id {
        self.x(bits(insn, 20, 8))
    }
    fn reg39(&mut self, insn: u64) -> Id {
        self.x(bits(insn, 39, 8))
    }
    fn imm20(&mut self, insn: u64) -> Id {
        let v = bits(insn, 20, 19);
        let v = if bit(insn, 56) { v.wrapping_sub(1 << 19) } else { v };
        self.cu(v)
    }
    fn fimm20(&mut self, insn: u64) -> Id {
        let v = bits(insn, 20, 19) << 12 | (bit(insn, 56) as u32) << 31;
        self.cu(v)
    }
    fn imm32(&mut self, insn: u64) -> Id {
        self.cu(bits(insn, 20, 32))
    }
    fn cbuf(&mut self, insn: u64) -> Result<Id, String> {
        let (index, word) = (bits(insn, 34, 5), bits(insn, 20, 14));
        if index >= CBUFS {
            return Err(self.err(format!("constant buffer {index}")));
        }
        Ok(self.cbuf_const(index, word))
    }
    fn as_f(&mut self, v: Id) -> Id {
        self.m.op(OP_BITCAST, self.f, &[v])
    }
    fn as_u(&mut self, v: Id) -> Id {
        self.m.op(OP_BITCAST, self.u, &[v])
    }

    /// Operand B of an instruction with register, constant buffer and immediate forms.
    fn src_b(&mut self, op: Op, insn: u64, float: bool) -> Result<Id, String> {
        let name = format!("{op:?}");
        let v = if name.ends_with("_reg") {
            self.reg20(insn)
        } else if name.ends_with("_cbuf") {
            self.cbuf(insn)?
        } else if name.ends_with("_imm") {
            if float { self.fimm20(insn) } else { self.imm20(insn) }
        } else if name.ends_with("32I") {
            self.imm32(insn)
        } else {
            return Err(self.err(format!("{op:?} has no operand B form")));
        };
        Ok(v)
    }

    fn fsrc_b(&mut self, op: Op, insn: u64) -> Result<Id, String> {
        let v = self.src_b(op, insn, true)?;
        Ok(self.as_f(v))
    }

    // Arithmetic helpers.

    fn abs_neg(&mut self, v: Id, abs: bool, neg: bool) -> Id {
        let f = self.f;
        let v = if abs { self.m.ext(f, GLSL_F_ABS, &[v]) } else { v };
        if neg { self.m.op(OP_F_NEGATE, f, &[v]) } else { v }
    }

    // Doubles: a register pair (low word first) holds one.

    fn dpair(&mut self, lo: Id, hi: Id) -> Id {
        self.m.capability(10); // Float64
        let (u, d) = (self.u, self.m.f64());
        let v2 = self.m.vec(u, 2);
        let pair = self.m.op(OP_COMPOSITE_CONSTRUCT, v2, &[lo, hi]);
        self.m.op(OP_BITCAST, d, &[pair])
    }

    fn dreg(&mut self, r: u32) -> Id {
        let (lo, hi) = (self.x(r), self.x(if r == RZ { RZ } else { r + 1 }));
        self.dpair(lo, hi)
    }

    fn set_d(&mut self, r: u32, v: Id) {
        let u = self.u;
        let v2 = self.m.vec(u, 2);
        let pair = self.m.op(OP_BITCAST, v2, &[v]);
        let lo = self.m.op(OP_COMPOSITE_EXTRACT, u, &[pair, 0]);
        let hi = self.m.op(OP_COMPOSITE_EXTRACT, u, &[pair, 1]);
        self.set_x(r, lo);
        if r != RZ {
            self.set_x(r + 1, hi);
        }
    }

    /// Operand B of a double instruction: a register pair, two constant buffer words, or the
    /// high 20 bits of the double.
    fn dsrc_b(&mut self, op: Op, insn: u64) -> Result<Id, String> {
        let name = format!("{op:?}");
        if name.ends_with("_reg") {
            return Ok(self.dreg(bits(insn, 20, 8)));
        }
        if name.ends_with("_cbuf") {
            let (index, word) = (bits(insn, 34, 5), bits(insn, 20, 14));
            if index >= CBUFS {
                return Err(self.err(format!("constant buffer {index}")));
            }
            let (lo, hi) = (self.cbuf_const(index, word), self.cbuf_const(index, word + 1));
            return Ok(self.dpair(lo, hi));
        }
        if name.ends_with("_imm") {
            let lo = self.cu(0);
            let hi = self.cu(bits(insn, 20, 19) << 12 | (bit(insn, 56) as u32) << 31);
            return Ok(self.dpair(lo, hi));
        }
        Err(self.err(format!("{op:?} has no operand B form")))
    }

    fn dabs_neg(&mut self, v: Id, abs: bool, neg: bool) -> Id {
        let d = self.m.f64();
        let v = if abs { self.m.ext(d, GLSL_F_ABS, &[v]) } else { v };
        if neg { self.m.op(OP_F_NEGATE, d, &[v]) } else { v }
    }

    fn saturate(&mut self, v: Id) -> Id {
        let (zero, one) = (self.cf(0.0), self.cf(1.0));
        self.m.ext(self.f, GLSL_N_CLAMP, &[v, zero, one])
    }

    /// FMZ: a product with a zero factor is zero (`result` when neither is).
    fn fmz(&mut self, a: Id, b: Id, zero_result: Id, result: Id) -> Id {
        let zero = self.cf(0.0);
        let za = self.m.op(OP_F_ORD_EQUAL, self.b, &[a, zero]);
        let zb = self.m.op(OP_F_ORD_EQUAL, self.b, &[b, zero]);
        let any = self.m.op(OP_LOGICAL_OR, self.b, &[za, zb]);
        self.m.op(OP_SELECT, self.f, &[any, zero_result, result])
    }

    fn fcompare(&mut self, a: Id, b: Id, op: u32) -> Id {
        let ops = [
            0,
            OP_F_ORD_LESS_THAN,
            OP_F_ORD_EQUAL,
            OP_F_ORD_LESS_THAN_EQUAL,
            OP_F_ORD_GREATER_THAN,
            OP_F_ORD_NOT_EQUAL,
            OP_F_ORD_GREATER_THAN_EQUAL,
            0,
            0,
            OP_F_UNORD_LESS_THAN,
            OP_F_UNORD_EQUAL,
            OP_F_UNORD_LESS_THAN_EQUAL,
            OP_F_UNORD_GREATER_THAN,
            OP_F_UNORD_NOT_EQUAL,
            OP_F_UNORD_GREATER_THAN_EQUAL,
            0,
        ];
        match op {
            0 => self.m.const_bool(false),
            15 => self.m.const_bool(true),
            7 | 8 => {
                let na = self.m.op(OP_IS_NAN, self.b, &[a]);
                let nb = self.m.op(OP_IS_NAN, self.b, &[b]);
                let any = self.m.op(OP_LOGICAL_OR, self.b, &[na, nb]);
                if op == 8 { any } else { self.m.op(OP_LOGICAL_NOT, self.b, &[any]) }
            }
            _ => self.m.op(ops[op as usize], self.b, &[a, b]),
        }
    }

    fn icompare(&mut self, a: Id, b: Id, op: u32, signed: bool) -> Id {
        let o = match (op, signed) {
            (0, _) => return self.m.const_bool(false),
            (7, _) => return self.m.const_bool(true),
            (1, false) => OP_U_LESS_THAN,
            (1, true) => OP_S_LESS_THAN,
            (2, _) => OP_I_EQUAL,
            (3, false) => OP_U_LESS_THAN_EQUAL,
            (3, true) => OP_S_LESS_THAN_EQUAL,
            (4, false) => OP_U_GREATER_THAN,
            (4, true) => OP_S_GREATER_THAN,
            (5, _) => OP_I_NOT_EQUAL,
            (6, false) => OP_U_GREATER_THAN_EQUAL,
            _ => OP_S_GREATER_THAN_EQUAL,
        };
        self.m.op(o, self.b, &[a, b])
    }

    fn combine(&mut self, a: Id, b: Id, bop: u32) -> Result<Id, String> {
        let o = match bop {
            0 => OP_LOGICAL_AND,
            1 => OP_LOGICAL_OR,
            2 => OP_LOGICAL_NOT_EQUAL,
            _ => return Err(self.err("boolean operation 3")),
        };
        Ok(self.m.op(o, self.b, &[a, b]))
    }

    /// The two results of a set-predicate instruction: `cmp bop p` and `!cmp bop p`.
    fn set_predicates(&mut self, insn: u64, cmp: Id) -> Result<(), String> {
        let p = self.pred(bits(insn, 39, 3), bit(insn, 42));
        let bop = bits(insn, 45, 2);
        let a = self.combine(cmp, p, bop)?;
        let ncmp = self.m.op(OP_LOGICAL_NOT, self.b, &[cmp]);
        let b = self.combine(ncmp, p, bop)?;
        self.set_pred(bits(insn, 3, 3), a);
        self.set_pred(bits(insn, 0, 3), b);
        Ok(())
    }

    /// Condition codes of the sum `v = a + b`: zero, sign, carry out of the unsigned sum, and
    /// overflow when both operands' signs differ from the result's.
    fn add_cc(&mut self, a: Id, bv: Id, v: Id) {
        let (u, b) = (self.u, self.b);
        let (zero, w) = (self.cu(0), self.cu(31));
        let z = self.m.op(OP_I_EQUAL, b, &[v, zero]);
        let sgn = self.m.op(OP_S_LESS_THAN, b, &[v, zero]);
        let c = self.m.op(OP_U_LESS_THAN, b, &[v, a]);
        let xa = self.m.op(OP_BITWISE_XOR, u, &[a, v]);
        let xb = self.m.op(OP_BITWISE_XOR, u, &[bv, v]);
        let both = self.m.op(OP_BITWISE_AND, u, &[xa, xb]);
        let top = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[both, w]);
        let o = self.m.op(OP_I_NOT_EQUAL, b, &[top, zero]);
        self.set_cc([z, sgn, c, o]);
    }

    /// The two halves of a packed-half operand as floats (`swizzle`: 0 H1_H0, 1 whole float,
    /// 2 H0_H0, 3 H1_H1). Half precision is computed in f32 and rounded when stored.
    fn half_pair(&mut self, v: Id, swizzle: u32) -> (Id, Id) {
        if swizzle == 1 {
            let f = self.as_f(v);
            return (f, f);
        }
        let v2 = self.m.vec(self.f, 2);
        let pair = self.m.ext(v2, GLSL_UNPACK_HALF_2X16, &[v]);
        let lo = self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[pair, 0]);
        let hi = self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[pair, 1]);
        match swizzle {
            0 => (lo, hi),
            2 => (lo, lo),
            _ => (hi, hi),
        }
    }

    /// Stores two half results into `dest` per the merge mode (0 H1_H0, 1 whole float, 2 and 3
    /// replace one half of the old value).
    fn half_store(&mut self, dest: u32, lo: Id, hi: Id, merge: u32) {
        let (u, v2) = (self.u, self.m.vec(self.f, 2));
        let pair = self.m.op(OP_COMPOSITE_CONSTRUCT, v2, &[lo, hi]);
        let packed = self.m.ext(u, GLSL_PACK_HALF_2X16, &[pair]);
        let v = match merge {
            0 => packed,
            1 => {
                let back = self.m.ext(v2, GLSL_UNPACK_HALF_2X16, &[packed]);
                let l = self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[back, 0]);
                self.as_u(l)
            }
            _ => {
                let old = self.x(dest);
                let (lo_mask, hi_mask) = (self.cu(0xffff), self.cu(0xffff_0000));
                let (keep, take) = if merge == 2 { (hi_mask, lo_mask) } else { (lo_mask, hi_mask) };
                let k = self.m.op(OP_BITWISE_AND, u, &[old, keep]);
                let t = self.m.op(OP_BITWISE_AND, u, &[packed, take]);
                self.m.op(OP_BITWISE_OR, u, &[k, t])
            }
        };
        self.set_x(dest, v);
    }

    /// The packed immediate of the half-precision immediate forms.
    fn half_imm(&mut self, insn: u64) -> Id {
        let v = bits(insn, 20, 9) << 6
            | (bit(insn, 29) as u32) << 15
            | bits(insn, 30, 9) << 22
            | (bit(insn, 56) as u32) << 31;
        self.cu(v)
    }

    /// HADD2, HMUL2 and HFMA2: two half-precision lanes computed in f32.
    fn half_arith(&mut self, op: Op, insn: u64) -> Result<(), String> {
        let name = format!("{op:?}");
        let (dest, a) = (bits(insn, 0, 8), self.reg8(insn));
        let ty = &name[..5];
        let sat = bit(insn, if name.ends_with("_reg") { 32 } else { 52 });
        let (merge, swz_a) = (bits(insn, 49, 2), bits(insn, 47, 2));
        let (al, ah) = self.half_pair(a, swz_a);
        let (lo, hi);
        if ty == "HFMA2" {
            // (src_b, swizzle, neg) and (src_c, swizzle, neg), precision.
            let (b, swz_b, neg_b, c, swz_c, neg_c, prec) = match &name[6..] {
                "reg" => (
                    self.reg20(insn),
                    bits(insn, 28, 2),
                    bit(insn, 31),
                    self.reg39(insn),
                    bits(insn, 35, 2),
                    bit(insn, 30),
                    bits(insn, 37, 2),
                ),
                "rc" => (
                    self.reg39(insn),
                    bits(insn, 53, 2),
                    bit(insn, 56),
                    self.cbuf(insn)?,
                    1,
                    bit(insn, 51),
                    bits(insn, 57, 2),
                ),
                "cr" => (
                    self.cbuf(insn)?,
                    1,
                    bit(insn, 56),
                    self.reg39(insn),
                    bits(insn, 53, 2),
                    bit(insn, 51),
                    bits(insn, 57, 2),
                ),
                _ => (
                    self.half_imm(insn),
                    0,
                    false,
                    self.reg39(insn),
                    bits(insn, 53, 2),
                    bit(insn, 51),
                    bits(insn, 57, 2),
                ),
            };
            let ((bl, bh), (cl, ch)) = (self.half_pair(b, swz_b), self.half_pair(c, swz_c));
            let (bl, bh) = (self.abs_neg(bl, false, neg_b), self.abs_neg(bh, false, neg_b));
            let (cl, ch) = (self.abs_neg(cl, false, neg_c), self.abs_neg(ch, false, neg_c));
            let mut r = [(al, bl, cl), (ah, bh, ch)].map(|(x, y, z)| self.m.ext(self.f, GLSL_FMA, &[x, y, z]));
            if prec == 2 && !sat {
                r[0] = self.fmz(al, bl, cl, r[0]);
                r[1] = self.fmz(ah, bh, ch, r[1]);
            }
            (lo, hi) = (r[0], r[1]);
        } else {
            let mul = ty == "HMUL2";
            let (b, swz_b, abs_b, neg_b, neg_a, abs_a) = match (mul, &name[6..]) {
                (false, "reg") => {
                    (self.reg20(insn), bits(insn, 28, 2), bit(insn, 30), bit(insn, 31), bit(insn, 43), bit(insn, 44))
                }
                (false, "cbuf") => (self.cbuf(insn)?, 1, bit(insn, 54), bit(insn, 56), bit(insn, 43), bit(insn, 44)),
                (false, _) => (self.half_imm(insn), 0, false, false, bit(insn, 43), bit(insn, 44)),
                (true, "reg") => {
                    (self.reg20(insn), bits(insn, 28, 2), bit(insn, 30), bit(insn, 31), false, bit(insn, 44))
                }
                (true, "cbuf") => (self.cbuf(insn)?, 1, bit(insn, 54), false, bit(insn, 43), bit(insn, 44)),
                (true, _) => (self.half_imm(insn), 0, false, false, bit(insn, 43), bit(insn, 44)),
            };
            let (bl, bh) = self.half_pair(b, swz_b);
            let (al, ah) = (self.abs_neg(al, abs_a, neg_a), self.abs_neg(ah, abs_a, neg_a));
            let (bl, bh) = (self.abs_neg(bl, abs_b, neg_b), self.abs_neg(bh, abs_b, neg_b));
            if mul {
                let prec = bits(insn, 39, 2);
                let mut r = [(al, bl), (ah, bh)].map(|(x, y)| self.m.op(OP_F_MUL, self.f, &[x, y]));
                if prec == 2 && !sat {
                    let zero = self.cf(0.0);
                    r[0] = self.fmz(al, bl, zero, r[0]);
                    r[1] = self.fmz(ah, bh, zero, r[1]);
                }
                (lo, hi) = (r[0], r[1]);
            } else {
                lo = self.m.op(OP_F_ADD, self.f, &[al, bl]);
                hi = self.m.op(OP_F_ADD, self.f, &[ah, bh]);
            }
        }
        let (lo, hi) = if sat { (self.saturate(lo), self.saturate(hi)) } else { (lo, hi) };
        self.half_store(dest, lo, hi, merge);
        Ok(())
    }

    fn no_cc(&self, insn: u64, b: u32) -> Result<(), String> {
        if bit(insn, b) {
            return Err(self.err("condition codes are not implemented"));
        }
        Ok(())
    }

    // The program.

    fn run(&mut self) -> Result<(), String> {
        let end = self.code.len() as u32 * 8;
        let mut leaders = BTreeSet::from([8u32]);
        let mut every = false;
        let mut a = 8;
        while a < end {
            self.at = a;
            let insn = self.insn(a);
            let op = decode(insn).ok_or_else(|| self.err("unknown instruction"))?;
            let target = branch_target(a, insn);
            match op {
                Op::BRA | Op::SSY | Op::PBK | Op::PCNT => {
                    leaders.insert(target);
                }
                Op::BRX => every = true,
                _ => {}
            }
            if matches!(op, Op::BRA | Op::BRX | Op::EXIT | Op::KIL | Op::SYNC | Op::BRK | Op::CONT) {
                leaders.insert(next(a));
            }
            a = next(a);
        }
        leaders.retain(|&l| l < end && l % 32 != 0);
        let leaders: Vec<u32> = leaders.into_iter().collect();

        let first = self.m.id();
        self.m.label(first);
        self.pc = self.m.local(self.u);
        let start = self.cu(8);
        self.m.emit(OP_STORE, &[self.pc, start]);
        let (header, body, cont, merge, default) = (self.m.id(), self.m.id(), self.m.id(), self.m.id(), self.m.id());
        let labels: Vec<Id> = leaders.iter().map(|_| self.m.id()).collect();
        self.m.emit(OP_BRANCH, &[header]);
        self.m.label(header);
        self.m.emit(OP_LOOP_MERGE, &[merge, cont, 0]);
        self.m.emit(OP_BRANCH, &[body]);
        self.m.label(body);
        let pc = self.m.op(OP_LOAD, self.u, &[self.pc]);
        self.m.emit(OP_SELECTION_MERGE, &[self.sw_merge, 0]);
        let mut sw = vec![pc, default];
        for (l, id) in leaders.iter().zip(&labels) {
            sw.extend([*l, *id]);
        }
        self.m.emit(OP_SWITCH, &sw);
        for (i, &l) in leaders.iter().enumerate() {
            self.m.label(labels[i]);
            let stop = leaders.get(i + 1).copied().unwrap_or(end);
            self.block(l, stop)?;
        }
        self.m.label(default);
        let done = self.cu(DONE);
        if every {
            let mut multi = Vec::new();
            for (i, &l) in leaders.iter().enumerate() {
                let stop = leaders.get(i + 1).copied().unwrap_or(end);
                if next(l) < stop {
                    multi.push((l, stop));
                }
            }
            self.fallback_dispatch(&multi, pc, self.sw_merge)?;
        } else {
            self.m.emit(OP_STORE, &[self.pc, done]);
            self.m.emit(OP_BRANCH, &[self.sw_merge]);
        }
        self.m.label(self.sw_merge);
        self.m.emit(OP_BRANCH, &[cont]);
        self.m.label(cont);
        let pc = self.m.op(OP_LOAD, self.u, &[self.pc]);
        let running = self.m.op(OP_I_NOT_EQUAL, self.b, &[pc, done]);
        self.m.emit(OP_BRANCH_CONDITIONAL, &[running, header, merge]);
        self.m.label(merge);
        if self.stage == Stage::Vertex && self.opts.depth_minus_one_to_one {
            // Clip space z from -w..w to 0..w: z' = (z + w) / 2.
            if let Some(&pos) = self.builtins.get(&BUILTIN_POSITION) {
                let (zp, wp) = (self.component(SC_OUTPUT, pos, 2), self.component(SC_OUTPUT, pos, 3));
                let z = self.m.op(OP_LOAD, self.f, &[zp]);
                let w = self.m.op(OP_LOAD, self.f, &[wp]);
                let s = self.m.op(OP_F_ADD, self.f, &[z, w]);
                let half = self.cf(0.5);
                let z = self.m.op(OP_F_MUL, self.f, &[s, half]);
                self.m.emit(OP_STORE, &[zp, z]);
            }
        }
        self.m.emit(OP_RETURN, &[]);
        Ok(())
    }

    /// Emits one instruction at `a`; returns `true` if control flow ended the block.
    fn step(&mut self, a: u32) -> Result<bool, String> {
        self.at = a;
        let insn = self.insn(a);
        let op = decode(insn).unwrap();
        let (p, neg) = (bits(insn, 16, 3), bit(insn, 19));
        if p == PT && neg && !matches!(op, Op::SSY | Op::PBK | Op::PCNT) {
            return Ok(false); // never runs
        }
        // Pushes are not predicated (Eden's control flow analysis ignores the field).
        let push = matches!(op, Op::SSY | Op::PBK | Op::PCNT);
        let mut cond = if p == PT || push { None } else { Some(self.pred(p, neg)) };
        // The flow control instructions also test the condition codes.
        if matches!(op, Op::BRA | Op::EXIT | Op::KIL | Op::SYNC | Op::BRK | Op::CONT) && bits(insn, 0, 5) != 0xf {
            let t = self.cc_test(bits(insn, 0, 5))?;
            cond = Some(match cond {
                None => t,
                Some(c) => self.m.op(OP_LOGICAL_AND, self.b, &[c, t]),
            });
        }
        if self.flow(op, insn, cond, next(a))? {
            return Ok(true);
        }
        match cond {
            None => self.inst(op, insn)?,
            Some(c) => {
                let (then, after) = (self.m.id(), self.m.id());
                self.m.emit(OP_SELECTION_MERGE, &[after, 0]);
                self.m.emit(OP_BRANCH_CONDITIONAL, &[c, then, after]);
                self.m.label(then);
                self.inst(op, insn)?;
                self.m.emit(OP_BRANCH, &[after]);
                self.m.label(after);
            }
        }
        Ok(false)
    }

    /// The instructions from `start` up to `stop`, then on to the next block.
    fn block(&mut self, start: u32, stop: u32) -> Result<(), String> {
        self.known.clear();
        let mut a = start;
        while a < stop {
            if self.step(a)? {
                return Ok(());
            }
            a = next(a);
        }
        let n = self.cu(stop);
        self.m.emit(OP_STORE, &[self.pc, n]);
        self.m.emit(OP_BRANCH, &[self.sw_merge]);
        Ok(())
    }

    /// Runs from a mid-block indirect jump (`start < pc < stop`) without splitting the fast path.
    fn fallback_block(&mut self, start: u32, stop: u32, pc: Id, merge_target: Id) -> Result<(), String> {
        let mut insns = Vec::new();
        let mut a = next(start);
        while a < stop {
            insns.push(a);
            a = next(a);
        }
        let last = insns.len() - 1;
        for &a in &insns[..last] {
            self.known.clear();
            let ca = self.cu(a);
            let le = self.m.op(OP_U_LESS_THAN_EQUAL, self.b, &[pc, ca]);
            let (do_it, after) = (self.m.id(), self.m.id());
            self.m.emit(OP_SELECTION_MERGE, &[after, 0]);
            self.m.emit(OP_BRANCH_CONDITIONAL, &[le, do_it, after]);
            self.m.label(do_it);
            let _ = self.step(a)?;
            self.m.emit(OP_BRANCH, &[after]);
            self.m.label(after);
        }
        self.known.clear();
        let old_merge = self.sw_merge;
        self.sw_merge = merge_target;
        let ended = self.step(insns[last])?;
        self.sw_merge = old_merge;
        if !ended {
            let n = self.cu(stop);
            self.m.emit(OP_STORE, &[self.pc, n]);
            self.m.emit(OP_BRANCH, &[merge_target]);
        }
        Ok(())
    }

    fn fallback_dispatch(&mut self, multi: &[(u32, u32)], pc: Id, merge_target: Id) -> Result<(), String> {
        if multi.is_empty() {
            let done = self.cu(DONE);
            self.m.emit(OP_STORE, &[self.pc, done]);
            self.m.emit(OP_BRANCH, &[merge_target]);
            return Ok(());
        }
        let sub_merge = self.m.id();
        if multi.len() == 1 {
            let (start, stop) = multi[0];
            let s = self.cu(start);
            let e = self.cu(stop);
            let gt = self.m.op(OP_U_GREATER_THAN, self.b, &[pc, s]);
            let lt = self.m.op(OP_U_LESS_THAN, self.b, &[pc, e]);
            let in_blk = self.m.op(OP_LOGICAL_AND, self.b, &[gt, lt]);
            let (hit, miss) = (self.m.id(), self.m.id());
            self.m.emit(OP_SELECTION_MERGE, &[sub_merge, 0]);
            self.m.emit(OP_BRANCH_CONDITIONAL, &[in_blk, hit, miss]);
            self.m.label(hit);
            self.fallback_block(start, stop, pc, sub_merge)?;
            self.m.label(miss);
            let done = self.cu(DONE);
            self.m.emit(OP_STORE, &[self.pc, done]);
            self.m.emit(OP_BRANCH, &[sub_merge]);
        } else {
            let mid = multi.len() / 2;
            let pivot = self.cu(multi[mid].0);
            let left_cond = self.m.op(OP_U_LESS_THAN, self.b, &[pc, pivot]);
            let (left, right) = (self.m.id(), self.m.id());
            self.m.emit(OP_SELECTION_MERGE, &[sub_merge, 0]);
            self.m.emit(OP_BRANCH_CONDITIONAL, &[left_cond, left, right]);
            self.m.label(left);
            self.fallback_dispatch(&multi[..mid], pc, sub_merge)?;
            self.m.label(right);
            self.fallback_dispatch(&multi[mid..], pc, sub_merge)?;
        }
        self.m.label(sub_merge);
        self.m.emit(OP_BRANCH, &[merge_target]);
        Ok(())
    }

    fn go(&mut self, cond: Option<Id>, target: Id, fallthrough: u32) {
        let v = match cond {
            None => target,
            Some(c) => {
                let n = self.cu(fallthrough);
                self.m.op(OP_SELECT, self.u, &[c, target, n])
            }
        };
        self.m.emit(OP_STORE, &[self.pc, v]);
        self.m.emit(OP_BRANCH, &[self.sw_merge]);
    }

    /// Control flow. Returns whether the instruction ended the block.
    fn flow(&mut self, op: Op, insn: u64, cond: Option<Id>, after: u32) -> Result<bool, String> {
        let target = branch_target(self.at, insn);
        let stack = match op {
            Op::SSY | Op::SYNC => Stack::Sync,
            Op::PBK | Op::BRK => Stack::Break,
            Op::PCNT | Op::CONT => Stack::Cont,
            _ => Stack::Sync,
        };
        match op {
            Op::BRA => {
                if bit(insn, 5) {
                    return Err(self.err("BRA to a constant buffer address"));
                }
                let t = self.cu(target);
                self.go(cond, t, after);
            }
            Op::BRX => {
                if cond.is_some() || bits(insn, 0, 5) != 0xf {
                    return Err(self.err("conditional BRX"));
                }
                let r = self.reg8(insn);
                // The register is added to the raw offset; only the sum is aligned.
                let raw = (self.at as i32 + 8 + sext(bits(insn, 20, 24), 24)) as u32;
                let base = self.cu(raw);
                let t = self.m.op(OP_I_ADD, self.u, &[r, base]);
                // A target on a scheduling word is the instruction after it.
                let (mask, zero, eight) = (self.cu(31), self.cu(0), self.cu(8));
                let low = self.m.op(OP_BITWISE_AND, self.u, &[t, mask]);
                let on = self.m.op(OP_I_EQUAL, self.b, &[low, zero]);
                let skip = self.m.op(OP_SELECT, self.u, &[on, eight, zero]);
                let t = self.m.op(OP_I_ADD, self.u, &[t, skip]);
                self.go(None, t, after);
            }
            Op::EXIT => {
                if self.stage == Stage::Fragment {
                    self.guarded(cond, |t| t.fragment_outputs())?;
                }
                let d = self.cu(DONE);
                self.go(cond, d, after);
            }
            Op::KIL => match cond {
                None => self.m.emit(OP_KILL, &[]),
                Some(c) => {
                    let (then, merge) = (self.m.id(), self.m.id());
                    self.m.emit(OP_SELECTION_MERGE, &[merge, 0]);
                    self.m.emit(OP_BRANCH_CONDITIONAL, &[c, then, merge]);
                    self.m.label(then);
                    self.m.emit(OP_KILL, &[]);
                    self.m.label(merge);
                    let n = self.cu(after);
                    self.go(None, n, after);
                }
            },
            Op::SSY | Op::PBK | Op::PCNT => {
                let (arr, sp) = self.stack(stack);
                let s = self.m.op(OP_LOAD, self.u, &[sp]);
                let mask = self.cu(STACK - 1);
                let i = self.m.op(OP_BITWISE_AND, self.u, &[s, mask]);
                let p = self.m.ptr(SC_FUNCTION, self.u);
                let slot = self.m.op(OP_ACCESS_CHAIN, p, &[arr, i]);
                let t = self.cu(target);
                self.m.emit(OP_STORE, &[slot, t]);
                let one = self.cu(1);
                let s1 = self.m.op(OP_I_ADD, self.u, &[s, one]);
                self.m.emit(OP_STORE, &[sp, s1]);
                return Ok(false);
            }
            Op::SYNC | Op::BRK | Op::CONT => {
                let (arr, sp) = self.stack(stack);
                let s = self.m.op(OP_LOAD, self.u, &[sp]);
                let one = self.cu(1);
                let s1 = self.m.op(OP_I_SUB, self.u, &[s, one]);
                let mask = self.cu(STACK - 1);
                let i = self.m.op(OP_BITWISE_AND, self.u, &[s1, mask]);
                let p = self.m.ptr(SC_FUNCTION, self.u);
                let slot = self.m.op(OP_ACCESS_CHAIN, p, &[arr, i]);
                let t = self.m.op(OP_LOAD, self.u, &[slot]);
                let new_sp = match cond {
                    None => s1,
                    Some(c) => self.m.op(OP_SELECT, self.u, &[c, s1, s]),
                };
                self.m.emit(OP_STORE, &[sp, new_sp]);
                self.go(cond, t, after);
            }
            Op::CAL | Op::JCAL | Op::RET | Op::JMP | Op::JMX | Op::LONGJMP | Op::PLONGJMP => {
                return Err(self.err(format!("{op:?} is not implemented")));
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Runs `f` under `cond` (always when `None`).
    fn guarded(&mut self, cond: Option<Id>, f: impl FnOnce(&mut Self) -> Result<(), String>) -> Result<(), String> {
        match cond {
            None => f(self),
            Some(c) => {
                let (then, after) = (self.m.id(), self.m.id());
                self.m.emit(OP_SELECTION_MERGE, &[after, 0]);
                self.m.emit(OP_BRANCH_CONDITIONAL, &[c, then, after]);
                self.m.label(then);
                f(self)?;
                self.m.emit(OP_BRANCH, &[after]);
                self.m.label(after);
                Ok(())
            }
        }
    }

    /// A fragment output component, with the target format's numeric type and the register's raw
    /// bits.
    fn fragment_value(&mut self, ty: OutputType, r: u32) -> Id {
        match ty {
            OutputType::Float | OutputType::Unorm16 => self.fx(r),
            OutputType::Sint => {
                let v = self.x(r);
                let i = self.m.i32();
                self.m.op(OP_BITCAST, i, &[v])
            }
            OutputType::Uint => self.x(r),
        }
    }

    fn fragment_zero(&mut self, ty: OutputType) -> Id {
        match ty {
            OutputType::Float | OutputType::Unorm16 => self.cf(0.0),
            OutputType::Sint => self.m.const_i32(0),
            OutputType::Uint => self.cu(0),
        }
    }

    fn fragment_vector(&mut self, ty: OutputType) -> Id {
        match ty {
            OutputType::Float | OutputType::Unorm16 => self.v4,
            OutputType::Sint => {
                let i = self.m.i32();
                self.m.vec(i, 4)
            }
            OutputType::Uint => self.m.vec(self.u, 4),
        }
    }

    /// A pixel program's results: from R0 on, four registers for each render target the header
    /// enables (a disabled component still takes its register), then the sample mask and depth.
    /// Each render target's output vector has the numeric type of its attachment format, or float
    /// by default.
    fn fragment_outputs(&mut self) -> Result<(), String> {
        if self.sph[19] & 1 != 0 {
            return Err(self.err("a pixel program writing the sample mask"));
        }
        let target = self.sph[18];
        let mut r = 0;
        for rt in 0..8 {
            let mask = target >> (rt * 4) & 0xf;
            if mask == 0 {
                continue;
            }
            let ty = self.opts.outputs[rt as usize];
            let mut comps = Vec::new();
            for c in 0..4 {
                comps.push(if mask >> c & 1 != 0 { self.fragment_value(ty, r) } else { self.fragment_zero(ty) });
                r += 1;
            }
            let vty = self.fragment_vector(ty);
            let v = self.m.op(OP_COMPOSITE_CONSTRUCT, vty, &comps);
            let var = match self.frag_out.get(&rt) {
                Some(&v) => v,
                None => {
                    let var = self.io_var(SC_OUTPUT, vty, &[&[DEC_LOCATION, rt]]);
                    self.frag_out.insert(rt, var);
                    var
                }
            };
            self.m.emit(OP_STORE, &[var, v]);
        }
        if self.sph[19] & 2 != 0 {
            let d = self.fx(r + 1);
            let f = self.f;
            let var = self.builtin(SC_OUTPUT, f, BUILTIN_FRAG_DEPTH);
            self.m.emit(OP_STORE, &[var, d]);
        }
        Ok(())
    }

    /// The interpolation of generic input `i` from the pixel header: 0 unused, 1 constant,
    /// 2 perspective, 3 screen linear (the first component that is used).
    fn imap(&self, i: u32) -> u32 {
        let byte = self.sph[6 + i as usize / 4] >> (8 * (i % 4)) & 0xff;
        (0..4).map(|c| byte >> (2 * c) & 3).find(|&m| m != 0).unwrap_or(0)
    }

    fn input(&mut self, i: u32) -> Id {
        if let Some(&v) = self.inputs.get(&i) {
            return v;
        }
        let ty = match (self.stage, self.opts.attribs[i as usize]) {
            (Stage::Vertex, AttribType::Sint) => {
                let s = self.m.i32();
                self.m.vec(s, 4)
            }
            (Stage::Vertex, AttribType::Uint) => self.m.vec(self.u, 4),
            _ => self.v4,
        };
        let mut decs: Vec<&[u32]> = Vec::new();
        let loc = [DEC_LOCATION, i];
        decs.push(&loc);
        if self.stage == Stage::Fragment {
            match self.imap(i) {
                1 => decs.push(&[DEC_FLAT]),
                3 => decs.push(&[DEC_NO_PERSPECTIVE]),
                _ => {}
            }
        }
        let v = self.io_var(SC_INPUT, ty, &decs);
        self.inputs.insert(i, v);
        v
    }

    /// Component `c` of vertex attribute `i`, as a float register value.
    fn attribute(&mut self, i: u32, c: u32) -> Id {
        let var = self.input(i);
        let ty = match self.opts.attribs[i as usize] {
            AttribType::Float => self.f,
            AttribType::Sint => self.m.i32(),
            AttribType::Uint => self.u,
        };
        let p = self.m.ptr(SC_INPUT, ty);
        let ci = self.cu(c);
        let ptr = self.m.op(OP_ACCESS_CHAIN, p, &[var, ci]);
        let v = self.m.op(OP_LOAD, ty, &[ptr]);
        if ty == self.f { v } else { self.as_f(v) }
    }

    fn output(&mut self, i: u32) -> Id {
        if let Some(&v) = self.outputs.get(&i) {
            return v;
        }
        let v = if self.stage == Stage::Vertex {
            // Components a vertex shader never writes read as (0, 0, 0, 1) on the hardware.
            let (z, o) = (self.m.const_f32(0.0), self.m.const_f32(1.0));
            let init = self.m.const_vec(self.v4, &[z, z, z, o]);
            let v = self.m.global_init(SC_OUTPUT, self.v4, init);
            self.m.decorate(v, &[DEC_LOCATION, i]);
            self.interface.push(v);
            v
        } else {
            self.io_var(SC_OUTPUT, self.v4, &[&[DEC_LOCATION, i]])
        };
        self.outputs.insert(i, v);
        v
    }

    fn ald(&mut self, insn: u64) -> Result<(), String> {
        if bits(insn, 8, 8) != RZ || bit(insn, 31) || bit(insn, 32) {
            return Err(self.err("indexed, patch or output attribute load"));
        }
        let (dest, offset, n) = (bits(insn, 0, 8), bits(insn, 20, 10), bits(insn, 47, 2) + 1);
        for e in 0..n {
            let a = offset + 4 * e;
            let v = match a {
                0x80..=0x27f => self.attribute((a - 0x80) / 16, a / 4 % 4),
                // The instance and vertex IDs count from the draw's base instance and vertex.
                0x2f8 | 0x2fc => {
                    let (which, base) = if a == 0x2f8 {
                        (BUILTIN_INSTANCE_INDEX, BUILTIN_BASE_INSTANCE)
                    } else {
                        (BUILTIN_VERTEX_INDEX, BUILTIN_BASE_VERTEX)
                    };
                    self.m.capability(4427); // DrawParameters
                    let i = self.m.i32();
                    let var = self.builtin(SC_INPUT, i, which);
                    let v = self.m.op(OP_LOAD, i, &[var]);
                    let var = self.builtin(SC_INPUT, i, base);
                    let b = self.m.op(OP_LOAD, i, &[var]);
                    let v = self.m.op(OP_I_SUB, i, &[v, b]);
                    self.as_f(v)
                }
                _ => return Err(self.err(format!("attribute load from {a:#x}"))),
            };
            self.set_f(dest + e, v);
        }
        Ok(())
    }

    fn ast(&mut self, insn: u64) -> Result<(), String> {
        if bits(insn, 8, 8) != RZ || bit(insn, 31) {
            return Err(self.err("indexed or patch attribute store"));
        }
        let (src, offset, n) = (bits(insn, 0, 8), bits(insn, 20, 10), bits(insn, 47, 2) + 1);
        for e in 0..n {
            let a = offset + 4 * e;
            let var = match a {
                0x70..=0x7f => {
                    let v4 = self.v4;
                    self.builtin(SC_OUTPUT, v4, BUILTIN_POSITION)
                }
                0x80..=0x27f => self.output((a - 0x80) / 16),
                _ => return Err(self.err(format!("attribute store to {a:#x}"))),
            };
            let ptr = self.component(SC_OUTPUT, var, a / 4 % 4);
            let v = self.fx(src + e);
            self.m.emit(OP_STORE, &[ptr, v]);
        }
        Ok(())
    }

    fn ipa(&mut self, insn: u64) -> Result<(), String> {
        let (dest, mult, attr) = (bits(insn, 0, 8), bits(insn, 20, 8), bits(insn, 30, 8) * 4);
        let (sat, sample, mode) = (bit(insn, 51), bits(insn, 52, 2), bits(insn, 54, 2));
        if bit(insn, 38) && bits(insn, 8, 8) != RZ {
            return Err(self.err("indexed IPA"));
        }
        if sample != 0 {
            return Err(self.err(format!("IPA sample mode {sample}")));
        }
        let mut v = match attr {
            0x70..=0x7f => {
                let v4 = self.v4;
                let var = self.builtin(SC_INPUT, v4, BUILTIN_FRAG_COORD);
                let ptr = self.component(SC_INPUT, var, attr / 4 % 4);
                self.m.op(OP_LOAD, self.f, &[ptr])
            }
            0x80..=0x27f => {
                let i = (attr - 0x80) / 16;
                let var = self.input(i);
                let ptr = self.component(SC_INPUT, var, attr / 4 % 4);
                let v = self.m.op(OP_LOAD, self.f, &[ptr]);
                // The hardware interpolates attribute / w; programs multiply by w afterwards.
                if matches!(self.imap(i), 0 | 2) {
                    let v4 = self.v4;
                    let fc = self.builtin(SC_INPUT, v4, BUILTIN_FRAG_COORD);
                    let ptr = self.component(SC_INPUT, fc, 3);
                    let w = self.m.op(OP_LOAD, self.f, &[ptr]);
                    self.m.op(OP_F_MUL, self.f, &[v, w])
                } else {
                    v
                }
            }
            0x3fc => {
                // Front facing: all ones when facing, zero otherwise.
                let b = self.b;
                let var = self.builtin(SC_INPUT, b, BUILTIN_FRONT_FACING);
                let facing = self.m.op(OP_LOAD, b, &[var]);
                let ones = self.cu(u32::MAX);
                let ones = self.as_f(ones);
                let zero = self.cf(0.0);
                self.m.op(OP_SELECT, self.f, &[facing, ones, zero])
            }
            _ => return Err(self.err(format!("IPA of attribute {attr:#x}"))),
        };
        if mode == 1 {
            let m = self.fx(mult);
            v = self.m.op(OP_F_MUL, self.f, &[v, m]);
        }
        if sat {
            v = self.saturate(v);
        }
        self.set_f(dest, v);
        Ok(())
    }

    /// The binding of a texture, declared on first use.
    fn texture_var(&mut self, tex: Texture) -> Id {
        use TextureKind::*;
        if let Some(&(_, v)) = self.textures.iter().find(|(t, _)| *t == tex) {
            return v;
        }
        let dim = match tex.kind {
            D1 => 0,
            D2 | D2Array => 1,
            D3 => 2,
            Cube | CubeArray => 3,
        };
        if tex.kind == D1 {
            self.m.capability(43); // Sampled1D
        }
        if tex.kind == CubeArray {
            self.m.capability(34); // ImageCubeArray
        }
        let ty = self.m.sampled_image(dim, tex.depth, matches!(tex.kind, D2Array | CubeArray));
        let binding = CBUFS + self.textures.len() as u32;
        let set = self.opts.descriptor_set;
        let v = self.m.global(SC_UNIFORM_CONSTANT, ty);
        self.m.decorate(v, &[DEC_DESCRIPTOR_SET, set]);
        self.m.decorate(v, &[DEC_BINDING, binding]);
        self.textures.push((tex, v));
        v
    }

    /// The kind and depth-ness of the first sampling instruction of the program that reads the
    /// texture at `handle`: TXQ does not say what it queries.
    fn sampled_shape(&self, handle: u32) -> Option<(TextureKind, bool)> {
        use TextureKind::*;
        self.code.iter().find_map(|&insn| match decode(insn)? {
            Op::TEXS if bits(insn, 36, 13) * 4 == handle => Some(match bits(insn, 53, 4) {
                0 => (D1, false),
                1..=3 => (D2, false),
                4..=6 => (D2, true),
                7 | 8 => (D2Array, false),
                9 => (D2Array, true),
                10 | 11 => (D3, false),
                12 | 13 => (Cube, false),
                _ => return None,
            }),
            Op::TEX if bits(insn, 36, 13) * 4 == handle => Some((
                match bits(insn, 28, 3) {
                    0 => D1,
                    2 => D2,
                    3 => D2Array,
                    4 => D3,
                    6 => Cube,
                    7 => CubeArray,
                    _ => return None,
                },
                bit(insn, 50),
            )),
            _ => None,
        })
    }

    /// Samples a texture of the constant buffer handle at byte offset `handle`: the float
    /// coordinates (array layer last), an explicit level (`None` is implicit) and a reference
    /// value for depth textures.
    #[allow(clippy::too_many_arguments)]
    fn sample_texture(
        &mut self,
        (cbuf, handle, or): (u32, u32, Option<(u32, u32)>),
        kind: TextureKind,
        cs: Vec<Id>,
        lod: Option<Id>,
        bias: Option<Id>,
        dref: Option<Id>,
        offset: Option<[i32; 3]>,
    ) -> Result<Id, String> {
        use TextureKind::*;
        let depth = dref.is_some();
        let var = self.texture_var(Texture { cbuf, handle_offset: handle, or, kind, depth });
        let si_ty = {
            let dim = match kind {
                D1 => 0,
                D2 | D2Array => 1,
                D3 => 2,
                Cube | CubeArray => 3,
            };
            self.m.sampled_image(dim, depth, matches!(kind, D2Array | CubeArray))
        };
        let si = self.m.op(OP_LOAD, si_ty, &[var]);
        let coord = if cs.len() == 1 {
            cs[0]
        } else {
            let ty = self.m.vec(self.f, cs.len() as u32);
            self.m.op(OP_COMPOSITE_CONSTRUCT, ty, &cs)
        };
        let lod = match lod {
            None if self.stage != Stage::Fragment => Some(self.cf(0.0)),
            l => l,
        };
        let result_ty = if depth { self.f } else { self.v4 };
        let mut ops = vec![si, coord];
        if let Some(d) = dref {
            ops.push(d);
        }
        let (mut mask, mut extra) = (0, vec![]);
        // A bias adjusts an implicit level, which only fragment shaders have.
        if let (Some(b), None) = (bias, lod) {
            mask |= IMAGE_OPERANDS_BIAS;
            extra.push(b);
        }
        if let Some(l) = lod {
            mask |= IMAGE_OPERANDS_LOD;
            extra.push(l);
        }
        if let Some(o) = offset {
            let n = match kind {
                D1 => 1,
                D2 | D2Array => 2,
                D3 => 3,
                Cube | CubeArray => return Err(self.err("a texel offset on a cube texture")),
            };
            let comps: Vec<Id> = o[..n].iter().map(|&v| self.cu(v as u32)).collect();
            let c = if n == 1 {
                comps[0]
            } else {
                let ty = self.m.vec(self.u, n as u32);
                self.m.const_vec(ty, &comps)
            };
            mask |= IMAGE_OPERANDS_CONST_OFFSET;
            extra.push(c);
        }
        if mask != 0 {
            ops.push(mask);
            ops.extend(extra);
        }
        let opcode = match (lod.is_some(), depth) {
            (false, false) => OP_IMAGE_SAMPLE_IMPLICIT_LOD,
            (false, true) => OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD,
            (true, false) => OP_IMAGE_SAMPLE_EXPLICIT_LOD,
            (true, true) => OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
        };
        Ok(self.m.op(opcode, result_ty, &ops))
    }

    /// TXQ of a texture this program also samples: its size or level count.
    fn txq(&mut self, insn: u64) -> Result<(), String> {
        use TextureKind::*;
        let (dest, ra, mask, handle) = (bits(insn, 0, 8), bits(insn, 8, 8), bits(insn, 31, 4), bits(insn, 36, 13) * 4);
        if bits(insn, 22, 3) != 1 {
            return Err(self.err("TXQ other than the dimension query"));
        }
        // A texture the program does not sample says nothing of its shape: assume 2D.
        let (kind, depth) = self.sampled_shape(handle).unwrap_or((D2, false));
        let tex = Texture { cbuf: TEXTURE_CBUF, handle_offset: handle, or: None, kind, depth };
        let var = self.texture_var(tex);
        let dim = match tex.kind {
            D1 => 0,
            D2 | D2Array => 1,
            D3 => 2,
            Cube | CubeArray => 3,
        };
        self.m.capability(50); // ImageQuery
        let si_ty = self.m.sampled_image(dim, tex.depth, matches!(tex.kind, D2Array | CubeArray));
        let img_ty = self.m.image(dim, tex.depth, matches!(tex.kind, D2Array | CubeArray));
        let si = self.m.op(OP_LOAD, si_ty, &[var]);
        let img = self.m.op(OP_IMAGE, img_ty, &[si]);
        let u = self.u;
        let n = match tex.kind {
            D1 => 1,
            D2 | Cube => 2,
            D2Array | D3 | CubeArray => 3,
        };
        let size = if mask & 7 != 0 {
            let lod = self.x(ra);
            let ty = if n == 1 { u } else { self.m.vec(u, n) };
            Some(self.m.op(OP_IMAGE_QUERY_SIZE_LOD, ty, &[img, lod]))
        } else {
            None
        };
        let mut d = dest;
        for c in 0..4u32 {
            if mask >> c & 1 == 0 {
                continue;
            }
            let v = match (c, size) {
                (3, _) => self.m.op(OP_IMAGE_QUERY_LEVELS, u, &[img]),
                (_, Some(sz)) if c < n && n == 1 => sz,
                (_, Some(sz)) if c < n => self.m.op(OP_COMPOSITE_EXTRACT, u, &[sz, c]),
                _ => self.cu(0),
            };
            self.set_x(d, v);
            d += 1;
        }
        Ok(())
    }

    /// Where the bindless texture handle in register `reg` at address `at` came from: the
    /// constant buffer word (buffer, byte offset) a straight-line run of instructions before it
    /// loaded, or ORed from two such words. Blocks are not tracked across branches (a program
    /// with BRX makes every instruction its own block), so this looks at the code itself.
    fn handle_source(&self, at: u32, reg: u32) -> Option<HandleSource> {
        let mut a = at;
        for _ in 0..512 {
            a = a.checked_sub(if a % 32 == 8 { 16 } else { 8 })?;
            if a < 8 {
                return None;
            }
            let insn = self.insn(a);
            let op = decode(insn)?;
            // (KIL ends only the killed lanes: the run goes on for the others.)
            if matches!(op, Op::BRA | Op::BRX | Op::EXIT | Op::SYNC | Op::BRK | Op::CONT) {
                return None;
            }
            if bits(insn, 0, 8) != reg || matches!(op, Op::SSY | Op::PBK | Op::PCNT) || !writes_gpr(op) {
                continue;
            }
            if bits(insn, 16, 3) != PT || bit(insn, 19) {
                return None;
            }
            return match op {
                Op::MOV_cbuf if bits(insn, 39, 4) == 0xf => Some((bits(insn, 34, 5), bits(insn, 20, 14) * 4, None)),
                Op::LDC if bits(insn, 44, 2) == 0 && bits(insn, 48, 3) == 4 && bits(insn, 8, 8) == RZ => {
                    Some((bits(insn, 36, 5), sext(bits(insn, 20, 16), 16) as u32, None))
                }
                Op::LOP_cbuf
                    if bits(insn, 41, 2) == 1
                        && !bit(insn, 39)
                        && !bit(insn, 40)
                        && !bit(insn, 43)
                        && bits(insn, 44, 2) == 0 =>
                {
                    let (index, offset, none) = self.handle_source(a, bits(insn, 8, 8))?;
                    none.is_none().then_some((index, offset, Some((bits(insn, 34, 5), bits(insn, 20, 14) * 4))))
                }
                _ => None,
            };
        }
        None
    }

    /// TEX and TEX_b: the latter takes its handle from a register, which must have been read
    /// straight from a constant buffer (the handle's place there is what the program is bound to).
    fn tex(&mut self, insn: u64, bindless: bool) -> Result<(), String> {
        use TextureKind::*;
        let (dest, ra, mut rb) = (bits(insn, 0, 8), bits(insn, 8, 8), bits(insn, 20, 8));
        let mask = bits(insn, 31, 4);
        // TEX_b has no constant buffer offset: its options sit where the offset would be.
        let (mut handle, blod, aoffi, lc) = if bindless {
            (0, bits(insn, 37, 3), bit(insn, 36), bit(insn, 40))
        } else {
            (bits(insn, 36, 13) * 4, bits(insn, 55, 3), bit(insn, 54), bit(insn, 58))
        };
        let (mut cbuf, mut or) = (TEXTURE_CBUF, None);
        if bindless {
            let Some((index, offset, second)) = self.handle_source(self.at, rb) else {
                return Err(self.err(format!("TEX_b with a handle (R{rb}) that is not read from a constant buffer")));
            };
            (cbuf, handle, or) = (index, offset, second);
            rb += 1;
        }
        let (dc, sparse) = (bit(insn, 50), bits(insn, 51, 3));
        if lc || sparse != PT || !matches!(blod, 0..=3) {
            return Err(self.err("TEX with LOD clamp, a sparse predicate or a level adjustment"));
        }
        let (kind, mut coords) = match bits(insn, 28, 3) {
            0 => (D1, vec![ra]),
            2 => (D2, vec![ra, ra + 1]),
            3 => (D2Array, vec![ra + 1, ra + 2]),
            4 => (D3, vec![ra, ra + 1, ra + 2]),
            6 => (Cube, vec![ra, ra + 1, ra + 2]),
            7 => (CubeArray, vec![ra + 1, ra + 2, ra + 3]),
            t => return Err(self.err(format!("TEX texture type {t}"))),
        };
        let mut meta = rb;
        let mut bias = None;
        let lod = match blod {
            0 => None,
            1 => Some(self.cf(0.0)),
            2 => {
                meta += 1;
                bias = Some(self.fx(meta - 1));
                None
            }
            _ => {
                meta += 1;
                Some(self.fx(meta - 1))
            }
        };
        // The texel offset, packed four bits per axis, must be known when translating.
        let offset = if aoffi {
            let packed = if meta == RZ { Some(0) } else { self.known.get(&meta).copied() };
            let Some(packed) = packed else {
                return Err(self.err("TEX with a texel offset that is not a constant"));
            };
            meta += 1;
            Some([0, 4, 8].map(|o| (packed >> o & 0xf) as i32 - if packed >> o & 8 != 0 { 16 } else { 0 }))
        } else {
            None
        };
        let dref = if dc { Some(self.fx(meta)) } else { None };
        let mut cs: Vec<Id> = coords.drain(..).map(|r| self.fx(r)).collect();
        if matches!(kind, D2Array | CubeArray) {
            let (layer, zero, n) = (self.x(ra), self.cu(0), self.cu(16));
            let layer = self.m.op(OP_BIT_FIELD_U_EXTRACT, self.u, &[layer, zero, n]);
            cs.push(self.m.op(OP_CONVERT_U_TO_F, self.f, &[layer]));
        }
        let sample = self.sample_texture((cbuf, handle, or), kind, cs, lod, bias, dref, offset)?;
        let mut d = dest;
        for c in 0..4 {
            if mask >> c & 1 != 0 {
                let v = if dc {
                    if c == 3 { self.cf(1.0) } else { sample }
                } else {
                    self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[sample, c])
                };
                self.set_f(d, v);
                d += 1;
            }
        }
        Ok(())
    }

    fn texs(&mut self, insn: u64) -> Result<(), String> {
        let (dest_a, dest_b) = (bits(insn, 0, 8), bits(insn, 28, 8));
        let (ra, rb) = (bits(insn, 8, 8), bits(insn, 20, 8));
        let (handle, encoding, swizzle) = (bits(insn, 36, 13) * 4, bits(insn, 53, 4), bits(insn, 50, 3));
        let f16 = !bit(insn, 59);
        use TextureKind::*;
        // (kind, depth, coordinates, lod: None implicit / Some(register or zero), dref)
        enum Lod {
            Implicit,
            Zero,
            Reg(u32),
        }
        let (kind, coords, lod, dref): (TextureKind, Vec<u32>, Lod, Option<u32>) = match encoding {
            0 => (D1, vec![ra], Lod::Zero, None),
            1 => (D2, vec![ra, rb], Lod::Implicit, None),
            2 => (D2, vec![ra, rb], Lod::Zero, None),
            3 => (D2, vec![ra, ra + 1], Lod::Reg(rb), None),
            4 => (D2, vec![ra, ra + 1], Lod::Implicit, Some(rb)),
            5 => (D2, vec![ra, ra + 1], Lod::Reg(rb), Some(rb + 1)),
            6 => (D2, vec![ra, ra + 1], Lod::Zero, Some(rb)),
            // Arrays: the layer in the low 16 bits of `ra`, the coordinates after it.
            7 => (D2Array, vec![ra + 1, rb], Lod::Implicit, None),
            8 => (D2Array, vec![ra + 1, rb], Lod::Zero, None),
            9 => (D2Array, vec![ra + 1, rb], Lod::Zero, Some(rb + 1)),
            10 => (D3, vec![ra, ra + 1, rb], Lod::Implicit, None),
            11 => (D3, vec![ra, ra + 1, rb], Lod::Zero, None),
            12 => (Cube, vec![ra, ra + 1, rb], Lod::Implicit, None),
            13 => (Cube, vec![ra, ra + 1, rb], Lod::Reg(rb + 1), None),
            _ => return Err(self.err(format!("TEXS encoding {encoding}"))),
        };
        let mut cs: Vec<Id> = coords.iter().map(|&r| self.fx(r)).collect();
        if kind == D2Array {
            let (layer, zero, n) = (self.x(ra), self.cu(0), self.cu(16));
            let layer = self.m.op(OP_BIT_FIELD_U_EXTRACT, self.u, &[layer, zero, n]);
            cs.push(self.m.op(OP_CONVERT_U_TO_F, self.f, &[layer]));
        }
        let lod = match lod {
            Lod::Implicit => None,
            Lod::Zero => Some(self.cf(0.0)),
            Lod::Reg(r) => Some(self.fx(r)),
        };
        let dref = dref.map(|d| self.fx(d));
        let depth = dref.is_some();
        let sample = self.sample_texture((TEXTURE_CBUF, handle, None), kind, cs, lod, None, dref, None)?;
        let comps: u32 = if dest_b == RZ {
            *[1, 2, 4, 8, 3, 9, 10, 12].get(swizzle as usize).ok_or_else(|| self.err("TEXS swizzle"))?
        } else {
            *[7, 11, 13, 14, 15].get(swizzle as usize).ok_or_else(|| self.err("TEXS swizzle"))?
        };
        let mut values = Vec::new();
        for c in 0..4 {
            if comps >> c & 1 != 0 {
                values.push(if depth {
                    if c == 3 { self.cf(1.0) } else { sample }
                } else {
                    self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[sample, c])
                });
            }
        }
        self.store_texels(values, dest_a, dest_b, f16);
        Ok(())
    }

    /// Texel components out: as floats in `dest_a`, `dest_a + 1`, `dest_b`, `dest_b + 1`, or as
    /// half precision pairs in `dest_a` and `dest_b`.
    fn store_texels(&mut self, values: Vec<Id>, dest_a: u32, dest_b: u32, f16: bool) {
        if f16 {
            let zero = self.cf(0.0);
            let v2 = self.m.vec(self.f, 2);
            let pack = |t: &mut Self, a: Id, b: Id| {
                let v = t.m.op(OP_COMPOSITE_CONSTRUCT, v2, &[a, b]);
                t.m.ext(t.u, GLSL_PACK_HALF_2X16, &[v])
            };
            let lo = pack(self, values[0], *values.get(1).unwrap_or(&zero));
            self.set_x(dest_a, lo);
            if values.len() > 2 {
                let hi = pack(self, values[2], *values.get(3).unwrap_or(&zero));
                self.set_x(dest_b, hi);
            }
        } else {
            let dests = [dest_a, dest_a + 1, dest_b, dest_b + 1];
            for (i, v) in values.into_iter().enumerate() {
                self.set_f(dests[i], v);
            }
        }
    }

    /// TLDS: fetches a texel by integer coordinates and level.
    fn tlds(&mut self, insn: u64) -> Result<(), String> {
        use TextureKind::*;
        let (dest_a, dest_b) = (bits(insn, 0, 8), bits(insn, 28, 8));
        let (ra, rb) = (bits(insn, 8, 8), bits(insn, 20, 8));
        let (handle, encoding, swizzle) = (bits(insn, 36, 13) * 4, bits(insn, 53, 4), bits(insn, 50, 3));
        let f16 = !bit(insn, 59);
        if bit(insn, 55) {
            return Err(self.err("TLDS of a multisampled texture"));
        }
        // (kind, coordinate registers, level register, offset register)
        let (kind, coords, lod, offset): (TextureKind, Vec<u32>, Option<u32>, Option<u32>) = match encoding {
            0 => (D1, vec![ra], None, None),
            1 => (D1, vec![ra], Some(rb), None),
            2 => (D2, vec![ra, rb], None, None),
            4 => (D2, vec![ra, ra + 1], None, Some(rb)),
            5 => (D2, vec![ra, ra + 1], Some(rb), None),
            7 => (D3, vec![ra, ra + 1, rb], None, None),
            8 => (D2Array, vec![rb, rb + 1], None, None),
            12 => (D2, vec![ra, ra + 1], Some(rb), Some(rb + 1)),
            _ => return Err(self.err(format!("TLDS encoding {encoding}"))),
        };
        let mut cs: Vec<Id> = coords.iter().map(|&r| self.x(r)).collect();
        if kind == D2Array {
            let (layer, zero, n) = (self.x(ra), self.cu(0), self.cu(16));
            cs.push(self.m.op(OP_BIT_FIELD_U_EXTRACT, self.u, &[layer, zero, n]));
        }
        let lod = match lod {
            Some(r) => self.x(r),
            None => self.cu(0),
        };
        let (dim, depth) = match kind {
            D1 => (0, 0),
            D2 | D2Array => (1, 0),
            D3 => (2, 0),
            Cube | CubeArray => return Err(self.err("TLDS of a cube texture")),
        };
        let _ = depth;
        let var = self.texture_var(Texture { cbuf: TEXTURE_CBUF, handle_offset: handle, or: None, kind, depth: false });
        let si_ty = self.m.sampled_image(dim, false, matches!(kind, D2Array | CubeArray));
        let img_ty = self.m.image(dim, false, matches!(kind, D2Array | CubeArray));
        let si = self.m.op(OP_LOAD, si_ty, &[var]);
        let img = self.m.op(OP_IMAGE, img_ty, &[si]);
        let coord = if cs.len() == 1 {
            cs[0]
        } else {
            let ty = self.m.vec(self.u, cs.len() as u32);
            self.m.op(OP_COMPOSITE_CONSTRUCT, ty, &cs)
        };
        let mut ops = vec![img, coord, IMAGE_OPERANDS_LOD, lod];
        if let Some(r) = offset {
            // Two signed nibbles, which must be known when translating.
            let Some(packed) = self.known.get(&r).copied() else {
                return Err(self.err("TLDS with a texel offset that is not a constant"));
            };
            let nib = |o: u32| (packed >> o & 0xf) as i32 - if packed >> o & 8 != 0 { 16 } else { 0 };
            if kind != D2 {
                return Err(self.err("a TLDS texel offset on a texture that is not 2D"));
            }
            let comps = [self.cu(nib(0) as u32), self.cu(nib(4) as u32)];
            let ty = self.m.vec(self.u, 2);
            let c = self.m.const_vec(ty, &comps);
            ops[2] = IMAGE_OPERANDS_LOD | IMAGE_OPERANDS_CONST_OFFSET;
            ops.push(c);
        }
        let sample = self.m.op(OP_IMAGE_FETCH, self.v4, &ops);
        let comps: u32 = if dest_b == RZ {
            *[1, 2, 4, 8, 3, 9, 10, 12].get(swizzle as usize).ok_or_else(|| self.err("TLDS swizzle"))?
        } else {
            *[7, 11, 13, 14, 15].get(swizzle as usize).ok_or_else(|| self.err("TLDS swizzle"))?
        };
        let values: Vec<Id> = (0..4)
            .filter(|c| comps >> c & 1 != 0)
            .map(|c| self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[sample, c]))
            .collect();
        self.store_texels(values, dest_a, dest_b, f16);
        Ok(())
    }

    /// TMML: the level of detail the texture unit would pick for a coordinate: x the clamped
    /// level and y the unclamped one, as signed and unsigned 8.8 fixed point.
    fn tmml(&mut self, insn: u64, bindless: bool) -> Result<(), String> {
        use TextureKind::*;
        let (dest, ra, mut rb) = (bits(insn, 0, 8), bits(insn, 8, 8), bits(insn, 20, 8));
        let mask = bits(insn, 31, 4);
        if mask & 0xc != 0 {
            return Err(self.err("TMML with a BA result"));
        }
        let (mut cbuf, mut handle, mut or) = (TEXTURE_CBUF, bits(insn, 36, 13) * 4, None);
        if bindless {
            let Some((index, offset, second)) = self.handle_source(self.at, rb) else {
                return Err(self.err(format!("TMML_b with a handle (R{rb}) that is not read from a constant buffer")));
            };
            (cbuf, handle, or) = (index, offset, second);
            rb += 1;
        }
        let _ = rb;
        let (kind, regs): (_, Vec<u32>) = match bits(insn, 28, 3) {
            0 => (D1, vec![ra]),
            2 => (D2, vec![ra, ra + 1]),
            3 => (D2Array, vec![ra + 1, ra + 2]),
            4 => (D3, vec![ra, ra + 1, ra + 2]),
            6 => (Cube, vec![ra, ra + 1, ra + 2]),
            t => return Err(self.err(format!("TMML texture type {t}"))),
        };
        let cs: Vec<Id> = regs.iter().map(|&r| self.fx(r)).collect();
        let var = self.texture_var(Texture { cbuf, handle_offset: handle, or, kind, depth: false });
        let dim = match kind {
            D1 => 0,
            D2 | D2Array => 1,
            D3 => 2,
            Cube | CubeArray => 3,
        };
        self.m.capability(50); // ImageQuery
        let si_ty = self.m.sampled_image(dim, false, matches!(kind, D2Array | CubeArray));
        let si = self.m.op(OP_LOAD, si_ty, &[var]);
        let coord = if cs.len() == 1 {
            cs[0]
        } else {
            let ty = self.m.vec(self.f, cs.len() as u32);
            self.m.op(OP_COMPOSITE_CONSTRUCT, ty, &cs)
        };
        let v2 = self.m.vec(self.f, 2);
        let lod = self.m.op(OP_IMAGE_QUERY_LOD, v2, &[si, coord]);
        let mut d = dest;
        for c in 0..2u32 {
            if mask >> c & 1 == 0 {
                continue;
            }
            // The host answers (clamped, raw); TMML answers (raw, clamped).
            let v = self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[lod, c ^ 1]);
            let k = self.cf(256.0);
            let scaled = self.m.op(OP_F_MUL, self.f, &[v, k]);
            let fixed = self.m.op(if c == 0 { OP_CONVERT_F_TO_S } else { OP_CONVERT_F_TO_U }, self.u, &[scaled]);
            let m = self.cu(0xffff);
            let fixed = self.m.op(OP_BITWISE_AND, self.u, &[fixed, m]);
            self.set_x(d, fixed);
            d += 1;
        }
        Ok(())
    }

    /// TLD4: gathers one component of the four texels around a coordinate; up to four values
    /// out. The texel offset, when present, must be a known constant.
    fn tld4(&mut self, insn: u64, bindless: bool) -> Result<(), String> {
        use TextureKind::*;
        let (dest, ra, mut rb) = (bits(insn, 0, 8), bits(insn, 8, 8), bits(insn, 20, 8));
        let mask = bits(insn, 31, 4);
        let (component, offset_type) =
            if bindless { (bits(insn, 38, 2), bits(insn, 36, 2)) } else { (bits(insn, 56, 2), bits(insn, 54, 2)) };
        let (dc, sparse) = (bit(insn, 50), bits(insn, 51, 3));
        if sparse != PT || offset_type == 2 || offset_type == 3 {
            return Err(self.err("TLD4 with a sparse predicate or per-texel offsets"));
        }
        let (mut cbuf, mut handle, mut or) = (TEXTURE_CBUF, bits(insn, 36, 13) * 4, None);
        if bindless {
            let Some((index, offset, second)) = self.handle_source(self.at, rb) else {
                return Err(self.err(format!("TLD4_b with a handle (R{rb}) that is not read from a constant buffer")));
            };
            (cbuf, handle, or) = (index, offset, second);
            rb += 1;
        }
        let (kind, regs): (_, Vec<u32>) = match bits(insn, 28, 3) {
            2 => (D2, vec![ra, ra + 1]),
            3 => (D2Array, vec![ra + 1, ra + 2]),
            6 => (Cube, vec![ra, ra + 1, ra + 2]),
            t => return Err(self.err(format!("TLD4 texture type {t}"))),
        };
        let mut meta = rb;
        let offset = if offset_type == 1 {
            let packed = if meta == RZ { Some(0) } else { self.known.get(&meta).copied() };
            let Some(packed) = packed else {
                return Err(self.err("TLD4 with a texel offset that is not a constant"));
            };
            meta += 1;
            let f = |o: u32| ((packed >> o & 0x3f) as i32) - if packed >> o & 0x20 != 0 { 64 } else { 0 };
            Some([f(0), f(8)])
        } else {
            None
        };
        let dref = if dc { Some(self.fx(meta)) } else { None };
        let mut cs: Vec<Id> = regs.iter().map(|&r| self.fx(r)).collect();
        if kind == D2Array {
            let (layer, zero, n) = (self.x(ra), self.cu(0), self.cu(16));
            let layer = self.m.op(OP_BIT_FIELD_U_EXTRACT, self.u, &[layer, zero, n]);
            cs.push(self.m.op(OP_CONVERT_U_TO_F, self.f, &[layer]));
        }
        let var = self.texture_var(Texture { cbuf, handle_offset: handle, or, kind, depth: dc });
        let dim = if kind == Cube { 3 } else { 1 };
        let si_ty = self.m.sampled_image(dim, dc, matches!(kind, D2Array | CubeArray));
        let si = self.m.op(OP_LOAD, si_ty, &[var]);
        let ty = self.m.vec(self.f, cs.len() as u32);
        let coord = self.m.op(OP_COMPOSITE_CONSTRUCT, ty, &cs);
        let mut ops = vec![si, coord];
        if let Some(d) = dref {
            ops.push(d);
        } else {
            ops.push(self.cu(component));
        }
        if let Some(o) = offset {
            if kind == Cube {
                return Err(self.err("a texel offset on a cube texture"));
            }
            let comps: Vec<Id> = o.iter().map(|&v| self.cu(v as u32)).collect();
            let ty = self.m.vec(self.u, 2);
            let c = self.m.const_vec(ty, &comps);
            ops.extend([IMAGE_OPERANDS_CONST_OFFSET, c]);
        }
        let opcode = if dc { OP_IMAGE_DREF_GATHER } else { OP_IMAGE_GATHER };
        let sample = self.m.op(opcode, self.v4, &ops);
        let mut d = dest;
        for c in 0..4 {
            if mask >> c & 1 != 0 {
                let v = self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[sample, c]);
                self.set_f(d, v);
                d += 1;
            }
        }
        Ok(())
    }

    /// TLD4S: gathers one component of the four texels around a 2D coordinate; four values out.
    fn tld4s(&mut self, insn: u64) -> Result<(), String> {
        let (dest_a, dest_b) = (bits(insn, 0, 8), bits(insn, 28, 8));
        let (ra, rb) = (bits(insn, 8, 8), bits(insn, 20, 8));
        let (handle, component, dc, f16) = (bits(insn, 36, 13) * 4, bits(insn, 52, 2), bit(insn, 50), bit(insn, 55));
        if bit(insn, 51) {
            return Err(self.err("TLD4S with a texel offset"));
        }
        let (cx, cy, dref) =
            if dc { (self.fx(ra), self.fx(ra + 1), Some(self.fx(rb))) } else { (self.fx(ra), self.fx(rb), None) };
        let var = self.texture_var(Texture {
            cbuf: TEXTURE_CBUF,
            handle_offset: handle,
            or: None,
            kind: TextureKind::D2,
            depth: dc,
        });
        let si_ty = self.m.sampled_image(1, dc, false);
        let si = self.m.op(OP_LOAD, si_ty, &[var]);
        let v2 = self.m.vec(self.f, 2);
        let coord = self.m.op(OP_COMPOSITE_CONSTRUCT, v2, &[cx, cy]);
        let sample = match dref {
            Some(d) => self.m.op(OP_IMAGE_DREF_GATHER, self.v4, &[si, coord, d]),
            None => {
                let c = self.cu(component);
                self.m.op(OP_IMAGE_GATHER, self.v4, &[si, coord, c])
            }
        };
        let values: Vec<Id> = (0..4).map(|c| self.m.op(OP_COMPOSITE_EXTRACT, self.f, &[sample, c])).collect();
        if f16 {
            let pack = |t: &mut Self, a: Id, b: Id| {
                let v = t.m.op(OP_COMPOSITE_CONSTRUCT, v2, &[a, b]);
                t.m.ext(t.u, GLSL_PACK_HALF_2X16, &[v])
            };
            let lo = pack(self, values[0], values[1]);
            self.set_x(dest_a, lo);
            let hi = pack(self, values[2], values[3]);
            self.set_x(dest_b, hi);
        } else {
            for (r, v) in [dest_a, dest_a + 1, dest_b, dest_b + 1].into_iter().zip(values) {
                self.set_f(r, v);
            }
        }
        Ok(())
    }

    fn ldc(&mut self, insn: u64) -> Result<(), String> {
        let (dest, index, mode, size) = (bits(insn, 0, 8), bits(insn, 36, 5), bits(insn, 44, 2), bits(insn, 48, 3));
        let offset = sext(bits(insn, 20, 16), 16) as u32;
        if mode != 0 || index >= CBUFS {
            return Err(self.err(format!("LDC mode {mode} from constant buffer {index}")));
        }
        let r = self.reg8(insn);
        let o = self.cu(offset);
        let addr = self.m.op(OP_I_ADD, self.u, &[r, o]);
        let two = self.cu(2);
        let word = self.m.op(OP_SHIFT_RIGHT_LOGICAL, self.u, &[addr, two]);
        let w = self.cbuf_word(index, word);
        match size {
            4 => self.set_x(dest, w),
            5 => {
                let one = self.cu(1);
                let w1i = self.m.op(OP_I_ADD, self.u, &[word, one]);
                let w1 = self.cbuf_word(index, w1i);
                self.set_x(dest, w);
                self.set_x(dest + 1, w1);
            }
            0..=3 => {
                let width = if size < 2 { 8 } else { 16 };
                let three = self.cu(3);
                let byte = self.m.op(OP_BITWISE_AND, self.u, &[addr, three]);
                let sh = self.m.op(OP_SHIFT_LEFT_LOGICAL, self.u, &[byte, three]);
                let n = self.cu(width);
                let e = if size % 2 == 1 { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                let v = self.m.op(e, self.u, &[w, sh, n]);
                self.set_x(dest, v);
            }
            _ => return Err(self.err(format!("LDC size {size}"))),
        }
        Ok(())
    }

    /// LDG: a global memory read, from whichever of the program's storage buffers holds the
    /// address (0 if none does). Encoding after Eden's `load_store_memory.cpp`.
    /// LDL and STL: 32, 64 or 128 bits of the thread's local memory at register + offset. The
    /// memory is a fixed array of words, indexed modulo its size.
    fn local_access(&mut self, insn: u64, store: bool) -> Result<(), String> {
        const WORDS: u32 = 1024;
        let (u, size) = (self.u, bits(insn, 48, 3));
        let words = match size {
            4 => 1,
            5 => 2,
            6 => 4,
            _ => return Err(self.err(format!("LDL/STL of size {size}"))),
        };
        let reg = bits(insn, 0, 8);
        if words > 1 && !(reg + words - 1 < RZ && reg.is_multiple_of(words)) {
            return Err(self.err(format!("LDL/STL of {words} words at R{reg}")));
        }
        let mem = match self.local_mem {
            Some(m) => m,
            None => {
                let arr = self.m.array(u, WORDS);
                let m = self.m.local(arr);
                self.local_mem = Some(m);
                m
            }
        };
        let base = self.reg8(insn);
        let off = self.cu(sext(bits(insn, 20, 24), 24) as u32);
        let addr = self.m.op(OP_I_ADD, u, &[base, off]);
        let two = self.cu(2);
        let word = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[addr, two]);
        let p = self.m.ptr(SC_FUNCTION, u);
        for k in 0..words {
            let kc = self.cu(k);
            let i = self.m.op(OP_I_ADD, u, &[word, kc]);
            let mask = self.cu(WORDS - 1);
            let i = self.m.op(OP_BITWISE_AND, u, &[i, mask]);
            let ptr = self.m.op(OP_ACCESS_CHAIN, p, &[mem, i]);
            if store {
                let v = self.x(reg + k);
                self.m.emit(OP_STORE, &[ptr, v]);
            } else {
                let v = self.m.op(OP_LOAD, u, &[ptr]);
                self.set_x(reg + k, v);
            }
        }
        Ok(())
    }

    /// The 64-bit address of a global access: a register (a pair with .E) plus a `len`-bit offset
    /// at bit `at`, signed unless the register is RZ. As (low word, high word).
    fn global_address(&mut self, insn: u64, at: u32, len: u32, e: u32) -> (Id, Id) {
        let (u, b) = (self.u, self.b);
        let a = bits(insn, 8, 8);
        let raw = bits(insn, at, len);
        let offset = if a == RZ { raw as i64 } else { sext(raw, len) as i64 };
        let lo = self.x(a);
        let hi = if bit(insn, e) && a != RZ { self.x(a + 1) } else { self.cu(0) };
        let o = self.cu(offset as u32);
        let lo2 = self.m.op(OP_I_ADD, u, &[lo, o]);
        let carried = self.m.op(OP_U_LESS_THAN, b, &[lo2, lo]);
        let (one, zero) = (self.cu(1), self.cu(0));
        let c = self.m.op(OP_SELECT, u, &[carried, one, zero]);
        let ohi = self.cu((offset >> 32) as u32);
        let hi = self.m.op(OP_I_ADD, u, &[hi, ohi]);
        let hi = self.m.op(OP_I_ADD, u, &[hi, c]);
        (lo2, hi)
    }

    /// Whether the address (`lo`, `hi`) is in storage buffer `j`, and its byte offset into it.
    fn storage_hit(&mut self, j: usize, lo: Id, hi: Id) -> (Id, Id) {
        let (u, b) = (self.u, self.b);
        let (one, zero) = (self.cu(1), self.cu(0));
        let w = self.storage[j] / 4;
        let base_lo = self.cbuf_const(0, w);
        let base_hi = self.cbuf_const(0, w + 1);
        let len = self.cbuf_const(0, w + 2);
        let d_lo = self.m.op(OP_I_SUB, u, &[lo, base_lo]);
        let borrowed = self.m.op(OP_U_LESS_THAN, b, &[lo, base_lo]);
        let borrow = self.m.op(OP_SELECT, u, &[borrowed, one, zero]);
        let d_hi = self.m.op(OP_I_SUB, u, &[hi, base_hi]);
        let d_hi = self.m.op(OP_I_SUB, u, &[d_hi, borrow]);
        let same = self.m.op(OP_I_EQUAL, b, &[d_hi, zero]);
        let within = self.m.op(OP_U_LESS_THAN, b, &[d_lo, len]);
        (self.m.op(OP_LOGICAL_AND, b, &[same, within]), d_lo)
    }

    fn check_storage(&self) -> Result<(), String> {
        if self.storage.is_empty() {
            return Err(self.err("a global access to an address not built from a storage buffer descriptor"));
        }
        if self.storage.len() > STORAGE as usize {
            return Err(self.err(format!("a global access to {} storage buffers", self.storage.len())));
        }
        Ok(())
    }

    fn ldg(&mut self, insn: u64) -> Result<(), String> {
        let u = self.u;
        let (dest, size) = (bits(insn, 0, 8), bits(insn, 48, 3));
        let words = match size {
            0..=4 => 1,
            5 => 2,
            6 | 7 => 4,
            _ => unreachable!(),
        };
        if words > 1 && !(dest + words - 1 < RZ && dest.is_multiple_of(words)) {
            return Err(self.err(format!("LDG of {words} words into R{dest}")));
        }
        self.check_storage()?;
        let (lo, hi) = self.global_address(insn, 20, 24, 45);
        let (one, zero) = (self.cu(1), self.cu(0));

        let mut result = vec![zero; words as usize];
        for j in (0..self.storage.len()).rev() {
            let (inside, d_lo) = self.storage_hit(j, lo, hi);
            let var = self.storage_var(j);
            // The buffer is bound with at least one word; reads past its end read its last word.
            let count = self.m.op(OP_ARRAY_LENGTH, u, &[var, 0]);
            let last = self.m.op(OP_I_SUB, u, &[count, one]);
            let two = self.cu(2);
            let first = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[d_lo, two]);
            let p = self.m.ptr(SC_STORAGE_BUFFER, u);
            for (k, r) in result.iter_mut().enumerate() {
                let kk = self.cu(k as u32);
                let i = self.m.op(OP_I_ADD, u, &[first, kk]);
                let i = self.m.ext(u, GLSL_U_MIN, &[i, last]);
                let ptr = self.m.op(OP_ACCESS_CHAIN, p, &[var, zero, i]);
                let v = self.m.op(OP_LOAD, u, &[ptr]);
                *r = self.m.op(OP_SELECT, u, &[inside, v, *r]);
            }
        }
        if size < 4 {
            let width = if size < 2 { 8 } else { 16 };
            let three = self.cu(3);
            let byte = self.m.op(OP_BITWISE_AND, u, &[lo, three]);
            let sh = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[byte, three]);
            let n = self.cu(width);
            let e = if size % 2 == 1 { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
            result[0] = self.m.op(e, u, &[result[0], sh, n]);
        }
        for (k, v) in result.into_iter().enumerate() {
            self.set_x(dest + k as u32, v);
        }
        Ok(())
    }

    /// Runs `body` only where `cond` holds.
    fn when(&mut self, cond: Id, body: impl FnOnce(&mut Self) -> Result<(), String>) -> Result<(), String> {
        let (then, after) = (self.m.id(), self.m.id());
        self.m.emit(OP_SELECTION_MERGE, &[after, 0]);
        self.m.emit(OP_BRANCH_CONDITIONAL, &[cond, then, after]);
        self.m.label(then);
        body(self)?;
        self.m.emit(OP_BRANCH, &[after]);
        self.m.label(after);
        Ok(())
    }

    /// The pointer to the word at word index `i` of storage buffer `j`.
    fn storage_word(&mut self, j: usize, i: Id) -> Id {
        let var = self.storage_var(j);
        let p = self.m.ptr(SC_STORAGE_BUFFER, self.u);
        let zero = self.cu(0);
        self.m.op(OP_ACCESS_CHAIN, p, &[var, zero, i])
    }

    /// Stores the `words` words from `value` (as register ids) at byte `d_lo` of storage buffer
    /// `j`, whose size in words is `count`. A part word is stored with atomic mask and or.
    fn store_words(&mut self, ptr_of: &dyn Fn(&mut Self, Id) -> Id, first: Id, count: Id, values: &[Id]) {
        let u = self.u;
        for (k, &v) in values.iter().enumerate() {
            let kk = self.cu(k as u32);
            let i = self.m.op(OP_I_ADD, u, &[first, kk]);
            let ok = self.m.op(OP_U_LESS_THAN, self.b, &[i, count]);
            let _ = self.when(ok, |t| {
                let ptr = ptr_of(t, i);
                t.m.emit(OP_STORE, &[ptr, v]);
                Ok(())
            });
        }
    }

    /// Stores the low `width` bits of `v` at bit `shift` of the word `ptr` points to.
    fn store_part(&mut self, ptr: Id, scope: u32, v: Id, shift: Id, width: u32) {
        let u = self.u;
        let ones = self.cu(if width == 8 { 0xff } else { 0xffff });
        let mask = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[ones, shift]);
        let keep = self.m.op(OP_NOT, u, &[mask]);
        let put = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[v, shift]);
        let put = self.m.op(OP_BITWISE_AND, u, &[put, mask]);
        let (scope, sem) = (self.cu(scope), self.cu(0));
        self.m.op(OP_ATOMIC_AND, u, &[ptr, scope, sem, keep]);
        self.m.op(OP_ATOMIC_OR, u, &[ptr, scope, sem, put]);
    }

    /// STG: a global store to whichever of the program's storage buffers holds the address.
    fn stg(&mut self, insn: u64) -> Result<(), String> {
        let u = self.u;
        let (src, size) = (bits(insn, 0, 8), bits(insn, 48, 3));
        let words = match size {
            0..=4 => 1,
            5 => 2,
            6 => 4,
            _ => return Err(self.err(format!("STG of size {size}"))),
        };
        // RZ stores zeros.
        if words > 1 && src != RZ && !(src + words - 1 < RZ && src.is_multiple_of(words)) {
            return Err(self.err(format!("STG of {words} words from R{src}")));
        }
        if !self.writes {
            return Ok(());
        }
        self.check_storage()?;
        let (lo, hi) = self.global_address(insn, 20, 24, 45);
        let values: Vec<Id> = (0..words).map(|k| self.x(if src == RZ { RZ } else { src + k })).collect();
        let (two, three) = (self.cu(2), self.cu(3));
        for j in 0..self.storage.len() {
            let (inside, d_lo) = self.storage_hit(j, lo, hi);
            self.when(inside, |t| {
                let var = t.storage_var(j);
                let count = t.m.op(OP_ARRAY_LENGTH, u, &[var, 0]);
                let first = t.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[d_lo, two]);
                if size < 4 {
                    let ok = t.m.op(OP_U_LESS_THAN, t.b, &[first, count]);
                    return t.when(ok, |t| {
                        let ptr = t.storage_word(j, first);
                        let byte = t.m.op(OP_BITWISE_AND, u, &[d_lo, three]);
                        let shift = t.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[byte, three]);
                        t.store_part(ptr, 1, values[0], shift, if size < 2 { 8 } else { 16 });
                        Ok(())
                    });
                }
                t.store_words(&|t, i| t.storage_word(j, i), first, count, &values);
                Ok(())
            })?;
        }
        Ok(())
    }

    /// RED and ATOM: an integer reduction of global memory (ATOM also returns the old value).
    fn atomic(&mut self, insn: u64, red: bool) -> Result<(), String> {
        let u = self.u;
        let (src, size, op, dest) = if red {
            (bits(insn, 0, 8), bits(insn, 20, 3), bits(insn, 23, 3), RZ)
        } else {
            (bits(insn, 20, 8), bits(insn, 49, 3), bits(insn, 52, 4), bits(insn, 0, 8))
        };
        if size > 1 {
            return Err(self.err(format!("an atomic operation of size {size}")));
        }
        let opcode = match op {
            0 => OP_ATOMIC_I_ADD,
            1 if size == 0 => OP_ATOMIC_U_MIN,
            1 => OP_ATOMIC_S_MIN,
            2 if size == 0 => OP_ATOMIC_U_MAX,
            2 => OP_ATOMIC_S_MAX,
            5 => OP_ATOMIC_AND,
            6 => OP_ATOMIC_OR,
            7 => OP_ATOMIC_XOR,
            8 => OP_ATOMIC_EXCHANGE,
            n => return Err(self.err(format!("atomic operation {n}"))),
        };
        if !self.writes {
            return Ok(());
        }
        self.check_storage()?;
        let (lo, hi) = self.global_address(insn, 28, 20, 48);
        let value = self.x(src);
        let (zero, two) = (self.cu(0), self.cu(2));
        let old = self.var(u, zero);
        for j in 0..self.storage.len() {
            let (inside, d_lo) = self.storage_hit(j, lo, hi);
            self.when(inside, |t| {
                let var = t.storage_var(j);
                let count = t.m.op(OP_ARRAY_LENGTH, u, &[var, 0]);
                let first = t.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[d_lo, two]);
                let ok = t.m.op(OP_U_LESS_THAN, t.b, &[first, count]);
                t.when(ok, |t| {
                    let ptr = t.storage_word(j, first);
                    let (scope, sem) = (t.cu(1), t.cu(0));
                    let v = t.m.op(opcode, u, &[ptr, scope, sem, value]);
                    t.m.emit(OP_STORE, &[old, v]);
                    Ok(())
                })
            })?;
        }
        if dest != RZ {
            let v = self.m.op(OP_LOAD, u, &[old]);
            self.set_x(dest, v);
        }
        Ok(())
    }

    /// The shared memory, a variable of `shared_size` bytes in words, and its length in words.
    fn shared_mem(&mut self) -> (Id, u32) {
        let words = self.opts.shared_size.div_ceil(4).max(1);
        if let Some(v) = self.shared {
            return (v, words);
        }
        let arr = self.m.array(self.u, words);
        let v = self.m.global(SC_WORKGROUP, arr);
        self.shared = Some(v);
        (v, words)
    }

    /// LDS and STS: 8 to 128 bits of the workgroup's shared memory at register + offset.
    fn shared_access(&mut self, insn: u64, store: bool) -> Result<(), String> {
        let (u, size) = (self.u, bits(insn, 48, 3));
        let words = match size {
            0..=4 => 1,
            5 => 2,
            6 => 4,
            _ => return Err(self.err(format!("LDS/STS of size {size}"))),
        };
        let reg = bits(insn, 0, 8);
        if words > 1 && !(reg + words - 1 < RZ && reg.is_multiple_of(words)) {
            return Err(self.err(format!("LDS/STS of {words} words at R{reg}")));
        }
        let (mem, n) = self.shared_mem();
        let a = bits(insn, 8, 8);
        let raw = bits(insn, 20, 24);
        let off = if a == RZ { raw } else { sext(raw, 24) as u32 };
        let base = self.x(a);
        let o = self.cu(off);
        let addr = self.m.op(OP_I_ADD, u, &[base, o]);
        let two = self.cu(2);
        let word = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[addr, two]);
        let last = self.cu(n - 1);
        let p = self.m.ptr(SC_WORKGROUP, u);
        let three = self.cu(3);
        for k in 0..words {
            let kc = self.cu(k);
            let i = self.m.op(OP_I_ADD, u, &[word, kc]);
            let i = self.m.ext(u, GLSL_U_MIN, &[i, last]);
            let ptr = self.m.op(OP_ACCESS_CHAIN, p, &[mem, i]);
            if size < 4 {
                let byte = self.m.op(OP_BITWISE_AND, u, &[addr, three]);
                let shift = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[byte, three]);
                if store {
                    let v = self.x(reg);
                    self.store_part(ptr, 2, v, shift, if size < 2 { 8 } else { 16 });
                } else {
                    let w = self.m.op(OP_LOAD, u, &[ptr]);
                    let width = self.cu(if size < 2 { 8 } else { 16 });
                    let e = if size % 2 == 1 { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                    let v = self.m.op(e, u, &[w, shift, width]);
                    self.set_x(reg, v);
                }
            } else if store {
                let v = self.x(reg + k);
                self.m.emit(OP_STORE, &[ptr, v]);
            } else {
                let v = self.m.op(OP_LOAD, u, &[ptr]);
                self.set_x(reg + k, v);
            }
        }
        Ok(())
    }

    /// SHFL: a read of another lane's register in the subgroup, as Eden's `warp_shuffle.cpp` and
    /// the PTX `shfl` describe it. The index is a register or a 5-bit immediate, the clamp and
    /// segment mask a register or a 13-bit immediate; the predicate says the source lane was in
    /// range (an out of range lane reads its own value).
    fn shfl(&mut self, insn: u64) -> Result<(), String> {
        let (u, b) = (self.u, self.b);
        self.m.capability(61); // GroupNonUniform
        self.m.capability(65); // GroupNonUniformShuffle
        let (dest, src, mode) = (bits(insn, 0, 8), bits(insn, 8, 8), bits(insn, 30, 2));
        let index = if bit(insn, 28) { self.cu(bits(insn, 20, 5)) } else { self.reg20(insn) };
        let mask = if bit(insn, 29) { self.cu(bits(insn, 34, 13)) } else { self.reg39(insn) };
        let (zero, five) = (self.cu(0), self.cu(5));
        let eight = self.cu(8);
        let clamp = self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[mask, zero, five]);
        let seg = self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[mask, eight, five]);
        let lane_var = self.builtin_flat_u32(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
        let lane = self.m.op(OP_LOAD, u, &[lane_var]);
        let min = self.m.op(OP_BITWISE_AND, u, &[lane, seg]);
        let nseg = self.m.op(OP_NOT, u, &[seg]);
        let free = self.m.op(OP_BITWISE_AND, u, &[clamp, nseg]);
        let max = self.m.op(OP_BITWISE_OR, u, &[min, free]);
        let (from, ok) = match mode {
            0 => {
                let hi = self.m.op(OP_BITWISE_AND, u, &[index, nseg]);
                let from = self.m.op(OP_BITWISE_OR, u, &[hi, min]);
                let ok = self.m.op(OP_U_LESS_THAN_EQUAL, b, &[from, max]);
                (from, ok)
            }
            1 => {
                let from = self.m.op(OP_I_SUB, u, &[lane, index]);
                let below = self.m.op(OP_U_LESS_THAN, b, &[lane, index]);
                let ge = self.m.op(OP_U_GREATER_THAN_EQUAL, b, &[from, min]);
                let nb = self.m.op(OP_LOGICAL_NOT, b, &[below]);
                (from, self.m.op(OP_LOGICAL_AND, b, &[ge, nb]))
            }
            2 => {
                let from = self.m.op(OP_I_ADD, u, &[lane, index]);
                (from, self.m.op(OP_U_LESS_THAN_EQUAL, b, &[from, max]))
            }
            _ => {
                let from = self.m.op(OP_BITWISE_XOR, u, &[lane, index]);
                (from, self.m.op(OP_U_LESS_THAN_EQUAL, b, &[from, max]))
            }
        };
        let own = self.x(src);
        let scope = self.cu(3); // Subgroup
        let got = self.m.op(OP_GROUP_NON_UNIFORM_SHUFFLE, u, &[scope, own, from]);
        let v = self.m.op(OP_SELECT, u, &[ok, got, own]);
        self.set_x(dest, v);
        let p = bits(insn, 48, 3);
        self.set_pred(p, ok);
        Ok(())
    }

    /// A component of a compute built-in (a vector of 3 words).
    fn compute_builtin(&mut self, which: u32, comp: u32) -> Id {
        let u = self.u;
        let v3 = self.m.vec(u, 3);
        let var = match self.builtins.get(&which) {
            Some(&v) => v,
            None => {
                let v = self.io_var(SC_INPUT, v3, &[&[DEC_BUILT_IN, which]]);
                self.builtins.insert(which, v);
                v
            }
        };
        let all = self.m.op(OP_LOAD, v3, &[var]);
        self.m.op(OP_COMPOSITE_EXTRACT, u, &[all, comp])
    }

    /// Clamps a bitfield's offset and count (from bits 0-7 and 8-15 of `src`) to the register.
    fn field(&mut self, src: Id) -> (Id, Id) {
        let (u, z, eight, w) = (self.u, self.cu(0), self.cu(8), self.cu(32));
        let off = self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[src, z, eight]);
        let cnt = self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[src, eight, eight]);
        let off = self.m.ext(u, GLSL_U_MIN, &[off, w]);
        let room = self.m.op(OP_I_SUB, u, &[w, off]);
        let cnt = self.m.ext(u, GLSL_U_MIN, &[cnt, room]);
        (off, cnt)
    }

    /// Everything but control flow.
    fn inst(&mut self, op: Op, insn: u64) -> Result<(), String> {
        let (u, f, b) = (self.u, self.f, self.b);
        let dest = bits(insn, 0, 8);
        match op {
            // Pushes are done in `flow`.
            Op::NOP | Op::DEPBAR | Op::SSY | Op::PBK | Op::PCNT => {}
            Op::MOV_reg | Op::MOV_cbuf | Op::MOV_imm | Op::MOV32I => {
                let mask = if op == Op::MOV32I { bits(insn, 12, 4) } else { bits(insn, 39, 4) };
                if mask != 0xf && mask != 1 {
                    return Err(self.err(format!("MOV with lane mask {mask:#x}")));
                }
                let v = self.src_b(op, insn, false)?;
                self.set_x(dest, v);
                let value = match op {
                    Op::MOV32I => Some(bits(insn, 20, 32)),
                    Op::MOV_reg if bits(insn, 20, 8) == RZ => Some(0),
                    _ => None,
                };
                if let (Some(value), true, false) = (value, bits(insn, 16, 3) == PT, bit(insn, 19))
                    && dest != RZ
                {
                    self.known.insert(dest, value);
                }
            }
            Op::FADD_reg | Op::FADD_cbuf | Op::FADD_imm | Op::FADD32I => {
                let (abs_a, neg_a, abs_b, neg_b, sat) = if op == Op::FADD32I {
                    self.no_cc(insn, 52)?;
                    (bit(insn, 54), bit(insn, 56), bit(insn, 57), bit(insn, 53), false)
                } else {
                    self.no_cc(insn, 47)?;
                    (bit(insn, 46), bit(insn, 48), bit(insn, 49), bit(insn, 45), bit(insn, 50))
                };
                let a = self.fx(bits(insn, 8, 8));
                let a = self.abs_neg(a, abs_a, neg_a);
                let bv = self.fsrc_b(op, insn)?;
                let bv = self.abs_neg(bv, abs_b, neg_b);
                let mut v = self.m.op(OP_F_ADD, f, &[a, bv]);
                if sat {
                    v = self.saturate(v);
                }
                self.set_f(dest, v);
            }
            Op::FMUL_reg | Op::FMUL_cbuf | Op::FMUL_imm | Op::FMUL32I => {
                let (fmz, sat, neg_b, scale) = if op == Op::FMUL32I {
                    self.no_cc(insn, 52)?;
                    (bits(insn, 53, 2), bit(insn, 55), false, 0)
                } else {
                    self.no_cc(insn, 47)?;
                    (bits(insn, 44, 2), bit(insn, 50), bit(insn, 48), bits(insn, 41, 3))
                };
                if fmz == 3 {
                    return Err(self.err("FMUL multiply mode 3"));
                }
                let mut a = self.fx(bits(insn, 8, 8));
                if scale != 0 {
                    let factor = [1.0, 0.5, 0.25, 0.125, 8.0, 4.0, 2.0];
                    let s = *factor.get(scale as usize).ok_or_else(|| self.err("FMUL scale 7"))?;
                    let s = self.cf(s);
                    a = self.m.op(OP_F_MUL, f, &[a, s]);
                }
                let bv = self.fsrc_b(op, insn)?;
                let bv = self.abs_neg(bv, false, neg_b);
                let mut v = self.m.op(OP_F_MUL, f, &[a, bv]);
                if fmz == 2 {
                    let zero = self.cf(0.0);
                    v = self.fmz(a, bv, zero, v);
                }
                if sat {
                    v = self.saturate(v);
                }
                self.set_f(dest, v);
            }
            Op::FFMA_reg | Op::FFMA_rc | Op::FFMA_cr | Op::FFMA_imm | Op::FFMA32I => {
                let (bv, cv, neg_a, neg_b, neg_c, sat, fmz) = if op == Op::FFMA32I {
                    self.no_cc(insn, 52)?;
                    let bv = self.imm32(insn);
                    let cv = self.x(dest);
                    (bv, cv, bit(insn, 56), false, bit(insn, 57), bit(insn, 55), bits(insn, 53, 2))
                } else {
                    self.no_cc(insn, 47)?;
                    let (bv, cv) = match op {
                        Op::FFMA_reg => (self.reg20(insn), self.reg39(insn)),
                        Op::FFMA_rc => (self.reg39(insn), self.cbuf(insn)?),
                        Op::FFMA_cr => (self.cbuf(insn)?, self.reg39(insn)),
                        _ => (self.fimm20(insn), self.reg39(insn)),
                    };
                    (bv, cv, false, bit(insn, 48), bit(insn, 49), bit(insn, 50), bits(insn, 53, 2))
                };
                if fmz == 3 {
                    return Err(self.err("FFMA multiply mode 3"));
                }
                let a = self.fx(bits(insn, 8, 8));
                let a = self.abs_neg(a, false, neg_a);
                let bv = self.as_f(bv);
                let bv = self.abs_neg(bv, false, neg_b);
                let cv = self.as_f(cv);
                let cv = self.abs_neg(cv, false, neg_c);
                let mut v = self.m.ext(f, GLSL_FMA, &[a, bv, cv]);
                if fmz == 2 {
                    v = self.fmz(a, bv, cv, v);
                }
                if sat {
                    v = self.saturate(v);
                }
                self.set_f(dest, v);
            }
            Op::FMNMX_reg | Op::FMNMX_cbuf | Op::FMNMX_imm => {
                self.no_cc(insn, 47)?;
                let p = self.pred(bits(insn, 39, 3), false);
                let a = self.fx(bits(insn, 8, 8));
                let a = self.abs_neg(a, bit(insn, 46), bit(insn, 48));
                let bv = self.fsrc_b(op, insn)?;
                let bv = self.abs_neg(bv, bit(insn, 49), bit(insn, 45));
                let mut min = self.m.ext(f, GLSL_N_MIN, &[a, bv]);
                let mut max = self.m.ext(f, GLSL_N_MAX, &[a, bv]);
                if bit(insn, 42) {
                    std::mem::swap(&mut min, &mut max);
                }
                let v = self.m.op(OP_SELECT, f, &[p, min, max]);
                self.set_f(dest, v);
            }
            Op::MUFU => {
                let a = self.fx(bits(insn, 8, 8));
                let a = self.abs_neg(a, bit(insn, 46), bit(insn, 48));
                let mut v = match bits(insn, 20, 4) {
                    0 => self.m.ext(f, GLSL_COS, &[a]),
                    1 => self.m.ext(f, GLSL_SIN, &[a]),
                    2 => self.m.ext(f, GLSL_EXP2, &[a]),
                    3 => self.m.ext(f, GLSL_LOG2, &[a]),
                    4 => {
                        let one = self.cf(1.0);
                        self.m.op(OP_F_DIV, f, &[one, a])
                    }
                    5 => self.m.ext(f, GLSL_INVERSE_SQRT, &[a]),
                    8 => self.m.ext(f, GLSL_SQRT, &[a]),
                    o => return Err(self.err(format!("MUFU operation {o}"))),
                };
                if bit(insn, 50) {
                    v = self.saturate(v);
                }
                self.set_f(dest, v);
            }
            Op::RRO_reg | Op::RRO_cbuf => {
                // Range reduction before MUFU SIN/COS/EX2, which here take their usual inputs.
                let v = self.fsrc_b(op, insn)?;
                let v = self.abs_neg(v, bit(insn, 49), bit(insn, 45));
                self.set_f(dest, v);
            }
            Op::HSETP2_reg => {
                if bit(insn, 6) {
                    return Err(self.err("HSETP2.FTZ"));
                }
                let av = self.reg8(insn);
                let bv = self.reg20(insn);
                let (a0, a1) = self.half_pair(av, bits(insn, 47, 2));
                let (b0, b1) = self.half_pair(bv, bits(insn, 28, 2));
                let (a0, a1) =
                    (self.abs_neg(a0, bit(insn, 44), bit(insn, 43)), self.abs_neg(a1, bit(insn, 44), bit(insn, 43)));
                let (b0, b1) =
                    (self.abs_neg(b0, bit(insn, 30), bit(insn, 31)), self.abs_neg(b1, bit(insn, 30), bit(insn, 31)));
                let cmp0 = self.fcompare(a0, b0, bits(insn, 35, 4));
                let cmp1 = self.fcompare(a1, b1, bits(insn, 35, 4));
                let p = self.pred(bits(insn, 39, 3), bit(insn, 42));
                let r0 = self.combine(cmp0, p, bits(insn, 45, 2))?;
                let r1 = self.combine(cmp1, p, bits(insn, 45, 2))?;
                let (r0, r1) = if bit(insn, 49) {
                    let both = self.m.op(OP_LOGICAL_AND, self.b, &[r0, r1]);
                    (both, self.m.op(OP_LOGICAL_NOT, self.b, &[both]))
                } else {
                    (r0, r1)
                };
                self.set_pred(bits(insn, 3, 3), r0);
                self.set_pred(bits(insn, 0, 3), r1);
            }
            Op::FSETP_reg | Op::FSETP_cbuf | Op::FSETP_imm => {
                let a = self.fx(bits(insn, 8, 8));
                let a = self.abs_neg(a, bit(insn, 7), bit(insn, 43));
                let bv = self.fsrc_b(op, insn)?;
                let bv = self.abs_neg(bv, bit(insn, 44), bit(insn, 6));
                let cmp = self.fcompare(a, bv, bits(insn, 48, 4));
                self.set_predicates(insn, cmp)?;
            }
            Op::FSET_reg | Op::FSET_cbuf | Op::FSET_imm => {
                let a = self.fx(bits(insn, 8, 8));
                let a = self.abs_neg(a, bit(insn, 54), bit(insn, 43));
                let bv = self.fsrc_b(op, insn)?;
                let bv = self.abs_neg(bv, bit(insn, 44), bit(insn, 53));
                let cmp = self.fcompare(a, bv, bits(insn, 48, 4));
                let p = self.pred(bits(insn, 39, 3), bit(insn, 42));
                let r = self.combine(cmp, p, bits(insn, 45, 2))?;
                let pass = self.cu(if bit(insn, 52) { 0x3f80_0000 } else { u32::MAX });
                let zero = self.cu(0);
                let v = self.m.op(OP_SELECT, u, &[r, pass, zero]);
                self.set_x(dest, v);
                if bit(insn, 47) {
                    let z = self.m.op(OP_I_EQUAL, self.b, &[v, zero]);
                    let f = self.m.const_bool(false);
                    let s = if bit(insn, 52) { f } else { self.m.op(OP_LOGICAL_NOT, self.b, &[z]) };
                    self.set_cc([z, s, f, f]);
                }
            }
            Op::ISETP_reg | Op::ISETP_cbuf | Op::ISETP_imm => {
                if bit(insn, 43) {
                    return Err(self.err("ISETP.X"));
                }
                let a = self.reg8(insn);
                let bv = self.src_b(op, insn, false)?;
                let cmp = self.icompare(a, bv, bits(insn, 49, 3), bit(insn, 48));
                self.set_predicates(insn, cmp)?;
            }
            Op::ICMP_reg | Op::ICMP_rc | Op::ICMP_cr | Op::ICMP_imm => {
                // dest = (operand <cmp> 0) ? R8 : alternative
                let (alt, operand) = match op {
                    Op::ICMP_reg => (self.reg20(insn), self.reg39(insn)),
                    Op::ICMP_rc => (self.reg39(insn), self.cbuf(insn)?),
                    Op::ICMP_cr => (self.cbuf(insn)?, self.reg39(insn)),
                    _ => (self.imm20(insn), self.reg39(insn)),
                };
                let zero = self.cu(0);
                let cmp = self.icompare(operand, zero, bits(insn, 49, 3), bit(insn, 48));
                let a = self.reg8(insn);
                let v = self.m.op(OP_SELECT, u, &[cmp, a, alt]);
                self.set_x(dest, v);
            }
            Op::VMNMX => {
                self.no_cc(insn, 47)?;
                if bit(insn, 55) {
                    return Err(self.err("VMNMX.SAT"));
                }
                let op2 = bits(insn, 51, 3);
                if !matches!(op2, 5 | 6) {
                    return Err(self.err(format!("VMNMX operation {op2}")));
                }
                let b_imm = !bit(insn, 50);
                let (a, c) = (self.reg8(insn), self.reg39(insn));
                let bv = if b_imm { self.cu(bits(insn, 20, 16)) } else { self.reg20(insn) };
                let (a_width, a_sel, a_signed) = (bits(insn, 37, 2), bits(insn, 36, 2), bit(insn, 48));
                // An immediate is 16 bits wide and takes no selector.
                let (b_width, b_sel, b_signed) = (
                    if b_imm { 2 } else { bits(insn, 29, 2) },
                    if b_imm { 0 } else { bits(insn, 28, 2) },
                    bit(insn, 49),
                );
                let extract = |t: &mut Self, v: Id, width: u32, sel: u32, signed: bool| -> Id {
                    let (w, o) = match width {
                        0 | 1 => (8, sel * 8),
                        2 => (16, (sel & 1) * 16),
                        _ => return v,
                    };
                    let (o, w) = (t.cu(o), t.cu(w));
                    t.m.op(if signed { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT }, u, &[v, o, w])
                };
                let oa = extract(self, a, a_width, a_sel, a_signed);
                let ob = extract(self, bv, b_width, b_sel, b_signed);
                let (mn, mx) = if b_signed { (GLSL_S_MIN, GLSL_S_MAX) } else { (GLSL_U_MIN, GLSL_U_MAX) };
                let first = self.m.ext(u, if bit(insn, 56) { mx } else { mn }, &[oa, ob]);
                let (mn, mx) = if bit(insn, 54) { (GLSL_S_MIN, GLSL_S_MAX) } else { (GLSL_U_MIN, GLSL_U_MAX) };
                let r = self.m.ext(u, if op2 == 5 { mn } else { mx }, &[first, c]);
                self.set_x(dest, r);
            }
            Op::POPC_reg | Op::POPC_cbuf | Op::POPC_imm => {
                let mut src = self.src_b(op, insn, false)?;
                if bit(insn, 40) {
                    src = self.m.op(OP_NOT, u, &[src]);
                }
                let r = self.m.op(OP_BIT_COUNT, u, &[src]);
                self.set_x(dest, r);
            }
            Op::FLO_reg | Op::FLO_cbuf | Op::FLO_imm => {
                self.no_cc(insn, 47)?;
                let mut src = self.src_b(op, insn, false)?;
                if bit(insn, 40) {
                    src = self.m.op(OP_NOT, u, &[src]);
                }
                let find = if bit(insn, 48) { GLSL_FIND_S_MSB } else { GLSL_FIND_U_MSB };
                let mut r = self.m.ext(u, find, &[src]);
                if bit(insn, 41) {
                    // .SH: the bit counted from the top, -1 (not found) kept.
                    let (m1, n31) = (self.cu(u32::MAX), self.cu(31));
                    let none = self.m.op(OP_I_EQUAL, b, &[r, m1]);
                    let x = self.m.op(OP_BITWISE_XOR, u, &[r, n31]);
                    r = self.m.op(OP_SELECT, u, &[none, r, x]);
                }
                self.set_x(dest, r);
            }
            Op::FCMP_reg | Op::FCMP_rc | Op::FCMP_cr | Op::FCMP_imm => {
                // dest = (operand <cmp> 0) ? R8 : alternative
                let (alt, operand) = match op {
                    Op::FCMP_reg => (self.reg20(insn), self.reg39(insn)),
                    Op::FCMP_rc => (self.reg39(insn), self.cbuf(insn)?),
                    Op::FCMP_cr => (self.cbuf(insn)?, self.reg39(insn)),
                    _ => (self.fimm20(insn), self.reg39(insn)),
                };
                let operand = self.as_f(operand);
                let zero = self.cf(0.0);
                let cmp = self.fcompare(operand, zero, bits(insn, 48, 4));
                let a = self.reg8(insn);
                let v = self.m.op(OP_SELECT, u, &[cmp, a, alt]);
                self.set_x(dest, v);
            }
            Op::IMNMX_reg | Op::IMNMX_cbuf | Op::IMNMX_imm => {
                self.no_cc(insn, 47)?;
                if bits(insn, 43, 2) != 0 {
                    return Err(self.err("IMNMX mode"));
                }
                let p = self.pred(bits(insn, 39, 3), false);
                let a = self.reg8(insn);
                let bv = self.src_b(op, insn, false)?;
                let (mn, mx) = if bit(insn, 48) { (GLSL_S_MIN, GLSL_S_MAX) } else { (GLSL_U_MIN, GLSL_U_MAX) };
                let mut min = self.m.ext(u, mn, &[a, bv]);
                let mut max = self.m.ext(u, mx, &[a, bv]);
                if bit(insn, 42) {
                    std::mem::swap(&mut min, &mut max);
                }
                let v = self.m.op(OP_SELECT, u, &[p, min, max]);
                self.set_x(dest, v);
            }
            Op::F2I_reg | Op::F2I_cbuf | Op::F2I_imm => {
                self.no_cc(insn, 47)?;
                let (dst, src) = (bits(insn, 8, 2), bits(insn, 10, 2));
                if !matches!(dst, 1 | 2) || src != 2 {
                    return Err(self.err(format!("F2I from float format {src} to integer format {dst}")));
                }
                let signed = bit(insn, 12);
                let a = self.fsrc_b(op, insn)?;
                let a = self.abs_neg(a, bit(insn, 45), bit(insn, 49));
                let round = [GLSL_ROUND_EVEN, GLSL_FLOOR, GLSL_CEIL, GLSL_TRUNC][bits(insn, 39, 2) as usize];
                let r = self.m.ext(f, round, &[a]);
                let (lo, hi) = match (dst, signed) {
                    (1, true) => (-32768.0, 32767.0),
                    (1, false) => (0.0, 65535.0),
                    (_, true) => (-2147483648.0, 2147483520.0),
                    (_, false) => (0.0, 4294967040.0),
                };
                let (lo, hi) = (self.cf(lo), self.cf(hi));
                let c = self.m.ext(f, GLSL_N_CLAMP, &[r, lo, hi]);
                let v = if signed {
                    let i = self.m.i32();
                    let s = self.m.op(OP_CONVERT_F_TO_S, i, &[c]);
                    self.as_u(s)
                } else {
                    self.m.op(OP_CONVERT_F_TO_U, u, &[c])
                };
                let nan = self.m.op(OP_IS_NAN, b, &[a]);
                let zero = self.cu(0);
                let v = self.m.op(OP_SELECT, u, &[nan, zero, v]);
                self.set_x(dest, v);
            }
            Op::F2F_reg | Op::F2F_cbuf | Op::F2F_imm => {
                self.no_cc(insn, 47)?;
                let (dst_fmt, src_fmt) = (bits(insn, 8, 2), bits(insn, 10, 2));
                if !matches!(dst_fmt, 1..=3) || !matches!(src_fmt, 1..=3) {
                    return Err(self.err(format!("F2F from float format {src_fmt} to {dst_fmt}")));
                }
                if src_fmt == 3 || dst_fmt == 3 {
                    // Through a double; rounding is the host's.
                    let d = self.m.f64();
                    let a = if src_fmt == 3 {
                        self.dsrc_b(op, insn)?
                    } else {
                        let a = if src_fmt == 1 {
                            let raw = self.src_b(op, insn, true)?;
                            let (lo, hi) = self.half_pair(raw, 0);
                            if bit(insn, 41) { hi } else { lo }
                        } else {
                            self.fsrc_b(op, insn)?
                        };
                        self.m.capability(10);
                        self.m.op(OP_F_CONVERT, d, &[a])
                    };
                    let a = self.dabs_neg(a, bit(insn, 49), bit(insn, 45));
                    let mut v = match bits(insn, 39, 4) & 0xb {
                        0 | 3 => a,
                        8 => self.m.ext(d, GLSL_ROUND_EVEN, &[a]),
                        9 => self.m.ext(d, GLSL_FLOOR, &[a]),
                        10 => self.m.ext(d, GLSL_CEIL, &[a]),
                        11 => self.m.ext(d, GLSL_TRUNC, &[a]),
                        r => return Err(self.err(format!("F2F rounding {r}"))),
                    };
                    if dst_fmt == 3 {
                        if bit(insn, 50) {
                            let (z, o) = (self.cf(0.0), self.cf(1.0));
                            let (z, o) = (self.m.op(OP_F_CONVERT, d, &[z]), self.m.op(OP_F_CONVERT, d, &[o]));
                            v = self.m.ext(d, GLSL_N_CLAMP, &[v, z, o]);
                        }
                        self.set_d(dest, v);
                    } else {
                        let mut s = self.m.op(OP_F_CONVERT, f, &[v]);
                        if bit(insn, 50) {
                            s = self.saturate(s);
                        }
                        if dst_fmt == 1 {
                            let zero = self.cf(0.0);
                            self.half_store(dest, s, zero, 0);
                        } else {
                            self.set_f(dest, s);
                        }
                    }
                } else {
                    let a = if src_fmt == 1 {
                        // A half in the low or (bit 41) high 16 bits.
                        let raw = self.src_b(op, insn, true)?;
                        let (lo, hi) = self.half_pair(raw, 0);
                        if bit(insn, 41) { hi } else { lo }
                    } else {
                        self.fsrc_b(op, insn)?
                    };
                    let a = self.abs_neg(a, bit(insn, 49), bit(insn, 45));
                    let mut v = match bits(insn, 39, 4) & 0xb {
                        0 | 3 => a,
                        8 => self.m.ext(f, GLSL_ROUND_EVEN, &[a]),
                        9 => self.m.ext(f, GLSL_FLOOR, &[a]),
                        10 => self.m.ext(f, GLSL_CEIL, &[a]),
                        11 => self.m.ext(f, GLSL_TRUNC, &[a]),
                        r => return Err(self.err(format!("F2F rounding {r}"))),
                    };
                    if bit(insn, 50) {
                        v = self.saturate(v);
                    }
                    if dst_fmt == 1 {
                        let zero = self.cf(0.0);
                        self.half_store(dest, v, zero, 0);
                    } else {
                        self.set_f(dest, v);
                    }
                }
            }
            Op::DADD_reg | Op::DADD_cbuf | Op::DADD_imm => {
                self.no_cc(insn, 47)?;
                let a = self.dreg(bits(insn, 8, 8));
                let a = self.dabs_neg(a, bit(insn, 46), bit(insn, 48));
                let bv = self.dsrc_b(op, insn)?;
                let bv = self.dabs_neg(bv, bit(insn, 49), bit(insn, 45));
                let d = self.m.f64();
                let v = self.m.op(OP_F_ADD, d, &[a, bv]);
                self.set_d(dest, v);
            }
            Op::DMUL_reg | Op::DMUL_cbuf | Op::DMUL_imm => {
                self.no_cc(insn, 47)?;
                let a = self.dreg(bits(insn, 8, 8));
                let bv = self.dsrc_b(op, insn)?;
                let d = self.m.f64();
                let v = self.m.op(OP_F_MUL, d, &[a, bv]);
                let v = self.dabs_neg(v, false, bit(insn, 48));
                self.set_d(dest, v);
            }
            Op::DFMA_reg | Op::DFMA_cr | Op::DFMA_rc | Op::DFMA_imm => {
                let a = self.dreg(bits(insn, 8, 8));
                let (bv, cv) = match op {
                    Op::DFMA_reg => (self.dreg(bits(insn, 20, 8)), self.dreg(bits(insn, 39, 8))),
                    Op::DFMA_imm => (self.dsrc_b(Op::DMUL_imm, insn)?, self.dreg(bits(insn, 39, 8))),
                    Op::DFMA_cr => (self.dsrc_b(Op::DMUL_cbuf, insn)?, self.dreg(bits(insn, 39, 8))),
                    _ => (self.dreg(bits(insn, 39, 8)), self.dsrc_b(Op::DMUL_cbuf, insn)?),
                };
                let bv = self.dabs_neg(bv, false, bit(insn, 48));
                let cv = self.dabs_neg(cv, false, bit(insn, 49));
                let d = self.m.f64();
                let v = self.m.ext(d, GLSL_FMA, &[a, bv, cv]);
                self.set_d(dest, v);
            }
            Op::LOP_reg | Op::LOP_cbuf | Op::LOP_imm | Op::LOP32I => {
                let (inv_a, inv_b, lop) = if op == Op::LOP32I {
                    self.no_cc(insn, 52)?;
                    if bit(insn, 57) {
                        return Err(self.err("LOP32I.X"));
                    }
                    (bit(insn, 55), bit(insn, 56), bits(insn, 53, 2))
                } else {
                    self.no_cc(insn, 47)?;
                    if bit(insn, 43) {
                        return Err(self.err("LOP.X"));
                    }
                    (bit(insn, 39), bit(insn, 40), bits(insn, 41, 2))
                };
                let mut a = self.reg8(insn);
                let mut bv = self.src_b(op, insn, false)?;
                if inv_a {
                    a = self.m.op(OP_NOT, u, &[a]);
                }
                if inv_b {
                    bv = self.m.op(OP_NOT, u, &[bv]);
                }
                let v = match lop {
                    0 => self.m.op(OP_BITWISE_AND, u, &[a, bv]),
                    1 => self.m.op(OP_BITWISE_OR, u, &[a, bv]),
                    2 => self.m.op(OP_BITWISE_XOR, u, &[a, bv]),
                    _ => bv,
                };
                if op != Op::LOP32I {
                    let pd = bits(insn, 48, 3);
                    let zero = self.cu(0);
                    let pv = match bits(insn, 44, 2) {
                        0 => self.m.const_bool(false),
                        1 => self.m.const_bool(true),
                        2 => self.m.op(OP_I_EQUAL, b, &[v, zero]),
                        _ => self.m.op(OP_I_NOT_EQUAL, b, &[v, zero]),
                    };
                    self.set_pred(pd, pv);
                }
                self.set_x(dest, v);
            }
            Op::LOP3_reg | Op::LOP3_cbuf | Op::LOP3_imm => {
                if bit(insn, 47) {
                    return Err(self.err("LOP3.CC"));
                }
                let reg = op == Op::LOP3_reg;
                if reg && bit(insn, 38) {
                    return Err(self.err("LOP3.X"));
                }
                let lut = if reg { bits(insn, 28, 8) } else { bits(insn, 48, 8) };
                let a = self.reg8(insn);
                let bv = self.src_b(op, insn, false)?;
                let c = self.reg39(insn);
                // The truth table: bit (a << 2 | b << 1 | c) of `lut` is the result bit for those inputs.
                let ones = self.cu(u32::MAX);
                let inv = [self.m.op(OP_NOT, u, &[a]), self.m.op(OP_NOT, u, &[bv]), self.m.op(OP_NOT, u, &[c])];
                let pos = [a, bv, c];
                let mut v = None;
                for k in 0..8u32 {
                    if lut >> k & 1 == 0 {
                        continue;
                    }
                    let pick = |n: usize| if k >> (2 - n) & 1 != 0 { pos[n] } else { inv[n] };
                    let ab = self.m.op(OP_BITWISE_AND, u, &[pick(0), pick(1)]);
                    let term = self.m.op(OP_BITWISE_AND, u, &[ab, pick(2)]);
                    v = Some(match v {
                        None => term,
                        Some(o) => self.m.op(OP_BITWISE_OR, u, &[o, term]),
                    });
                }
                let v = match (lut, v) {
                    (0xff, _) => ones,
                    (_, Some(v)) => v,
                    (_, None) => self.cu(0),
                };
                if reg {
                    let zero = self.cu(0);
                    let pv = match bits(insn, 36, 2) {
                        0 => self.m.const_bool(false),
                        1 => self.m.const_bool(true),
                        2 => self.m.op(OP_I_EQUAL, b, &[v, zero]),
                        _ => self.m.op(OP_I_NOT_EQUAL, b, &[v, zero]),
                    };
                    self.set_pred(bits(insn, 48, 3), pv);
                }
                self.set_x(dest, v);
            }
            Op::SHL_reg | Op::SHL_cbuf | Op::SHL_imm => {
                self.no_cc(insn, 47)?;
                if bit(insn, 43) {
                    return Err(self.err("SHL.X"));
                }
                let a = self.reg8(insn);
                let s = self.src_b(op, insn, false)?;
                let v = if bit(insn, 39) {
                    let m = self.cu(31);
                    let s = self.m.op(OP_BITWISE_AND, u, &[s, m]);
                    self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[a, s])
                } else {
                    let (w, zero) = (self.cu(32), self.cu(0));
                    let safe = self.m.op(OP_U_LESS_THAN, b, &[s, w]);
                    let r = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[a, s]);
                    self.m.op(OP_SELECT, u, &[safe, r, zero])
                };
                self.set_x(dest, v);
            }
            Op::XMAD_reg | Op::XMAD_imm | Op::XMAD_rc | Op::XMAD_cr => {
                // 16x16 multiply-add: (half of A) * (half of B) + C.
                let (sel_n, half_b, psl, mrg, x) = match op {
                    Op::XMAD_reg => (3, bit(insn, 35), bit(insn, 36), bit(insn, 37), bit(insn, 38)),
                    Op::XMAD_imm => (3, false, bit(insn, 36), bit(insn, 37), bit(insn, 38)),
                    Op::XMAD_rc => (2, bit(insn, 52), false, false, bit(insn, 54)),
                    _ => (2, bit(insn, 52), bit(insn, 55), bit(insn, 56), bit(insn, 54)),
                };
                let sel = bits(insn, 50, sel_n);
                if x || bit(insn, 47) || sel == 3 || sel > 4 {
                    return Err(self.err("XMAD with .X, .CC or .CSFU"));
                }
                let (bv, cv) = match op {
                    Op::XMAD_reg => (self.reg20(insn), self.reg39(insn)),
                    Op::XMAD_imm => (self.cu(bits(insn, 20, 16)), self.reg39(insn)),
                    Op::XMAD_rc => (self.reg39(insn), self.cbuf(insn)?),
                    _ => (self.cbuf(insn)?, self.reg39(insn)),
                };
                let a = self.reg8(insn);
                let (z, sixteen) = (self.cu(0), self.cu(16));
                let half_a = if bit(insn, 53) { sixteen } else { z };
                let half_b = if half_b { sixteen } else { z };
                let ea = if bit(insn, 48) { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                let eb = if bit(insn, 49) { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                let oa = self.m.op(ea, u, &[a, half_a, sixteen]);
                let ob = self.m.op(eb, u, &[bv, half_b, sixteen]);
                let mut product = self.m.op(OP_I_MUL, u, &[oa, ob]);
                if psl {
                    product = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[product, sixteen]);
                }
                let opc = match sel {
                    0 => cv,
                    1 => self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[cv, z, sixteen]),
                    2 => self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[cv, sixteen, sixteen]),
                    _ => {
                        let hi = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[bv, sixteen]);
                        self.m.op(OP_I_ADD, u, &[hi, cv])
                    }
                };
                let mut v = self.m.op(OP_I_ADD, u, &[product, opc]);
                if mrg {
                    // .MRG puts B[15:0] into the result's [31:16].
                    let lo = self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[bv, z, sixteen]);
                    v = self.m.op(OP_BIT_FIELD_INSERT, u, &[v, lo, sixteen, sixteen]);
                }
                self.set_x(dest, v);
            }
            Op::VOTE => {
                // The active lanes of the subgroup (a warp on the hardware this targets).
                self.m.capability(62); // GroupNonUniformVote
                self.m.capability(64); // GroupNonUniformBallot
                let scope = self.cu(3);
                let p = self.pred(bits(insn, 39, 3), bit(insn, 42));
                let result = match bits(insn, 48, 2) {
                    0 => self.m.op(OP_GROUP_NON_UNIFORM_ALL, b, &[scope, p]),
                    1 => self.m.op(OP_GROUP_NON_UNIFORM_ANY, b, &[scope, p]),
                    2 => self.m.op(OP_GROUP_NON_UNIFORM_ALL_EQUAL, b, &[scope, p]),
                    n => return Err(self.err(format!("VOTE operation {n}"))),
                };
                self.set_pred(bits(insn, 45, 3), result);
                let v4u = self.m.vec(u, 4);
                let ballot = self.m.op(OP_GROUP_NON_UNIFORM_BALLOT, v4u, &[scope, p]);
                let word = self.m.op(OP_COMPOSITE_EXTRACT, u, &[ballot, 0]);
                self.set_x(dest, word);
            }
            Op::SHFL => {
                // Only the quad forms fragment programs use for derivatives: the mask is the quad
                // mask and the lane is an immediate.
                // The lane may be RZ for lane 0.
                let (lane, mask) = (bits(insn, 20, 5), bits(insn, 34, 13));
                let lane_known = bit(insn, 28) || bits(insn, 20, 8) == RZ;
                let lane = if bit(insn, 28) { lane } else { 0 };
                if self.stage != Stage::Fragment || !lane_known || !bit(insn, 29) || mask != (28 << 8 | 3) {
                    return self.shfl(insn);
                }
                let src = self.reg8(insn);
                self.m.capability(68); // GroupNonUniformQuad
                let (scope, dir) = (self.cu(3), self.cu(lane.wrapping_sub(1)));
                let v = match (bits(insn, 30, 2), lane) {
                    (0, 0..=3) => {
                        let l = self.cu(lane);
                        self.m.op(OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, u, &[scope, src, l])
                    }
                    (3, 1..=3) => self.m.op(OP_GROUP_NON_UNIFORM_QUAD_SWAP, u, &[scope, src, dir]),
                    _ => return Err(self.err("SHFL quad mode")),
                };
                let t = self.m.const_bool(true);
                self.set_pred(bits(insn, 48, 3), t);
                self.set_x(dest, v);
            }
            Op::FSWZADD => {
                // Per-lane signs from the swizzle byte: a * mod_a + b * mod_b.
                if bit(insn, 47) || bit(insn, 44) {
                    return Err(self.err("FSWZADD with .CC or .FTZ"));
                }
                if self.stage != Stage::Fragment {
                    return Err(self.err("FSWZADD outside a fragment program"));
                }
                self.m.capability(61); // GroupNonUniform
                let lane = {
                    let var = self.builtin_flat_u32(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
                    self.m.op(OP_LOAD, u, &[var])
                };
                let (a, bf) = (self.reg8(insn), self.reg20(insn));
                let (a, bf) = (self.as_f(a), self.as_f(bf));
                let (three, one_u) = (self.cu(3), self.cu(1));
                let sw = self.cu(bits(insn, 28, 8));
                let l = self.m.op(OP_BITWISE_AND, u, &[lane, three]);
                let sh = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[l, one_u]);
                let m = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[sw, sh]);
                let m = self.m.op(OP_BITWISE_AND, u, &[m, three]);
                let (n1, p1, z0) = (self.cf(-1.0), self.cf(1.0), self.cf(0.0));
                let (c0, c1, c2) = (self.cu(0), self.cu(1), self.cu(2));
                let is0 = self.m.op(OP_I_EQUAL, b, &[m, c0]);
                let is1 = self.m.op(OP_I_EQUAL, b, &[m, c1]);
                let is2 = self.m.op(OP_I_EQUAL, b, &[m, c2]);
                // a: -1, 1, -1, 0; b: -1, -1, 1, -1.
                let ta = self.m.op(OP_SELECT, self.f, &[is2, n1, z0]);
                let ta = self.m.op(OP_SELECT, self.f, &[is1, p1, ta]);
                let ma = self.m.op(OP_SELECT, self.f, &[is0, n1, ta]);
                let tb = self.m.op(OP_SELECT, self.f, &[is2, p1, n1]);
                let mb = tb;
                let pa = self.m.op(OP_F_MUL, self.f, &[a, ma]);
                let pb = self.m.op(OP_F_MUL, self.f, &[bf, mb]);
                let v = self.m.op(OP_F_ADD, self.f, &[pa, pb]);
                let v = self.as_u(v);
                self.set_x(dest, v);
            }
            Op::HADD2_reg
            | Op::HADD2_cbuf
            | Op::HADD2_imm
            | Op::HMUL2_reg
            | Op::HMUL2_cbuf
            | Op::HMUL2_imm
            | Op::HFMA2_reg
            | Op::HFMA2_rc
            | Op::HFMA2_cr
            | Op::HFMA2_imm => self.half_arith(op, insn)?,
            Op::PSETP => {
                let a = self.pred(bits(insn, 12, 3), bit(insn, 15));
                let bp = self.pred(bits(insn, 29, 3), bit(insn, 32));
                let c = self.pred(bits(insn, 39, 3), bit(insn, 42));
                let na = self.m.op(OP_LOGICAL_NOT, self.b, &[a]);
                let (bop1, bop2) = (bits(insn, 24, 2), bits(insn, 45, 2));
                let lhs_a = self.combine(a, bp, bop1)?;
                let lhs_b = self.combine(na, bp, bop1)?;
                let ra = self.combine(lhs_a, c, bop2)?;
                let rb = self.combine(lhs_b, c, bop2)?;
                self.set_pred(bits(insn, 3, 3), ra);
                self.set_pred(bits(insn, 0, 3), rb);
            }
            Op::CSETP => {
                let cmp = self.cc_test(bits(insn, 8, 5))?;
                self.set_predicates(insn, cmp)?;
            }
            Op::SEL_reg | Op::SEL_cbuf | Op::SEL_imm => {
                let p = self.pred(bits(insn, 39, 3), bit(insn, 42));
                let a = self.reg8(insn);
                let bv = self.src_b(op, insn, false)?;
                let v = self.m.op(OP_SELECT, u, &[p, a, bv]);
                self.set_x(dest, v);
            }
            Op::R2P_reg | Op::R2P_cbuf | Op::R2P_imm => {
                if bit(insn, 40) {
                    return Err(self.err("R2P into the condition codes".to_string()));
                }
                let mask = self.src_b(op, insn, false)?;
                let src = self.reg8(insn);
                let base = bits(insn, 41, 2) * 8;
                let zero = self.cu(0);
                for i in 0..7u32 {
                    let (sh, mi) = (self.cu(base + i), self.cu(i));
                    let one = self.cu(1);
                    let sb = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[src, sh]);
                    let sb = self.m.op(OP_BITWISE_AND, u, &[sb, one]);
                    let sv = self.m.op(OP_I_NOT_EQUAL, self.b, &[sb, zero]);
                    let mb = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[mask, mi]);
                    let mb = self.m.op(OP_BITWISE_AND, u, &[mb, one]);
                    let mv = self.m.op(OP_I_NOT_EQUAL, self.b, &[mb, zero]);
                    let old = self.pred(i, false);
                    let new = self.m.op(OP_SELECT, self.b, &[mv, sv, old]);
                    self.set_pred(i, new);
                }
            }
            Op::S2R => {
                // SR_Y_DIRECTION is +1.0 here: the renderer already presents the viewport upright.
                let v = match bits(insn, 20, 8) {
                    0 => {
                        self.m.capability(61); // GroupNonUniform
                        let var = self.builtin_flat_u32(BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
                        self.m.op(OP_LOAD, self.u, &[var])
                    }
                    // SR_TID.X/Y/Z and SR_CTAID.X/Y/Z, and TID packed as x | y << 16 | z << 26.
                    n @ (33..=35 | 37..=39) if self.stage == Stage::Compute => {
                        let (which, c) =
                            if n < 36 { (BUILTIN_LOCAL_INVOCATION_ID, n - 33) } else { (BUILTIN_WORKGROUP_ID, n - 37) };
                        self.compute_builtin(which, c)
                    }
                    32 if self.stage == Stage::Compute => {
                        let (x, y, z) = (
                            self.compute_builtin(BUILTIN_LOCAL_INVOCATION_ID, 0),
                            self.compute_builtin(BUILTIN_LOCAL_INVOCATION_ID, 1),
                            self.compute_builtin(BUILTIN_LOCAL_INVOCATION_ID, 2),
                        );
                        let (s16, s26) = (self.cu(16), self.cu(26));
                        let y = self.m.op(OP_SHIFT_LEFT_LOGICAL, self.u, &[y, s16]);
                        let z = self.m.op(OP_SHIFT_LEFT_LOGICAL, self.u, &[z, s26]);
                        let xy = self.m.op(OP_BITWISE_OR, self.u, &[x, y]);
                        self.m.op(OP_BITWISE_OR, self.u, &[xy, z])
                    }
                    18 => self.cu(1.0f32.to_bits()),
                    // SR_THREAD_KILL: no helper invocations are modelled.
                    19 => self.cu(0),
                    n => return Err(self.err(format!("S2R of special register {n}"))),
                };
                self.set_x(dest, v);
            }
            Op::ISCADD_reg | Op::ISCADD_cbuf | Op::ISCADD_imm => {
                let cc = bit(insn, 47);
                let (neg_b, neg_a) = (bit(insn, 48), bit(insn, 49));
                let mut a = self.reg8(insn);
                let mut bv = self.src_b(op, insn, false)?;
                if neg_a && neg_b {
                    let one = self.cu(1);
                    bv = self.m.op(OP_I_ADD, u, &[bv, one]);
                } else {
                    if neg_a {
                        a = self.m.op(OP_S_NEGATE, u, &[a]);
                    }
                    if neg_b {
                        bv = self.m.op(OP_S_NEGATE, u, &[bv]);
                    }
                }
                let s = self.cu(bits(insn, 39, 5));
                let sa = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[a, s]);
                let v = self.m.op(OP_I_ADD, u, &[sa, bv]);
                if cc {
                    self.add_cc(sa, bv, v);
                }
                self.set_x(dest, v);
            }
            Op::IADD3_reg | Op::IADD3_cbuf | Op::IADD3_imm => {
                if bit(insn, 47) || bit(insn, 48) {
                    return Err(self.err("IADD3 with .CC or .X"));
                }
                if op == Op::IADD3_reg && (bits(insn, 31, 6) != 0 || bits(insn, 37, 2) != 0) {
                    return Err(self.err("IADD3 with half selects or .RS/.LS"));
                }
                let neg = [bit(insn, 51), bit(insn, 50), bit(insn, 49)];
                let mut t = [self.reg8(insn), self.src_b(op, insn, false)?, self.reg39(insn)];
                for (v, n) in t.iter_mut().zip(neg) {
                    if n {
                        *v = self.m.op(OP_S_NEGATE, u, &[*v]);
                    }
                }
                let s = self.m.op(OP_I_ADD, u, &[t[0], t[1]]);
                let v = self.m.op(OP_I_ADD, u, &[s, t[2]]);
                self.set_x(dest, v);
            }
            Op::IADD_reg | Op::IADD_cbuf | Op::IADD_imm | Op::IADD32I => {
                let (po, neg_a, neg_b, cc, x, sat) = if op == Op::IADD32I {
                    let po = bits(insn, 55, 2) == 3;
                    (po, !po && bit(insn, 56), false, bit(insn, 52), bit(insn, 53), bit(insn, 54))
                } else {
                    let po = bits(insn, 48, 2) == 3;
                    (po, !po && bit(insn, 49), !po && bit(insn, 48), bit(insn, 47), bit(insn, 43), bit(insn, 50))
                };
                if sat || (x && po) || (cc && (x || po)) {
                    return Err(self.err("IADD with .SAT, .X and .PO, or .CC with .X or .PO"));
                }
                let mut a = self.reg8(insn);
                let mut bv = self.src_b(op, insn, false)?;
                if neg_a {
                    a = self.m.op(OP_S_NEGATE, u, &[a]);
                }
                if neg_b {
                    bv = self.m.op(OP_S_NEGATE, u, &[bv]);
                }
                let mut v = self.m.op(OP_I_ADD, u, &[a, bv]);
                if cc {
                    self.add_cc(a, bv, v);
                }
                if x {
                    let c = self.carry();
                    let (one, zero) = (self.cu(1), self.cu(0));
                    let c = self.m.op(OP_SELECT, u, &[c, one, zero]);
                    v = self.m.op(OP_I_ADD, u, &[v, c]);
                }
                if po {
                    let one = self.cu(1);
                    v = self.m.op(OP_I_ADD, u, &[v, one]);
                }
                self.set_x(dest, v);
            }
            Op::I2I_reg | Op::I2I_cbuf | Op::I2I_imm => {
                let (dst, src) = (bits(insn, 8, 2), bits(insn, 10, 2));
                let (dst_signed, src_signed) = (bit(insn, 12), bit(insn, 13));
                let selector = bits(insn, 41, 3);
                if dst == 3 || src == 3 || (src == 1 && selector % 2 == 1) || (src == 2 && selector != 0) {
                    return Err(self.err(format!("I2I from format {src} (selector {selector}) to {dst}")));
                }
                let width = [8, 16, 32][src as usize];
                let v = self.src_b(op, insn, false)?;
                let (off, n) = (self.cu(selector * 8), self.cu(width));
                let e = if src_signed { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                let mut v = self.m.op(e, u, &[v, off, n]);
                if bit(insn, 49) {
                    v = self.m.ext(u, GLSL_S_ABS, &[v]);
                }
                if bit(insn, 45) {
                    v = self.m.op(OP_S_NEGATE, u, &[v]);
                }
                let v = if bit(insn, 50) {
                    let (min, max): (u32, u32) = match (dst, dst_signed) {
                        (0, true) => (0xffff_ff80, 0x7f),
                        (0, false) => (0, 0xff),
                        (1, true) => (0xffff_8000, 0x7fff),
                        (1, false) => (0, 0xffff),
                        (_, true) => (0x8000_0000, 0x7fff_ffff),
                        (_, false) => (0, u32::MAX),
                    };
                    let both = dst_signed && src_signed;
                    let (min, max, zero) = (self.cu(if both { min } else { 0 }), self.cu(max), self.cu(0));
                    let v = if !dst_signed && src_signed { self.m.ext(u, GLSL_S_MAX, &[zero, v]) } else { v };
                    let clamp = if both { GLSL_S_CLAMP } else { GLSL_U_CLAMP };
                    self.m.ext(u, clamp, &[v, min, max])
                } else {
                    let (zero, n) = (self.cu(0), self.cu([8, 16, 32][dst as usize]));
                    self.m.op(OP_BIT_FIELD_U_EXTRACT, u, &[v, zero, n])
                };
                self.set_x(dest, v);
                if bit(insn, 47) {
                    self.set_cc_zs(v);
                }
            }
            Op::I2F_reg | Op::I2F_cbuf | Op::I2F_imm => {
                self.no_cc(insn, 47)?;
                let (fmt, int, signed, selector) =
                    (bits(insn, 8, 2), bits(insn, 10, 2), bit(insn, 13), bits(insn, 41, 2));
                if fmt != 2 || int == 3 || (int == 1 && selector % 2 == 1) || (int == 2 && selector != 0) {
                    return Err(
                        self.err(format!("I2F from integer format {int} (selector {selector}) to float format {fmt}"))
                    );
                }
                let (abs, neg) = (bit(insn, 49), bit(insn, 45));
                let width = [8, 16, 32][int as usize];
                let mut v = self.src_b(op, insn, false)?;
                if width < 32 {
                    let (off, n) = (self.cu(selector * 8), self.cu(width));
                    let e = if signed { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                    v = self.m.op(e, u, &[v, off, n]);
                }
                if abs && signed {
                    // The most negative value stays as it is.
                    let least = self.cu((-(1i64 << (width - 1))) as u32);
                    let is_least = self.m.op(OP_I_EQUAL, b, &[v, least]);
                    let a = self.m.ext(u, GLSL_S_ABS, &[v]);
                    v = self.m.op(OP_SELECT, u, &[is_least, v, a]);
                }
                let conv = if signed { OP_CONVERT_S_TO_F } else { OP_CONVERT_U_TO_F };
                let mut fv = self.m.op(conv, f, &[v]);
                if neg {
                    let n = self.m.op(OP_F_NEGATE, f, &[fv]);
                    fv = if abs || !signed {
                        n
                    } else {
                        let least = self.cu((-(1i64 << (width - 1))) as u32);
                        let is_least = self.m.op(OP_I_EQUAL, b, &[v, least]);
                        self.m.op(OP_SELECT, f, &[is_least, fv, n])
                    };
                }
                self.set_f(dest, fv);
            }
            Op::SHR_reg | Op::SHR_cbuf | Op::SHR_imm => {
                self.no_cc(insn, 47)?;
                if bit(insn, 43) {
                    return Err(self.err("SHR.X"));
                }
                let mut a = self.reg8(insn);
                if bit(insn, 40) {
                    a = self.m.op(OP_BIT_REVERSE, u, &[a]);
                }
                let s = self.src_b(op, insn, false)?;
                let wrapped = bit(insn, 39);
                let safe = if wrapped {
                    let m = self.cu(31);
                    self.m.op(OP_BITWISE_AND, u, &[s, m])
                } else {
                    s
                };
                let signed = bit(insn, 48);
                let sh = if signed { OP_SHIFT_RIGHT_ARITHMETIC } else { OP_SHIFT_RIGHT_LOGICAL };
                let mut v = self.m.op(sh, u, &[a, safe]);
                if !wrapped {
                    // Shifts of 32 or more: all sign bits (arithmetic) or 0.
                    let (zero, w) = (self.cu(0), self.cu(32));
                    let top = self.cu(31);
                    let fill = if signed { self.m.op(OP_SHIFT_RIGHT_ARITHMETIC, u, &[a, top]) } else { zero };
                    let ok = self.m.op(OP_U_LESS_THAN, b, &[s, w]);
                    v = self.m.op(OP_SELECT, u, &[ok, v, fill]);
                }
                self.set_x(dest, v);
            }
            Op::ISET_reg | Op::ISET_cbuf | Op::ISET_imm => {
                if bit(insn, 43) {
                    return Err(self.err("ISET.X"));
                }
                let a = self.reg8(insn);
                let bv = self.src_b(op, insn, false)?;
                let cmp = self.icompare(a, bv, bits(insn, 49, 3), bit(insn, 48));
                let p = self.pred(bits(insn, 39, 3), bit(insn, 42));
                let r = self.combine(cmp, p, bits(insn, 45, 2))?;
                let bf = bit(insn, 44);
                let (pass, zero) = (self.cu(if bf { 0x3f80_0000 } else { u32::MAX }), self.cu(0));
                let v = self.m.op(OP_SELECT, u, &[r, pass, zero]);
                self.set_x(dest, v);
                if bit(insn, 47) {
                    let z = self.m.op(OP_I_EQUAL, b, &[v, zero]);
                    let fl = self.m.const_bool(false);
                    let sgn = if bf { fl } else { self.m.op(OP_LOGICAL_NOT, b, &[z]) };
                    self.set_cc([z, sgn, fl, fl]);
                }
            }
            Op::BFE_reg | Op::BFE_cbuf | Op::BFE_imm => {
                self.no_cc(insn, 47)?;
                let src = self.src_b(op, insn, false)?;
                let (off, cnt) = self.field(src);
                let mut base = self.reg8(insn);
                if bit(insn, 40) {
                    base = self.m.op(OP_BIT_REVERSE, u, &[base]);
                }
                let e = if bit(insn, 48) { OP_BIT_FIELD_S_EXTRACT } else { OP_BIT_FIELD_U_EXTRACT };
                let v = self.m.op(e, u, &[base, off, cnt]);
                self.set_x(dest, v);
            }
            Op::BFI_reg | Op::BFI_rc | Op::BFI_cr | Op::BFI_imm => {
                self.no_cc(insn, 47)?;
                let (src, base) = match op {
                    Op::BFI_reg => (self.reg20(insn), self.reg39(insn)),
                    Op::BFI_rc => (self.reg39(insn), self.cbuf(insn)?),
                    Op::BFI_cr => (self.cbuf(insn)?, self.reg39(insn)),
                    _ => (self.imm20(insn), self.reg39(insn)),
                };
                let (off, cnt) = self.field(src);
                let insert = self.reg8(insn);
                let v = self.m.op(OP_BIT_FIELD_INSERT, u, &[base, insert, off, cnt]);
                self.set_x(dest, v);
            }
            Op::SHF_l_reg | Op::SHF_l_imm | Op::SHF_r_reg | Op::SHF_r_imm => {
                // A funnel shift: the 64-bit value (high word R39, low word R8) shifted, and the
                // high (left) or low (right) word of the result.
                let (cc, x_mode, max) = (bit(insn, 47), bits(insn, 48, 2), bits(insn, 37, 2));
                if cc || x_mode != 0 || max == 1 {
                    return Err(self.err("SHF with .CC, .X or an undefined maximum shift"));
                }
                let right = matches!(op, Op::SHF_r_reg | Op::SHF_r_imm);
                let shift = match op {
                    Op::SHF_l_reg | Op::SHF_r_reg => self.reg20(insn),
                    _ => self.imm20(insn),
                };
                let (lo, hi) = (self.reg8(insn), self.reg39(insn));
                let top = self.cu(if max == 0 { 32 } else { 63 });
                let s = if bit(insn, 50) {
                    let m = self.cu(if max == 0 { 31 } else { 62 });
                    self.m.op(OP_BITWISE_AND, u, &[shift, m])
                } else {
                    self.m.ext(u, GLSL_U_MIN, &[shift, top])
                };
                let (c31, c32, zero) = (self.cu(31), self.cu(32), self.cu(0));
                let s31 = self.m.op(OP_BITWISE_AND, u, &[s, c31]);
                let inv = self.m.op(OP_I_SUB, u, &[c32, s31]);
                let inv = self.m.op(OP_BITWISE_AND, u, &[inv, c31]);
                let none = self.m.op(OP_I_EQUAL, self.b, &[s31, zero]);
                let wide = self.m.op(OP_U_LESS_THAN, self.b, &[s, c32]);
                let wide = self.m.op(OP_LOGICAL_NOT, self.b, &[wide]);
                let v = if right {
                    let a = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[lo, s31]);
                    let c = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[hi, inv]);
                    let c = self.m.op(OP_SELECT, u, &[none, zero, c]);
                    let narrow = self.m.op(OP_BITWISE_OR, u, &[a, c]);
                    let sh = if max == 3 { OP_SHIFT_RIGHT_ARITHMETIC } else { OP_SHIFT_RIGHT_LOGICAL };
                    let big = self.m.op(sh, u, &[hi, s31]);
                    self.m.op(OP_SELECT, u, &[wide, big, narrow])
                } else {
                    let a = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[hi, s31]);
                    let c = self.m.op(OP_SHIFT_RIGHT_LOGICAL, u, &[lo, inv]);
                    let c = self.m.op(OP_SELECT, u, &[none, zero, c]);
                    let narrow = self.m.op(OP_BITWISE_OR, u, &[a, c]);
                    let big = self.m.op(OP_SHIFT_LEFT_LOGICAL, u, &[lo, s31]);
                    self.m.op(OP_SELECT, u, &[wide, big, narrow])
                };
                self.set_x(dest, v);
            }
            Op::LDC => self.ldc(insn)?,
            // The other stages' storage buffers are bound read-only: their stores are dropped
            // (see debt.md).
            Op::STG => self.stg(insn)?,
            Op::RED => self.atomic(insn, true)?,
            Op::ATOM => self.atomic(insn, false)?,
            Op::LDS => self.shared_access(insn, false)?,
            Op::STS => self.shared_access(insn, true)?,
            Op::BAR => {
                // Only the synchronizing form is used: a barrier over the whole workgroup.
                let (workgroup, sem) = (self.cu(2), self.cu(0x8 | 0x100));
                self.m.emit(OP_CONTROL_BARRIER, &[workgroup, workgroup, sem]);
            }
            Op::MEMBAR => {
                let scope = self.cu(if bits(insn, 8, 2) == 0 { 2 } else { 1 });
                let sem = self.cu(0x8 | 0x40 | 0x100);
                self.m.emit(OP_MEMORY_BARRIER, &[scope, sem]);
            }
            Op::LDG => self.ldg(insn)?,
            Op::LDL => self.local_access(insn, false)?,
            Op::STL => self.local_access(insn, true)?,
            Op::ALD => self.ald(insn)?,
            Op::AST => self.ast(insn)?,
            Op::IPA => self.ipa(insn)?,
            Op::TEXS => self.texs(insn)?,
            Op::TLD4S => self.tld4s(insn)?,
            Op::TLDS => self.tlds(insn)?,
            Op::TLD4 => self.tld4(insn, false)?,
            Op::TMML => self.tmml(insn, false)?,
            Op::TMML_b => self.tmml(insn, true)?,
            Op::TLD4_b => self.tld4(insn, true)?,
            Op::TEX => self.tex(insn, false)?,
            Op::TEX_b => self.tex(insn, true)?,
            Op::TXQ => self.txq(insn)?,
            _ => return Err(self.err(format!("{op:?} is not implemented"))),
        }
        Ok(())
    }

    fn finish(mut self) -> Shader {
        let func = self.func;
        let model = match self.stage {
            Stage::Vertex => MODEL_VERTEX,
            Stage::Fragment => MODEL_FRAGMENT,
            Stage::Compute => MODEL_GL_COMPUTE,
        };
        if self.stage == Stage::Compute {
            let [x, y, z] = self.opts.local_size.map(|n| n.max(1));
            self.m.execution_mode_args(func, MODE_LOCAL_SIZE, &[x, y, z]);
            if self.shared.is_none() && self.opts.shared_size != 0 {
                self.shared_mem();
            }
        }
        if self.stage == Stage::Fragment {
            self.m.execution_mode(func, MODE_ORIGIN_UPPER_LEFT);
            if self.builtins.contains_key(&BUILTIN_FRAG_DEPTH) {
                self.m.execution_mode(func, MODE_DEPTH_REPLACING);
            }
        }
        let interface = self.interface.clone();
        self.m.entry_point(model, func, &interface);
        let header = self.m.function_header(func);
        let first = self.m.code[1];
        let mask = |keys: &mut dyn Iterator<Item = u32>| keys.fold(0u32, |m, k| m | 1 << k);
        let outputs = match self.stage {
            Stage::Vertex => mask(&mut self.outputs.keys().copied()),
            Stage::Fragment => mask(&mut self.frag_out.keys().copied()),
            Stage::Compute => 0,
        };
        Shader {
            cbufs: mask(&mut self.cbufs.keys().copied()),
            cbuf_reach: self.cbuf_reach,
            textures: self.textures.iter().map(|t| t.0).collect(),
            storage: if self.storage_vars.is_empty() { vec![] } else { self.storage },
            writes: self.writes,
            depth: self.builtins.contains_key(&BUILTIN_FRAG_DEPTH),
            inputs: mask(&mut self.inputs.keys().copied()),
            outputs,
            spirv: self.m.finish(header, first),
        }
    }
}

/// Whether the low byte of `op`'s encoding names a general register it writes (comparisons write
/// predicates there, stores read a register there).
fn writes_gpr(op: Op) -> bool {
    use Op::*;
    !matches!(
        op,
        FSETP_cbuf
            | FSETP_reg
            | FSETP_imm
            | ISETP_cbuf
            | ISETP_reg
            | ISETP_imm
            | DSETP_cbuf
            | DSETP_reg
            | DSETP_imm
            | HSETP2_cbuf
            | HSETP2_reg
            | HSETP2_imm
            | PSETP
            | CSETP
            | VSETP
            | R2P_cbuf
            | R2P_reg
            | R2P_imm
            | ST
            | STG
            | STL
            | STP
            | STS
            | RED
            | SUST
            | AST
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    use shaders::spv_hash;

    const EXIT: u64 = 0xe300_0000_0007_000f;
    const SELF_BRANCH: u64 = 0xe240_0fff_ff87_000f;

    fn mov32i(dest: u32, imm: u32) -> u64 {
        1 << 56 | (imm as u64) << 20 | 7 << 16 | 0xf << 12 | dest as u64
    }

    /// A pixel program with the given render target mask (four bits per target).
    fn fragment_program(targets: u32, code: &[u64]) -> Vec<u8> {
        let mut sph = [0u32; 20];
        sph[0] = 2 | 3 << 5; // pixel, version 3
        sph[18] = targets;
        let mut p: Vec<u8> = sph.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut words = Vec::new();
        for &insn in code {
            if words.len() % 4 == 0 {
                words.push(0); // scheduling
            }
            words.push(insn);
        }
        p.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        p
    }

    /// A pixel program writing all of render target 0 from R0-R3.
    fn program(code: &[u64]) -> Vec<u8> {
        fragment_program(0xf, code)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum OutputScalar {
        Float,
        Sint,
        Uint,
    }

    /// The declared fragment outputs and the definitions they are built from.
    struct SpirvOutputs {
        outputs: BTreeMap<u32, (u32, OutputScalar)>,
        scalars: HashMap<u32, OutputScalar>,
        defs: HashMap<u32, (u16, u32)>,
        constants: HashMap<u32, (OutputScalar, u32)>,
        bitcasts: HashMap<u32, u32>,
        composites: Vec<(u32, Vec<u32>)>,
        opcodes: Vec<u16>,
    }

    impl SpirvOutputs {
        fn parse(spirvv: &[u32]) -> Self {
            let mut scalars = HashMap::new();
            let mut vectors = HashMap::new();
            let mut pointers = HashMap::new();
            let mut defs = HashMap::new();
            let mut constants = HashMap::new();
            let mut bitcasts = HashMap::new();
            let mut composites = Vec::new();
            let mut opcodes = Vec::new();
            let mut output_vars = Vec::new();
            let mut locations = HashMap::new();
            let mut i = 5;
            while i < spirvv.len() {
                let len = (spirvv[i] >> 16) as usize;
                let op = (spirvv[i] & 0xffff) as u16;
                let ops = &spirvv[i + 1..i + len];
                opcodes.push(op);
                match op {
                    OP_TYPE_INT if ops[1] == 32 => {
                        let kind = if ops[2] == 0 { OutputScalar::Uint } else { OutputScalar::Sint };
                        scalars.insert(ops[0], kind);
                    }
                    OP_TYPE_FLOAT if ops[1] == 32 => {
                        scalars.insert(ops[0], OutputScalar::Float);
                    }
                    OP_TYPE_VECTOR if ops[2] == 4 => {
                        if let Some(&kind) = scalars.get(&ops[1]) {
                            vectors.insert(ops[0], kind);
                        }
                    }
                    OP_TYPE_POINTER => {
                        pointers.insert(ops[0], ops[2]);
                    }
                    OP_VARIABLE => {
                        defs.insert(ops[1], (op, ops[0]));
                        if ops[2] == SC_OUTPUT {
                            output_vars.push((ops[1], ops[0]));
                        }
                    }
                    OP_DECORATE if ops[1] == DEC_LOCATION => {
                        locations.insert(ops[0], ops[2]);
                    }
                    OP_CONSTANT => {
                        defs.insert(ops[1], (op, ops[0]));
                        if let Some(&kind) = scalars.get(&ops[0]) {
                            constants.insert(ops[1], (kind, ops[2]));
                        }
                    }
                    OP_CONSTANT_COMPOSITE | OP_LOAD | OP_BITCAST | OP_COMPOSITE_CONSTRUCT => {
                        defs.insert(ops[1], (op, ops[0]));
                        if op == OP_BITCAST {
                            bitcasts.insert(ops[1], ops[2]);
                        }
                        if op == OP_COMPOSITE_CONSTRUCT {
                            composites.push((ops[0], ops[2..].to_vec()));
                        }
                    }
                    _ => {}
                }
                i += len;
            }
            let outputs = output_vars
                .into_iter()
                .map(|(id, ptr)| {
                    let ty = pointers[&ptr];
                    (locations[&id], (ty, vectors[&ty]))
                })
                .collect::<BTreeMap<_, _>>();
            Self { outputs, scalars, defs, constants, bitcasts, composites, opcodes }
        }

        fn scalar(&self, location: u32) -> OutputScalar {
            self.outputs.get(&location).unwrap_or_else(|| panic!("no output at location {location}")).1
        }

        /// The four components of the output vector at `location`: their defining opcode, the
        /// numeric type of that definition, and its id.
        fn components(&self, location: u32) -> Vec<(u16, OutputScalar, u32)> {
            let (ty, _) = self.outputs[&location];
            let mut found = self.composites.iter().filter(|(t, _)| *t == ty);
            let (_, comps) = found.next().unwrap_or_else(|| panic!("no composite for location {location}"));
            assert!(found.next().is_none(), "more than one composite for location {location}");
            assert_eq!(comps.len(), 4, "output vector at location {location} must have four components");
            comps
                .iter()
                .map(|&id| {
                    let &(op, def_ty) =
                        self.defs.get(&id).unwrap_or_else(|| panic!("component {id} has no definition"));
                    (op, self.scalars[&def_ty], id)
                })
                .collect()
        }

        fn assert_no_numeric_conversion(&self) {
            for op in [OP_CONVERT_F_TO_U, OP_CONVERT_F_TO_S, OP_CONVERT_S_TO_F, OP_CONVERT_U_TO_F] {
                assert!(!self.opcodes.contains(&op), "unexpected numeric conversion opcode {op}");
            }
        }
    }

    fn validate(spirv: &[u32]) {
        let dir = std::env::temp_dir().join(format!("theseus-spv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{:p}.spv", spirv.as_ptr()));
        std::fs::write(&path, spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        let out = std::process::Command::new("spirv-val").args(["--target-env", "vulkan1.1"]).arg(&path).output();
        let _ = std::fs::remove_file(&path);
        match out {
            Ok(o) => assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr)),
            Err(_) => eprintln!("spirv-val not found; module not validated"),
        }
    }

    fn module_processed(spirv: &[u32]) -> Vec<String> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let count = (spirv[i] >> 16) as usize;
            let opcode = spirv[i] as u16;
            if opcode == OP_MODULE_PROCESSED {
                let bytes: Vec<u8> = spirv[i + 1..i + count].iter().flat_map(|word| word.to_le_bytes()).collect();
                let end = bytes.iter().position(|&byte| byte == 0).unwrap();
                out.push(String::from_utf8(bytes[..end].to_vec()).unwrap());
            }
            i += count;
        }
        out
    }

    #[test]
    fn decodes() {
        assert_eq!(decode(EXIT), Some(Op::EXIT));
        assert_eq!(decode(SELF_BRANCH), Some(Op::BRA));
        assert_eq!(decode(mov32i(0, 0)), Some(Op::MOV32I));
        assert_eq!(decode(0x5c68_1180_0047_0604), Some(Op::FMUL_reg));
        assert_eq!(decode(0xe2a0_0000_0e00_0000), Some(Op::PBK));
    }

    #[test]
    fn branch_targets() {
        // The self-branch at 0x38 jumps to itself although the word after it is scheduling.
        assert_eq!(branch_target(0x38, SELF_BRANCH), 0x38);
        assert_eq!(branch_target(0x10, SELF_BRANCH), 0x10);
        // A target on a scheduling word is the next instruction.
        assert_eq!(branch_target(0x470, 0xe290_0000_0880_0000), 0x508);
        assert_eq!(next(0x10), 0x18);
        assert_eq!(next(0x18), 0x28);
    }

    #[test]
    fn fragment_constant() {
        let one = 1.0f32.to_bits();
        let code = [mov32i(0, one), mov32i(1, 0), mov32i(2, 0), mov32i(3, one), EXIT, SELF_BRANCH];
        let s = translate(Stage::Fragment, &program(&code), &Options::default()).unwrap();
        assert_eq!((s.outputs, s.inputs, s.cbufs), (1, 0, 0));
        validate(&s.spirv);
    }

    #[test]
    fn fragment_outputs_default_float_hashes_are_unchanged() {
        // Full target 0, all components.
        let one = 1.0f32.to_bits();
        let code = [mov32i(0, one), mov32i(1, 0), mov32i(2, 0), mov32i(3, one), EXIT, SELF_BRANCH];
        let s = translate(Stage::Fragment, &program(&code), &Options::default()).unwrap();
        assert_eq!(s.spirv.len(), 237);
        assert_eq!(spv_hash(&s.spirv), 0xb65a_05df_9fec_99d3);
        assert_eq!(SpirvOutputs::parse(&s.spirv).scalar(0), OutputScalar::Float);
        validate(&s.spirv);

        // Partial target 0 (x and z).
        let code = [
            mov32i(0, 0x1122_3344),
            mov32i(1, 0x5566_7788),
            mov32i(2, 0x99aa_bbcc),
            mov32i(3, 0xddee_ff00),
            EXIT,
            SELF_BRANCH,
        ];
        let s = translate(Stage::Fragment, &fragment_program(0x5, &code), &Options::default()).unwrap();
        assert_eq!(s.spirv.len(), 237);
        assert_eq!(spv_hash(&s.spirv), 0x087e_aca0_8013_e76c);
        assert_eq!(SpirvOutputs::parse(&s.spirv).scalar(0), OutputScalar::Float);
        validate(&s.spirv);

        // Several enabled targets with one disabled between them.
        let code = [
            mov32i(0, 0x1122_3344),
            mov32i(4, 0x5566_7788),
            mov32i(8, 0x99aa_bbcc),
            mov32i(12, 0xddee_ff00),
            EXIT,
            SELF_BRANCH,
        ];
        let s = translate(Stage::Fragment, &fragment_program(0x307ff, &code), &Options::default()).unwrap();
        assert_eq!(s.spirv.len(), 427);
        assert_eq!(spv_hash(&s.spirv), 0x7584_e054_5d55_7cd5);
        validate(&s.spirv);
    }

    #[test]
    fn fragment_uint_output_is_uvec4_and_keeps_raw_bits() {
        let raw = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
        let code = [mov32i(0, raw[0]), mov32i(1, raw[1]), mov32i(2, raw[2]), mov32i(3, raw[3]), EXIT, SELF_BRANCH];
        let mut outputs = [OutputType::Float; 8];
        outputs[0] = OutputType::Uint;
        let opts = Options { descriptor_set: 1, outputs, ..Options::default() };
        let s = translate(Stage::Fragment, &program(&code), &opts).unwrap();
        let spv = SpirvOutputs::parse(&s.spirv);
        assert_eq!(spv.scalar(0), OutputScalar::Uint);
        for (component, (op, ty, _)) in spv.components(0).into_iter().enumerate() {
            assert_eq!(ty, OutputScalar::Uint, "component {component} must be u32");
            assert_eq!(op, OP_LOAD, "component {component} must load the raw register without conversion");
        }
        for &bits in &raw {
            assert!(spv.constants.values().any(|&(ty, v)| ty == OutputScalar::Uint && v == bits));
        }
        spv.assert_no_numeric_conversion();
        validate(&s.spirv);
        assert_ne!(
            spv_hash(&s.spirv),
            spv_hash(&translate(Stage::Fragment, &program(&code), &Options::default()).unwrap().spirv)
        );
    }

    #[test]
    fn fragment_sint_output_is_ivec4_and_keeps_raw_bits() {
        let raw = [0x8000_0001, 0xffff_ffff, 0x1122_3344, 0x7fff_ffff];
        let code = [mov32i(0, raw[0]), mov32i(1, raw[1]), mov32i(2, raw[2]), mov32i(3, raw[3]), EXIT, SELF_BRANCH];
        let mut outputs = [OutputType::Float; 8];
        outputs[0] = OutputType::Sint;
        let opts = Options { descriptor_set: 1, outputs, ..Options::default() };
        let s = translate(Stage::Fragment, &program(&code), &opts).unwrap();
        let spv = SpirvOutputs::parse(&s.spirv);
        assert_eq!(spv.scalar(0), OutputScalar::Sint);
        for (component, (op, ty, id)) in spv.components(0).into_iter().enumerate() {
            assert_eq!(ty, OutputScalar::Sint, "component {component} must be i32");
            assert_eq!(op, OP_BITCAST, "signed output must reinterpret the raw register bits");
            let source = spv.bitcasts[&id];
            let &(source_op, source_ty) = &spv.defs[&source];
            assert_eq!(source_op, OP_LOAD);
            assert_eq!(spv.scalars[&source_ty], OutputScalar::Uint);
        }
        spv.assert_no_numeric_conversion();
        validate(&s.spirv);
    }

    #[test]
    fn fragment_partial_outputs_and_skipped_targets() {
        // Target 0 enables x and z; target 1 is disabled; target 2 enables x.
        let code = [
            mov32i(0, 0x1111_1111),
            mov32i(1, 0x2222_2222),
            mov32i(2, 0x3333_3333),
            mov32i(3, 0x4444_4444),
            mov32i(4, 0x5555_5555),
            EXIT,
            SELF_BRANCH,
        ];
        let mut outputs = [OutputType::Float; 8];
        outputs[2] = OutputType::Uint;
        let opts = Options { descriptor_set: 1, outputs, ..Options::default() };
        let s = translate(Stage::Fragment, &fragment_program(0x105, &code), &opts).unwrap();
        let spv = SpirvOutputs::parse(&s.spirv);
        assert_eq!(spv.outputs.keys().copied().collect::<Vec<_>>(), vec![0, 2]);
        assert_eq!(spv.scalar(0), OutputScalar::Float);
        assert_eq!(spv.scalar(2), OutputScalar::Uint);

        let rt0 = spv.components(0);
        assert_eq!(rt0.iter().map(|c| c.0).collect::<Vec<_>>(), vec![OP_BITCAST, OP_CONSTANT, OP_BITCAST, OP_CONSTANT]);
        for (component, &(op, ty, id)) in rt0.iter().enumerate() {
            assert_eq!(ty, OutputScalar::Float);
            if component % 2 == 0 {
                assert_eq!(op, OP_BITCAST);
            } else {
                assert_eq!(spv.constants[&id], (OutputScalar::Float, 0));
            }
        }

        let rt2 = spv.components(2);
        assert_eq!(rt2.iter().map(|c| c.0).collect::<Vec<_>>(), vec![OP_LOAD, OP_CONSTANT, OP_CONSTANT, OP_CONSTANT]);
        for &(op, ty, id) in &rt2 {
            assert_eq!(ty, OutputScalar::Uint);
            if op == OP_CONSTANT {
                assert_eq!(spv.constants[&id], (OutputScalar::Uint, 0));
            } else {
                assert_eq!(op, OP_LOAD);
            }
        }
        spv.assert_no_numeric_conversion();
        validate(&s.spirv);
    }

    #[test]
    fn fragment_mixed_mrt_types() {
        // Target 0 uvec4 with all components, target 1 ivec4 with only y, target 2 vec4 with only w.
        let targets = 0xf | (0x2 << 4) | (0x8 << 8);
        let code = [
            mov32i(0, 0x1111_1111),
            mov32i(1, 0x2222_2222),
            mov32i(2, 0x3333_3333),
            mov32i(3, 0x4444_4444),
            mov32i(5, 0x8000_0001),
            mov32i(11, 0x3f80_0000),
            EXIT,
            SELF_BRANCH,
        ];
        let mut outputs = [OutputType::Float; 8];
        outputs[0] = OutputType::Uint;
        outputs[1] = OutputType::Sint;
        let opts = Options { descriptor_set: 1, outputs, ..Options::default() };
        let s = translate(Stage::Fragment, &fragment_program(targets, &code), &opts).unwrap();
        let spv = SpirvOutputs::parse(&s.spirv);
        assert_eq!(spv.scalar(0), OutputScalar::Uint);
        assert_eq!(spv.scalar(1), OutputScalar::Sint);
        assert_eq!(spv.scalar(2), OutputScalar::Float);

        for (op, ty, _) in spv.components(0) {
            assert_eq!(op, OP_LOAD);
            assert_eq!(ty, OutputScalar::Uint);
        }
        let rt1 = spv.components(1);
        assert_eq!(rt1[1].0, OP_BITCAST);
        assert_eq!(rt1[1].1, OutputScalar::Sint);
        for component in [0, 2, 3] {
            assert_eq!(rt1[component].0, OP_CONSTANT);
            assert_eq!(spv.constants[&rt1[component].2], (OutputScalar::Sint, 0));
        }
        let rt2 = spv.components(2);
        assert_eq!(rt2[3].0, OP_BITCAST);
        assert_eq!(rt2[3].1, OutputScalar::Float);
        for component in [0, 1, 2] {
            assert_eq!(rt2[component].0, OP_CONSTANT);
            assert_eq!(spv.constants[&rt2[component].2], (OutputScalar::Float, 0));
        }
        spv.assert_no_numeric_conversion();
        validate(&s.spirv);

        let default = translate(Stage::Fragment, &fragment_program(targets, &code), &Options::default()).unwrap();
        assert_ne!(spv_hash(&default.spirv), spv_hash(&s.spirv));
        validate(&default.spirv);
    }

    #[test]
    fn fragment_unorm16_marker_tracks_only_written_locations() {
        // Targets 0, 2 and 3 are written. Location 1 has an Unorm16 attachment but is disabled.
        let targets = 0xf | (0x1 << 8) | (0xf << 12);
        let code = [
            mov32i(0, 0x3f80_0000),
            mov32i(4, 0x3f80_0000),
            mov32i(8, 0x3f80_0000),
            mov32i(12, 0x3f80_0000),
            EXIT,
            SELF_BRANCH,
        ];
        let mut outputs = [OutputType::Float; 8];
        outputs[0] = OutputType::Unorm16;
        outputs[1] = OutputType::Unorm16;
        outputs[3] = OutputType::Unorm16;
        let opts = Options { outputs, ..Options::default() };
        let translated = translate(Stage::Fragment, &fragment_program(targets, &code), &opts).unwrap();
        assert_eq!(module_processed(&translated.spirv), ["theseus.unorm16=09"]);
        let spv = SpirvOutputs::parse(&translated.spirv);
        assert_eq!(spv.outputs.keys().copied().collect::<Vec<_>>(), [0, 2, 3]);
        assert_eq!(spv.scalar(0), OutputScalar::Float);
        assert_eq!(spv.scalar(2), OutputScalar::Float);
        assert_eq!(spv.scalar(3), OutputScalar::Float);

        let default = translate(Stage::Fragment, &fragment_program(targets, &code), &Options::default()).unwrap();
        assert!(module_processed(&default.spirv).is_empty());
        assert_ne!(spv_hash(&default.spirv), spv_hash(&translated.spirv));
        validate(&translated.spirv);
    }

    #[test]
    fn fragment_unorm16_marker_is_absent_when_no_unorm_target_is_written() {
        let code = [mov32i(0, 0x3f80_0000), EXIT, SELF_BRANCH];
        let mut outputs = [OutputType::Float; 8];
        outputs[1] = OutputType::Unorm16;
        let translated =
            translate(Stage::Fragment, &fragment_program(0xf, &code), &Options { outputs, ..Options::default() })
                .unwrap();
        assert!(module_processed(&translated.spirv).is_empty());
        validate(&translated.spirv);
    }

    #[test]
    fn compute_empty() {
        let code = [EXIT, SELF_BRANCH];
        let o = Options { local_size: [8, 4, 1], shared_size: 0x100, ..Options::default() };
        let s = translate(Stage::Compute, &program(&code), &o).unwrap();
        assert!(!s.writes);
        validate(&s.spirv);
    }

    #[test]
    fn half_set_predicate_register() {
        // Synthetic comparison of two registers, with all source swizzles and both result modes.
        for swizzle in 0..4u64 {
            for and_lanes in 0..2u64 {
                let instruction = 0x5d20_0000_0000_0000u64
                    | (swizzle << 28)
                    | (swizzle << 47)
                    | (and_lanes << 49)
                    | (2 << 35)
                    | (7 << 39)
                    | (7 << 16)
                    | 1;
                let code = [instruction, EXIT, SELF_BRANCH];
                let s = translate(Stage::Compute, &program(&code), &Options::default()).unwrap();
                validate(&s.spirv);
            }
        }
    }

    #[test]
    fn unsupported_is_an_error() {
        // MOV32I with lane mask 2.
        let code = [mov32i(0, 0) & !(0xf << 12) | 2 << 12, EXIT, SELF_BRANCH];
        let e = translate(Stage::Fragment, &program(&code), &Options::default()).unwrap_err();
        assert!(e.contains("lane mask"), "{e}");
    }

    #[test]
    fn brx_keeps_static_blocks_and_validates() {
        const BRX: u64 = 0xe250_0000_0007_000f;
        let one = 1.0f32.to_bits();
        let code = [mov32i(0, one), mov32i(1, 0), BRX, mov32i(2, 0), mov32i(3, one), mov32i(4, one), EXIT, SELF_BRANCH];
        let s = translate(Stage::Fragment, &program(&code), &Options::default()).unwrap();
        validate(&s.spirv);
    }

    #[test]
    fn vertex_output_initializes_to_zero_zero_zero_one() {
        // AST a[0x80], R0 (writes Location 0.x only; .yzw must default to 0, 0, 1).
        const AST_A80_R0: u64 = 0xeff0_0000_0807_ff00;
        let one = 1.0f32.to_bits();
        let code = [mov32i(0, one), AST_A80_R0, EXIT, SELF_BRANCH];
        let s = translate(Stage::Vertex, &program(&code), &Options::default()).unwrap();
        assert_eq!(s.outputs, 1);
        // OpVariable (opcode 59) for Output storage class (3) must carry an initializer (word count 5).
        let mut i = 5;
        let mut init_outputs = 0;
        while i < s.spirv.len() {
            let len = (s.spirv[i] >> 16) as usize;
            let op = s.spirv[i] & 0xffff;
            if op == 59 && s.spirv[i + 3] == SC_OUTPUT {
                assert_eq!(len, 5, "vertex output OpVariable must have a (0,0,0,1) initializer");
                init_outputs += 1;
            }
            i += len;
        }
        assert!(init_outputs >= 1);
        validate(&s.spirv);
    }
}
