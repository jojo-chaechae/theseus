//! The 3D engine's macro processor (MME). A title uploads programs of 32-bit instructions and
//! the start of each; calling macro `n` (methods 0xe00 + 2n with the first parameter, 0xe01 + 2n
//! with the rest) runs it with those parameters. A program reads engine registers, computes in
//! eight registers (r0 reads 0) and sends values to methods; NVN draws through macros.
//!
//! An instruction: bits 0-2 operation, 4-6 what happens to the result, 7 exit (after the next
//! instruction), 8-10 destination, 11-13 and 14-16 sources, 14-31 a signed immediate; ALU
//! operations in bits 17-21; bitfield operations take source bit 17-21, size 22-26 and
//! destination bit 27-31. Branches (operation 7) test source a for zero (bit 4 clear) or
//! non-zero and jump by the immediate in words, running the next instruction first unless bit 5
//! annuls it; a branch not taken with the exit flag exits. The instruction after an exit (its
//! delay slot) runs too.

/// The engine a macro runs against: its registers and its methods.
pub trait Engine {
    fn read(&mut self, method: u32) -> u32;
    fn call(&mut self, method: u32, value: u32);
}

pub const MACROS: usize = 0x80;
const CODE_WORDS: usize = 0x2000;
const STEP_LIMIT: u64 = 1 << 26;

#[derive(Clone)]
pub struct Mme {
    code: Vec<u32>,
    starts: [u32; MACROS],
    code_ptr: u32,
    start_ptr: u32,
}

impl Default for Mme {
    fn default() -> Self {
        Mme { code: vec![0; CODE_WORDS], starts: [0; MACROS], code_ptr: 0, start_ptr: 0 }
    }
}

impl Mme {
    /// Method 0x45: where the next instruction word goes.
    pub fn set_code_pointer(&mut self, v: u32) {
        self.code_ptr = v;
    }

    /// Method 0x46: the next instruction word.
    pub fn load_code(&mut self, v: u32) -> Result<(), String> {
        let slot =
            self.code.get_mut(self.code_ptr as usize).ok_or_else(|| format!("macro code word {:#x}", self.code_ptr))?;
        *slot = v;
        self.code_ptr += 1;
        Ok(())
    }

    /// Method 0x47: which macro's start the next start address sets.
    pub fn set_start_pointer(&mut self, v: u32) {
        self.start_ptr = v;
    }

    /// Method 0x48: the next macro's start, in words.
    pub fn load_start(&mut self, v: u32) -> Result<(), String> {
        let slot = self
            .starts
            .get_mut(self.start_ptr as usize)
            .ok_or_else(|| format!("macro number {:#x}", self.start_ptr))?;
        *slot = v;
        self.start_ptr += 1;
        Ok(())
    }

    /// Runs macro `index` with its parameters (at least one).
    pub fn run(&self, index: usize, params: &[u32], e: &mut impl Engine) -> Result<(), String> {
        let start = *self.starts.get(index).ok_or_else(|| format!("macro {index:#x} does not exist"))? as usize;
        let mut r = [0u32; 8];
        r[1] = *params.first().ok_or("a macro call without parameters")?;
        let mut next_param = 1;
        let mut carry = false;
        let (mut method, mut increment) = (0u32, 0u32);
        let mut pc = start;
        let mut delayed: Option<usize> = None;
        let mut exiting = false;
        for _ in 0..STEP_LIMIT {
            let at = pc;
            let op = *self.code.get(at).ok_or_else(|| format!("macro {index:#x} runs off its code at {at:#x}"))?;
            let in_delay_slot = exiting || delayed.is_some();
            pc = delayed.take().unwrap_or(at + 1);
            let a = r[(op >> 11 & 7) as usize];
            let b = r[(op >> 14 & 7) as usize];
            let imm = ((op as i32) >> 14) as u32;
            let (src_bit, size, dst_bit) = (op >> 17 & 31, op >> 22 & 31, op >> 27 & 31);
            let mask = if size == 0 { 0 } else { u32::MAX >> (32 - size) };
            let result = match op & 7 {
                0 => {
                    let (v, c) = match op >> 17 & 31 {
                        0 => {
                            let s = a as u64 + b as u64;
                            (s as u32, s >> 32 != 0)
                        }
                        1 => {
                            let s = a as u64 + b as u64 + carry as u64;
                            (s as u32, s >> 32 != 0)
                        }
                        2 => {
                            let s = (a as u64).wrapping_sub(b as u64);
                            (s as u32, s < 1 << 32)
                        }
                        3 => {
                            let s = (a as u64).wrapping_sub(b as u64).wrapping_sub(!carry as u64);
                            (s as u32, s < 1 << 32)
                        }
                        8 => (a ^ b, carry),
                        9 => (a | b, carry),
                        10 => (a & b, carry),
                        11 => (a & !b, carry),
                        12 => (!(a & b), carry),
                        o => return Err(format!("macro ALU operation {o} at {at:#x}")),
                    };
                    carry = c;
                    v
                }
                1 => a.wrapping_add(imm),
                2 => (a & !(mask << dst_bit)) | ((b >> src_bit) & mask) << dst_bit,
                3 => (b.checked_shr(a).unwrap_or(0) & mask) << dst_bit,
                4 => ((b >> src_bit) & mask).checked_shl(a).unwrap_or(0),
                5 => e.read(a.wrapping_add(imm) & 0xfff),
                7 => {
                    if in_delay_slot {
                        return Err(format!("a macro branch in a delay slot at {at:#x}"));
                    }
                    let taken = (a == 0) == (op >> 4 & 1 == 0);
                    if taken {
                        let target = (at as i64 + imm as i32 as i64) as usize;
                        if op >> 5 & 1 != 0 {
                            pc = target;
                        } else {
                            delayed = Some(target);
                        }
                    } else if op >> 7 & 1 != 0 {
                        exiting = true; // a branch not taken exits, after the next instruction
                    }
                    continue;
                }
                o => return Err(format!("macro operation {o} at {at:#x}")),
            };
            let dst = (op >> 8 & 7) as usize;
            let mut fetch = || {
                next_param += 1;
                params
                    .get(next_param - 1)
                    .copied()
                    .ok_or_else(|| format!("macro {index:#x} reads parameter {} of {}", next_param - 1, params.len()))
            };
            let (keep, set_method, send) = match op >> 4 & 7 {
                0 => (fetch()?, None, None),
                1 => (result, None, None),
                2 => (result, Some(result), None),
                3 => (fetch()?, None, Some(result)),
                4 => (result, None, Some(result)),
                5 => (fetch()?, Some(result), None),
                6 => (result, Some(result), Some(fetch()?)),
                _ => (result, Some(result), Some(result >> 12 & 0x3f)),
            };
            if dst != 0 {
                r[dst] = keep;
            }
            if let Some(m) = set_method {
                method = m & 0xfff;
                increment = m >> 12 & 0x3f;
            }
            if let Some(v) = send {
                e.call(method, v);
                method = (method + increment) & 0xfff;
            }
            if exiting {
                return Ok(());
            }
            if op >> 7 & 1 != 0 {
                if in_delay_slot {
                    continue; // an exit in a delay slot does not exit
                }
                exiting = true;
            }
        }
        Err(format!("macro {index:#x} ran for {STEP_LIMIT} steps"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Regs {
        regs: Vec<u32>,
        calls: Vec<(u32, u32)>,
    }

    impl Engine for Regs {
        fn read(&mut self, m: u32) -> u32 {
            self.regs.get(m as usize).copied().unwrap_or(0)
        }
        fn call(&mut self, m: u32, v: u32) {
            self.calls.push((m, v));
        }
    }

    fn alu(op: u32, dst: u32, a: u32, b: u32, result: u32) -> u32 {
        op << 17 | b << 14 | a << 11 | dst << 8 | result << 4
    }
    fn addi(dst: u32, a: u32, imm: i32, result: u32) -> u32 {
        ((imm as u32) << 14) | a << 11 | dst << 8 | result << 4 | 1
    }
    const EXIT: u32 = 0x80;

    fn mme(code: &[u32]) -> Mme {
        let mut m = Mme::default();
        m.set_code_pointer(0);
        for &w in code {
            m.load_code(w).unwrap();
        }
        m.set_start_pointer(3);
        m.load_start(0).unwrap();
        m
    }

    const NOP: u32 = 0x11; // r0 = r0 + r0

    #[test]
    fn sends_parameters_to_methods() {
        let code = [
            addi(0, 1, 0, 2),        // method and increment from the first parameter
            addi(2, 0, 0, 0),        // r2 = the next parameter
            addi(0, 2, 0, 4),        // send r2
            addi(3, 0, 0, 3),        // r3 = the next parameter, send 0
            addi(0, 3, 0, 4) | EXIT, // send r3
            NOP,
        ];
        let mut e = Regs::default();
        mme(&code).run(3, &[0x1100, 7, 9], &mut e).unwrap();
        assert_eq!(e.calls, vec![(0x100, 7), (0x101, 0), (0x102, 9)]);
    }

    #[test]
    fn branches_have_a_delay_slot() {
        let code = [
            addi(0, 0, 0x10, 2),                           // method 0x10, increment 0
            addi(2, 0, 3, 1),                              // r2 = 3
            addi(2, 2, -1, 4),                             // loop: r2 -= 1, send it
            ((-1i32 as u32) << 14) | 2 << 11 | 1 << 4 | 7, // while r2 != 0, after:
            addi(3, 3, 1, 1),                              // the delay slot: r3 += 1
            addi(0, 3, 0, 4) | EXIT,                       // send r3
            NOP,
        ];
        let mut e = Regs::default();
        mme(&code).run(3, &[0], &mut e).unwrap();
        assert_eq!(e.calls, vec![(0x10, 2), (0x10, 1), (0x10, 0), (0x10, 3)]);
    }

    #[test]
    fn reads_registers_and_inserts_bits() {
        let code = [
            addi(0, 0, 0x30, 2),           // method 0x30
            4 << 14 | 2 << 8 | 1 << 4 | 5, // r2 = register 4
            // r3 = r1 with bits 8-11 replaced by bits 4-7 of r2; send it
            8 << 27 | 4 << 22 | 4 << 17 | 2 << 14 | 1 << 11 | 3 << 8 | 4 << 4 | 2 | EXIT,
            NOP,
        ];
        let mut e = Regs { regs: vec![0; 8], ..Default::default() };
        e.regs[4] = 0xab;
        mme(&code).run(3, &[0xffff_ffff], &mut e).unwrap();
        assert_eq!(e.calls, vec![(0x30, 0xffff_faff)]);
    }

    #[test]
    fn annulled_branches_skip_the_delay_slot() {
        let code = [
            addi(0, 0, 0x10, 2),
            2 << 14 | 1 << 5 | 7,    // r0 == 0: jump 2 ahead, annulled
            addi(0, 0, 1, 4),        // skipped
            addi(0, 0, 2, 4) | EXIT, // send 2
            NOP,
        ];
        let mut e = Regs::default();
        mme(&code).run(3, &[0], &mut e).unwrap();
        assert_eq!(e.calls, vec![(0x10, 2)]);
    }

    #[test]
    fn alu_carries() {
        let code = [
            addi(0, 0, 0x10, 2),
            addi(2, 0, 0, 0),          // r2 = 3
            alu(2, 3, 1, 2, 4),        // r3 = r1 - r2 = 2, no borrow (carry set); send
            alu(1, 0, 0, 0, 4),        // send 0 + 0 + carry
            alu(0, 3, 1, 1, 1),        // r3 = r1 + r1: no carry
            alu(1, 0, 0, 0, 4) | EXIT, // send 0 + 0 + carry
            NOP,
        ];
        let mut e = Regs::default();
        mme(&code).run(3, &[5, 3], &mut e).unwrap();
        assert_eq!(e.calls, vec![(0x10, 2), (0x10, 1), (0x10, 0)]);
    }
}
