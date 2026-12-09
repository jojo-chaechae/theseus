//! Lists a dumped shader program's instructions: `cargo run -p theseus-switch1-gpu --example dis -- <file>`.

use switch1_gpu::shader::decode;

fn main() {
    let path = std::env::args().nth(1).expect("usage: dis <program>");
    let program = std::fs::read(path).unwrap();
    let code = &program[0x50..];
    for (i, w) in code.chunks_exact(8).enumerate() {
        let insn = u64::from_le_bytes(w.try_into().unwrap());
        if i % 4 == 0 {
            continue; // scheduling word
        }
        println!("{:#06x}: {insn:016x} {:?}", i * 8, decode(insn));
    }
}
