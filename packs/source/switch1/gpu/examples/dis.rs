//! Lists a dumped shader program's instructions: `cargo run -p theseus-switch1-gpu --example dis -- <file>`.

use switch1_gpu::shader::decode;

fn main() {
    let path = std::env::args().nth(1).expect("usage: dis <program>");
    let program = std::fs::read(path).unwrap();
    let code = &program[0x50..];
    for (i, w) in code.as_chunks::<8>().0.iter().enumerate() {
        let insn = u64::from_le_bytes(*w);
        if i % 4 == 0 {
            continue; // scheduling word
        }
        println!("{:#06x}: {insn:016x} {:?}", i * 8, decode(insn));
    }
}
