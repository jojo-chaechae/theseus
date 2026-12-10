//! Translates shader programs dumped with `THESEUS_DUMP_SHADERS` and checks each with
//! `spirv-val`: `cargo run -p theseus-switch1-gpu --example spv -- <dump dir> <out dir>`.

use std::process::Command;

use switch1_gpu::shader::{Options, Stage, translate};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, out] = &args[..] else {
        eprintln!("usage: spv <dump dir> <out dir>");
        std::process::exit(2);
    };
    std::fs::create_dir_all(out).unwrap();
    let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    let mut failed = 0;
    for path in entries.iter().filter(|p| p.extension().is_some_and(|e| e == "bin")) {
        let program = std::fs::read(path).unwrap();
        let name = path.file_stem().unwrap().to_string_lossy();
        // Compute programs (dumped as `c-<offset>-<hash>.bin`, with an empty header) are
        // translated for a 32 x 1 x 1 workgroup with 1 KiB of shared memory.
        let compute = name.starts_with("c-");
        let stage = match program.first().map(|b| b & 0x1f) {
            _ if compute => Stage::Compute,
            Some(1) => Stage::Vertex,
            Some(2) => Stage::Fragment,
            other => {
                println!("{name}: header type {other:?}, skipped");
                continue;
            }
        };
        let shader = match translate(
            stage,
            &program,
            &Options { local_size: [32, 1, 1], shared_size: 0x400, ..Default::default() },
        ) {
            Ok(s) => s,
            Err(e) => {
                println!("{name}: {e}");
                failed += 1;
                continue;
            }
        };
        let spv = format!("{out}/{name}.spv");
        let bytes: Vec<u8> = shader.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&spv, bytes).unwrap();
        let val = Command::new("spirv-val").args(["--target-env", "vulkan1.1", &spv]).output();
        match val {
            Ok(o) if o.status.success() => println!(
                "{name}: {stage:?}, {} words, cbufs {:#x}, {} textures, ok",
                shader.spirv.len(),
                shader.cbufs,
                shader.textures.len()
            ),
            Ok(o) => {
                println!("{name}: spirv-val: {}", String::from_utf8_lossy(&o.stderr).trim());
                failed += 1;
            }
            Err(e) => println!("{name}: {stage:?}, translated; spirv-val: {e}"),
        }
    }
    std::process::exit(if failed == 0 { 0 } else { 1 });
}
