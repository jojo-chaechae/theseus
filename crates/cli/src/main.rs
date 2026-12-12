//! `theseus`: the builder's command line.

mod gamepack;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const USAGE: &str = "\
theseus: static recompilation framework

<image> is an ELF executable or a Switch title's NSP.

usage:
  theseus disasm <image> [--func <hex addr>]   decoded instructions per function
  theseus lift   <image> [--gir] [-o <file>] [--roots <file>]   GIR (--gir) or LLVM IR
  theseus build  <image> -o <exe> [--work <dir>] [--cc <clang>] [--opt <level>]
                 [--roots <file>] [--interp-only] [--full-sync]
  theseus title  <nsp> [--update <nsp>]       a Switch title's program ID and modules
  theseus dump   <image> -o <dir>              each segment's bytes (<vaddr>.bin) and the symbols,
                                               for reading with other tools; nothing is lifted
  theseus stats  <image> [--roots <file>] [--all]   functions, instructions, unsupported words
  theseus --version

build options:
  --roots <file>   extra function starts, one hex address per line ('#' starts a comment);
                   the <exe>.misses log a built program writes is in this format
  --keys <file>    console keys for Switch titles (default: ~/.switch/prod.keys)
  --update <nsp>   a Switch title's update, whose code replaces the base NSP's
  --firmware <dir> a folder of the console's system NCAs, for the shared fonts Switch titles use
  --interp-only    lift nothing: every guest function runs in the runtime's interpreter
  --full-sync      sync every guest register with the context around calls and at returns,
                   for code that does not follow the source ABI (AAPCS64)

environment:
  THESEUS_RUNTIME   runtime source folder (default: the repository's runtime/)
  THESEUS_RTLIB     the runtime's Rust half, libtheseus_rt.a or a platform pack's
                    (libtheseus_switch1_rt.a; default: next to this executable)
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("disasm") => disasm(&args[1..]),
        Some("lift") => lift(&args[1..]),
        Some("build") => build(&args[1..]),
        Some("stats") => stats(&args[1..]),
        Some("title") => title(&args[1..]),
        Some("dump") => dump(&args[1..]),
        Some("--version" | "version") => {
            println!("theseus {} (runtime ABI {})", env!("CARGO_PKG_VERSION"), llvm::ABI_VERSION);
            return ExitCode::SUCCESS;
        }
        _ => {
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("theseus: {e}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    positional: Vec<String>,
    opts: Vec<(String, Option<String>)>,
}

impl Args {
    fn parse(args: &[String], with_value: &[&str]) -> Args {
        let mut a = Args { positional: Vec::new(), opts: Vec::new() };
        let mut i = 0;
        while i < args.len() {
            let s = &args[i];
            if s.starts_with('-') {
                if with_value.contains(&s.as_str()) {
                    a.opts.push((s.clone(), args.get(i + 1).cloned()));
                    i += 1;
                } else {
                    a.opts.push((s.clone(), None));
                }
            } else {
                a.positional.push(s.clone());
            }
            i += 1;
        }
        a
    }
    fn flag(&self, n: &str) -> bool {
        self.opts.iter().any(|(k, _)| k == n)
    }
    fn value(&self, n: &str) -> Option<&str> {
        self.opts.iter().find(|(k, _)| k == n).and_then(|(_, v)| v.as_deref())
    }
}

/// Options every command that loads an image takes.
const LOAD_OPTS: [&str; 2] = ["--keys", "--update"];

/// The guest program a command works on.
struct Guest {
    path: PathBuf,
    /// For analysis (discovery, lifting).
    img: image::Image,
    /// For running, when it differs from the file at `path` (written into the build).
    run: Option<image::Image>,
    /// The source platform pack whose runtime half the build links, and its settings.
    pack: &'static str,
    config: Vec<u8>,
    /// The title's program ID and code modules, when it has them (for its game pack).
    title: Option<(u64, Vec<gamepack::Module>)>,
}

fn load(a: &Args) -> Result<(PathBuf, image::Image), String> {
    let g = load_guest(a)?;
    Ok((g.path, g.img))
}

fn load_guest(a: &Args) -> Result<Guest, String> {
    let p = a.positional.first().ok_or("no image given")?;
    let path = std::fs::canonicalize(p).map_err(|e| format!("{p}: {e}"))?;
    let (img, run, pack, config, title) = if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("nsp")) {
        let t = load_switch1(a, &path)?;
        let modules = t
            .modules
            .iter()
            .map(|(base, m)| gamepack::Module { name: m.name.clone(), base: *base, build_id: m.build_id.to_vec() })
            .collect();
        let config = t.platform_config().map_err(|e| e.to_string())?;
        (t.image(), Some(t.runtime_image()), "switch1", config, Some((t.program_id, modules)))
    } else {
        (image::Image::load(&path).map_err(|e| e.to_string())?, None, "a64-linux-test", Vec::new(), None)
    };
    if img.machine != image::EM_AARCH64 {
        return Err(format!("{}: only AArch64 images are supported so far", path.display()));
    }
    Ok(Guest { path, img, run, pack, config, title })
}

/// A Switch title from its NSP (and an update NSP), with the console keys.
fn load_switch1(a: &Args, path: &Path) -> Result<switch1::title::Title, String> {
    let keys = switch1::keys::Keys::load(&keys_path(a)?).map_err(|e| e.to_string())?;
    let update = a.value("--update").map(PathBuf::from);
    switch1::title::open(path, update.as_deref(), &keys).map_err(|e| e.to_string())
}

fn title(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &LOAD_OPTS);
    let p = a.positional.first().ok_or("no NSP given")?;
    let keys = keys_path(&a)?;
    let keys = switch1::keys::Keys::load(&keys).map_err(|e| e.to_string())?;
    let update = a.value("--update").map(PathBuf::from);
    let t = switch1::title::open(Path::new(p), update.as_deref(), &keys).map_err(|e| e.to_string())?;
    println!("program {:016x}", t.program_id);
    for (base, m) in &t.modules {
        let id: String = m.build_id.iter().map(|b| format!("{b:02x}")).collect();
        println!("  {:<8} {base:#011x}  {:#9x} bytes  build {id}", m.name, m.size());
    }
    println!("{:?}", t.meta().map_err(|e| e.to_string())?);
    Ok(())
}

/// Writes the title's RomFS (the update's patch applied, decrypted) to `<work>/romfs.bin`, where
/// the `switch1` runtime reads it. Skipped when the stamp next to it says it came from the same
/// NSPs.
fn switch1_romfs(a: &Args, base: &Path, work: &Path) -> Result<(), String> {
    let update = a.value("--update").map(PathBuf::from);
    let mut stamp = String::new();
    for p in std::iter::once(base).chain(update.as_deref()) {
        let m = std::fs::metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        stamp.push_str(&format!("{} {} {t}\n", p.display(), m.len()));
    }
    let out = work.join("romfs.bin");
    let stamp_path = work.join("romfs.bin.stamp");
    if out.exists() && std::fs::read_to_string(&stamp_path).is_ok_and(|s| s == stamp) {
        return Ok(());
    }
    let keys = switch1::keys::Keys::load(&keys_path(a)?).map_err(|e| e.to_string())?;
    let mut r = switch1::romfs::RomFs::open(base, update.as_deref(), &keys).map_err(|e| e.to_string())?;
    eprintln!("theseus: writing the RomFS ({} MiB) to {}", r.size >> 20, out.display());
    let _ = std::fs::remove_file(&stamp_path);
    let f = std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut w = std::io::BufWriter::with_capacity(16 << 20, f);
    r.write(&mut w).map_err(|e| e.to_string())?;
    std::io::Write::flush(&mut w).map_err(|e| format!("{}: {e}", out.display()))?;
    std::fs::write(&stamp_path, stamp).map_err(|e| format!("{}: {e}", stamp_path.display()))
}

/// The system's shared fonts, from `--firmware`, as `fonts.bin` in the work folder (rewritten
/// when the firmware folder changes). Without `--firmware` a title that asks for them stops.
fn switch1_fonts(a: &Args, work: &Path) -> Result<(), String> {
    let out = work.join("fonts.bin");
    let stamp_path = work.join("fonts.bin.stamp");
    let Some(dir) = a.value("--firmware").map(PathBuf::from) else {
        let _ = std::fs::remove_file(&out);
        let _ = std::fs::remove_file(&stamp_path);
        return Ok(());
    };
    let m = std::fs::metadata(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
    let stamp = format!("{} {t}\n", dir.display());
    if out.exists() && std::fs::read_to_string(&stamp_path).is_ok_and(|s| s == stamp) {
        return Ok(());
    }
    let keys = switch1::keys::Keys::load(&keys_path(a)?).map_err(|e| e.to_string())?;
    let img = switch1::fonts::image(&dir, &keys).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_file(&stamp_path);
    std::fs::write(&out, img).map_err(|e| format!("{}: {e}", out.display()))?;
    std::fs::write(&stamp_path, stamp).map_err(|e| format!("{}: {e}", stamp_path.display()))
}

/// The compiler with the flags every compile of a build shares.
fn cc_command(a: &Args) -> Command {
    let mut cmd = Command::new(a.value("--cc").unwrap_or("clang"));
    cmd.arg(format!("-{}", a.value("--opt").unwrap_or("O2"))).arg("-g").arg("-Wno-override-module");
    // 16-byte compare-and-exchange (CASP, STXP) inline instead of a libatomic call. The target is
    // the build host for now. FMA likewise: without it every FMLA/FMADD is a libm `fmaf` call.
    if cfg!(target_arch = "x86_64") {
        cmd.arg("-mcx16").arg("-mfma");
    }
    cmd
}

/// Shards so that each holds about 1500 functions; a power of two, so it rarely changes between
/// builds of one program.
fn shard_count(funcs: usize) -> usize {
    (funcs / 1500).max(1).next_power_of_two()
}

/// Emits the lifted program as shards in `<work>/lifted/` and compiles them to objects, in
/// parallel; a shard whose text and flags did not change keeps its object. Returns the objects.
fn compile_lifted(
    a: &Args,
    funcs: &[gir::Function],
    meta: &llvm::ModuleMeta,
    work: &Path,
) -> Result<Vec<PathBuf>, String> {
    let dir = work.join("lifted");
    let n = shard_count(funcs.len());
    let stamp = format!("{} {} {n} fma\n", a.value("--cc").unwrap_or("clang"), a.value("--opt").unwrap_or("O2"));
    let stamp_path = dir.join("flags");
    if std::fs::read_to_string(&stamp_path).ok().as_deref() != Some(stamp.as_str()) {
        let _ = std::fs::remove_dir_all(&dir);
    }
    let _ = std::fs::remove_file(work.join("lifted.ll")); // from builds before shards
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    std::fs::write(&stamp_path, &stamp).map_err(|e| format!("{}: {e}", stamp_path.display()))?;

    let mut objs = Vec::new();
    let mut todo = Vec::new();
    let mut err = None;
    llvm::emit_shards(funcs, meta, n, &mut |i, text| {
        let ll = dir.join(format!("{i:04}.ll"));
        let obj = dir.join(format!("{i:04}.o"));
        if !std::fs::read(&ll).is_ok_and(|old| old == text.as_bytes()) {
            let _ = std::fs::remove_file(&obj);
            if let Err(e) = std::fs::write(&ll, text) {
                err.get_or_insert(format!("{}: {e}", ll.display()));
            }
        }
        if !obj.exists() {
            todo.push((ll, obj.clone()));
        }
        objs.push(obj);
    });
    if let Some(e) = err {
        return Err(e);
    }
    if todo.is_empty() {
        return Ok(objs);
    }
    // Each compile of a large shard takes a few GiB.
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mem_gib = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| {
            m.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
        })
        .map_or(u64::MAX, |kib| kib >> 20);
    let jobs = cpus.min((mem_gib / 2).max(1) as usize).min(todo.len());
    eprintln!("theseus: compiling {} of {} lifted shards, {jobs} at a time", todo.len(), objs.len());
    let queue = std::sync::Mutex::new(todo);
    let failed = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                loop {
                    let Some((ll, obj)) = queue.lock().unwrap().pop() else { break };
                    let mut cmd = cc_command(a);
                    cmd.arg("-c").arg(&ll).arg("-o").arg(&obj);
                    match cmd.status() {
                        Ok(st) if st.success() => {}
                        r => {
                            let _ = std::fs::remove_file(&obj);
                            failed.lock().unwrap().push(format!("{}: {r:?}", ll.display()));
                        }
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    if !failed.is_empty() {
        return Err(format!("compiling lifted code failed: {}", failed.join("; ")));
    }
    Ok(objs)
}

fn keys_path(a: &Args) -> Result<PathBuf, String> {
    Ok(match a.value("--keys") {
        Some(k) => PathBuf::from(k),
        None => {
            let home = std::env::var_os("HOME").ok_or("no --keys given and HOME is not set")?;
            Path::new(&home).join(".switch/prod.keys")
        }
    })
}

fn parse_hex(s: &str) -> Result<u64, String> {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|e| format!("{s}: {e}"))
}

/// Extra discovery roots from `--roots <file>`, deduplicated.
fn roots(a: &Args) -> Result<Vec<u64>, String> {
    let Some(p) = a.value("--roots") else { return Ok(Vec::new()) };
    let text = std::fs::read_to_string(p).map_err(|e| format!("{p}: {e}"))?;
    let mut v = std::collections::BTreeSet::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap().trim();
        if !line.is_empty() {
            v.insert(parse_hex(line).map_err(|e| format!("{p}:{}: {e}", i + 1))?);
        }
    }
    Ok(v.into_iter().collect())
}

fn disasm(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["--func", LOAD_OPTS[0], LOAD_OPTS[1]]);
    let (_, img) = load(&a)?;
    let mut starts = a64::discover(&img, &[]);
    let only = a.value("--func").map(parse_hex).transpose()?;
    // --func decodes from any address, found as a function start or not (a .misses entry, say).
    if let Some(o) = only
        && !starts.contains(&o)
    {
        starts = a64::discover(&img, &[o]);
    }
    for &f in &starts {
        if only.is_some_and(|o| o != f) {
            continue;
        }
        let t = a64::traverse(&img, f, &starts);
        println!("{} @{f:#x}:", a64::function_name(&img, f));
        for (pc, k) in &t.insns {
            let mark = if t.leaders.contains(pc) { ">" } else { " " };
            println!("{mark} {pc:#x}: {:08x}  {k:?}", img.read_u32(*pc).unwrap_or(0));
        }
        for e in &t.external {
            println!("  -> tail {e:#x}");
        }
        println!();
    }
    Ok(())
}

fn dump(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["-o", LOAD_OPTS[0], LOAD_OPTS[1]]);
    let dir = PathBuf::from(a.value("-o").ok_or("no output folder given (-o)")?);
    let (_, img) = load(&a)?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for s in &img.segments {
        let mut bytes = s.data.clone();
        bytes.resize(s.memsz as usize, 0);
        let path = dir.join(format!("{:x}.bin", s.vaddr));
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    let mut syms: Vec<_> = img.symbols.iter().collect();
    syms.sort_by_key(|s| s.addr);
    let text: String = syms.iter().map(|s| format!("{:#x} {:#x} {}\n", s.addr, s.size, s.name)).collect();
    let path = dir.join("symbols.txt");
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn sync_policy(a: &Args) -> gir::SyncPolicy {
    if a.flag("--full-sync") { gir::SyncPolicy::default() } else { a64::aapcs64_sync() }
}

fn lift(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["-o", "--roots", LOAD_OPTS[0], LOAD_OPTS[1]]);
    let (path, img) = load(&a)?;
    let funcs = a64::lift_program(&img, &roots(&a)?);
    let text = if a.flag("--gir") {
        funcs.iter().map(|f| f.to_string()).collect::<Vec<_>>().join("\n")
    } else {
        let meta = llvm::ModuleMeta {
            entry: img.entry,
            image_path: path.display().to_string(),
            miss_log: String::new(),
            sync: sync_policy(&a),
            platform_config: Vec::new(),
            hooks: Default::default(),
        };
        llvm::emit_module(&funcs, &meta)
    };
    match a.value("-o") {
        Some(o) => std::fs::write(o, text).map_err(|e| format!("{o}: {e}")),
        None => {
            print!("{text}");
            Ok(())
        }
    }
}

fn unsupported(img: &image::Image, extra: &[u64]) -> (usize, usize, Vec<(u64, u32)>) {
    let starts = a64::discover(img, extra);
    let mut seen = std::collections::BTreeMap::new();
    for &f in &starts {
        for (pc, k) in a64::traverse(img, f, &starts).insns {
            seen.insert(pc, k);
        }
    }
    let unknown: Vec<(u64, u32)> = seen
        .iter()
        .filter(|(_, k)| matches!(k, a64::decode::Kind::Unknown))
        .map(|(pc, _)| (*pc, img.read_u32(*pc).unwrap_or(0)))
        .collect();
    (starts.len(), seen.len(), unknown)
}

fn stats(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["--roots", LOAD_OPTS[0], LOAD_OPTS[1]]);
    let (_, img) = load(&a)?;
    let (nf, ni, unknown) = unsupported(&img, &roots(&a)?);
    let text: u64 = img.segments.iter().filter(|s| s.flags & image::PF_X != 0).map(|s| s.data.len() as u64 / 4).sum();
    println!(
        "{nf} functions, {ni} instructions ({:.1}% of {text} executable words), {} unsupported",
        ni as f64 * 100.0 / text.max(1) as f64,
        unknown.len()
    );
    let shown = if a.flag("--all") { unknown.len() } else { 50 };
    for (pc, w) in unknown.iter().take(shown) {
        println!("  {pc:#x}: {w:08x}");
    }
    Ok(())
}

fn runtime_dir() -> PathBuf {
    match std::env::var_os("THESEUS_RUNTIME") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime"),
    }
}

/// The runtime's Rust half, built by cargo next to the `theseus` executable: crates/rt, or a
/// platform pack's own library that contains it, with the system libraries that library needs.
fn rtlib(pack: &str) -> Result<(PathBuf, &'static [&'static str]), String> {
    let (name, libs): (_, &[&str]) = match pack {
        "switch1" => ("libtheseus_switch1_rt.a", &["-lSDL3"]),
        _ => ("libtheseus_rt.a", &[]),
    };
    let p = match std::env::var_os("THESEUS_RTLIB") {
        Some(p) => PathBuf::from(p),
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("locating the theseus executable: {e}"))?;
            exe.with_file_name(name)
        }
    };
    if !p.is_file() {
        return Err(format!("runtime library {} not found (build the workspace, or set THESEUS_RTLIB)", p.display()));
    }
    Ok((p, libs))
}

/// The source platform pack's runtime half for this image. Only one exists so far.
fn platform_runtime(pack: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../packs/source").join(pack).join("runtime")
}

fn c_sources(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "c"))
        .collect();
    v.sort();
    Ok(v)
}

fn build(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["-o", "--work", "--cc", "--opt", "--roots", "--firmware", LOAD_OPTS[0], LOAD_OPTS[1]]);
    let Guest { path, img, run, pack, config, title } = load_guest(&a)?;
    let game = match &title {
        Some((program, modules)) => gamepack::select(&gamepack::packs_dir(), *program, modules)?,
        None => None,
    };
    if let Some(g) = &game {
        eprintln!("theseus: game pack {} for build {}", g.dir.display(), g.build);
    }
    let out = PathBuf::from(a.value("-o").ok_or("build needs -o <exe>")?);
    let work = match a.value("--work") {
        Some(w) => PathBuf::from(w),
        None => PathBuf::from(format!("{}.work", out.display())),
    };
    std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;

    let mut extra = roots(&a)?;
    if let Some(g) = &game {
        extra.extend(g.hooks.keys());
    }
    let interp_only = a.flag("--interp-only");
    let funcs = if interp_only {
        Vec::new()
    } else {
        let (_, _, unknown) = unsupported(&img, &extra);
        if !unknown.is_empty() {
            eprintln!("theseus: warning: {} unsupported instructions (they trap if reached)", unknown.len());
        }
        a64::lift_program(&img, &extra)
    };
    let out_abs = std::path::absolute(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    // A guest that is not a plain ELF file (a Switch title) is written into the build as one: the
    // decrypted code the program runs. It stays in the build output, like the lifted code.
    let image_path = match run {
        Some(r) => {
            let p = std::path::absolute(work.join("guest.elf")).map_err(|e| e.to_string())?;
            std::fs::write(&p, r.write_elf()).map_err(|e| format!("{}: {e}", p.display()))?;
            p
        }
        None => path.clone(),
    };
    if pack == "switch1" {
        switch1_romfs(&a, &path, &work)?;
        switch1::sysdata::write(&work).map_err(|e| e.to_string())?;
        switch1_fonts(&a, &work)?;
    }
    let meta = llvm::ModuleMeta {
        entry: img.entry,
        image_path: image_path.display().to_string(),
        miss_log: format!("{}.misses", out_abs.display()),
        sync: sync_policy(&a),
        platform_config: config,
        hooks: game.as_ref().map(|g| g.hooks.clone()).unwrap_or_default(),
    };
    for (addr, f) in &meta.hooks {
        if interp_only || !funcs.iter().any(|x| x.addr == *addr) {
            return Err(format!("game pack hook {f}: no lifted function at {addr:#x}"));
        }
    }
    let objs = compile_lifted(&a, &funcs, &meta, &work)?;

    let rt = runtime_dir();
    let plat = platform_runtime(pack);
    let mut cmd = cc_command(&a);
    cmd.arg("-I").arg(rt.join("include")).args(&objs);
    cmd.args(c_sources(&rt)?);
    cmd.arg("-DTHESEUS_PAL_POSIX").arg(rt.join("pal/posix.c"));
    cmd.args(c_sources(&plat)?);
    let settings = work.join("game_settings.c");
    let text = game.as_ref().map_or_else(gamepack::no_settings_c, |g| g.settings_c());
    std::fs::write(&settings, text).map_err(|e| format!("{}: {e}", settings.display()))?;
    cmd.arg(&settings);
    if let Some(g) = &game {
        // A game pack's C sees its source platform pack's runtime headers.
        cmd.arg("-I").arg(&plat).args(g.sources()?);
    }
    let (lib, libs) = rtlib(pack)?;
    cmd.arg(lib).args(libs);
    // What the Rust standard library in the runtime library needs (rustc --print native-static-libs).
    cmd.args(["-lgcc_s", "-lutil", "-lrt", "-lpthread", "-lm", "-ldl"]);
    cmd.arg("-o").arg(&out);
    let st = cmd.status().map_err(|e| format!("running the compiler: {e}"))?;
    if !st.success() {
        return Err(format!("compiler failed ({st})"));
    }
    Ok(())
}
