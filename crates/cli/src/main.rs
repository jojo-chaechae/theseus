//! `theseus`: the builder's command line.

mod aot_shaders;
mod gamepack;

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

const USAGE: &str = "\
theseus: static recompilation framework

<image> is an ELF executable or a Switch title's NSP.

usage:
  theseus disasm <image> [--func <hex addr>]   decoded instructions per function
  theseus lift   <image> [--gir] [-o <file>] [--roots <file>]   GIR (--gir) or LLVM IR
  theseus build  <image> -o <exe> [--target <target>] [--work <dir>] [--cc <clang>]
                 [--opt <level>] [--roots <file>] [--miss-log <path>] [--interp-only]
                 [--full-sync]
  theseus title  <nsp> [--update <nsp>]       a Switch title's program ID and modules
  theseus title  <nup>                        a Switch 2 title's program ID and modules
  theseus dump   <image> -o <dir>              each segment's bytes (<vaddr>.bin) and the symbols,
                                               for reading with other tools; nothing is lifted
  theseus stats   <image> [--roots <file>] [--all] [--rank]   functions, instructions, unsupported
                                               words (--rank: by how often each word occurs)
  theseus shaders <image> [-o <dir>] [--target <t>]  extract and compile shaders ahead of time
  theseus package <elf> -o <pkg> [--work <dir>]  a PS4 program linked as an application (for
                                               test programs; `build --target ps4-pkg` does this)
  theseus --version

build options:
  --target <name>  linux-x64 (the default); ps4: an ELF-loader payload that carries its guest
                   image, built with the OpenOrbis toolchain (OO_PS4_TOOLCHAIN) and the runtime
                   library tools/ps4-rtlib.sh builds; or ps4-pkg: the same as an installable
                   fake package (-o <name>.pkg), for tools/ps4-pkg.py; or android-arm64 and
                   android-x64: a static bionic executable (API 30): the runtime and the link use
                   the NDK's clang (ANDROID_NDK_HOME), the lifted code the host clang or --cc; the
                   runtime library is tools/android-rtlib.sh's (arm64 or x64); or
                   android-arm64-apk and android-x64-apk: the same code as a shared library in a
                   debug-signed APK (-o <name>.apk) that NativeActivity loads, for
                   tools/difftest.py --target android-x64-apk
  --miss-log <path> where the built program logs code it had to interpret (default: <exe>.misses;
                   for ps4 and ps4-pkg, /data/theseus/<exe name>.misses on the console; for APKs,
                   a file in the app's files directory, read back with run-as)
  --roots <file>   extra function starts, one hex address per line ('#' starts a comment);
                   the <exe>.misses log a built program writes is in this format
  --keys <file>    console keys for Switch titles (default: ~/.switch/prod.keys)
  --update <nsp>   a Switch title's update, whose code replaces the base NSP's
  --firmware <dir> a folder of the console's system NCAs, for the shared fonts Switch titles use
  --no-aot-shaders skip build-time shader extraction and target compilation
  --interp-only    lift nothing: every guest function runs in the runtime's interpreter
  --full-sync      sync every guest register with the context around calls and at returns,
                   for code that does not follow the source ABI (AAPCS64)

environment:
  OO_PS4_TOOLCHAIN  the OpenOrbis PS4 toolchain, for --target ps4 and ps4-pkg
  ANDROID_NDK_HOME  the Android NDK, for the android targets
  ANDROID_HOME     the Android SDK (or ANDROID_SDK_ROOT), for the APK targets: aapt2, zipalign,
                    apksigner and android.jar; default: the SDK the NDK lives in
  THESEUS_RUNTIME   runtime source folder (default: the repository's runtime/)
  THESEUS_RTLIB     the runtime's Rust half, libtheseus_rt.a or a platform pack's
                    (libtheseus_switch1_rt.a; default: next to this executable)
  THESEUS_PS4_FFMPEG  a VP9-only FFmpeg built for the console (tools/ps4-ffmpeg.sh), linked into
                    ps4 builds for Switch movies; without it they stay blank
  THESEUS_PS4_VULKAN  experimental driver and renderer built by tools/ps4-vulkan.sh for ps4-pkg
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("disasm") => disasm(&args[1..]),
        Some("lift") => lift(&args[1..]),
        Some("build") => build(&args[1..]),
        Some("stats") => stats(&args[1..]),
        Some("shaders") => shaders_cmd(&args[1..]),
        Some("title") => title(&args[1..]),
        Some("dump") => dump(&args[1..]),
        Some("package") => package(&args[1..]),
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
    let g = load_guest(a, Target::LinuxX64)?;
    Ok((g.path, g.img))
}

// Installed applications can occupy the start of the guest code region. Move every
// module together before resolving hooks, applying relocations or lifting instructions.
const PKG_CODE_SLIDE: u64 = 0x4000_0000 - switch1::title::CODE_BASE;

fn place_modules(modules: &mut [(u64, switch1::nso::Nso)], target: Target) {
    if target == Target::Ps4Pkg {
        for (base, _) in modules {
            *base += PKG_CODE_SLIDE;
        }
    }
}

// Accept both original discovery roots and misses from the installed build.
fn package_roots(img: &image::Image, roots: &mut [u64]) {
    for pc in roots {
        if !img.is_exec(*pc)
            && let Some(at) = pc.checked_add(PKG_CODE_SLIDE)
            && img.is_exec(at)
        {
            *pc = at;
        }
    }
}

fn load_guest(a: &Args, target: Target) -> Result<Guest, String> {
    let p = a.positional.first().ok_or("no image given")?;
    let path = std::fs::canonicalize(p).map_err(|e| format!("{p}: {e}"))?;
    let (img, run, pack, config, title) = if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("nsp")) {
        let mut t = load_switch1(a, &path)?;
        place_modules(&mut t.modules, target);
        let modules = t
            .modules
            .iter()
            .map(|(base, m)| gamepack::Module { name: m.name.clone(), base: *base, build_id: m.build_id.to_vec() })
            .collect();
        let config = t.platform_config().map_err(|e| e.to_string())?;
        (t.image(), Some(t.runtime_image()), "switch1", config, Some((t.program_id, modules)))
    } else if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("nup")) {
        let mut t = switch2::title::open(&path).map_err(|e| e.to_string())?;
        place_modules(&mut t.modules, target);
        let modules = t
            .modules
            .iter()
            .map(|(base, m)| gamepack::Module { name: m.name.clone(), base: *base, build_id: m.build_id.to_vec() })
            .collect();
        (t.image(), Some(t.runtime_image()), "switch2", Vec::new(), Some((t.program_id, modules)))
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

/// Packs a program linked as a PS4 application, as `build --target ps4-pkg` packs its own.
fn package(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["-o", "--work"]);
    let elf = PathBuf::from(a.positional.first().ok_or("no program given")?);
    let out = PathBuf::from(a.value("-o").ok_or("no output given (-o <pkg>)")?);
    let exe_name = out.file_name().map_or("".into(), |n| n.to_string_lossy().into_owned());
    Target::Ps4Pkg.data_name(&exe_name)?;
    let work = a.value("--work").map_or_else(|| out.with_extension("work"), PathBuf::from);
    std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
    std::fs::copy(&elf, work.join("app.elf")).map_err(|e| format!("{}: {e}", elf.display()))?;
    ps4_package(&work, &out, &exe_name)
}

fn title(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &LOAD_OPTS);
    let p = a.positional.first().ok_or("no NSP given")?;
    if Path::new(p).extension().is_some_and(|x| x.eq_ignore_ascii_case("nup")) {
        return title_switch2(Path::new(p));
    }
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

fn title_switch2(path: &Path) -> Result<(), String> {
    let t = switch2::title::open(path).map_err(|e| e.to_string())?;
    println!("program {:016x} version {}", t.program_id, t.version);
    let n = &t.names;
    for (label, value) in
        [("title", &n.title), ("publisher", &n.publisher), ("display", &n.display_version), ("dump", &n.source_dump)]
    {
        if !value.is_empty() {
            println!("  {label}: {value}");
        }
    }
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
    if let Some(update) = update.as_deref() {
        reject_same_input(base, update)?;
    }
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
    promote_romfs(&out, &stamp_path, &stamp, r.size, |f| {
        let mut w = std::io::BufWriter::with_capacity(16 << 20, f);
        r.write(&mut w).map_err(|e| e.to_string())?;
        std::io::Write::flush(&mut w).map_err(|e| format!("{}: {e}", out.display()))
    })
}

fn reject_same_input(base: &Path, update: &Path) -> Result<(), String> {
    let base_real = std::fs::canonicalize(base).map_err(|e| format!("{}: {e}", base.display()))?;
    let update_real = std::fs::canonicalize(update).map_err(|e| format!("{}: {e}", update.display()))?;
    if base_real == update_real {
        return Err("base and update NSP refer to the same file".into());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let bm = std::fs::metadata(&base_real).map_err(|e| format!("{}: {e}", base.display()))?;
        let um = std::fs::metadata(&update_real).map_err(|e| format!("{}: {e}", update.display()))?;
        if bm.dev() == um.dev() && bm.ino() == um.ino() {
            return Err("base and update NSP refer to the same file".into());
        }
    }
    Ok(())
}

/// Stage a complete image beside its destination. The stamp is invalidated only after writing and
/// size verification succeed, so extraction errors leave the previous cache pair untouched.
fn promote_romfs(
    out: &Path,
    stamp_path: &Path,
    stamp: &str,
    expected_size: u64,
    write_image: impl FnOnce(std::fs::File) -> Result<(), String>,
) -> Result<(), String> {
    use std::io::Write;
    static NEXT_STAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = out.parent().unwrap_or_else(|| Path::new("."));
    let name = out.file_name().ok_or_else(|| format!("{}: no file name", out.display()))?.to_string_lossy();
    let (stage_path, file) = loop {
        let serial = NEXT_STAGE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = parent.join(format!(".{name}.{}.{}.tmp", std::process::id(), serial));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => break (path, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    };
    let result = (|| {
        write_image(file)?;
        let actual = std::fs::metadata(&stage_path).map_err(|e| format!("{}: {e}", stage_path.display()))?.len();
        if actual != expected_size {
            return Err(format!(
                "{}: extracted RomFS size {actual} does not match expected {expected_size}",
                out.display()
            ));
        }
        // A crash from here on leaves no valid stamp until both files have been promoted.
        match std::fs::remove_file(stamp_path) {
            Ok(()) => (),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(format!("{}: {e}", stamp_path.display())),
        }
        std::fs::rename(&stage_path, out).map_err(|e| format!("{}: {e}", out.display()))?;
        // The image rename freed our unique staging name. Reuse it for the stamp.
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&stage_path)
            .map_err(|e| format!("{}: {e}", stage_path.display()))?;
        f.write_all(stamp.as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("{}: {e}", stage_path.display()))?;
        std::fs::rename(&stage_path, stamp_path).map_err(|e| format!("{}: {e}", stamp_path.display()))
    })();
    let _ = std::fs::remove_file(stage_path);
    result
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

/// What a build runs on.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    /// The build host, Linux on x86-64.
    LinuxX64,
    /// A PS4 payload for the console's ELF loader (docs/dev/ps4.md).
    Ps4,
    /// A PS4 fake package (fpkg): an installed application, with far more memory than a payload.
    Ps4Pkg,
    /// An Android executable on arm64, linked statically against bionic (tools/difftest.py runs it
    /// under qemu-aarch64).
    AndroidArm64,
    /// The same executable for x86-64 Android (emulators, ChromeOS); the same code path.
    AndroidX64,
    /// An APK for arm64 Android: the program as a shared library that NativeActivity loads
    /// (runtime/pal/android_activity.c), packaged and debug-signed by `android_package`.
    AndroidArm64Apk,
    /// The APK for x86-64 Android, for the emulator that tools/difftest.py --target android-x64-apk
    /// runs on.
    AndroidX64Apk,
}

/// The bionic API level the android targets compile against. 30 (Android 11) is the lowest at which
/// the POSIX PAL compiles unchanged: pal_shm_new uses memfd_create, which bionic declares from 30.
/// Below it the PAL would need a syscall fallback.
const ANDROID_API: u32 = 30;

/// The package name every android APK is built with. One name: a new build replaces the last one
/// installed (tools/difftest.py installs each program over the previous).
const APK_PACKAGE: &str = "org.theseus.guest";

impl Target {
    fn of(a: &Args) -> Result<Target, String> {
        match a.value("--target").unwrap_or("linux-x64") {
            "linux-x64" => Ok(Target::LinuxX64),
            "ps4" => Ok(Target::Ps4),
            "ps4-pkg" => Ok(Target::Ps4Pkg),
            "android-arm64" => Ok(Target::AndroidArm64),
            "android-x64" => Ok(Target::AndroidX64),
            "android-arm64-apk" => Ok(Target::AndroidArm64Apk),
            "android-x64-apk" => Ok(Target::AndroidX64Apk),
            t => Err(format!(
                "unknown target {t} (linux-x64, ps4, ps4-pkg, android-arm64, android-x64, android-arm64-apk \
                 or android-x64-apk)"
            )),
        }
    }
    // The uploaded package occupies <name>.pkg. Share <name>/ with the payload build.
    fn data_name(self, exe: &str) -> Result<&str, String> {
        if self != Target::Ps4Pkg {
            return Ok(exe);
        }
        match exe.strip_suffix(".pkg") {
            None | Some("" | "." | "..") => Err("ps4-pkg output must be <name>.pkg".into()),
            Some(name) => Ok(name),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Target::LinuxX64 => "linux-x64",
            Target::Ps4 => "ps4",
            Target::Ps4Pkg => "ps4-pkg",
            Target::AndroidArm64 => "android-arm64",
            Target::AndroidX64 => "android-x64",
            Target::AndroidArm64Apk => "android-arm64-apk",
            Target::AndroidX64Apk => "android-x64-apk",
        }
    }
    fn is_ps4(self) -> bool {
        matches!(self, Target::Ps4 | Target::Ps4Pkg)
    }
    fn is_android(self) -> bool {
        self.android_arch().is_some()
    }
    fn is_apk(self) -> bool {
        matches!(self, Target::AndroidArm64Apk | Target::AndroidX64Apk)
    }
    /// The machine of an android target, as its Rust and clang triples name it.
    fn android_arch(self) -> Option<&'static str> {
        match self {
            Target::AndroidArm64 | Target::AndroidArm64Apk => Some("aarch64"),
            Target::AndroidX64 | Target::AndroidX64Apk => Some("x86_64"),
            _ => None,
        }
    }
    /// The APK's library folder for this target's ABI.
    fn apk_abi(self) -> &'static str {
        match self.android_arch() {
            Some("aarch64") => "arm64-v8a",
            _ => "x86_64",
        }
    }
}

/// The OpenOrbis PS4 toolchain: its headers and the stubs of the console's system libraries.
fn openorbis() -> Result<PathBuf, String> {
    let p = PathBuf::from(
        std::env::var_os("OO_PS4_TOOLCHAIN")
            .ok_or("--target ps4 needs OO_PS4_TOOLCHAIN set to the OpenOrbis PS4 toolchain")?,
    );
    if !p.join("lib/libkernel.so").is_file() {
        return Err(format!("OO_PS4_TOOLCHAIN={}: no lib/libkernel.so there", p.display()));
    }
    Ok(p)
}

/// The console's FFmpeg (THESEUS_PS4_FFMPEG, made by tools/ps4-ffmpeg.sh): its install folder.
fn ps4_ffmpeg() -> Result<Option<PathBuf>, String> {
    let Some(p) = std::env::var_os("THESEUS_PS4_FFMPEG").map(PathBuf::from) else {
        return Ok(None);
    };
    for f in ["include/libavcodec/avcodec.h", "lib/libavcodec.a", "lib/libavutil.a"] {
        if !p.join(f).is_file() {
            return Err(format!("THESEUS_PS4_FFMPEG={}: no {f} there (tools/ps4-ffmpeg.sh)", p.display()));
        }
    }
    Ok(Some(p))
}

/// The NDK's LLVM toolchain for this host, from ANDROID_NDK_HOME.
fn android_toolchain() -> Result<PathBuf, String> {
    let ndk = std::env::var_os("ANDROID_NDK_HOME")
        .ok_or("--target android-arm64 needs ANDROID_NDK_HOME set to the Android NDK")?;
    let tc = PathBuf::from(ndk).join("toolchains/llvm/prebuilt/linux-x86_64");
    if !tc.join("bin/clang").is_file() || !tc.join("sysroot/usr/include").is_dir() {
        return Err(format!("ANDROID_NDK_HOME: no LLVM toolchain at {} (linux-x86_64 prebuilt)", tc.display()));
    }
    Ok(tc)
}

/// The compiler and the flags every compile of a build shares.
fn cc_flags(a: &Args, t: Target) -> Result<(String, Vec<String>), String> {
    let mut args: Vec<String> = vec![format!("-{}", a.value("--opt").unwrap_or("O2")), "-g".into()];
    args.push("-Wno-override-module".into());
    let cc = a.value("--cc").unwrap_or("clang").to_string();
    match t {
        // 16-byte compare-and-exchange (CASP, STXP) inline instead of a libatomic call. FMA
        // likewise: without it every FMLA/FMADD is a libm `fmaf` call.
        Target::LinuxX64 => {
            if cfg!(target_arch = "x86_64") {
                args.extend(["-mcx16".into(), "-mfma".into()]);
            }
        }
        // Jaguar (btver2): AVX and CMPXCHG16B, no AVX2 or FMA. Position-independent, as the ELF loader
        // places the program; FreeBSD's ABI, which the console's libraries follow.
        Target::Ps4 | Target::Ps4Pkg => {
            args.extend(
                ["--target=x86_64-pc-freebsd12-elf", "-march=btver2", "-fPIC", "-fno-stack-protector"]
                    .map(String::from),
            );
        }
        // The NDK's sysroot for this API, so that the host's headers and libraries are not used. The
        // x86-64 flags are those of linux-x64: bionic has no libatomic for 16-byte compare-and-exchange.
        Target::AndroidArm64 | Target::AndroidArm64Apk | Target::AndroidX64 | Target::AndroidX64Apk => {
            let tc = android_toolchain()?;
            let arch = t.android_arch().expect("an android target has an arch");
            args.push(format!("--target={arch}-linux-android{ANDROID_API}"));
            args.push(format!("--sysroot={}", tc.join("sysroot").display()));
            if arch == "x86_64" {
                args.extend(["-mcx16".into(), "-mfma".into()]);
            }
            // The APK's program is a shared library.
            if t.is_apk() {
                args.push("-fPIC".into());
            }
        }
    }
    Ok((cc, args))
}

/// The compiler with the flags every compile of a build shares.
fn cc_command(a: &Args, t: Target) -> Result<Command, String> {
    let (cc, args) = cc_flags(a, t)?;
    let mut cmd = Command::new(cc);
    cmd.args(args);
    Ok(cmd)
}

/// The driver for the runtime's C and the link. For android it is always the NDK's clang: the
/// sysroot's libunwind and libgcc are on that driver's search path, not a host clang's. `--cc`
/// and the host default apply to the lifted code only (see `cc_flags`).
fn build_driver(a: &Args, t: Target) -> Result<Command, String> {
    if !t.is_android() {
        return cc_command(a, t);
    }
    let (_, args) = cc_flags(a, t)?;
    let mut cmd = Command::new(android_toolchain()?.join("bin/clang"));
    cmd.args(args);
    Ok(cmd)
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
    t: Target,
    funcs: &[gir::Function],
    meta: &llvm::ModuleMeta,
    work: &Path,
) -> Result<Vec<PathBuf>, String> {
    let dir = work.join("lifted");
    let n = shard_count(funcs.len());
    let (cc, cc_args) = cc_flags(a, t)?;
    let stamp = format!("{cc} {} {n} fma {}\n", cc_args.join(" "), t.name());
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
                    let mut cmd = Command::new(&cc);
                    cmd.args(&cc_args).arg("-c").arg(&ll).arg("-o").arg(&obj);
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
    if a.flag("--rank") {
        // Each distinct word once, most frequent first (ties by word), with its first address.
        let mut by_word: std::collections::BTreeMap<u32, (usize, u64)> = std::collections::BTreeMap::new();
        for &(pc, w) in &unknown {
            let e = by_word.entry(w).or_insert((0, pc));
            e.0 += 1;
            e.1 = e.1.min(pc);
        }
        let mut ranked: Vec<(u32, usize, u64)> = by_word.into_iter().map(|(w, (n, pc))| (w, n, pc)).collect();
        ranked.sort_by(|x, y| y.1.cmp(&x.1).then(x.0.cmp(&y.0)));
        println!("{} distinct unsupported words", ranked.len());
        for (w, n, pc) in ranked.iter().take(shown) {
            println!("  {n:>7}  {w:08x}  first at {pc:#x}");
        }
        return Ok(());
    }
    for (pc, w) in unknown.iter().take(shown) {
        println!("  {pc:#x}: {w:08x}");
    }
    Ok(())
}

fn shader_stamp_for(a: &Args, base: &Path, romfs_stamp: Option<&Path>) -> String {
    let mut s = romfs_stamp.and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    if s.is_empty() {
        let update = a.value("--update").map(PathBuf::from);
        for p in std::iter::once(base).chain(update.as_deref()) {
            if let Ok(m) = std::fs::metadata(p) {
                let t = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_secs());
                s.push_str(&format!("{} {} {t}\n", p.display(), m.len()));
            }
        }
    }
    s.push_str(&format!("theseus={}\n", env!("CARGO_PKG_VERSION")));
    s
}

fn shaders_cmd(args: &[String]) -> Result<(), String> {
    let a = Args::parse(args, &["-o", "--work", "--target", LOAD_OPTS[0], LOAD_OPTS[1]]);
    let t = Target::of(&a)?;
    let Guest { path, img, pack, .. } = load_guest(&a, t)?;
    let work = a.value("--work").map_or_else(|| path.with_extension("shaders.work"), PathBuf::from);
    let out = a.value("-o").map_or_else(|| work.join("shaders"), PathBuf::from);
    std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let romfs_bin = if pack == "switch1" {
        std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;
        switch1_romfs(&a, &path, &work)?;
        Some(work.join("romfs.bin"))
    } else {
        None
    };
    let stamp = shader_stamp_for(&a, &path, romfs_bin.as_deref().map(|p| p.with_extension("bin.stamp")).as_deref());
    aot_shaders::extract(pack, &img, romfs_bin.as_deref(), &out, &stamp)?;
    aot_shaders::compile_target(t, &out)
}

fn runtime_dir() -> PathBuf {
    match std::env::var_os("THESEUS_RUNTIME") {
        Some(p) => PathBuf::from(p),
        None => Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runtime"),
    }
}

/// The runtime's Rust half, built by cargo next to the `theseus` executable: crates/rt, or a
/// platform pack's own library that contains it, with the system libraries that library needs.
/// For ps4, crates/rt built for the console by tools/ps4-rtlib.sh, in the same target folder; for
/// the android targets, built for that triple by tools/android-rtlib.sh.
fn rtlib(pack: &str, t: Target) -> Result<(PathBuf, &'static [&'static str]), String> {
    if pack == "switch1" && t.is_android() {
        return Err("switch1 has no android build yet (its runtime needs SDL and Vulkan for that target)".into());
    }
    let android_lib = t.android_arch().map(|arch| format!("{arch}-linux-android/release/libtheseus_rt.a"));
    let (name, libs): (&str, &[&str]) = match (pack, t) {
        ("switch1", Target::LinuxX64) => ("libtheseus_switch1_rt.a", &["-lSDL3"]),
        (_, Target::LinuxX64) => ("libtheseus_rt.a", &[]),
        ("switch1", _) => ("x86_64-theseus-ps4/release/libtheseus_switch1_rt.a", &[]),
        (_, Target::Ps4 | Target::Ps4Pkg) => ("x86_64-theseus-ps4/release/libtheseus_rt.a", &[]),
        (_, _) => (android_lib.as_deref().expect("an android target has a library"), &[]),
    };
    let linked = std::env::var_os("THESEUS_PS4_VULKAN")
        .filter(|_| pack == "switch1" && t == Target::Ps4Pkg)
        .map(|dir| PathBuf::from(dir).join("libtheseus_switch1_rt.a"));
    let p = match std::env::var_os("THESEUS_RTLIB").map(PathBuf::from).or(linked) {
        Some(p) => p,
        None => {
            let exe = std::env::current_exe().map_err(|e| format!("locating the theseus executable: {e}"))?;
            let dir = exe.parent().ok_or("locating the theseus executable")?;
            match t {
                Target::LinuxX64 => dir.join(name),
                _ => dir.join("..").join(name),
            }
        }
    };
    if !p.is_file() {
        let how = match t {
            Target::LinuxX64 => "build the workspace",
            Target::Ps4 | Target::Ps4Pkg => "run tools/ps4-rtlib.sh",
            _ => "run tools/android-rtlib.sh",
        };
        return Err(format!("runtime library {} not found ({how}, or set THESEUS_RTLIB)", p.display()));
    }
    Ok((p, libs))
}

/// The ps4 link: a position-independent executable with 16 KiB segment alignment (the console's
/// page size), whose imports the ELF loader binds by name in the console's libkernel and C library.
/// The loader finds those by their module names, so the OpenOrbis stubs are linked under them.
///
/// An application (ps4-pkg) is linked as OpenOrbis links one: with its linker script and its crt1,
/// whose `_start` calls the PAL's `__libc_start_main`, against the stubs under their own names
/// (`create-fself` names the modules), and with `libSceNet` for the log connection and
/// `libSceSystemService` to exit.
fn ps4_link_args(cmd: &mut Command, t: Target, work: &Path, image: &Path) -> Result<(), String> {
    let tc = openorbis()?;
    let stubs = work.join("ps4-stubs");
    if t == Target::Ps4 {
        std::fs::create_dir_all(&stubs).map_err(|e| format!("{}: {e}", stubs.display()))?;
        for (module, stub) in
            [("libkernel_sys.sprx", "libkernel.so"), ("libSceLibcInternal.sprx", "libSceLibcInternal.so")]
        {
            let link = stubs.join(module);
            let _ = std::fs::remove_file(&link);
            std::os::unix::fs::symlink(tc.join("lib").join(stub), &link)
                .map_err(|e| format!("{}: {e}", link.display()))?;
        }
    }
    cmd.arg(image_asm(work, image)?).arg("-isystem").arg(tc.join("include")).arg(format!("--sysroot={}", tc.display()));
    cmd.args(["-nostdlib", "-fuse-ld=lld", "-Wl,-pie,--no-dynamic-linker,-e,_start,--gc-sections"]);
    if t == Target::Ps4 {
        cmd.args(["-Wl,-z,max-page-size=0x4000,-z,separate-code"]);
        cmd.arg("-L").arg(&stubs).args(["-l:libkernel_sys.sprx", "-l:libSceLibcInternal.sprx"]);
    } else {
        if let Some(dir) = std::env::var_os("THESEUS_PS4_VULKAN").map(PathBuf::from) {
            cmd.arg(dir.join("libvulkan-ps4.a")).arg(dir.join("libopengnm.a")).arg("-lSceGnmDriver");
        }
        cmd.arg(format!("-Wl,--script={},--eh-frame-hdr", tc.join("link.x").display()));
        cmd.arg(tc.join("lib/crt1.o")).arg(tc.join("lib/crtlib.o")).arg("-L").arg(tc.join("lib")).args([
            "-lkernel",
            "-lSceLibcInternal",
            "-lSceNet",
            "-lSceSystemService",
            "-lSceVideoOut",
            "-lScePad",
            "-lSceAudioOut",
            "-lSceUserService",
        ]);
    }
    cmd.arg(tc.join("lib/libclang_rt.builtins-x86_64.a"));
    Ok(())
}

/// Assembly that carries the guest image in the program (theseus_image_data, theseus_image_size): a
/// payload or an APK runs without the build's files.
fn image_asm(work: &Path, image: &Path) -> Result<PathBuf, String> {
    let asm = work.join("image.S");
    let text = format!(
        ".section .rodata.theseus_image,\"a\"\n.globl theseus_image_data\n.balign 16\ntheseus_image_data:\n\
         .incbin \"{}\"\n.Lend:\n.globl theseus_image_size\n.balign 8\ntheseus_image_size:\n\
         .quad .Lend - theseus_image_data\n",
        image.display()
    );
    std::fs::write(&asm, text).map_err(|e| format!("{}: {e}", asm.display()))?;
    Ok(asm)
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
    let a = Args::parse(
        args,
        &[
            "-o",
            "--target",
            "--work",
            "--cc",
            "--opt",
            "--roots",
            "--miss-log",
            "--firmware",
            LOAD_OPTS[0],
            LOAD_OPTS[1],
        ],
    );
    let t = Target::of(&a)?;
    if a.positional.first().is_some_and(|p| Path::new(p).extension().is_some_and(|x| x.eq_ignore_ascii_case("nup"))) {
        return Err("build: Switch 2 titles have no runtime yet; `theseus title` and `theseus stats` read them".into());
    }
    let Guest { path, img, run, pack, config, title } = load_guest(&a, t)?;
    let game = match &title {
        Some((program, modules)) => gamepack::select(&gamepack::packs_dir(), *program, modules)?,
        None => None,
    };
    if let Some(g) = &game {
        eprintln!("theseus: game pack {} for build {}", g.dir.display(), g.build);
    }
    let out = PathBuf::from(a.value("-o").ok_or("build needs -o <exe>")?);
    let exe_name = out.file_name().map_or("".into(), |n| n.to_string_lossy().into_owned());
    let data_name = t.data_name(&exe_name)?;
    if t.is_apk() && out.extension().is_none_or(|x| x != "apk") {
        return Err(format!("{} output must be <name>.apk", t.name()));
    }
    let work = match a.value("--work") {
        Some(w) => PathBuf::from(w),
        None => PathBuf::from(format!("{}.work", out.display())),
    };
    std::fs::create_dir_all(&work).map_err(|e| format!("{}: {e}", work.display()))?;

    let mut extra = roots(&a)?;
    if t == Target::Ps4Pkg && title.is_some() {
        package_roots(&img, &mut extra);
    }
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
        if !a.flag("--no-aot-shaders") {
            let shader_stamp = shader_stamp_for(&a, &path, Some(&work.join("romfs.bin.stamp")));
            let shader_dir = work.join("shaders");
            aot_shaders::extract(pack, &img, Some(&work.join("romfs.bin")), &shader_dir, &shader_stamp)?;
            aot_shaders::compile_target(t, &shader_dir)?;
        }
    }
    let meta = llvm::ModuleMeta {
        entry: img.entry,
        // Where the runtime looks for the files written beside the image (romfs.bin, fonts.bin,
        // save data). The ps4 build embeds the image itself; the runner sends the rest
        // (tools/ps4-run.py or tools/ps4-pkg.py).
        image_path: if t.is_ps4() {
            format!("/data/theseus/{data_name}/guest.elf")
        } else {
            image_path.display().to_string()
        },
        miss_log: match (a.value("--miss-log"), t) {
            (Some(m), _) => m.to_string(),
            // An APK's log is a file name: the app puts it in its files directory (see
            // runtime/pal/android_activity.c), and tools/difftest.py reads it from there.
            (None, _) if t.is_apk() => format!("{exe_name}.misses"),
            (None, Target::Ps4 | Target::Ps4Pkg) => format!("/data/theseus/{exe_name}.misses"),
            (None, _) => format!("{}.misses", out_abs.display()),
        },
        sync: sync_policy(&a),
        platform_config: config,
        hooks: game.as_ref().map(|g| g.hooks.clone()).unwrap_or_default(),
    };
    for (addr, f) in &meta.hooks {
        if interp_only || !funcs.iter().any(|x| x.addr == *addr) {
            return Err(format!("game pack hook {f}: no lifted function at {addr:#x}"));
        }
    }
    let objs = compile_lifted(&a, t, &funcs, &meta, &work)?;

    let rt = runtime_dir();
    let plat = platform_runtime(pack);
    let mut cmd = build_driver(&a, t)?;
    cmd.arg("-I").arg(rt.join("include")).args(&objs);
    cmd.args(c_sources(&rt)?);
    match t {
        Target::LinuxX64 => cmd.arg("-DTHESEUS_PAL_POSIX").arg(rt.join("pal/posix.c")),
        Target::Ps4 => cmd.arg("-DTHESEUS_PAL_ORBIS").arg(rt.join("pal/orbis.c")),
        Target::Ps4Pkg => cmd.args(["-DTHESEUS_PAL_ORBIS", "-DTHESEUS_PAL_ORBIS_APP"]).arg(rt.join("pal/orbis.c")),
        Target::AndroidArm64 | Target::AndroidX64 | Target::AndroidArm64Apk | Target::AndroidX64Apk => {
            cmd.arg("-DTHESEUS_PAL_POSIX").arg(rt.join("pal/posix.c"))
        }
    };
    if t.is_apk() {
        cmd.arg(rt.join("pal/android_activity.c"));
    }
    if t.is_ps4() {
        cmd.arg(rt.join("pal/orbis_media.c"));
    }
    let ffmpeg = if t.is_ps4() { ps4_ffmpeg()? } else { None };
    if let Some(dir) = &ffmpeg {
        cmd.arg("-DTHESEUS_PS4_FFMPEG").arg("-I").arg(dir.join("include"));
    }
    // A switch1 application with the experimental PS4 driver also gets opengnm, for its GNM backend.
    if let Some(dir) =
        std::env::var_os("THESEUS_PS4_VULKAN").map(PathBuf::from).filter(|_| pack == "switch1" && t == Target::Ps4Pkg)
    {
        let gnm = dir.join("include");
        if !gnm.join("gnm.h").is_file() {
            return Err(format!("{}: no opengnm headers (rerun tools/ps4-vulkan.sh)", gnm.display()));
        }
        cmd.args(["-DTHESEUS_GNM", "-DOPENGNM_ORBIS"]).arg("-I").arg(gnm);
    }
    cmd.args(c_sources(&plat)?);
    let settings = work.join("game_settings.c");
    let text = game.as_ref().map_or_else(gamepack::no_settings_c, |g| g.settings_c());
    std::fs::write(&settings, text).map_err(|e| format!("{}: {e}", settings.display()))?;
    cmd.arg(&settings);
    if let Some(g) = &game {
        // A game pack's C sees its source platform pack's runtime headers.
        cmd.arg("-I").arg(&plat).args(g.sources()?);
    }
    if let Some(dir) = &ffmpeg {
        cmd.arg(dir.join("lib/libavcodec.a")).arg(dir.join("lib/libavutil.a"));
    }
    let (lib, libs) = rtlib(pack, t)?;
    cmd.arg(lib).args(libs);
    match t {
        // What the Rust standard library in the runtime library needs (rustc --print
        // native-static-libs).
        Target::LinuxX64 => {
            cmd.args(["-lgcc_s", "-lutil", "-lrt", "-lpthread", "-lm", "-ldl"]);
        }
        Target::Ps4 | Target::Ps4Pkg => ps4_link_args(&mut cmd, t, &work, &image_path)?,
        // Static, so that the executable runs without bionic's dynamic linker, which a device
        // would not have for it. 16 KiB segments run on 4 KiB and 16 KiB page kernels alike.
        Target::AndroidArm64 | Target::AndroidX64 => {
            cmd.args(["-static", "-Wl,-z,max-page-size=16384", "-lm"]);
        }
        // The program is a shared library that NativeActivity loads. The guest image is carried in it
        // (the APK has no other files), and liblog carries the program's stdout and stderr to logcat.
        Target::AndroidArm64Apk | Target::AndroidX64Apk => {
            cmd.arg(image_asm(&work, &image_path)?);
            cmd.args(["-shared", "-Wl,-z,max-page-size=16384", "-lm", "-llog"]);
        }
    }
    // A ps4 payload goes over the network and into the console through the loader's debugger
    // interface, both slow: it is sent without debug information, which stays in the work folder.
    let linked = match t {
        Target::Ps4 | Target::Ps4Pkg => work.join("payload.debug.elf"),
        Target::AndroidArm64Apk | Target::AndroidX64Apk => {
            let _ = std::fs::remove_dir_all(apk_root(&work));
            let so = apk_root(&work).join("lib").join(t.apk_abi()).join("libtheseus.so");
            let dir = so.parent().expect("a file in the APK's lib folder has a parent");
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            so
        }
        _ => out.clone(),
    };
    cmd.arg("-o").arg(&linked);
    let st = cmd.status().map_err(|e| format!("running the compiler: {e}"))?;
    if !st.success() {
        return Err(format!("compiler failed ({st})"));
    }
    if t.is_ps4() {
        let stripped = if t == Target::Ps4 { out.clone() } else { work.join("app.elf") };
        let st = Command::new("llvm-objcopy")
            .arg("--strip-debug")
            .arg(&linked)
            .arg(&stripped)
            .status()
            .map_err(|e| format!("running llvm-objcopy: {e}"))?;
        if !st.success() {
            return Err(format!("llvm-objcopy failed ({st})"));
        }
    }
    if t == Target::Ps4Pkg {
        ps4_package(&work, &out, &exe_name)?;
    }
    if t.is_apk() {
        android_package(&work, &out, t)?;
    }
    Ok(())
}

fn run_tool(cmd: &mut Command) -> Result<(), String> {
    let name = cmd.get_program().to_string_lossy().into_owned();
    let st = cmd.status().map_err(|e| format!("running {name}: {e}"))?;
    if !st.success() {
        return Err(format!("{name} failed ({st})"));
    }
    Ok(())
}

/// run_tool with the tool's output captured: shown only when it fails.
fn run_quiet(cmd: &mut Command) -> Result<(), String> {
    let name = cmd.get_program().to_string_lossy().into_owned();
    let out = cmd.output().map_err(|e| format!("running {name}: {e}"))?;
    if !out.status.success() {
        return Err(format!("{name} failed ({})\n{}", out.status, String::from_utf8_lossy(&out.stderr)));
    }
    Ok(())
}

/// The title ID and content ID of a ps4-pkg build: THES and five digits from the program's name,
/// and a label of its first 16 letters and digits, so that different programs install side by side.
fn ps4_ids(exe_name: &str) -> (String, String) {
    let hash = exe_name.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    let title = format!("THES{:05}", hash % 100000);
    let mut label: String =
        exe_name.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_uppercase()).take(16).collect();
    while label.len() < 16 {
        label.push('0');
    }
    (title.clone(), format!("IV0000-{title}_00-{label}"))
}

/// Packs `<work>/app.elf` as an fpkg at `out`, with OpenOrbis's tools: the program signed as a
/// fake SELF (eboot.bin), param.sfo, and the files every OpenOrbis package carries, taken from its
/// hello_world sample (the license notice, icon, and the libc and Fios2 modules).
fn ps4_package(work: &Path, out: &Path, exe_name: &str) -> Result<(), String> {
    let tc = openorbis()?;
    let bin = tc.join("bin/linux");
    let dir = work.join("pkg");
    let _ = std::fs::remove_dir_all(&dir);
    for d in ["sce_sys/about", "sce_module"] {
        std::fs::create_dir_all(dir.join(d)).map_err(|e| format!("{}: {e}", dir.display()))?;
    }
    let sample = tc.join("samples/hello_world");
    let files = ["sce_sys/about/right.sprx", "sce_sys/icon0.png", "sce_module/libc.prx", "sce_module/libSceFios2.prx"];
    for f in files {
        std::fs::copy(sample.join(f), dir.join(f)).map_err(|e| format!("{}: {e}", sample.join(f).display()))?;
    }
    run_tool(
        Command::new(bin.join("create-fself"))
            .arg(format!("-in={}", work.join("app.elf").display()))
            .arg(format!("-out={}", work.join("app.oelf").display()))
            .arg("--eboot")
            .arg(dir.join("eboot.bin"))
            .arg("--paid")
            .arg("0x3800000000000011"),
    )?;
    let (title_id, content_id) = ps4_ids(exe_name);
    let sfo = "sce_sys/param.sfo";
    let pkgtool = bin.join("PkgTool.Core");
    run_tool(Command::new(&pkgtool).current_dir(&dir).args(["sfo_new", sfo]))?;
    for (key, ty, max, value) in [
        ("APP_TYPE", "Integer", "4", "1"),
        ("APP_VER", "Utf8", "8", "01.00"),
        ("ATTRIBUTE", "Integer", "4", "0"),
        ("CATEGORY", "Utf8", "4", "gd"),
        ("CONTENT_ID", "Utf8", "48", &content_id),
        ("DOWNLOAD_DATA_SIZE", "Integer", "4", "0"),
        ("SYSTEM_VER", "Integer", "4", "0"),
        ("TITLE", "Utf8", "128", exe_name),
        ("TITLE_ID", "Utf8", "12", &title_id),
        ("VERSION", "Utf8", "8", "01.00"),
    ] {
        run_tool(Command::new(&pkgtool).current_dir(&dir).args([
            "sfo_setentry",
            sfo,
            key,
            "--type",
            ty,
            "--maxsize",
            max,
            "--value",
            value,
        ]))?;
    }
    let listed = ["eboot.bin", sfo].into_iter().chain(files).collect::<Vec<_>>().join(" ");
    run_tool(Command::new(bin.join("create-gp4")).current_dir(&dir).args([
        "-out",
        "pkg.gp4",
        &format!("--content-id={content_id}"),
        "--files",
        &listed,
    ]))?;
    run_tool(Command::new(&pkgtool).current_dir(&dir).args(["pkg_build", "pkg.gp4", "."]))?;
    let built = dir.join(format!("{content_id}.pkg"));
    std::fs::rename(&built, out).map_err(|e| format!("{} to {}: {e}", built.display(), out.display()))?;
    eprintln!("theseus: {} is title {title_id}", out.display());
    Ok(())
}

/// The folder the APK's files are taken from: lib/<abi>/libtheseus.so, and nothing else.
fn apk_root(work: &Path) -> PathBuf {
    work.join("apk").join("root")
}

/// The Android SDK: ANDROID_HOME or ANDROID_SDK_ROOT, else the one the NDK lives in (<sdk>/ndk/<version>).
fn android_sdk() -> Result<PathBuf, String> {
    for var in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(p) = std::env::var_os(var) {
            return Ok(PathBuf::from(p));
        }
    }
    let ndk = std::env::var_os("ANDROID_NDK_HOME").ok_or("an APK needs ANDROID_HOME or ANDROID_NDK_HOME")?;
    PathBuf::from(ndk)
        .parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .ok_or("ANDROID_NDK_HOME: no SDK above it".into())
}

/// The newest entry of `dir` that holds `file`, by the numbers in its name ("36.0.0", "android-37.0").
fn newest_with(dir: &Path, file: &str) -> Result<PathBuf, String> {
    let mut best: Option<(Vec<u64>, PathBuf)> = None;
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let path = e.path();
        if !path.join(file).is_file() {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        let key: Vec<u64> = name.split(|c: char| !c.is_ascii_digit()).filter_map(|n| n.parse().ok()).collect();
        if best.as_ref().is_none_or(|(k, _)| key > *k) {
            best = Some((key, path));
        }
    }
    best.map(|(_, p)| p).ok_or_else(|| format!("{}: no entry with {file}", dir.display()))
}

/// The debug signing key, a PKCS#12 file generated with openssl the first time and kept in
/// $XDG_CONFIG_HOME/theseus (~/.config/theseus), outside the repository.
fn android_debug_key() -> Result<PathBuf, String> {
    let dir = match std::env::var_os("XDG_CONFIG_HOME") {
        Some(x) => PathBuf::from(x),
        None => PathBuf::from(std::env::var_os("HOME").ok_or("HOME is not set")?).join(".config"),
    }
    .join("theseus");
    let p12 = dir.join("android-debug.p12");
    if p12.is_file() {
        return Ok(p12);
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let (key, cert) = (dir.join("android-debug.key.pem"), dir.join("android-debug.cert.pem"));
    run_quiet(
        Command::new("openssl")
            .args([
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-sha256",
                "-days",
                "10000",
                "-nodes",
                "-subj",
                "/CN=Theseus debug",
                "-keyout",
            ])
            .arg(&key)
            .arg("-out")
            .arg(&cert),
    )?;
    run_quiet(
        Command::new("openssl")
            .args(["pkcs12", "-export", "-name", "theseus", "-passout", "pass:android", "-inkey"])
            .arg(&key)
            .arg("-in")
            .arg(&cert)
            .arg("-out")
            .arg(&p12),
    )?;
    let _ = std::fs::remove_file(&key);
    let _ = std::fs::remove_file(&cert);
    Ok(p12)
}

/// Packages the program's shared library (apk_root/lib/<abi>/libtheseus.so) as the APK `out`: a
/// manifest that starts android.app.NativeActivity with that library, compiled by aapt2 from the
/// build-tools of the SDK; the library stored uncompressed and page-aligned by zipalign, and signed
/// with the debug key. The package has no Java code, so no dex and no Gradle.
fn android_package(work: &Path, out: &Path, t: Target) -> Result<(), String> {
    let work = std::path::absolute(work).map_err(|e| format!("{}: {e}", work.display()))?;
    let out = std::path::absolute(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let sdk = android_sdk()?;
    let bt = newest_with(&sdk.join("build-tools"), "aapt2")?;
    let tool = |name: &str| -> Result<PathBuf, String> {
        let p = bt.join(name);
        if p.is_file() { Ok(p) } else { Err(format!("{}: missing from the build-tools", p.display())) }
    };
    let (aapt2, zipalign, apksigner) = (tool("aapt2")?, tool("zipalign")?, tool("apksigner")?);
    let jar = newest_with(&sdk.join("platforms"), "android.jar")?.join("android.jar");
    let key = android_debug_key()?;

    let dir = work.join("apk");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let manifest = dir.join("AndroidManifest.xml");
    std::fs::write(&manifest, android_manifest()).map_err(|e| format!("{}: {e}", manifest.display()))?;
    let (base, aligned) = (dir.join("base.apk"), dir.join("aligned.apk"));
    for stale in [&base, &aligned, &out] {
        let _ = std::fs::remove_file(stale);
    }
    run_tool(
        Command::new(&aapt2)
            .arg("link")
            .arg("-o")
            .arg(&base)
            .arg("--manifest")
            .arg(&manifest)
            .arg("-I")
            .arg(&jar)
            .args(["--min-sdk-version", &ANDROID_API.to_string(), "--target-sdk-version", "34"]),
    )?;
    // The library is stored, not deflated: zipalign can only page-align stored entries.
    run_tool(
        Command::new("zip").current_dir(apk_root(&work)).arg("-q").arg("-X").arg("-0").arg("-r").arg(&base).arg("lib"),
    )?;
    run_tool(Command::new(&zipalign).args(["-f", "-P", "16", "4"]).arg(&base).arg(&aligned))?;
    run_quiet(
        Command::new(&apksigner)
            .args(["sign", "--ks-type", "PKCS12", "--ks-key-alias", "theseus", "--ks-pass", "pass:android"])
            .args(["--key-pass", "pass:android", "--ks"])
            .arg(&key)
            .arg("--out")
            .arg(&out)
            .arg(&aligned),
    )?;
    run_tool(Command::new(&apksigner).arg("verify").arg(&out))?;
    eprintln!("theseus: {} is {APK_PACKAGE} for {}", out.display(), t.name());
    Ok(())
}

/// The APK's manifest: a debuggable package with no code, whose one activity is NativeActivity,
/// loading the library named theseus (lib/<abi>/libtheseus.so). Debuggable, so that run-as can read
/// the program's output files (tools/difftest.py).
fn android_manifest() -> String {
    format!(
        r#"<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android" package="{APK_PACKAGE}"
    android:versionCode="1" android:versionName="1.0">
  <uses-sdk android:minSdkVersion="{ANDROID_API}" android:targetSdkVersion="34"/>
  <application android:label="Theseus guest" android:hasCode="false" android:debuggable="true">
    <activity android:name="android.app.NativeActivity" android:exported="true">
      <meta-data android:name="android.app.lib_name" android:value="theseus"/>
    </activity>
  </application>
</manifest>
"#
    )
}

#[test]
fn package_and_payload_share_data_directory() {
    assert_eq!(Target::Ps4Pkg.data_name("test.v1.pkg").unwrap(), Target::Ps4.data_name("test.v1").unwrap());
    assert_eq!(Target::Ps4.data_name("test.pkg").unwrap(), "test.pkg");
    for bad in ["test", ".pkg", "..pkg", "...pkg"] {
        assert!(Target::Ps4Pkg.data_name(bad).is_err());
    }
}

#[test]
fn package_moves_modules_and_original_roots_together() {
    use switch1::title::{CODE_BASE, Title};
    let module = |name: &str| switch1::nso::Nso {
        name: name.into(),
        build_id: [0; 32],
        segments: [(0, vec![0; 16]), (0x1000, vec![0; 8]), (0x2000, vec![0; 8])],
        bss_size: 0,
    };
    let mut title = Title {
        program_id: 0,
        npdm: vec![],
        modules: vec![(CODE_BASE, module("rtld")), (CODE_BASE + 0x3000, module("main"))],
    };
    place_modules(&mut title.modules, Target::Ps4);
    assert_eq!(title.image().entry, CODE_BASE);
    place_modules(&mut title.modules, Target::Ps4Pkg);
    let img = title.image();
    assert_eq!(img.entry, 0x4000_0000);
    assert_eq!(title.runtime_image().entry, img.entry);
    let mut roots = [CODE_BASE + 0x3004, img.entry + 8, CODE_BASE + 0x1000, u64::MAX];
    package_roots(&img, &mut roots);
    assert_eq!(roots, [img.entry + 0x3004, img.entry + 8, CODE_BASE + 0x1000, u64::MAX]);
}

#[cfg(test)]
mod romfs_cache_tests {
    use super::{promote_romfs, reject_same_input};
    use std::io::Write;
    use std::path::PathBuf;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let p = std::env::temp_dir().join(format!(
                "theseus-romfs-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn extraction_failure_preserves_cached_image_and_stamp() {
        let dir = TempDir::new();
        let out = dir.0.join("romfs.bin");
        let stamp = dir.0.join("romfs.bin.stamp");
        std::fs::write(&out, b"old image").unwrap();
        std::fs::write(&stamp, b"old stamp").unwrap();

        let result = promote_romfs(&out, &stamp, "new stamp", 9, |mut f| {
            f.write_all(b"partial").map_err(|e| e.to_string())?;
            Err("synthetic extraction error".into())
        });

        assert!(result.unwrap_err().contains("synthetic extraction error"));
        let short =
            promote_romfs(&out, &stamp, "new stamp", 9, |mut f| f.write_all(b"short").map_err(|e| e.to_string()));
        assert!(short.unwrap_err().contains("does not match expected"));
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 2);
        assert_eq!(std::fs::read(&out).unwrap(), b"old image");
        assert_eq!(std::fs::read(&stamp).unwrap(), b"old stamp");
    }

    #[test]
    fn successful_extraction_promotes_image_and_stamp() {
        let dir = TempDir::new();
        let out = dir.0.join("romfs.bin");
        let stamp = dir.0.join("romfs.bin.stamp");
        std::fs::write(&out, b"old image").unwrap();
        std::fs::write(&stamp, b"old stamp").unwrap();

        promote_romfs(&out, &stamp, "new stamp", 9, |mut f| f.write_all(b"new image").map_err(|e| e.to_string()))
            .unwrap();

        assert_eq!(std::fs::read(&out).unwrap(), b"new image");
        assert_eq!(std::fs::read_to_string(&stamp).unwrap(), "new stamp");
    }

    #[test]
    fn base_and_update_must_be_distinct_files() {
        let dir = TempDir::new();
        let base = dir.0.join("base.nsp");
        #[cfg(unix)]
        let alias = dir.0.join("alias.nsp");
        std::fs::write(&base, b"synthetic").unwrap();
        assert!(reject_same_input(&base, &base).is_err());
        #[cfg(unix)]
        std::fs::hard_link(&base, &alias).unwrap();
        #[cfg(unix)]
        assert!(reject_same_input(&base, &alias).unwrap_err().contains("same file"));
    }
}
