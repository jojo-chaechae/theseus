//! Build-time shader extraction and target compilation driver.
//!
//! Connects source-pack shader extractors (producing SPIR-V via `switch1_gpu::extract`) to the
//! core [`shaders::Store`] and invokes target-specific offline compilers (such as `opengnm-psbc`
//! for PS4).

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use shaders::{Store, sha256_prefix16};

use crate::Target;

/// Maximum RomFS entry size scanned into memory for shader containers (256 MiB).
const MAX_ROMFS_ENTRY: u64 = 256 << 20;

/// Extracts and translates AOT shaders for `pack` into `store_dir`, reusing `aot.stamp` when valid.
pub fn extract(
    pack: &str,
    img: &image::Image,
    romfs_bin: Option<&Path>,
    store_dir: &Path,
    stamp_key: &str,
) -> Result<(), String> {
    if pack != "switch1" {
        return Ok(());
    }
    let stamp_path = store_dir.join("aot.stamp");
    if store_dir.join("spv").is_dir() && fs::read_to_string(&stamp_path).is_ok_and(|s| s == stamp_key) {
        return Ok(());
    }

    let mut collector = switch1_gpu::extract::Collector::new();
    for seg in &img.segments {
        collector.scan_blob(&format!("exefs@{:#x}", seg.vaddr), &seg.data);
    }

    if let Some(romfs_path) = romfs_bin
        && romfs_path.is_file()
    {
        let mut f = File::open(romfs_path).map_err(|e| format!("{}: {e}", romfs_path.display()))?;
        let entries = switch1::romfs::RomFs::files_in_image(&mut f).map_err(|e| e.to_string())?;
        for (name, off, size) in entries {
            if size == 0 || size > MAX_ROMFS_ENTRY {
                continue;
            }
            f.seek(SeekFrom::Start(off)).map_err(|e| format!("{}: {e}", romfs_path.display()))?;
            let mut buf = vec![0u8; size as usize];
            f.read_exact(&mut buf).map_err(|e| format!("{}: {name}: {e}", romfs_path.display()))?;
            collector.scan_blob(&name, &buf);
        }
    }

    let programs = collector.translate_all();
    let store = Store::new(store_dir);
    let stats = store.insert_all(&programs).map_err(|e| format!("{}: {e}", store_dir.display()))?;
    let _ = fs::write(&stamp_path, stamp_key);
    let r = &collector.report;
    eprintln!(
        "theseus: shaders: scanned {} blobs, {} unique -> {} SPIR-V ({} new, {} unsupported/failed)",
        r.blobs_scanned, r.raw_unique, stats.unique_spirv, stats.written_spirv, r.failed
    );
    if r.zstd_skipped > 0 {
        eprintln!("theseus: warning: skipped {} zstd-compressed assets (`zstd` not in PATH)", r.zstd_skipped);
    }
    Ok(())
}

/// Runs target-specific offline shader compilation over `<store_dir>/spv/*.spv`.
pub fn compile_target(target: Target, store_dir: &Path) -> Result<(), String> {
    if !target.is_ps4() {
        return Ok(());
    }
    let store = Store::new(store_dir);
    let spvs = store.list_spv().map_err(|e| format!("{}: {e}", store_dir.display()))?;
    if spvs.is_empty() {
        return Ok(());
    }
    let Some(psbc) = find_psbc() else {
        eprintln!(
            "theseus: shaders: {} SPIR-V modules wait for `psbc` ([tools] psbc in local.toml or THESEUS_PSBC)",
            spvs.len()
        );
        return Ok(());
    };
    let psbc_bytes = fs::read(&psbc).map_err(|e| format!("{}: {e}", psbc.display()))?;
    let compiler_id = format!("{}\n", sha256_prefix16(&psbc_bytes));
    let stamp_path = store_dir.join("compiler");
    let compiler_changed = fs::read_to_string(&stamp_path).is_ok_and(|s| s != compiler_id);
    if compiler_changed {
        for mode in ["base", "neo"] {
            if let Ok(entries) = fs::read_dir(store_dir.join(mode)) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.extension().is_some_and(|x| x == "sb") {
                        let _ = fs::remove_file(p);
                    }
                }
            }
        }
    }
    fs::write(&stamp_path, &compiler_id).map_err(|e| format!("{}: {e}", stamp_path.display()))?;

    let modes = [("base", "-4"), ("neo", "-n")];
    for (mode, _) in modes {
        fs::create_dir_all(store_dir.join(mode)).map_err(|e| format!("{}: {e}", store_dir.display()))?;
    }

    let mut jobs = Vec::new();
    for (hash, stage, spv_path) in spvs {
        for (mode, flag) in modes {
            let sb = store_dir.join(mode).join(format!("{hash:016x}.{}.sb", stage.as_str()));
            if !sb.exists() {
                jobs.push((flag, stage.as_str(), spv_path.clone(), sb));
            }
        }
    }
    if jobs.is_empty() {
        return Ok(());
    }

    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len());
    let next = AtomicUsize::new(0);
    let made = AtomicUsize::new(0);
    let failed = Mutex::new(Vec::<String>::new());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some((flag, stage, spv, sb)) = jobs.get(idx) else { break };
                    let res = Command::new(&psbc).args([*flag, "-s", *stage, "-f"]).arg(spv).arg("-o").arg(sb).output();
                    match res {
                        Ok(o) if o.status.success() => {
                            made.fetch_add(1, Ordering::Relaxed);
                        }
                        Ok(o) => {
                            let _ = fs::remove_file(sb);
                            let err_text = String::from_utf8_lossy(&o.stderr);
                            let line = err_text.lines().last().unwrap_or("failed").trim().to_string();
                            failed.lock().unwrap().push(format!("{}: {line}", spv.display()));
                        }
                        Err(e) => {
                            let _ = fs::remove_file(sb);
                            failed.lock().unwrap().push(format!("{}: {e}", spv.display()));
                        }
                    }
                }
            });
        }
    });

    let failed = failed.into_inner().unwrap();
    eprintln!("theseus: shaders: compiled {} ps4 binaries, {} failed", made.load(Ordering::Relaxed), failed.len());
    for msg in failed.iter().take(10) {
        eprintln!("  {msg}");
    }
    if failed.len() > 10 {
        eprintln!("  ... and {} more", failed.len() - 10);
    }
    Ok(())
}

/// Locates `opengnm-psbc` via `THESEUS_PSBC` or `[tools] psbc` in `local.toml`.
fn find_psbc() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("THESEUS_PSBC").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(p);
        return p.is_file().then_some(p);
    }
    static CACHED: OnceLock<Option<PathBuf>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local.toml");
            let text = fs::read_to_string(local).ok()?;
            parse_local_tools_psbc(&text)
        })
        .clone()
}

fn parse_local_tools_psbc(toml_text: &str) -> Option<PathBuf> {
    let mut in_tools = false;
    for raw in toml_text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_tools = line == "[tools]";
            continue;
        }
        if in_tools
            && let Some((k, v)) = line.split_once('=')
            && k.trim() == "psbc"
        {
            let val = v.trim().trim_matches('"').trim_matches('\'');
            let p = if let Some(rest) = val.strip_prefix("~/") {
                std::env::var_os("HOME").map(|h| PathBuf::from(h).join(rest))?
            } else {
                PathBuf::from(val)
            };
            return p.is_file().then_some(p);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_psbc_from_tools_section() {
        let dir = std::env::temp_dir().join(format!("theseus-cli-psbc-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let bin = dir.join("fake-psbc");
        fs::write(&bin, b"ok").unwrap();
        let toml = format!("[paths]\npsbc = \"/nope\"\n[tools]\n# comment\npsbc = \"{}\"\n", bin.display());
        assert_eq!(parse_local_tools_psbc(&toml).as_deref(), Some(bin.as_path()));
        let _ = fs::remove_dir_all(&dir);
    }
}
