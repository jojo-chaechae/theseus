//! Build-time shader extraction driver: source-pack shader extractors (producing SPIR-V via
//! `switch1_gpu::extract`) into the core [`shaders::Store`].

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use shaders::Store;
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
