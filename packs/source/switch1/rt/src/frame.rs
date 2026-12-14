//! Validate the queued surface before either display path reads the guest buffer.
use crate::{fatal, gpu};
use switch1_gpu::surface;

const LAYOUT_PITCH: u32 = 1;
const LAYOUT_BLOCK_LINEAR: u32 = 3;
const FORMAT_A8B8G8R8: u64 = 0x1_0053_2120;

/// Shows one frame: the `crop` (left, top, right, bottom; all zero for the whole surface) of
/// `size` bytes of guest memory at `mem` holding a `width` x `height` surface with rows of `pitch`
/// bytes, laid out as `layout` (an NvGraphicBuffer's layout field). `transform` is the buffer
/// transform the title queued it with: 0, or 2 to show it upside down.
///
/// # Safety
/// `mem` points to `size` readable bytes, `crop` to four i32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn switch1_display_frame(
    mem: *const u8,
    size: u64,
    width: u32,
    height: u32,
    pitch: u32,
    layout: u32,
    block_height_log2: u32,
    format: u64,
    crop: *const i32,
    transform: u32,
) {
    if width == 0
        || height == 0
        || width > 16384
        || height > 16384
        || pitch > 1 << 20
        || (layout == LAYOUT_BLOCK_LINEAR && block_height_log2 > 5)
    {
        fatal(format!("invalid frame {width}x{height} pitch {pitch} block height {block_height_log2}"));
    }
    if !matches!(transform, 0 | 2) {
        fatal(format!("a frame queued with buffer transform {transform:#x} is not supported"));
    }
    let flip_v = transform == 2;
    if std::env::var_os("THESEUS_TRACE_PRESENT").is_some() {
        eprintln!("[present] {:#x} {width}x{height} pitch {pitch} layout {layout} crop {:?}", mem as usize, unsafe {
            std::slice::from_raw_parts(crop, 4)
        });
    }
    if format != FORMAT_A8B8G8R8 {
        fatal(format!("frames in color format {format:#x} are not supported"));
    }
    // SAFETY: the caller's four i32.
    let crop = unsafe { std::slice::from_raw_parts(crop, 4) };
    let (x, y, cw, ch) = match crop {
        [0, 0, 0, 0] => (0, 0, width as usize, height as usize),
        &[l, t, r, b] if 0 <= l && l < r && r as u32 <= width && 0 <= t && t < b && b as u32 <= height => {
            (l as usize, t as usize, (r - l) as usize, (b - t) as usize)
        }
        _ => fatal(format!("a frame cropped to {crop:?} of {width}x{height}")),
    };
    let (h, row) = (height as usize, width as usize * 4);
    let need = match layout {
        LAYOUT_PITCH => pitch as usize * (h - 1) + row,
        LAYOUT_BLOCK_LINEAR => surface::block_linear_size(pitch as usize, h, block_height_log2),
        _ => fatal(format!("frames in layout {layout} are not supported")),
    };
    if (pitch as usize) < row || need as u64 > size {
        fatal(format!("a {width}x{height} frame of pitch {pitch} does not fit its {size:#x} bytes"));
    }
    let read = |pixels: &mut Vec<u8>| {
        #[cfg(all(feature = "renderer", not(feature = "host")))]
        if gpu::read_frame(mem as usize, [x as u32, y as u32, cw as u32, ch as u32], flip_v, pixels) {
            return;
        }
        gpu::flush(mem as usize, need);
        // SAFETY: the caller's memory, `size` >= `need` bytes.
        let src = unsafe { std::slice::from_raw_parts(mem, need) };
        // Kept between frames: a new one each frame costs the console a page fault per 4 KiB.
        static WIDE: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        let mut wide = WIDE.lock().unwrap_or_else(|e| e.into_inner());
        let rows = match layout {
            LAYOUT_PITCH => src,
            _ => {
                wide.resize(pitch as usize * h, 0);
                surface::deswizzle(src, pitch as usize, h, block_height_log2, &mut wide);
                &wide[..]
            }
        };
        let out = cw * 4;
        pixels.resize(out * ch, 0);
        for (i, line) in pixels.chunks_exact_mut(out).enumerate() {
            let from = if flip_v { ch - 1 - i } else { i };
            line.copy_from_slice(&rows[(y + from) * pitch as usize + x * 4..][..out]);
        }
    };
    #[cfg(feature = "host")]
    crate::display::present(mem as usize, [x as u32, y as u32, cw as u32, ch as u32], flip_v, read);
    #[cfg(not(feature = "host"))]
    crate::portable::present(mem as usize, [x as u32, y as u32, cw as u32, ch as u32], flip_v, read);
}
