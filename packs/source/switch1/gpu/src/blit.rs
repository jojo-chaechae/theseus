//! CPU fallback for four-byte color copies. Coordinates are pixel edges.
#[derive(Clone, Copy)]
pub struct Area {
    pub width: usize,
    pub rect: [i32; 4],
}

impl Area {
    fn valid(self, len: usize) -> bool {
        let [x, y, u, v] = self.rect;
        self.width > 0
            && x != u
            && y != v
            && x.min(u) >= 0
            && y.min(v) >= 0
            && x.max(u) as usize <= self.width
            && y.max(v) as usize <= len / 4 / self.width
    }
}

pub fn copy(src: &[u8], a: Area, dst: &mut [u8], b: Area, linear: bool) -> bool {
    if !a.valid(src.len()) || !b.valid(dst.len()) {
        return false;
    }
    let [sx, sy, sr, sb] = a.rect;
    let [dx, dy, dr, db] = b.rect;
    if dr <= dx || db <= dy {
        return false;
    }
    let w = (dr - dx) as usize;
    let pixel = |x: i32, y: i32| (y as usize * a.width + x as usize) * 4;
    for y in dy..db {
        let start = ((y as usize * b.width) + dx as usize) * 4;
        let out = &mut dst[start..start + w * 4];
        if sr - sx == dr - dx && (sb - sy).abs() == db - dy {
            let at = pixel(sx, if sb > sy { sy + y - dy } else { sy - 1 - (y - dy) });
            out.copy_from_slice(&src[at..at + w * 4]);
            continue;
        }
        let coord = |i: i32, n: i32, l: i32, r: i32| {
            let p = l as f64 + (i as f64 + 0.5) * (r - l) as f64 / n as f64;
            if !linear {
                return (p.floor() as i32, p.floor() as i32, 0.);
            }
            let p = (p - 0.5).clamp(l.min(r) as f64, (l.max(r) - 1) as f64);
            (p.floor() as i32, p.ceil() as i32, p.fract())
        };
        let (v0, v1, fy) = coord(y - dy, db - dy, sy, sb);
        for (x, d) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (u0, u1, fx) = coord(x as i32, dr - dx, sx, sr);
            let at = pixel(u0, v0);
            if !linear {
                d.copy_from_slice(&src[at..at + 4]);
                continue;
            }
            for (k, c) in d.iter_mut().enumerate() {
                let row = |v| src[pixel(u0, v) + k] as f64 * (1. - fx) + src[pixel(u1, v) + k] as f64 * fx;
                *c = (row(v0) * (1. - fy) + row(v1) * fy).round() as u8;
            }
        }
    }
    true
}

#[test]
fn flipped_scaled_and_cropped() {
    let src = [0, 0, 0, 0, 100, 100, 100, 100, 60, 60, 60, 60, 80, 80, 80, 80];
    let a = Area { width: 2, rect: [0, 2, 2, 0] };
    let mut out = [7; 24];
    assert!(copy(&src, a, &mut out, Area { width: 3, rect: [1, 0, 3, 2] }, false));
    assert_eq!(&out[4..12], &src[8..]);
    assert_eq!(&out[16..], &src[..8]);
    assert_eq!(out[12], 7);
    assert!(copy(&src, a, &mut out, Area { width: 3, rect: [0, 0, 3, 1] }, true));
    assert_eq!([out[0], out[4], out[8]], [30, 60, 90]);
    assert!(!copy(&src, a, &mut out, Area { width: 3, rect: [0, 0, 4, 1] }, false));
}
