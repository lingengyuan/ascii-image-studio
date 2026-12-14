use rayon::prelude::*;

use crate::color::{LUMA_WEIGHT, Oklab};
use crate::config::DitherMode;
use crate::grid::{OklabGrid, Palette};

const BAYER_4_RAW: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

const BLUE_NOISE_16_RAW: [[u8; 16]; 16] = [
    [
        0, 217, 35, 55, 247, 1, 199, 90, 68, 209, 2, 114, 33, 241, 188, 87,
    ],
    [
        169, 131, 96, 204, 160, 125, 43, 225, 157, 51, 250, 78, 213, 62, 120, 207,
    ],
    [
        73, 228, 14, 115, 77, 216, 177, 15, 118, 192, 94, 174, 141, 10, 159, 47,
    ],
    [
        31, 147, 183, 238, 26, 53, 101, 143, 233, 24, 132, 40, 237, 184, 92, 243,
    ],
    [
        194, 105, 59, 166, 133, 193, 251, 80, 58, 167, 222, 69, 108, 20, 219, 123,
    ],
    [
        3, 252, 38, 83, 224, 4, 161, 36, 208, 111, 5, 198, 136, 57, 152, 79,
    ],
    [
        179, 126, 214, 153, 106, 66, 122, 182, 91, 242, 154, 84, 253, 170, 211, 45,
    ],
    [
        146, 95, 16, 185, 32, 245, 205, 17, 145, 54, 27, 189, 41, 11, 110, 232,
    ],
    [
        61, 203, 75, 235, 135, 46, 156, 76, 215, 130, 230, 103, 127, 202, 88, 29,
    ],
    [
        246, 162, 49, 117, 172, 93, 226, 112, 22, 178, 71, 168, 56, 227, 140, 186,
    ],
    [
        6, 104, 220, 21, 200, 7, 63, 190, 248, 97, 8, 210, 150, 18, 74, 119,
    ],
    [
        42, 138, 181, 81, 254, 134, 164, 34, 144, 48, 236, 116, 37, 255, 173, 218,
    ],
    [
        89, 239, 64, 158, 39, 107, 234, 85, 121, 201, 163, 82, 191, 102, 60, 155,
    ],
    [
        28, 196, 12, 124, 212, 70, 195, 13, 221, 65, 19, 137, 223, 9, 128, 206,
    ],
    [
        113, 171, 100, 231, 25, 175, 50, 149, 180, 98, 240, 44, 72, 176, 229, 52,
    ],
    [
        249, 67, 148, 187, 86, 139, 109, 244, 30, 129, 165, 197, 151, 99, 23, 142,
    ],
];

const MAX_DITHER_PALETTE_GAP: f32 = 0.28;
const ORPHAN_CONTRAST_THRESHOLD_SQ: f32 = 0.14 * 0.14;

#[inline]
fn threshold_value(mode: DitherMode, x: usize, y: usize) -> f32 {
    match mode {
        DitherMode::None => 1.0,
        DitherMode::Bayer4 => (f32::from(BAYER_4_RAW[y & 3][x & 3]) + 0.5) / 16.0,
        DitherMode::BlueNoise16 => (f32::from(BLUE_NOISE_16_RAW[y & 15][x & 15]) + 0.5) / 256.0,
    }
}

pub fn temporal_smooth_working(current: &OklabGrid, prev: &OklabGrid, stability: f32) -> OklabGrid {
    if stability <= 0.0
        || current.width != prev.width
        || current.height != prev.height
        || current.pixels.len() != prev.pixels.len()
    {
        return current.clone();
    }
    let motion_gate = 0.045 * stability;
    let max_alpha = 0.35 * stability;
    let pixels = current
        .pixels
        .par_iter()
        .zip(&prev.pixels)
        .map(|(&cur, &prv)| {
            let delta = cur.weighted_distance_sq(prv, LUMA_WEIGHT).sqrt();
            if delta >= motion_gate {
                cur
            } else {
                let t = 1.0 - (delta / motion_gate);
                let alpha = max_alpha * t * t;
                let inv = 1.0 - alpha;
                Oklab {
                    l: cur.l * inv + prv.l * alpha,
                    a: cur.a * inv + prv.a * alpha,
                    b: cur.b * inv + prv.b * alpha,
                }
            }
        })
        .collect();
    OklabGrid {
        width: current.width,
        height: current.height,
        pixels,
    }
}

pub fn quantize(
    grid: &OklabGrid,
    palette: &Palette,
    dither: DitherMode,
    strength: f32,
) -> Vec<u16> {
    quantize_temporal(grid, palette, dither, strength, None, 0.0)
}

pub fn quantize_temporal(
    grid: &OklabGrid,
    palette: &Palette,
    dither: DitherMode,
    strength: f32,
    prev_indices: Option<&[u16]>,
    hysteresis: f32,
) -> Vec<u16> {
    let w = grid.width as usize;
    let h = grid.height as usize;
    let pal_w: Vec<[f32; 3]> = palette
        .colors_lab
        .iter()
        .map(|c| c.weighted(LUMA_WEIGHT))
        .collect();
    let use_dither = dither != DitherMode::None && strength > 0.0 && pal_w.len() >= 2;
    let prev_slice = prev_indices.filter(|p| p.len() == w * h && hysteresis > 0.0);

    let mut out = vec![0_u16; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let src_row = &grid.pixels[y * w..(y + 1) * w];
        let prev_row = prev_slice.map(|p| &p[y * w..(y + 1) * w]);
        for (x, (px, dst)) in src_row.iter().zip(out_row.iter_mut()).enumerate() {
            let p = px.weighted(LUMA_WEIGHT);
            let mut idx1 = 0_u16;
            let mut d1 = f32::INFINITY;
            let mut idx2 = 0_u16;
            let mut d2 = f32::INFINITY;

            for (ci, c) in pal_w.iter().enumerate() {
                let dl = p[0] - c[0];
                let da = p[1] - c[1];
                let db = p[2] - c[2];
                let dist_sq = dl * dl + da * da + db * db;
                if dist_sq < d1 {
                    d2 = d1;
                    idx2 = idx1;
                    d1 = dist_sq;
                    idx1 = ci as u16;
                } else if dist_sq < d2 {
                    d2 = dist_sq;
                    idx2 = ci as u16;
                }
            }

            let cand_idx = if !use_dither {
                idx1
            } else {
                let c1 = pal_w[usize::from(idx1)];
                let c2 = pal_w[usize::from(idx2)];
                let v = [c2[0] - c1[0], c2[1] - c1[1], c2[2] - c1[2]];
                let v_dot = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                let dist12 = v_dot.sqrt();
                if dist12 > MAX_DITHER_PALETTE_GAP {
                    idx1
                } else {
                    let proj =
                        ((p[0] - c1[0]) * v[0] + (p[1] - c1[1]) * v[1] + (p[2] - c1[2]) * v[2])
                            / (v_dot + 1.0e-8);
                    let t = proj.clamp(0.0, 0.5);
                    let p_swap = ((t - 0.5 * (1.0 - strength)) / strength).clamp(0.0, 0.5);
                    if threshold_value(dither, x, y) < p_swap {
                        idx2
                    } else {
                        idx1
                    }
                }
            };

            *dst = if let Some(prow) = prev_row {
                let prev_idx = prow[x];
                if prev_idx != cand_idx && usize::from(prev_idx) < pal_w.len() {
                    let c_cand = pal_w[usize::from(cand_idx)];
                    let c_prev = pal_w[usize::from(prev_idx)];
                    let d_cand = dist_sq_3(p, c_cand).sqrt();
                    let d_prev = dist_sq_3(p, c_prev).sqrt();
                    if d_prev <= d_cand + hysteresis {
                        prev_idx
                    } else {
                        cand_idx
                    }
                } else {
                    cand_idx
                }
            } else {
                cand_idx
            };
        }
    });
    out
}

#[inline]
fn dist_sq_3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

/// Removes low-contrast 1x1 speckles while preserving high-contrast catchlights and outlines.
pub fn orphan_cleanup(indices: &[u16], grid: &OklabGrid, palette: &Palette) -> Vec<u16> {
    let w = grid.width as usize;
    let h = grid.height as usize;
    let mut out = vec![0_u16; w * h];

    out.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        for (x, dst) in out_row.iter_mut().enumerate() {
            let idx = y * w + x;
            let cur = indices[idx];
            let mut nbs = [0_u16; 4];
            let mut nb_len = 0_usize;
            if y > 0 {
                nbs[nb_len] = indices[(y - 1) * w + x];
                nb_len += 1;
            }
            if y + 1 < h {
                nbs[nb_len] = indices[(y + 1) * w + x];
                nb_len += 1;
            }
            if x > 0 {
                nbs[nb_len] = indices[y * w + (x - 1)];
                nb_len += 1;
            }
            if x + 1 < w {
                nbs[nb_len] = indices[y * w + (x + 1)];
                nb_len += 1;
            }

            let active = &nbs[..nb_len];
            if active.contains(&cur) || active.is_empty() {
                *dst = cur;
                continue;
            }

            let mut best_nb = active[0];
            let mut best_count = 0_usize;
            let mut best_dist = f32::INFINITY;
            let px_lab = grid.pixels[idx];

            for &cand in active {
                let count = active.iter().filter(|&&n| n == cand).count();
                let dist = palette.colors_lab[usize::from(cand)].distance_sq(px_lab);
                if count > best_count
                    || (count == best_count
                        && (dist < best_dist || (dist == best_dist && cand < best_nb)))
                {
                    best_count = count;
                    best_dist = dist;
                    best_nb = cand;
                }
            }

            let gap_sq = palette.colors_lab[usize::from(cur)]
                .distance_sq(palette.colors_lab[usize::from(best_nb)]);
            *dst = if gap_sq < ORPHAN_CONTRAST_THRESHOLD_SQ {
                best_nb
            } else {
                cur
            };
        }
    });

    out
}

#[cfg(test)]
mod tests {
    use crate::color::srgb_to_oklab;
    use crate::config::DitherMode;
    use crate::grid::{OklabGrid, Palette};

    use super::{orphan_cleanup, quantize, quantize_temporal, temporal_smooth_working};
    use crate::color::Oklab;

    #[test]
    fn exact_palette_match_produces_zero_dither_speckles() {
        let pal = Palette::from_rgb(vec![[40, 80, 120], [200, 190, 180]]).unwrap();
        let grid = OklabGrid {
            width: 8,
            height: 8,
            pixels: vec![pal.colors_lab[0]; 64],
        };
        let indices = quantize(&grid, &pal, DitherMode::Bayer4, 0.45);
        assert!(indices.iter().all(|&i| i == 0));
    }

    #[test]
    fn orphan_cleanup_removes_low_contrast_speckle_but_keeps_eye_catchlight() {
        let bg = [100, 100, 100];
        let close = [110, 110, 110];
        let bright = [250, 250, 250];
        let pal = Palette::from_rgb(vec![bg, close, bright]).unwrap();
        let mut indices = vec![0_u16; 5 * 5];
        indices[6] = 1; // low-contrast speckle at (1, 1) -> removed
        indices[3 * 5 + 3] = 2; // high-contrast catchlight at (3, 3) -> kept
        let pixels: Vec<_> = indices
            .iter()
            .map(|&i| pal.colors_lab[usize::from(i)])
            .collect();
        let grid = OklabGrid {
            width: 5,
            height: 5,
            pixels,
        };
        let cleaned = orphan_cleanup(&indices, &grid, &pal);
        assert_eq!(cleaned[6], 0);
        assert_eq!(cleaned[3 * 5 + 3], 2);
        let _ = srgb_to_oklab(bg);
    }

    #[test]
    fn temporal_smooth_damps_tiny_noise_and_preserves_large_motion() {
        let base = Oklab {
            l: 0.5,
            a: 0.0,
            b: 0.0,
        };
        let noisy = Oklab {
            l: 0.505,
            a: 0.0,
            b: 0.0,
        };
        let jumped = Oklab {
            l: 0.85,
            a: 0.0,
            b: 0.0,
        };
        let prev = OklabGrid {
            width: 2,
            height: 1,
            pixels: vec![base, base],
        };
        let cur = OklabGrid {
            width: 2,
            height: 1,
            pixels: vec![noisy, jumped],
        };
        let out = temporal_smooth_working(&cur, &prev, 0.5);
        assert!(out.pixels[0].l < noisy.l && out.pixels[0].l > base.l);
        assert_eq!(out.pixels[1].l, jumped.l);
    }

    #[test]
    fn quantize_temporal_holds_previous_index_within_hysteresis_and_switches_outside() {
        let c0 = [100, 100, 100];
        let c1 = [130, 130, 130];
        let pal = Palette::from_rgb(vec![c0, c1]).unwrap();
        let mid_slightly_c1 = Oklab {
            l: 0.5 * (pal.colors_lab[0].l + pal.colors_lab[1].l) + 0.002,
            a: 0.0,
            b: 0.0,
        };
        let clearly_c1 = pal.colors_lab[1];
        let grid = OklabGrid {
            width: 2,
            height: 1,
            pixels: vec![mid_slightly_c1, clearly_c1],
        };
        let prev = vec![0_u16, 0_u16];
        let res = quantize_temporal(&grid, &pal, DitherMode::None, 0.0, Some(&prev), 0.02);
        assert_eq!(res[0], 0);
        assert_eq!(res[1], 1);
    }
}
