use std::collections::HashSet;

use rayon::prelude::*;

use crate::color::{LUMA_WEIGHT, Oklab, oklab_to_srgb, srgb_to_oklab};
use crate::grid::{OklabGrid, Palette};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}

pub fn compute_importance_weights(grid: &OklabGrid) -> Vec<f32> {
    let w = grid.width as usize;
    let h = grid.height as usize;
    let mut grads = vec![0.0_f32; w * h];
    let mut max_grad = 0.0_f32;

    let sample_l = |x: isize, y: isize| -> f32 {
        let cx = x.clamp(0, w as isize - 1) as usize;
        let cy = y.clamp(0, h as isize - 1) as usize;
        grid.pixels[cy * w + cx].l
    };

    for y in 0..h {
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let tl = sample_l(xi - 1, yi - 1);
            let t = sample_l(xi, yi - 1);
            let tr = sample_l(xi + 1, yi - 1);
            let l = sample_l(xi - 1, yi);
            let r = sample_l(xi + 1, yi);
            let bl = sample_l(xi - 1, yi + 1);
            let b = sample_l(xi, yi + 1);
            let br = sample_l(xi + 1, yi + 1);
            let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
            let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
            let mag = gx.hypot(gy);
            grads[y * w + x] = mag;
            if mag > max_grad {
                max_grad = mag;
            }
        }
    }

    let inv_max = if max_grad > 1.0e-6 {
        1.0 / max_grad
    } else {
        0.0
    };
    grid.pixels
        .iter()
        .zip(grads)
        .map(|(px, g)| 1.0 + 2.5 * px.chroma() + 1.5 * (g * inv_max))
        .collect()
}

pub fn extract_palette(grid: &OklabGrid, colors: u16) -> Palette {
    let weights = compute_importance_weights(grid);
    extract_palette_weighted(&grid.pixels, &weights, colors)
}

pub fn extract_palette_weighted(pixels: &[Oklab], weights: &[f32], colors: u16) -> Palette {
    let k = usize::from(colors.max(1));
    let mut unique_set = HashSet::new();
    let mut unique_rgb = Vec::new();
    for &px in pixels {
        let rgb = oklab_to_srgb(px);
        if unique_set.insert(rgb) {
            unique_rgb.push(rgb);
            if unique_rgb.len() > k {
                break;
            }
        }
    }
    if unique_rgb.len() <= k {
        unique_rgb.sort_unstable();
        return Palette::from_rgb(unique_rgb).expect("non-empty unique palette");
    }

    let pts: Vec<[f32; 3]> = pixels.iter().map(|p| p.weighted(LUMA_WEIGHT)).collect();
    let n = pts.len();
    let mut rng = SplitMix64(0x9e37_79b9_7f4a_7c15);

    let mut centroids = Vec::with_capacity(k);
    let first_idx = sample_weighted_index(&mut rng, weights);
    centroids.push(pts[first_idx]);

    let mut min_d2: Vec<f32> = pts
        .par_iter()
        .map(|p| dist_sq_3(*p, centroids[0]))
        .collect();

    for _ in 1..k {
        let weighted_d2: Vec<f32> = min_d2.iter().zip(weights).map(|(&d2, &w)| d2 * w).collect();
        let next_idx = sample_weighted_index(&mut rng, &weighted_d2);
        let c = pts[next_idx];
        centroids.push(c);
        min_d2.par_iter_mut().zip(&pts).for_each(|(d2, p)| {
            let new_d2 = dist_sq_3(*p, c);
            if new_d2 < *d2 {
                *d2 = new_d2;
            }
        });
    }

    let mut labels = vec![0_u16; n];
    for _ in 0..25 {
        labels
            .par_iter_mut()
            .zip(min_d2.par_iter_mut())
            .zip(&pts)
            .for_each(|((label, d2_out), p)| {
                let mut best_idx = 0_u16;
                let mut best_d2 = f32::INFINITY;
                for (ci, c) in centroids.iter().enumerate() {
                    let d2 = dist_sq_3(*p, *c);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_idx = ci as u16;
                    }
                }
                *label = best_idx;
                *d2_out = best_d2;
            });

        // Accumulate sequentially in f64 for bit-exact determinism across thread counts.
        let mut sums = vec![[0.0_f64; 3]; k];
        let mut w_sums = vec![0.0_f64; k];
        for ((&label, p), &w) in labels.iter().zip(&pts).zip(weights) {
            let ci = usize::from(label);
            let wf = f64::from(w);
            w_sums[ci] += wf;
            sums[ci][0] += f64::from(p[0]) * wf;
            sums[ci][1] += f64::from(p[1]) * wf;
            sums[ci][2] += f64::from(p[2]) * wf;
        }

        let mut max_move_sq = 0.0_f32;
        let mut new_centroids = centroids.clone();
        let mut empty_clusters = Vec::new();
        for ci in 0..k {
            if w_sums[ci] > 1.0e-8 {
                let inv = 1.0 / w_sums[ci];
                let nc = [
                    (sums[ci][0] * inv) as f32,
                    (sums[ci][1] * inv) as f32,
                    (sums[ci][2] * inv) as f32,
                ];
                let mv = dist_sq_3(nc, centroids[ci]);
                if mv > max_move_sq {
                    max_move_sq = mv;
                }
                new_centroids[ci] = nc;
            } else {
                empty_clusters.push(ci);
            }
        }

        if !empty_clusters.is_empty() {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| min_d2[b].total_cmp(&min_d2[a]));
            for (slot, ci) in empty_clusters.into_iter().enumerate() {
                new_centroids[ci] = pts[order[slot % n]];
            }
            max_move_sq = f32::INFINITY;
        }

        centroids = new_centroids;
        if max_move_sq < 1.0e-10 {
            break;
        }
    }

    let mut seen = HashSet::new();
    let mut final_rgb = Vec::with_capacity(k);
    for c in centroids {
        let lab = Oklab {
            l: c[0] / LUMA_WEIGHT,
            a: c[1],
            b: c[2],
        };
        let rgb = oklab_to_srgb(lab);
        if seen.insert(rgb) {
            final_rgb.push(rgb);
        }
    }
    // Sort by Oklab L then chroma so palette order is clean and canonical.
    final_rgb.sort_by(|&a, &b| {
        let la = srgb_to_oklab(a);
        let lb = srgb_to_oklab(b);
        la.l.total_cmp(&lb.l)
            .then_with(|| la.a.total_cmp(&lb.a))
            .then_with(|| la.b.total_cmp(&lb.b))
    });
    Palette::from_rgb(final_rgb).expect("quantized palette is non-empty")
}

#[inline]
fn dist_sq_3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    d0 * d0 + d1 * d1 + d2 * d2
}

fn sample_weighted_index(rng: &mut SplitMix64, weights: &[f32]) -> usize {
    let total: f64 = weights.iter().map(|&w| f64::from(w.max(0.0))).sum();
    if total <= 1.0e-12 {
        return (rng.next_u64() as usize) % weights.len();
    }
    let target = rng.next_f64() * total;
    let mut acc = 0.0_f64;
    for (i, &w) in weights.iter().enumerate() {
        acc += f64::from(w.max(0.0));
        if acc >= target {
            return i;
        }
    }
    weights.len() - 1
}

#[cfg(test)]
mod tests {
    use crate::color::srgb_to_oklab;
    use crate::grid::OklabGrid;

    use super::extract_palette;

    #[test]
    fn saliency_weighting_preserves_small_vivid_accent_color() {
        let bg = srgb_to_oklab([180, 180, 180]);
        let accent = srgb_to_oklab([240, 30, 30]);
        let mut pixels = Vec::with_capacity(32 * 32);
        for y in 0..32 {
            for x in 0..32 {
                if (14..18).contains(&x) && (14..18).contains(&y) {
                    pixels.push(accent);
                } else {
                    let delta = ((x + y) % 5) as f32 * 0.01;
                    pixels.push(crate::color::Oklab {
                        l: (bg.l + delta).clamp(0.0, 1.0),
                        a: bg.a,
                        b: bg.b,
                    });
                }
            }
        }
        let grid = OklabGrid {
            width: 32,
            height: 32,
            pixels,
        };
        let pal = extract_palette(&grid, 4);
        assert!(
            pal.colors_lab
                .iter()
                .any(|c| c.distance_sq(accent).sqrt() < 0.08),
            "palette={:?}",
            pal.colors_rgb
        );
    }
}
