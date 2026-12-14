use rayon::prelude::*;

use crate::color::Oklab;
use crate::config::{PixelConfig, SamplerMode};
use crate::grid::{OklabGrid, RgbGrid};

pub fn target_height(src_w: u32, src_h: u32, target_w: u32) -> u32 {
    ((f64::from(target_w) * f64::from(src_h) / f64::from(src_w.max(1))).round() as u32).max(1)
}

#[derive(Clone, Copy)]
struct SpanTap {
    src: usize,
    weight: f32,
}

fn build_1d_resample_plan(src_len: usize, dst_len: usize) -> Vec<Vec<SpanTap>> {
    if dst_len < src_len {
        let scale = src_len as f64 / dst_len as f64;
        (0..dst_len)
            .map(|dst| {
                let start = dst as f64 * scale;
                let end = (dst + 1) as f64 * scale;
                let first = (start.floor() as usize).min(src_len - 1);
                let last = ((end - 1.0e-9).floor() as usize).min(src_len - 1);
                let mut taps = Vec::with_capacity(last - first + 1);
                let mut w_sum = 0.0_f64;
                for src in first..=last {
                    let overlap = (end.min((src + 1) as f64) - start.max(src as f64)).max(0.0);
                    if overlap > 0.0 {
                        taps.push(SpanTap {
                            src,
                            weight: overlap as f32,
                        });
                        w_sum += overlap;
                    }
                }
                if w_sum > 0.0 {
                    let inv = (1.0 / w_sum) as f32;
                    for tap in &mut taps {
                        tap.weight *= inv;
                    }
                } else {
                    taps.push(SpanTap {
                        src: first,
                        weight: 1.0,
                    });
                }
                taps
            })
            .collect()
    } else {
        let ratio = src_len as f64 / dst_len as f64;
        (0..dst_len)
            .map(|dst| {
                let pos = ((dst as f64 + 0.5) * ratio - 0.5).clamp(0.0, (src_len - 1) as f64);
                let i0 = pos.floor() as usize;
                let i1 = (i0 + 1).min(src_len - 1);
                let t = (pos - i0 as f64) as f32;
                if i0 == i1 || t <= 1.0e-6 {
                    vec![SpanTap {
                        src: i0,
                        weight: 1.0,
                    }]
                } else {
                    vec![
                        SpanTap {
                            src: i0,
                            weight: 1.0 - t,
                        },
                        SpanTap { src: i1, weight: t },
                    ]
                }
            })
            .collect()
    }
}

/// 2-pass separable area resampling when shrinking, bilinear when enlarging.
pub fn resize_area(src: &RgbGrid, dst_w: u32, dst_h: u32) -> RgbGrid {
    if src.width == dst_w && src.height == dst_h {
        return src.clone();
    }
    let sw = src.width as usize;
    let sh = src.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let x_plan = build_1d_resample_plan(sw, dw);
    let y_plan = build_1d_resample_plan(sh, dh);

    let mut horiz = vec![[0.0_f32; 3]; sh * dw];
    horiz
        .par_chunks_mut(dw)
        .enumerate()
        .for_each(|(sy, out_row)| {
            let src_row = &src.pixels[sy * sw..(sy + 1) * sw];
            for (dx, taps) in x_plan.iter().enumerate() {
                let mut acc = [0.0_f32; 3];
                for tap in taps {
                    let px = src_row[tap.src];
                    acc[0] += f32::from(px[0]) * tap.weight;
                    acc[1] += f32::from(px[1]) * tap.weight;
                    acc[2] += f32::from(px[2]) * tap.weight;
                }
                out_row[dx] = acc;
            }
        });

    let mut out_pixels = vec![[0_u8; 3]; dw * dh];
    out_pixels
        .par_chunks_mut(dw)
        .enumerate()
        .for_each(|(dy, out_row)| {
            let taps = &y_plan[dy];
            for (dx, out_px) in out_row.iter_mut().enumerate() {
                let mut acc = [0.0_f32; 3];
                for tap in taps {
                    let px = horiz[tap.src * dw + dx];
                    acc[0] += px[0] * tap.weight;
                    acc[1] += px[1] * tap.weight;
                    acc[2] += px[2] * tap.weight;
                }
                *out_px = [
                    acc[0].round().clamp(0.0, 255.0) as u8,
                    acc[1].round().clamp(0.0, 255.0) as u8,
                    acc[2].round().clamp(0.0, 255.0) as u8,
                ];
            }
        });

    RgbGrid {
        width: dst_w,
        height: dst_h,
        pixels: out_pixels,
    }
}

pub fn bilateral_filter(src: &RgbGrid, radius: u32, sigma_color: f32, sigma_space: f32) -> RgbGrid {
    if radius == 0 || sigma_color <= 0.0 || sigma_space <= 0.0 {
        return src.clone();
    }
    let w = src.width as usize;
    let h = src.height as usize;
    let r = radius as isize;

    let inv_2sc2 = -0.5 / (sigma_color * sigma_color);
    let mut color_lut = [0.0_f32; 766];
    for (d, entry) in color_lut.iter_mut().enumerate() {
        let df = d as f32;
        *entry = (df * df * inv_2sc2).exp();
    }

    let inv_2ss2 = -0.5 / (sigma_space * sigma_space);
    let side = (2 * r + 1) as usize;
    let mut spatial = Vec::with_capacity(side * side);
    for dy in -r..=r {
        for dx in -r..=r {
            let d2 = (dx * dx + dy * dy) as f32;
            spatial.push((d2 * inv_2ss2).exp());
        }
    }

    let mut out_pixels = vec![[0_u8; 3]; w * h];
    out_pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            for (x, out_px) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let center = src.pixels[y * w + x];
                let mut sum = [0.0_f32; 3];
                let mut w_sum = 0.0_f32;
                let mut k = 0_usize;
                for dy in -r..=r {
                    let ny = (yi + dy).clamp(0, h as isize - 1) as usize;
                    let n_row = &src.pixels[ny * w..(ny + 1) * w];
                    for dx in -r..=r {
                        let nx = (xi + dx).clamp(0, w as isize - 1) as usize;
                        let nb = n_row[nx];
                        let l1 = (i32::from(nb[0]) - i32::from(center[0])).abs()
                            + (i32::from(nb[1]) - i32::from(center[1])).abs()
                            + (i32::from(nb[2]) - i32::from(center[2])).abs();
                        let weight = spatial[k] * color_lut[l1 as usize];
                        sum[0] += weight * f32::from(nb[0]);
                        sum[1] += weight * f32::from(nb[1]);
                        sum[2] += weight * f32::from(nb[2]);
                        w_sum += weight;
                        k += 1;
                    }
                }
                if w_sum > 1.0e-12 {
                    let inv = 1.0 / w_sum;
                    *out_px = [
                        (sum[0] * inv).round().clamp(0.0, 255.0) as u8,
                        (sum[1] * inv).round().clamp(0.0, 255.0) as u8,
                        (sum[2] * inv).round().clamp(0.0, 255.0) as u8,
                    ];
                } else {
                    *out_px = center;
                }
            }
        });

    RgbGrid {
        width: src.width,
        height: src.height,
        pixels: out_pixels,
    }
}

pub fn unsharp_oklab_l(src: &RgbGrid, amount: f32, sigma: f32) -> RgbGrid {
    if amount <= 0.0 || sigma <= 0.0 {
        return src.clone();
    }
    let mut lab_grid = src.to_oklab();
    let w = lab_grid.width as usize;
    let h = lab_grid.height as usize;

    let radius = (3.0 * sigma).ceil() as isize;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut k_sum = 0.0_f32;
    for offset in -radius..=radius {
        let val = (-0.5 * (offset as f32 / sigma).powi(2)).exp();
        kernel.push(val);
        k_sum += val;
    }
    for val in &mut kernel {
        *val /= k_sum;
    }

    let mut horiz = vec![0.0_f32; w * h];
    horiz
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row = &lab_grid.pixels[y * w..(y + 1) * w];
            for (x, dst) in out_row.iter_mut().enumerate() {
                let xi = x as isize;
                let mut acc = 0.0_f32;
                for (ki, &weight) in kernel.iter().enumerate() {
                    let sx = (xi + ki as isize - radius).clamp(0, w as isize - 1) as usize;
                    acc += row[sx].l * weight;
                }
                *dst = acc;
            }
        });

    lab_grid
        .pixels
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let yi = y as isize;
            for (x, px) in out_row.iter_mut().enumerate() {
                let mut blurred = 0.0_f32;
                for (ki, &weight) in kernel.iter().enumerate() {
                    let sy = (yi + ki as isize - radius).clamp(0, h as isize - 1) as usize;
                    blurred += horiz[sy * w + x] * weight;
                }
                px.l = (px.l + amount * (px.l - blurred)).clamp(0.0, 1.0);
            }
        });

    lab_grid.to_rgb()
}

pub fn slic_grid_aligned(
    src_4x: &RgbGrid,
    stride: u32,
    compactness: f32,
    iterations: usize,
) -> OklabGrid {
    let s = stride.max(1) as usize;
    let gw = (src_4x.width as usize / s).max(1);
    let gh = (src_4x.height as usize / s).max(1);
    let hi_w = gw * s;
    let hi_h = gh * s;

    let full_lab = src_4x.to_oklab();
    let src_w = src_4x.width as usize;
    let mut lab_hi = Vec::with_capacity(hi_w * hi_h);
    for y in 0..hi_h {
        let row = &full_lab.pixels[y * src_w..y * src_w + hi_w];
        lab_hi.extend_from_slice(row);
    }

    let s_f = s as f32;
    let num_cells = gw * gh;
    let mut grid_cx = vec![0.0_f32; num_cells];
    let mut grid_cy = vec![0.0_f32; num_cells];
    let mut clab = vec![
        Oklab {
            l: 0.0,
            a: 0.0,
            b: 0.0
        };
        num_cells
    ];

    for r in 0..gh {
        for c in 0..gw {
            let idx = r * gw + c;
            grid_cx[idx] = (c as f32 + 0.5) * s_f - 0.5;
            grid_cy[idx] = (r as f32 + 0.5) * s_f - 0.5;
            let mut sum_l = 0.0_f32;
            let mut sum_a = 0.0_f32;
            let mut sum_b = 0.0_f32;
            for dy in 0..s {
                for dx in 0..s {
                    let px = lab_hi[(r * s + dy) * hi_w + (c * s + dx)];
                    sum_l += px.l;
                    sum_a += px.a;
                    sum_b += px.b;
                }
            }
            let inv = 1.0 / (s * s) as f32;
            clab[idx] = Oklab {
                l: sum_l * inv,
                a: sum_a * inv,
                b: sum_b * inv,
            };
        }
    }

    let spatial_weight = (compactness / s_f) * (compactness / s_f);
    let mut assigned = vec![0_u32; hi_w * hi_h];

    for _ in 0..iterations {
        assigned
            .par_chunks_mut(hi_w)
            .enumerate()
            .for_each(|(y, out_row)| {
                let yf = y as f32;
                let r0 = (y / s).min(gh - 1) as isize;
                for (x, dst) in out_row.iter_mut().enumerate() {
                    let xf = x as f32;
                    let c0 = (x / s).min(gw - 1) as isize;
                    let px = lab_hi[y * hi_w + x];
                    let mut best_dist = f32::INFINITY;
                    let mut best_cell = 0_u32;

                    for dr in -1..=1 {
                        let rr = (r0 + dr).clamp(0, gh as isize - 1) as usize;
                        for dc in -1..=1 {
                            let cc = (c0 + dc).clamp(0, gw as isize - 1) as usize;
                            let cid = rr * gw + cc;
                            let d_lab = px.distance_sq(clab[cid]);
                            let dx = xf - grid_cx[cid];
                            let dy = yf - grid_cy[cid];
                            let dist = d_lab + spatial_weight * (dx * dx + dy * dy);
                            if dist < best_dist {
                                best_dist = dist;
                                best_cell = cid as u32;
                            }
                        }
                    }
                    *dst = best_cell;
                }
            });

        let mut counts = vec![0_u32; num_cells];
        let mut sum_x = vec![0.0_f64; num_cells];
        let mut sum_y = vec![0.0_f64; num_cells];
        let mut sum_l = vec![0.0_f64; num_cells];
        let mut sum_a = vec![0.0_f64; num_cells];
        let mut sum_b = vec![0.0_f64; num_cells];

        for y in 0..hi_h {
            for x in 0..hi_w {
                let idx = y * hi_w + x;
                let cid = assigned[idx] as usize;
                let px = lab_hi[idx];
                counts[cid] += 1;
                sum_x[cid] += x as f64;
                sum_y[cid] += y as f64;
                sum_l[cid] += f64::from(px.l);
                sum_a[cid] += f64::from(px.a);
                sum_b[cid] += f64::from(px.b);
            }
        }

        for r in 0..gh {
            for c in 0..gw {
                let cid = r * gw + c;
                if counts[cid] > 0 {
                    let inv = 1.0 / f64::from(counts[cid]);
                    grid_cx[cid] = (sum_x[cid] * inv) as f32;
                    grid_cy[cid] = (sum_y[cid] * inv) as f32;
                    clab[cid] = Oklab {
                        l: (sum_l[cid] * inv) as f32,
                        a: (sum_a[cid] * inv) as f32,
                        b: (sum_b[cid] * inv) as f32,
                    };
                } else {
                    grid_cx[cid] = (c as f32 + 0.5) * s_f - 0.5;
                    grid_cy[cid] = (r as f32 + 0.5) * s_f - 0.5;
                }
            }
        }

        if gh > 2 && gw > 2 {
            let prev_cx = grid_cx.clone();
            let prev_cy = grid_cy.clone();
            for r in 1..(gh - 1) {
                for c in 1..(gw - 1) {
                    let cid = r * gw + c;
                    let mx = 0.25
                        * (prev_cx[(r - 1) * gw + c]
                            + prev_cx[(r + 1) * gw + c]
                            + prev_cx[r * gw + (c - 1)]
                            + prev_cx[r * gw + (c + 1)]);
                    let my = 0.25
                        * (prev_cy[(r - 1) * gw + c]
                            + prev_cy[(r + 1) * gw + c]
                            + prev_cy[r * gw + (c - 1)]
                            + prev_cy[r * gw + (c + 1)]);
                    grid_cx[cid] = (0.6 * prev_cx[cid] + 0.4 * mx).clamp(0.0, (hi_w - 1) as f32);
                    grid_cy[cid] = (0.6 * prev_cy[cid] + 0.4 * my).clamp(0.0, (hi_h - 1) as f32);
                }
            }
        }
    }

    OklabGrid {
        width: gw as u32,
        height: gh as u32,
        pixels: clab,
    }
}

pub fn prepare_working_grid(src: &RgbGrid, cfg: &PixelConfig) -> OklabGrid {
    let w = cfg.width.get();
    let h = target_height(src.width, src.height, w);
    match cfg.sampler {
        SamplerMode::Slic => {
            let hi = resize_area(src, 4 * w, 4 * h);
            let smoothed = bilateral_filter(
                &hi,
                cfg.bilateral_radius,
                cfg.bilateral_sigma_color,
                cfg.bilateral_sigma_space,
            );
            let sharpened = unsharp_oklab_l(&smoothed, cfg.unsharp_amount, cfg.unsharp_sigma);
            slic_grid_aligned(&sharpened, 4, 0.08, 10)
        }
        SamplerMode::Area => {
            let pre = if src.width > 4 * w {
                resize_area(src, 4 * w, 4 * h)
            } else {
                src.clone()
            };
            let smoothed = bilateral_filter(
                &pre,
                cfg.bilateral_radius,
                cfg.bilateral_sigma_color,
                cfg.bilateral_sigma_space,
            );
            let sharpened = unsharp_oklab_l(&smoothed, cfg.unsharp_amount, cfg.unsharp_sigma);
            let low = resize_area(&sharpened, w, h);
            low.to_oklab()
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::grid::RgbGrid;

    use super::{bilateral_filter, resize_area, slic_grid_aligned, target_height};

    #[test]
    fn target_height_preserves_aspect_ratio_and_clamps_to_one() {
        assert_eq!(target_height(400, 200, 100), 50);
        assert_eq!(target_height(4000, 1, 10), 1);
    }

    #[test]
    fn resize_area_preserves_solid_color_and_averages_blocks() {
        let mut pixels = Vec::with_capacity(4 * 4);
        for y in 0..4 {
            for x in 0..4 {
                if x < 2 && y < 2 {
                    pixels.push([100, 0, 0]);
                } else {
                    pixels.push([0, 200, 0]);
                }
            }
        }
        let src = RgbGrid::new(4, 4, pixels).unwrap();
        let dst = resize_area(&src, 2, 2);
        assert_eq!(dst.pixels[0], [100, 0, 0]);
        assert_eq!(dst.pixels[1], [0, 200, 0]);
        assert_eq!(dst.pixels[2], [0, 200, 0]);
        assert_eq!(dst.pixels[3], [0, 200, 0]);
    }

    #[test]
    fn bilateral_filter_preserves_sharp_high_contrast_step_edge() {
        let mut pixels = vec![[10, 10, 10]; 12 * 12];
        for y in 0..12 {
            for x in 6..12 {
                pixels[y * 12 + x] = [245, 245, 245];
            }
        }
        let src = RgbGrid::new(12, 12, pixels).unwrap();
        let out = bilateral_filter(&src, 2, 28.0, 28.0);
        assert!(out.pixels[6 * 12 + 5][0] <= 15);
        assert!(out.pixels[6 * 12 + 6][0] >= 240);
    }

    #[test]
    fn slic_grid_aligned_preserves_sharp_step_edge_and_dimensions() {
        let mut pixels = vec![[15, 20, 25]; 32 * 32];
        for y in 0..32 {
            for x in 16..32 {
                pixels[y * 32 + x] = [240, 235, 230];
            }
        }
        let src = RgbGrid::new(32, 32, pixels).unwrap();
        let out = slic_grid_aligned(&src, 4, 0.08, 10);
        assert_eq!((out.width, out.height), (8, 8));
        assert!(out.pixels[4 * 8 + 3].l < 0.25);
        assert!(out.pixels[4 * 8 + 4].l > 0.85);
    }
}
