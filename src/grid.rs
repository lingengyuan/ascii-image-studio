use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use image::{Rgb, RgbImage};
use rayon::prelude::*;

use crate::color::{Oklab, oklab_to_srgb, srgb_to_oklab};

pub const MAX_PALETTE_COLORS: usize = 256;

#[derive(Clone, Debug)]
pub struct RgbGrid {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[u8; 3]>,
}

impl RgbGrid {
    pub fn new(width: u32, height: u32, pixels: Vec<[u8; 3]>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "图片尺寸必须大于 0");
        let expected = usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| anyhow::anyhow!("图片像素数超出可处理范围"))?;
        ensure!(pixels.len() == expected, "RGB 像素数组长度与尺寸不匹配");
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn to_oklab(&self) -> OklabGrid {
        let pixels = self
            .pixels
            .par_iter()
            .map(|&rgb| srgb_to_oklab(rgb))
            .collect();
        OklabGrid {
            width: self.width,
            height: self.height,
            pixels,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OklabGrid {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<Oklab>,
}

impl OklabGrid {
    pub fn to_rgb(&self) -> RgbGrid {
        let pixels = self
            .pixels
            .par_iter()
            .map(|&lab| oklab_to_srgb(lab))
            .collect();
        RgbGrid {
            width: self.width,
            height: self.height,
            pixels,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuiltinPalette {
    Endesga32,
    Pico8,
    Gameboy,
}

impl BuiltinPalette {
    pub fn to_palette(self) -> Palette {
        let hexes: &[&str] = match self {
            Self::Endesga32 => &[
                "be4a2f", "d77643", "ead4aa", "e4a672", "b86f50", "733e39", "3e2731", "a22633",
                "e43b44", "f77622", "feae34", "fee761", "63c74d", "3e8948", "265c42", "193c3e",
                "124e89", "0099db", "2ce8f5", "ffffff", "c0cbdc", "8b9bb4", "5a6988", "3a4466",
                "262b44", "181425", "ff0044", "68386c", "b55088", "f6757a", "e8b796", "c28569",
            ],
            Self::Pico8 => &[
                "000000", "1d2b53", "7e2553", "008751", "ab5236", "5f574f", "c2c3c7", "fff1e8",
                "ff004d", "ffa300", "ffec27", "00e436", "29adff", "83769c", "ff77a8", "ffccaa",
            ],
            Self::Gameboy => &["0f380f", "306230", "8bac0f", "9bbc0f"],
        };
        let colors = hexes
            .iter()
            .map(|h| parse_hex_rgb(h).expect("built-in hex palette is valid"))
            .collect();
        Palette::from_rgb(colors).expect("built-in palette is non-empty and <= 256 colors")
    }
}

#[derive(Clone, Debug)]
pub struct Palette {
    pub colors_rgb: Vec<[u8; 3]>,
    pub colors_lab: Vec<Oklab>,
}

impl Palette {
    pub fn from_rgb(colors_rgb: Vec<[u8; 3]>) -> Result<Self> {
        ensure!(!colors_rgb.is_empty(), "色板不能为空");
        ensure!(
            colors_rgb.len() <= MAX_PALETTE_COLORS,
            "色板颜色数不能超过 {MAX_PALETTE_COLORS}"
        );
        let colors_lab = colors_rgb.iter().map(|&c| srgb_to_oklab(c)).collect();
        Ok(Self {
            colors_rgb,
            colors_lab,
        })
    }

    pub fn from_hex_str(content: &str) -> Result<Self> {
        let mut colors = Vec::new();
        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx + 1;
            let trimmed = raw_line.trim();
            if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with("//") {
                continue;
            }
            let body = trimmed.split([';', '/']).next().unwrap_or("").trim();
            let hex = body.strip_prefix('#').unwrap_or(body);
            let rgb = parse_hex_rgb(hex).with_context(|| {
                format!("色板第 {line_no} 行不是有效的 RRGGBB 十六进制颜色: {trimmed:?}")
            })?;
            colors.push(rgb);
        }
        Self::from_rgb(colors)
    }

    pub fn from_hex_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("无法读取色板文件 {}", path.display()))?;
        Self::from_hex_str(&content)
            .with_context(|| format!("解析色板文件 {} 失败", path.display()))
    }
}

fn parse_hex_rgb(hex: &str) -> Result<[u8; 3]> {
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        bail!("需要 6 位十六进制 RGB，实际为 {hex:?}");
    }
    let r = u8::from_str_radix(&hex[0..2], 16)?;
    let g = u8::from_str_radix(&hex[2..4], 16)?;
    let b = u8::from_str_radix(&hex[4..6], 16)?;
    Ok([r, g, b])
}

#[derive(Clone, Debug)]
pub struct PixelGrid {
    pub width: u32,
    pub height: u32,
    pub indices: Vec<u16>,
    pub palette: Palette,
}

impl PixelGrid {
    pub fn unique_color_count(&self) -> usize {
        let mut seen = [false; MAX_PALETTE_COLORS];
        let mut count = 0_usize;
        for &idx in &self.indices {
            let i = usize::from(idx);
            if i < MAX_PALETTE_COLORS && !seen[i] {
                seen[i] = true;
                count += 1;
            }
        }
        count
    }

    pub fn render_rgb_image(&self, scale: u32) -> Result<RgbImage> {
        ensure!(scale >= 1, "放大倍数必须大于等于 1");
        let out_w = self
            .width
            .checked_mul(scale)
            .ok_or_else(|| anyhow::anyhow!("输出宽度溢出"))?;
        let out_h = self
            .height
            .checked_mul(scale)
            .ok_or_else(|| anyhow::anyhow!("输出高度溢出"))?;
        let out_len = usize::try_from(u64::from(out_w) * u64::from(out_h) * 3)
            .map_err(|_| anyhow::anyhow!("输出图像内存超出范围"))?;
        let mut buf = vec![0_u8; out_len];
        let row_bytes = out_w as usize * 3;
        let logical_w = self.width as usize;
        let scale_usize = scale as usize;

        buf.par_chunks_mut(row_bytes * scale_usize)
            .enumerate()
            .for_each(|(ly, band)| {
                let src_row = &self.indices[ly * logical_w..(ly + 1) * logical_w];
                let first_row = &mut band[..row_bytes];
                for (lx, &pal_idx) in src_row.iter().enumerate() {
                    let rgb = self.palette.colors_rgb[usize::from(pal_idx)];
                    let x_start = lx * scale_usize * 3;
                    for sx in 0..scale_usize {
                        let off = x_start + sx * 3;
                        first_row[off..off + 3].copy_from_slice(&rgb);
                    }
                }
                let (src_slice, rest) = band.split_at_mut(row_bytes);
                for dup in rest.chunks_mut(row_bytes) {
                    dup.copy_from_slice(src_slice);
                }
            });

        let mut img = RgbImage::from_raw(out_w, out_h, buf)
            .ok_or_else(|| anyhow::anyhow!("无法构造输出 RGB 图像"))?;
        // No-op check keeps image::Rgb type referenced cleanly if needed
        let _ = img.get_pixel(0, 0) as &Rgb<u8>;
        let _ = &mut img;
        Ok(img)
    }
}

#[cfg(test)]
mod tests {
    use super::{BuiltinPalette, Palette, PixelGrid};

    #[test]
    fn hex_palette_parses_comments_and_rejects_bad_lines() {
        let pal = Palette::from_hex_str(
            "\n; header\n// another comment\n#112233\n445566 ; inline comment\n",
        )
        .unwrap();
        assert_eq!(pal.colors_rgb, vec![[0x11, 0x22, 0x33], [0x44, 0x55, 0x66]]);
        assert!(Palette::from_hex_str("#12345").is_err());
        assert!(Palette::from_hex_str("").is_err());
    }

    #[test]
    fn builtin_palettes_have_expected_sizes() {
        assert_eq!(BuiltinPalette::Endesga32.to_palette().colors_rgb.len(), 32);
        assert_eq!(BuiltinPalette::Pico8.to_palette().colors_rgb.len(), 16);
        assert_eq!(BuiltinPalette::Gameboy.to_palette().colors_rgb.len(), 4);
    }

    #[test]
    fn pixel_grid_nearest_neighbor_upscale_preserves_exact_blocks() {
        let pal = Palette::from_rgb(vec![[10, 20, 30], [200, 100, 50]]).unwrap();
        let grid = PixelGrid {
            width: 2,
            height: 2,
            indices: vec![0, 1, 1, 0],
            palette: pal,
        };
        assert_eq!(grid.unique_color_count(), 2);
        let img = grid.render_rgb_image(3).unwrap();
        assert_eq!(img.width(), 6);
        assert_eq!(img.height(), 6);
        assert_eq!(img.get_pixel(0, 0).0, [10, 20, 30]);
        assert_eq!(img.get_pixel(2, 2).0, [10, 20, 30]);
        assert_eq!(img.get_pixel(3, 0).0, [200, 100, 50]);
        assert_eq!(img.get_pixel(5, 2).0, [200, 100, 50]);
        assert_eq!(img.get_pixel(0, 3).0, [200, 100, 50]);
        assert_eq!(img.get_pixel(3, 3).0, [10, 20, 30]);
    }
}
