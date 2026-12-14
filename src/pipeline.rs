use std::path::Path;

use anyhow::{Context, Result, bail};
use image::metadata::Orientation;
use image::{DynamicImage, ImageDecoder, ImageReader};

use crate::config::{PaletteSpec, PixelConfig};
use crate::grid::{Palette, PixelGrid, RgbGrid};
use crate::{palette, preprocess, quantize};

pub fn load_rgb_grid(path: &Path) -> Result<RgbGrid> {
    let reader = ImageReader::open(path)
        .with_context(|| format!("无法打开输入图片 {}", path.display()))?
        .with_guessed_format()
        .with_context(|| format!("无法识别图片格式 {}", path.display()))?;
    let mut decoder = reader
        .into_decoder()
        .with_context(|| format!("无法创建图片解码器 {}", path.display()))?;
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut dynamic = DynamicImage::from_decoder(decoder)
        .with_context(|| format!("无法解码输入图片 {}", path.display()))?;
    dynamic.apply_orientation(orientation);

    let rgba = dynamic.to_rgba8();
    let width = rgba.width();
    let height = rgba.height();
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize));
    for px in rgba.pixels() {
        let a = u16::from(px[3]);
        if a == 255 {
            pixels.push([px[0], px[1], px[2]]);
        } else {
            let blend = |c: u8| ((u16::from(c) * a + 127) / 255) as u8;
            pixels.push([blend(px[0]), blend(px[1]), blend(px[2])]);
        }
    }
    RgbGrid::new(width, height, pixels)
}

pub fn pixelize(src: &RgbGrid, cfg: &PixelConfig) -> Result<PixelGrid> {
    let working = preprocess::prepare_working_grid(src, cfg);
    let palette = match &cfg.palette {
        PaletteSpec::Adaptive(colors) => palette::extract_palette(&working, *colors),
        PaletteSpec::Builtin(builtin) => builtin.to_palette(),
        PaletteSpec::File(path) => Palette::from_hex_file(path)?,
    };
    let mut indices = quantize::quantize(&working, &palette, cfg.dither, cfg.dither_strength);
    if cfg.orphan_cleanup {
        indices = quantize::orphan_cleanup(&indices, &working, &palette);
    }
    Ok(PixelGrid {
        width: working.width,
        height: working.height,
        indices,
        palette,
    })
}

pub fn save_pixel_grid(grid: &PixelGrid, scale: u32, path: &Path) -> Result<(u32, u32)> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("png" | "webp" | "jpg" | "jpeg" | "bmp") => {}
        _ => bail!("输出文件扩展名必须是 .png、.webp、.jpg、.jpeg 或 .bmp"),
    }

    let rendered = grid.render_rgb_image(scale)?;
    rendered
        .save(path)
        .with_context(|| format!("无法写入输出图片 {}", path.display()))?;
    Ok((rendered.width(), rendered.height()))
}
