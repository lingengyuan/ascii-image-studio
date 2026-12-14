use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};
use clap::{Parser, ValueEnum};

use crate::config::{DitherMode, PaletteSpec, PixelConfig, ScaleMode, StylePreset};
use crate::grid::BuiltinPalette;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum StyleArg {
    Realistic,
    Balanced,
    Retro,
}

impl From<StyleArg> for StylePreset {
    fn from(arg: StyleArg) -> Self {
        match arg {
            StyleArg::Realistic => Self::Realistic,
            StyleArg::Balanced => Self::Balanced,
            StyleArg::Retro => Self::Retro,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum DitherArg {
    None,
    Bayer,
    BlueNoise,
}

impl From<DitherArg> for DitherMode {
    fn from(arg: DitherArg) -> Self {
        match arg {
            DitherArg::None => Self::None,
            DitherArg::Bayer => Self::Bayer4,
            DitherArg::BlueNoise => Self::BlueNoise16,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ascii-image-studio",
    version,
    about = "将照片转换为保留细节与真实色彩的像素风格图像"
)]
pub struct Cli {
    /// 输入图片路径
    pub input: PathBuf,

    /// 输出文件路径（支持 .png、.webp、.jpg、.bmp）；省略时输出到当前目录 <文件名>-pixel.png
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,

    /// 风格预设：realistic（高细节写实）、balanced（均衡颗粒）、retro（复古色板）
    #[arg(long, value_enum, default_value = "realistic")]
    pub style: StyleArg,

    /// 逻辑像素宽度（像素格列数）
    #[arg(short = 'w', long, value_parser = parse_nonzero_u32)]
    pub width: Option<NonZeroU32>,

    /// 自适应色板颜色数量（2 到 256）
    #[arg(short = 'c', long, conflicts_with = "palette", value_parser = parse_color_count)]
    pub colors: Option<u16>,

    /// 固定色板名称（endesga32、pico8、gameboy）或 .hex 色板文件路径
    #[arg(long)]
    pub palette: Option<String>,

    /// 过渡带抖动算法
    #[arg(long, value_enum)]
    pub dither: Option<DitherArg>,

    /// 过渡带抖动强度（0.0 到 1.0）
    #[arg(long, value_parser = parse_unit_f32)]
    pub dither_strength: Option<f32>,

    /// 整数最近邻放大倍数；省略时自动缩放到约 960 px 宽
    #[arg(short = 's', long, value_parser = parse_nonzero_u32)]
    pub scale: Option<NonZeroU32>,

    /// 关闭对比度保护的孤立 1x1 像素清理
    #[arg(long)]
    pub no_cleanup: bool,
}

impl Cli {
    pub fn into_config(&self) -> Result<(PixelConfig, PathBuf)> {
        let mut cfg = PixelConfig::from_preset(self.style.into());
        if let Some(w) = self.width {
            cfg.width = w;
        }
        if let Some(colors) = self.colors {
            cfg.palette = PaletteSpec::Adaptive(colors);
        }
        if let Some(ref spec) = self.palette {
            cfg.palette = parse_palette_spec(spec)?;
        }
        if let Some(dither) = self.dither {
            cfg.dither = dither.into();
        }
        if let Some(strength) = self.dither_strength {
            ensure!(
                strength.is_finite() && (0.0..=1.0).contains(&strength),
                "dither-strength 必须在 0.0 到 1.0 之间"
            );
            cfg.dither_strength = strength;
        }
        if let Some(scale) = self.scale {
            cfg.scale = ScaleMode::Fixed(scale);
        }
        if self.no_cleanup {
            cfg.orphan_cleanup = false;
        }

        let output = match &self.output {
            Some(path) => path.clone(),
            None => default_output_path(&self.input)?,
        };
        Ok((cfg, output))
    }
}

fn default_output_path(input: &Path) -> Result<PathBuf> {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty());
    match stem {
        Some(name) => Ok(PathBuf::from(format!("{name}-pixel.png"))),
        None => bail!("无法从输入路径推导默认输出文件名，请通过 -o 指定输出路径"),
    }
}

fn parse_palette_spec(spec: &str) -> Result<PaletteSpec> {
    match spec.to_ascii_lowercase().as_str() {
        "endesga32" => Ok(PaletteSpec::Builtin(BuiltinPalette::Endesga32)),
        "pico8" => Ok(PaletteSpec::Builtin(BuiltinPalette::Pico8)),
        "gameboy" => Ok(PaletteSpec::Builtin(BuiltinPalette::Gameboy)),
        _ => {
            let path = PathBuf::from(spec);
            ensure!(
                path.is_file(),
                "未知内置色板 {spec:?}，且文件不存在（内置支持 endesga32、pico8、gameboy）"
            );
            Ok(PaletteSpec::File(path))
        }
    }
}

fn parse_nonzero_u32(value: &str) -> Result<NonZeroU32, String> {
    let parsed = value
        .parse::<u32>()
        .map_err(|_| "必须是大于 0 的整数".to_owned())?;
    NonZeroU32::new(parsed).ok_or_else(|| "必须大于 0".to_owned())
}

fn parse_color_count(value: &str) -> Result<u16, String> {
    let parsed = value
        .parse::<u16>()
        .map_err(|_| "颜色数量必须是 2 到 256 的整数".to_owned())?;
    if !(2..=256).contains(&parsed) {
        return Err("颜色数量必须在 2 到 256 之间".to_owned());
    }
    Ok(parsed)
}

fn parse_unit_f32(value: &str) -> Result<f32, String> {
    let parsed = value
        .parse::<f32>()
        .map_err(|_| "参数必须是浮点数".to_owned())?;
    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
        return Err("参数必须在 0.0 到 1.0 之间".to_owned());
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use clap::Parser;

    use super::{Cli, StyleArg};
    use crate::config::{DitherMode, PaletteSpec, ScaleMode};

    #[test]
    fn defaults_match_v1_realistic_preset() {
        let cli = Cli::try_parse_from(["tool", "photo.jpg"]).unwrap();
        assert_eq!(cli.style, StyleArg::Realistic);
        let (cfg, out) = cli.into_config().unwrap();
        assert_eq!(cfg.width.get(), 192);
        assert_eq!(cfg.palette, PaletteSpec::Adaptive(48));
        assert_eq!(cfg.dither, DitherMode::Bayer4);
        assert_eq!(cfg.scale, ScaleMode::Auto);
        assert!(cfg.orphan_cleanup);
        assert_eq!(out, PathBuf::from("photo-pixel.png"));
    }

    #[test]
    fn rejects_invalid_cli_arguments() {
        for args in [
            vec!["tool", "photo.jpg", "--width", "0"],
            vec!["tool", "photo.jpg", "--colors", "1"],
            vec!["tool", "photo.jpg", "--colors", "257"],
            vec![
                "tool",
                "photo.jpg",
                "--colors",
                "32",
                "--palette",
                "endesga32",
            ],
            vec!["tool", "photo.jpg", "--dither-strength", "1.5"],
            vec!["tool", "photo.jpg", "--scale", "0"],
        ] {
            assert!(Cli::try_parse_from(args).is_err());
        }
    }
}
