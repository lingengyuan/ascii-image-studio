use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail, ensure};
use clap::{Parser, ValueEnum};

use crate::config::{DitherMode, PaletteSpec, PixelConfig, ScaleMode, StylePreset, VideoConfig};
use crate::grid::BuiltinPalette;
use crate::video;
use crate::web::UiOptions;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum StyleArg {
    Realistic,
    Balanced,
    Abstract,
    Retro,
}

impl From<StyleArg> for StylePreset {
    fn from(arg: StyleArg) -> Self {
        match arg {
            StyleArg::Realistic => Self::Realistic,
            StyleArg::Balanced => Self::Balanced,
            StyleArg::Abstract => Self::Abstract,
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

#[derive(Clone, Debug)]
pub enum AppMode {
    Process {
        input: PathBuf,
        pixel: PixelConfig,
        video: VideoConfig,
        output: PathBuf,
    },
    Ui(UiOptions),
}

#[derive(Debug, Parser)]
#[command(
    name = "ascii-image-studio",
    version,
    about = "将照片或视频转换为保留细节与真实色彩的像素风格作品"
)]
pub struct Cli {
    /// 输入图片或视频路径（使用 --ui 时可省略）
    pub input: Option<PathBuf>,

    /// 启动本地网页实时调参预览界面
    #[arg(long)]
    pub ui: bool,

    /// 本地网页服务端口（0 为随机空闲端口）
    #[arg(long, default_value_t = 7860)]
    pub port: u16,

    /// 启动网页界面时不自动打开浏览器
    #[arg(long)]
    pub no_open: bool,

    /// 输出文件路径（图片支持 .png/.webp/.jpg/.bmp；视频支持 .mp4/.mov/.mkv/.webm/.gif）
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,

    /// 风格预设：realistic（高细节写实）、balanced（均衡颗粒）、abstract（SLIC 超像素）、retro（复古色板）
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

    /// 视频输出帧率（1.0 到 240.0）；省略时沿用源帧率（GIF 默认上限 15 fps）
    #[arg(long, value_parser = parse_fps)]
    pub fps: Option<f64>,

    /// 视频时序抗闪烁强度（0.0 关闭，1.0 最强，默认 0.5）
    #[arg(long, default_value_t = 0.5, value_parser = parse_unit_f32)]
    pub stability: f32,

    /// 视频输出不保留音轨
    #[arg(long)]
    pub no_audio: bool,
}

impl Cli {
    pub fn into_mode(&self) -> Result<AppMode> {
        if self.ui {
            return Ok(AppMode::Ui(UiOptions {
                initial_input: self.input.clone(),
                port: self.port,
                open_browser: !self.no_open,
            }));
        }
        let input = self
            .input
            .clone()
            .ok_or_else(|| anyhow::anyhow!("请提供输入图片或视频路径，或使用 --ui 启动网页预览"))?;
        let (pixel, video, output) = self.build_configs(&input)?;
        Ok(AppMode::Process {
            input,
            pixel,
            video,
            output,
        })
    }

    pub fn into_configs(&self) -> Result<(PixelConfig, VideoConfig, PathBuf)> {
        let input = self
            .input
            .clone()
            .ok_or_else(|| anyhow::anyhow!("请提供输入图片或视频路径"))?;
        self.build_configs(&input)
    }

    fn build_configs(&self, input: &Path) -> Result<(PixelConfig, VideoConfig, PathBuf)> {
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

        let video_cfg = VideoConfig {
            fps: self.fps,
            stability: self.stability,
            include_audio: !self.no_audio,
        };

        let output = match &self.output {
            Some(path) => path.clone(),
            None => default_output_path(input)?,
        };
        Ok((cfg, video_cfg, output))
    }
}

fn default_output_path(input: &Path) -> Result<PathBuf> {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty());
    match stem {
        Some(name) => {
            if video::is_video_input(input) {
                let is_gif = input
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gif"));
                let ext = if is_gif { "gif" } else { "mp4" };
                Ok(PathBuf::from(format!("{name}-pixel.{ext}")))
            } else {
                Ok(PathBuf::from(format!("{name}-pixel.png")))
            }
        }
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

fn parse_fps(value: &str) -> Result<f64, String> {
    let parsed = value
        .parse::<f64>()
        .map_err(|_| "帧率必须是浮点数".to_owned())?;
    if !parsed.is_finite() || !(1.0..=240.0).contains(&parsed) {
        return Err("帧率必须在 1.0 到 240.0 之间".to_owned());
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
        let (cfg, vcfg, out) = cli.into_configs().unwrap();
        assert_eq!(cfg.width.get(), 192);
        assert_eq!(cfg.palette, PaletteSpec::Adaptive(48));
        assert_eq!(cfg.dither, DitherMode::Bayer4);
        assert_eq!(cfg.scale, ScaleMode::Auto);
        assert!(cfg.orphan_cleanup);
        assert_eq!(vcfg.stability, 0.5);
        assert!(vcfg.include_audio);
        assert_eq!(out, PathBuf::from("photo-pixel.png"));

        let vcli = Cli::try_parse_from(["tool", "clip.mp4"]).unwrap();
        let (_, _, vout) = vcli.into_configs().unwrap();
        assert_eq!(vout, PathBuf::from("clip-pixel.mp4"));

        let uicli = Cli::try_parse_from(["tool", "--ui", "--no-open", "--port", "0"]).unwrap();
        assert!(matches!(uicli.into_mode().unwrap(), super::AppMode::Ui(_)));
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
