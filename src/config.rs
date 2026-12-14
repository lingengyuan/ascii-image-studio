use std::num::NonZeroU32;
use std::path::PathBuf;

use crate::grid::BuiltinPalette;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StylePreset {
    Realistic,
    Balanced,
    Abstract,
    Retro,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerMode {
    Area,
    Slic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PaletteSpec {
    Adaptive(u16),
    Builtin(BuiltinPalette),
    File(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DitherMode {
    None,
    Bayer4,
    BlueNoise16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    Auto,
    Fixed(NonZeroU32),
}

impl ScaleMode {
    pub fn resolve(self, grid_width: u32) -> u32 {
        match self {
            Self::Fixed(n) => n.get(),
            Self::Auto => ((960.0_f32 / grid_width.max(1) as f32).round() as u32).max(1),
        }
    }

    pub fn resolve_for_video(self, grid_w: u32, grid_h: u32) -> u32 {
        match self {
            Self::Fixed(n) => n.get(),
            Self::Auto => {
                let max_dim = grid_w.max(grid_h).max(1) as f32;
                let raw = (1280.0 / max_dim).round() as u32;
                // Even scale aligns every logical pixel to 2x2 yuv420p chroma blocks.
                ((raw.max(2) + 1) & !1).max(2)
            }
        }
    }

    pub fn resolve_for_gif(self, grid_width: u32) -> u32 {
        match self {
            Self::Fixed(n) => n.get(),
            Self::Auto => ((640.0_f32 / grid_width.max(1) as f32).round() as u32).max(1),
        }
    }
}

#[derive(Clone, Debug)]
pub struct VideoConfig {
    pub fps: Option<f64>,
    pub stability: f32,
    pub include_audio: bool,
}

impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            fps: None,
            stability: 0.5,
            include_audio: true,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PixelConfig {
    pub width: NonZeroU32,
    pub palette: PaletteSpec,
    pub dither: DitherMode,
    pub dither_strength: f32,
    pub bilateral_radius: u32,
    pub bilateral_sigma_color: f32,
    pub bilateral_sigma_space: f32,
    pub unsharp_amount: f32,
    pub unsharp_sigma: f32,
    pub sampler: SamplerMode,
    pub orphan_cleanup: bool,
    pub scale: ScaleMode,
}

impl PixelConfig {
    pub fn from_preset(preset: StylePreset) -> Self {
        match preset {
            StylePreset::Realistic => Self {
                width: NonZeroU32::new(192).expect("192 > 0"),
                palette: PaletteSpec::Adaptive(48),
                dither: DitherMode::Bayer4,
                dither_strength: 0.45,
                bilateral_radius: 2,
                bilateral_sigma_color: 28.0,
                bilateral_sigma_space: 28.0,
                unsharp_amount: 0.35,
                unsharp_sigma: 1.2,
                sampler: SamplerMode::Area,
                orphan_cleanup: true,
                scale: ScaleMode::Auto,
            },
            StylePreset::Balanced => Self {
                width: NonZeroU32::new(144).expect("144 > 0"),
                palette: PaletteSpec::Adaptive(32),
                dither: DitherMode::BlueNoise16,
                dither_strength: 0.50,
                bilateral_radius: 3,
                bilateral_sigma_color: 42.0,
                bilateral_sigma_space: 42.0,
                unsharp_amount: 0.45,
                unsharp_sigma: 1.2,
                sampler: SamplerMode::Area,
                orphan_cleanup: true,
                scale: ScaleMode::Auto,
            },
            StylePreset::Abstract => Self {
                width: NonZeroU32::new(96).expect("96 > 0"),
                palette: PaletteSpec::Adaptive(24),
                dither: DitherMode::None,
                dither_strength: 0.0,
                bilateral_radius: 2,
                bilateral_sigma_color: 24.0,
                bilateral_sigma_space: 24.0,
                unsharp_amount: 0.0,
                unsharp_sigma: 1.2,
                sampler: SamplerMode::Slic,
                orphan_cleanup: true,
                scale: ScaleMode::Auto,
            },
            StylePreset::Retro => Self {
                width: NonZeroU32::new(128).expect("128 > 0"),
                palette: PaletteSpec::Builtin(BuiltinPalette::Endesga32),
                dither: DitherMode::Bayer4,
                dither_strength: 0.60,
                bilateral_radius: 2,
                bilateral_sigma_color: 35.0,
                bilateral_sigma_space: 35.0,
                unsharp_amount: 0.35,
                unsharp_sigma: 1.2,
                sampler: SamplerMode::Area,
                orphan_cleanup: true,
                scale: ScaleMode::Auto,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ScaleMode;

    #[test]
    fn auto_scale_targets_around_960_px() {
        assert_eq!(ScaleMode::Auto.resolve(192), 5);
        assert_eq!(ScaleMode::Auto.resolve(144), 7);
        assert_eq!(ScaleMode::Auto.resolve(128), 8);
        assert_eq!(ScaleMode::Auto.resolve(2000), 1);
    }

    #[test]
    fn video_and_gif_auto_scales_align_to_expected_targets() {
        assert_eq!(ScaleMode::Auto.resolve_for_video(192, 108), 8);
        assert_eq!(ScaleMode::Auto.resolve_for_video(192, 341), 4);
        assert_eq!(ScaleMode::Auto.resolve_for_video(192, 144), 8);
        assert_eq!(ScaleMode::Auto.resolve_for_gif(192), 3);
    }
}
