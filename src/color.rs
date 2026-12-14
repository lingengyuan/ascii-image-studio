pub const LUMA_WEIGHT: f32 = 1.15;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Oklab {
    #[inline]
    pub fn chroma(self) -> f32 {
        self.a.hypot(self.b)
    }

    #[inline]
    pub fn distance_sq(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        dl * dl + da * da + db * db
    }

    #[inline]
    pub fn weighted_distance_sq(self, other: Self, l_weight: f32) -> f32 {
        let dl = (self.l - other.l) * l_weight;
        let da = self.a - other.a;
        let db = self.b - other.b;
        dl * dl + da * da + db * db
    }

    #[inline]
    pub fn weighted(self, l_weight: f32) -> [f32; 3] {
        [self.l * l_weight, self.a, self.b]
    }
}

#[inline]
fn srgb_to_linear(c: u8) -> f32 {
    let v = f32::from(c) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(v: f32) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let srgb = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Converts sRGB `[r, g, b]` to Oklab using Björn Ottosson's 2020 matrix.
#[inline]
pub fn srgb_to_oklab(rgb: [u8; 3]) -> Oklab {
    let r = srgb_to_linear(rgb[0]);
    let g = srgb_to_linear(rgb[1]);
    let b = srgb_to_linear(rgb[2]);

    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    Oklab {
        l: 0.210_454_26 * l_ + 0.793_617_8 * m_ - 0.004_072_047 * s_,
        a: 1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        b: 0.025_904_037 * l_ + 0.782_771_77 * m_ - 0.808_675_77 * s_,
    }
}

/// Converts Oklab back to clamped 8-bit sRGB `[r, g, b]`.
#[inline]
pub fn oklab_to_srgb(lab: Oklab) -> [u8; 3] {
    let l_ = lab.l + 0.396_337_78 * lab.a + 0.215_803_76 * lab.b;
    let m_ = lab.l - 0.105_561_346 * lab.a - 0.063_854_17 * lab.b;
    let s_ = lab.l - 0.089_484_18 * lab.a - 1.291_485_5 * lab.b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = 4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s;
    let g = -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s;
    let b = -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s;

    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
}

#[cfg(test)]
mod tests {
    use super::{LUMA_WEIGHT, oklab_to_srgb, srgb_to_oklab};

    #[test]
    fn oklab_roundtrip_16x16x16_within_one_lsb() {
        for ri in 0..16_u32 {
            let r = (ri * 255 / 15) as u8;
            for gi in 0..16_u32 {
                let g = (gi * 255 / 15) as u8;
                for bi in 0..16_u32 {
                    let b = (bi * 255 / 15) as u8;
                    let orig = [r, g, b];
                    let rec = oklab_to_srgb(srgb_to_oklab(orig));
                    for ch in 0..3 {
                        let diff = (i16::from(orig[ch]) - i16::from(rec[ch])).abs();
                        assert!(diff <= 1, "orig={orig:?} rec={rec:?} diff={diff}");
                    }
                }
            }
        }
    }

    #[test]
    fn weighted_distance_amplifies_luminance_difference() {
        let dark = srgb_to_oklab([40, 40, 40]);
        let light = srgb_to_oklab([200, 200, 200]);
        assert!(dark.weighted_distance_sq(light, LUMA_WEIGHT) > dark.distance_sq(light));
    }
}
