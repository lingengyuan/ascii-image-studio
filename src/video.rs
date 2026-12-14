use std::io::{BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

use anyhow::{Context, Result, bail, ensure};

use crate::color::Oklab;
use crate::config::{PaletteSpec, PixelConfig, SamplerMode, VideoConfig};
use crate::grid::{OklabGrid, Palette, PixelGrid, RgbGrid};
use crate::{palette, preprocess, quantize};

const MAX_SHOT_SNAPSHOTS: usize = 12;
const MAX_PALETTE_SAMPLE_PIXELS: usize = 120_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoOutputFormat {
    Mp4,
    Mov,
    Mkv,
    Webm,
    Gif,
}

impl VideoOutputFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        match ext.as_deref() {
            Some("mp4") => Ok(Self::Mp4),
            Some("mov") => Ok(Self::Mov),
            Some("mkv") => Ok(Self::Mkv),
            Some("webm") => Ok(Self::Webm),
            Some("gif") => Ok(Self::Gif),
            _ => bail!("视频输出扩展名必须是 .mp4、.mov、.mkv、.webm 或 .gif"),
        }
    }
}

pub fn is_video_input(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "mp4" | "mov" | "mkv" | "webm" | "avi" | "m4v" | "gif"
    )
}

#[derive(Clone, Debug)]
pub struct VideoInfo {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub has_audio: bool,
}

#[derive(Clone, Debug)]
pub struct VideoSummary {
    pub frames: u64,
    pub shots: usize,
    pub grid_width: u32,
    pub grid_height: u32,
    pub out_width: u32,
    pub out_height: u32,
    pub scale: u32,
    pub fps: f64,
    pub has_audio: bool,
}

struct ShotPalette {
    end_frame: u64,
    palette: Palette,
}

fn spawn_tool(cmd: &mut Command, tool_name: &str) -> Result<Child> {
    cmd.spawn().map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            anyhow::anyhow!("未找到 {tool_name}，处理视频或 GIF 前请先安装 FFmpeg")
        } else {
            anyhow::anyhow!("无法启动 {tool_name}: {err}")
        }
    })
}

pub fn probe_video(input: &Path) -> Result<VideoInfo> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(input)
        .output()
        .map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                anyhow::anyhow!("未找到 ffmpeg/ffprobe，处理视频或 GIF 前请先安装 FFmpeg")
            } else {
                anyhow::anyhow!("无法启动 ffprobe: {err}")
            }
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        bail!("ffprobe 检测视频失败: {}", stderr.trim());
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let (width, height, fps) = parse_ffprobe_video_info(&stdout)?;

    let audio_out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(input)
        .output()
        .context("检测音频流失败")?;
    let has_audio = audio_out.status.success()
        && String::from_utf8_lossy(&audio_out.stdout)
            .lines()
            .any(|l| l.trim() == "codec_type=audio");

    Ok(VideoInfo {
        width,
        height,
        fps,
        has_audio,
    })
}

pub fn parse_ffprobe_video_info(stdout: &str) -> Result<(u32, u32, f64)> {
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut avg_fps: Option<f64> = None;
    let mut r_fps: Option<f64> = None;
    let mut rotation: i32 = 0;

    for line in stdout.lines() {
        let line = line.trim();
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        match key {
            "width" => width = val.parse().ok(),
            "height" => height = val.parse().ok(),
            "avg_frame_rate" => avg_fps = parse_rational_fps(val),
            "r_frame_rate" => r_fps = parse_rational_fps(val),
            "TAG:rotate" | "rotation" => {
                if let Ok(deg) = val.parse::<f64>() {
                    rotation = deg.round() as i32;
                }
            }
            _ => {}
        }
    }

    let (mut w, mut h) = match (width, height) {
        (Some(w), Some(h)) if w > 0 && h > 0 => (w, h),
        _ => bail!("ffprobe 未返回有效的视频宽高"),
    };
    if rotation.abs() % 180 == 90 {
        std::mem::swap(&mut w, &mut h);
    }
    let fps = avg_fps.or(r_fps).unwrap_or(30.0);
    Ok((w, h, fps))
}

fn parse_rational_fps(raw: &str) -> Option<f64> {
    let fps = if let Some((n, d)) = raw.split_once('/') {
        let num: f64 = n.parse().ok()?;
        let den: f64 = d.parse().ok()?;
        if den <= 0.0 {
            return None;
        }
        num / den
    } else {
        raw.parse().ok()?
    };
    if fps.is_finite() && (1.0..=240.0).contains(&fps) {
        Some(fps)
    } else {
        None
    }
}

pub fn frame_histogram_l1(a: &OklabGrid, b: &OklabGrid) -> (f32, f32) {
    if a.pixels.len() != b.pixels.len() || a.pixels.is_empty() {
        return (1.0, 2.0);
    }
    let n = a.pixels.len() as f32;
    let mut dl_sum = 0.0_f32;
    let mut h_a_l = [0_u32; 16];
    let mut h_b_l = [0_u32; 16];
    let mut h_a_a = [0_u32; 8];
    let mut h_b_a = [0_u32; 8];
    let mut h_a_b = [0_u32; 8];
    let mut h_b_b = [0_u32; 8];

    let bin_ab = |v: f32| -> usize { ((v + 0.4) / 0.8 * 8.0).clamp(0.0, 7.0) as usize };

    for (pa, pb) in a.pixels.iter().zip(&b.pixels) {
        dl_sum += (pa.l - pb.l).abs();
        h_a_l[(pa.l * 16.0).clamp(0.0, 15.0) as usize] += 1;
        h_b_l[(pb.l * 16.0).clamp(0.0, 15.0) as usize] += 1;
        h_a_a[bin_ab(pa.a)] += 1;
        h_b_a[bin_ab(pb.a)] += 1;
        h_a_b[bin_ab(pa.b)] += 1;
        h_b_b[bin_ab(pb.b)] += 1;
    }

    let l1 = |ha: &[u32], hb: &[u32]| -> f32 {
        ha.iter()
            .zip(hb)
            .map(|(&x, &y)| (x as f32 - y as f32).abs() / n)
            .sum()
    };
    let hist_l1 = (l1(&h_a_l, &h_b_l) + l1(&h_a_a, &h_b_a) + l1(&h_a_b, &h_b_b)) / 3.0;
    (dl_sum / n, hist_l1)
}

pub fn is_scene_cut(prev: &OklabGrid, cur: &OklabGrid, frames_in_shot: u64) -> bool {
    if frames_in_shot < 12 {
        return false;
    }
    let (mean_abs_dl, hist_l1) = frame_histogram_l1(prev, cur);
    mean_abs_dl > 0.16 && hist_l1 > 0.45
}

fn bytes_to_rgb_grid(buf: &[u8], width: u32, height: u32) -> RgbGrid {
    let pixels = buf.as_chunks::<3>().0.to_vec();
    RgbGrid {
        width,
        height,
        pixels,
    }
}

fn finalize_shot_palette(end_frame: u64, snapshots: &[OklabGrid], colors: u16) -> ShotPalette {
    let mut all_pixels: Vec<Oklab> = Vec::new();
    let mut all_weights: Vec<f32> = Vec::new();
    for grid in snapshots {
        let w = palette::compute_importance_weights(grid);
        all_pixels.extend_from_slice(&grid.pixels);
        all_weights.extend_from_slice(&w);
    }

    if all_pixels.len() > MAX_PALETTE_SAMPLE_PIXELS {
        let stride = all_pixels.len().div_ceil(MAX_PALETTE_SAMPLE_PIXELS);
        let sampled_p: Vec<Oklab> = all_pixels.iter().step_by(stride).copied().collect();
        let sampled_w: Vec<f32> = all_weights.iter().step_by(stride).copied().collect();
        all_pixels = sampled_p;
        all_weights = sampled_w;
    }

    ShotPalette {
        end_frame,
        palette: palette::extract_palette_weighted(&all_pixels, &all_weights, colors),
    }
}

fn extract_shot_palettes(
    input: &Path,
    grid_w: u32,
    grid_h: u32,
    out_fps: f64,
    colors: u16,
) -> Result<Vec<ShotPalette>> {
    let vf = format!("fps={out_fps:.6},scale={grid_w}:{grid_h}:flags=area");
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = spawn_tool(&mut cmd, "ffmpeg")?;
    let stdout = child.stdout.take().context("无法获取解码输出流")?;
    let stderr = child.stderr.take().context("无法获取解码错误流")?;

    let frame_bytes = (grid_w as usize) * (grid_h as usize) * 3;
    let mut shots = Vec::new();

    let stderr_text = std::thread::scope(|scope| -> Result<String> {
        let err_handle = scope.spawn(move || {
            let mut s = String::new();
            let mut r = stderr;
            let _ = r.read_to_string(&mut s);
            s
        });

        let mut reader = BufReader::new(stdout);
        let mut buf = vec![0_u8; frame_bytes];
        let mut frame_idx = 0_u64;
        let mut shot_start = 0_u64;
        let mut prev_grid: Option<OklabGrid> = None;
        let mut snapshots: Vec<OklabGrid> = Vec::new();
        let mut sample_stride = 1_u64;

        loop {
            match reader.read_exact(&mut buf) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e).context("Pass 1 读取视频帧失败"),
            }
            let lab_grid = bytes_to_rgb_grid(&buf, grid_w, grid_h).to_oklab();

            if let Some(ref prev) = prev_grid {
                let frames_in_shot = frame_idx - shot_start;
                if is_scene_cut(prev, &lab_grid, frames_in_shot) {
                    shots.push(finalize_shot_palette(frame_idx - 1, &snapshots, colors));
                    shot_start = frame_idx;
                    snapshots.clear();
                    sample_stride = 1;
                }
            }

            let rel = frame_idx - shot_start;
            if rel.is_multiple_of(sample_stride) {
                snapshots.push(lab_grid.clone());
                if snapshots.len() > MAX_SHOT_SNAPSHOTS {
                    // Thin evenly across the shot so long scenes stay bounded in RAM.
                    let thinned: Vec<OklabGrid> = snapshots.into_iter().step_by(2).collect();
                    snapshots = thinned;
                    sample_stride *= 2;
                }
            }

            prev_grid = Some(lab_grid);
            frame_idx += 1;
        }

        if frame_idx > shot_start && !snapshots.is_empty() {
            shots.push(finalize_shot_palette(frame_idx - 1, &snapshots, colors));
        }

        Ok(err_handle.join().unwrap_or_default())
    })?;

    let status = child.wait().context("等待 ffmpeg Pass 1 结束失败")?;
    if !status.success() {
        bail!("ffmpeg Pass 1 失败: {}", stderr_text.trim());
    }
    ensure!(!shots.is_empty(), "输入视频不包含有效视频帧");
    Ok(shots)
}

pub fn process_video(
    input: &Path,
    output: &Path,
    cfg: &PixelConfig,
    video_cfg: &VideoConfig,
) -> Result<VideoSummary> {
    let format = VideoOutputFormat::from_path(output)?;
    let info = probe_video(input)?;

    let out_fps = match video_cfg.fps {
        Some(f) => f,
        None if format == VideoOutputFormat::Gif => info.fps.min(15.0),
        None => info.fps,
    };

    let grid_w = cfg.width.get();
    let grid_h = preprocess::target_height(info.width, info.height, grid_w);
    let (pre_w, pre_h) = match cfg.sampler {
        SamplerMode::Slic => (4 * grid_w, 4 * grid_h),
        SamplerMode::Area => {
            let pw = info.width.min(4 * grid_w);
            (pw, preprocess::target_height(info.width, info.height, pw))
        }
    };

    let scale = match format {
        VideoOutputFormat::Gif => cfg.scale.resolve_for_gif(grid_w),
        _ => cfg.scale.resolve_for_video(grid_w, grid_h),
    };
    let out_w = grid_w * scale;
    let out_h = grid_h * scale;

    let shot_palettes = match &cfg.palette {
        PaletteSpec::Adaptive(colors) => {
            extract_shot_palettes(input, grid_w, grid_h, out_fps, *colors)?
        }
        PaletteSpec::Builtin(builtin) => vec![ShotPalette {
            end_frame: u64::MAX,
            palette: builtin.to_palette(),
        }],
        PaletteSpec::File(path) => vec![ShotPalette {
            end_frame: u64::MAX,
            palette: Palette::from_hex_file(path)?,
        }],
    };

    let vf_dec = format!("fps={out_fps:.6},scale={pre_w}:{pre_h}:flags=area");
    let mut dec_cmd = Command::new("ffmpeg");
    dec_cmd
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(input)
        .args([
            "-vf", &vf_dec, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let use_audio = format != VideoOutputFormat::Gif && video_cfg.include_audio && info.has_audio;
    let size_arg = format!("{out_w}x{out_h}");
    let fps_arg = format!("{out_fps:.6}");

    let mut enc_cmd = Command::new("ffmpeg");
    enc_cmd.args([
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &size_arg,
        "-r",
        &fps_arg,
        "-i",
        "pipe:0",
    ]);
    if use_audio {
        enc_cmd
            .arg("-i")
            .arg(input)
            .args(["-map", "0:v:0", "-map", "1:a:0"]);
    }

    let need_even_pad =
        format != VideoOutputFormat::Gif && (!out_w.is_multiple_of(2) || !out_h.is_multiple_of(2));
    match format {
        VideoOutputFormat::Mp4 | VideoOutputFormat::Mov => {
            if need_even_pad {
                enc_cmd.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]);
            }
            enc_cmd.args([
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]);
            if use_audio {
                enc_cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
            }
        }
        VideoOutputFormat::Mkv => {
            if need_even_pad {
                enc_cmd.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]);
            }
            enc_cmd.args([
                "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            ]);
            if use_audio {
                enc_cmd.args(["-c:a", "aac", "-b:a", "192k", "-shortest"]);
            }
        }
        VideoOutputFormat::Webm => {
            if need_even_pad {
                enc_cmd.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]);
            }
            enc_cmd.args([
                "-c:v",
                "libvpx-vp9",
                "-crf",
                "24",
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]);
            if use_audio {
                enc_cmd.args(["-c:a", "libopus", "-b:a", "128k", "-shortest"]);
            }
        }
        VideoOutputFormat::Gif => {
            enc_cmd.args([
                "-filter_complex",
                "[0:v]split[s0][s1];[s0]palettegen=max_colors=256:reserve_transparent=0[p];[s1][p]paletteuse=dither=none:diff_mode=rectangle",
            ]);
        }
    }
    enc_cmd
        .arg(output)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped());

    let mut dec_child = spawn_tool(&mut dec_cmd, "ffmpeg")?;
    let mut enc_child = spawn_tool(&mut enc_cmd, "ffmpeg")?;

    let dec_stdout = dec_child.stdout.take().context("无法获取解码输出流")?;
    let dec_stderr = dec_child.stderr.take().context("无法获取解码错误流")?;
    let enc_stdin = enc_child.stdin.take().context("无法获取编码输入流")?;
    let enc_stderr = enc_child.stderr.take().context("无法获取编码错误流")?;

    let pre_frame_bytes = (pre_w as usize) * (pre_h as usize) * 3;
    let hysteresis = 0.030 * video_cfg.stability;
    let mut frame_idx = 0_u64;

    let (dec_err_text, enc_err_text) = std::thread::scope(|scope| -> Result<(String, String)> {
        let dec_err_h = scope.spawn(move || {
            let mut s = String::new();
            let mut r = dec_stderr;
            let _ = r.read_to_string(&mut s);
            s
        });
        let enc_err_h = scope.spawn(move || {
            let mut s = String::new();
            let mut r = enc_stderr;
            let _ = r.read_to_string(&mut s);
            s
        });

        let mut reader = BufReader::new(dec_stdout);
        let mut writer = BufWriter::new(enc_stdin);
        let mut buf = vec![0_u8; pre_frame_bytes];

        let mut shot_cursor = 0_usize;
        let mut prev_working: Option<OklabGrid> = None;
        let mut prev_indices: Option<Vec<u16>> = None;

        loop {
            match reader.read_exact(&mut buf) {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e).context("Pass 2 读取视频帧失败"),
            }

            while shot_cursor + 1 < shot_palettes.len()
                && frame_idx > shot_palettes[shot_cursor].end_frame
            {
                shot_cursor += 1;
                prev_working = None;
                prev_indices = None;
            }
            let active_palette = &shot_palettes[shot_cursor].palette;

            let pre_rgb = bytes_to_rgb_grid(&buf, pre_w, pre_h);
            let smoothed = preprocess::bilateral_filter(
                &pre_rgb,
                cfg.bilateral_radius,
                cfg.bilateral_sigma_color,
                cfg.bilateral_sigma_space,
            );
            let sharpened =
                preprocess::unsharp_oklab_l(&smoothed, cfg.unsharp_amount, cfg.unsharp_sigma);
            let mut working = match cfg.sampler {
                SamplerMode::Slic => preprocess::slic_grid_aligned(&sharpened, 4, 0.08, 10),
                SamplerMode::Area => preprocess::resize_area(&sharpened, grid_w, grid_h).to_oklab(),
            };

            if let Some(ref prev_w) = prev_working {
                working = quantize::temporal_smooth_working(&working, prev_w, video_cfg.stability);
            }

            let mut indices = quantize::quantize_temporal(
                &working,
                active_palette,
                cfg.dither,
                cfg.dither_strength,
                prev_indices.as_deref(),
                hysteresis,
            );
            if cfg.orphan_cleanup {
                indices = quantize::orphan_cleanup(&indices, &working, active_palette);
            }

            let pixel_grid = PixelGrid {
                width: grid_w,
                height: grid_h,
                indices: indices.clone(),
                palette: active_palette.clone(),
            };
            let upscaled = pixel_grid.render_rgb_image(scale)?;
            writer
                .write_all(upscaled.as_raw())
                .context("写入编码器帧数据失败")?;

            prev_working = Some(working);
            prev_indices = Some(indices);
            frame_idx += 1;
        }

        writer.flush().context("刷新编码器缓冲失败")?;
        drop(writer);

        Ok((
            dec_err_h.join().unwrap_or_default(),
            enc_err_h.join().unwrap_or_default(),
        ))
    })?;

    let dec_status = dec_child.wait().context("等待 ffmpeg 解码进程失败")?;
    let enc_status = enc_child.wait().context("等待 ffmpeg 编码进程失败")?;
    if !dec_status.success() {
        bail!("ffmpeg 解码失败: {}", dec_err_text.trim());
    }
    if !enc_status.success() {
        bail!("ffmpeg 编码失败: {}", enc_err_text.trim());
    }

    Ok(VideoSummary {
        frames: frame_idx,
        shots: shot_palettes.len(),
        grid_width: grid_w,
        grid_height: grid_h,
        out_width: out_w,
        out_height: out_h,
        scale,
        fps: out_fps,
        has_audio: use_audio,
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::color::Oklab;
    use crate::grid::OklabGrid;

    use super::{VideoOutputFormat, is_scene_cut, is_video_input, parse_ffprobe_video_info};

    #[test]
    fn parses_ffprobe_dimensions_rotation_and_fractional_fps() {
        let normal = "width=1920\nheight=1080\navg_frame_rate=30000/1001\nr_frame_rate=30/1\n";
        let (w, h, fps) = parse_ffprobe_video_info(normal).unwrap();
        assert_eq!((w, h), (1920, 1080));
        assert!((fps - 29.97).abs() < 0.02);

        let rotated = "width=1920\nheight=1080\navg_frame_rate=30/1\nTAG:rotate=90\n";
        let (rw, rh, _) = parse_ffprobe_video_info(rotated).unwrap();
        assert_eq!((rw, rh), (1080, 1920));

        let side_rot = "width=1280\nheight=720\nr_frame_rate=24/1\nrotation=-90\n";
        let (sw, sh, sfps) = parse_ffprobe_video_info(side_rot).unwrap();
        assert_eq!((sw, sh), (720, 1280));
        assert!((sfps - 24.0).abs() < 1e-6);
    }

    #[test]
    fn detects_video_inputs_and_output_formats() {
        assert!(is_video_input(Path::new("clip.MP4")));
        assert!(is_video_input(Path::new("anim.gif")));
        assert!(!is_video_input(Path::new("photo.jpg")));
        assert_eq!(
            VideoOutputFormat::from_path(Path::new("out.mp4")).unwrap(),
            VideoOutputFormat::Mp4
        );
        assert_eq!(
            VideoOutputFormat::from_path(Path::new("out.GIF")).unwrap(),
            VideoOutputFormat::Gif
        );
        assert!(VideoOutputFormat::from_path(Path::new("out.png")).is_err());
    }

    #[test]
    fn scene_cut_triggers_only_after_min_shot_length_and_large_shift() {
        let dark = OklabGrid {
            width: 8,
            height: 8,
            pixels: vec![
                Oklab {
                    l: 0.1,
                    a: 0.0,
                    b: 0.0
                };
                64
            ],
        };
        let bright = OklabGrid {
            width: 8,
            height: 8,
            pixels: vec![
                Oklab {
                    l: 0.9,
                    a: 0.1,
                    b: 0.1
                };
                64
            ],
        };
        assert!(!is_scene_cut(&dark, &bright, 5));
        assert!(!is_scene_cut(&dark, &dark, 20));
        assert!(is_scene_cut(&dark, &bright, 12));
    }
}
