use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use image::{DynamicImage, Rgb, RgbImage};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> Self {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ascii-image-studio-{name}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_ascii-image-studio")
}

fn run(args: &[&str]) -> Output {
    Command::new(bin()).args(args).output().unwrap()
}

fn path_str(path: &Path) -> &str {
    path.to_str().unwrap()
}

fn write_test_photo(path: &Path, width: u32, height: u32) {
    let mut img = RgbImage::new(width, height);
    for y in 0..height {
        for x in 0..width {
            let r = (x * 255 / width.saturating_sub(1).max(1)) as u8;
            let g = (y * 255 / height.saturating_sub(1).max(1)) as u8;
            let b = (((x + y) * 127) / (width + height).max(1)) as u8;
            img.put_pixel(x, y, Rgb([r, g, b]));
        }
    }
    DynamicImage::ImageRgb8(img).save(path).unwrap();
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "status={:?}\nstdout={}\nstderr={}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn default_v1_run_is_deterministic_and_respects_color_budget() {
    let temp = TempDir::new("v1-determinism");
    let input = temp.path("sample.png");
    let out1 = temp.path("out1.png");
    let out2 = temp.path("out2.png");
    write_test_photo(&input, 320, 240);

    let r1 = run(&[path_str(&input), "-o", path_str(&out1)]);
    assert_success(&r1);
    let r2 = run(&[path_str(&input), "-o", path_str(&out2)]);
    assert_success(&r2);

    let bytes1 = fs::read(&out1).unwrap();
    let bytes2 = fs::read(&out2).unwrap();
    assert_eq!(bytes1, bytes2);

    let rendered = image::open(&out1).unwrap().to_rgb8();
    // V1 width=192 -> Auto scale=5 -> 960px wide; 240/320 * 192 = 144 -> 720px tall
    assert_eq!(rendered.width(), 960);
    assert_eq!(rendered.height(), 720);

    let unique: HashSet<[u8; 3]> = rendered.pixels().map(|p| p.0).collect();
    assert!(!unique.is_empty() && unique.len() <= 48);
}

#[test]
fn omitted_output_writes_pixel_png_in_current_directory() {
    let temp = TempDir::new("default-out");
    let input = temp.path("sunset.png");
    write_test_photo(&input, 200, 100);

    let output = Command::new(bin())
        .current_dir(&temp.0)
        .args([path_str(&input), "--width", "64", "--scale", "2"])
        .output()
        .unwrap();
    assert_success(&output);

    let expected_out = temp.path("sunset-pixel.png");
    assert!(expected_out.is_file());
    let img = image::open(&expected_out).unwrap().to_rgb8();
    assert_eq!(img.width(), 128);
    assert_eq!(img.height(), 64);
}

#[test]
fn presets_and_custom_hex_palette_restrict_output_colors() {
    let temp = TempDir::new("presets");
    let input = temp.path("photo.png");
    write_test_photo(&input, 256, 192);

    let balanced_out = temp.path("balanced.png");
    assert_success(&run(&[
        path_str(&input),
        "--style",
        "balanced",
        "-o",
        path_str(&balanced_out),
    ]));
    let b_img = image::open(&balanced_out).unwrap().to_rgb8();
    assert_eq!(b_img.width(), 144 * 7);

    let retro_out = temp.path("retro.png");
    assert_success(&run(&[
        path_str(&input),
        "--style",
        "retro",
        "--dither",
        "none",
        "--no-cleanup",
        "-o",
        path_str(&retro_out),
    ]));
    let r_img = image::open(&retro_out).unwrap().to_rgb8();
    assert_eq!(r_img.width(), 128 * 8);

    let abstract_out = temp.path("abstract.png");
    assert_success(&run(&[
        path_str(&input),
        "--style",
        "abstract",
        "-o",
        path_str(&abstract_out),
    ]));
    let a_img = image::open(&abstract_out).unwrap().to_rgb8();
    // 96px wide -> Auto scale=10 -> 960px wide
    assert_eq!(a_img.width(), 960);
    let a_unique: HashSet<[u8; 3]> = a_img.pixels().map(|p| p.0).collect();
    assert!(!a_unique.is_empty() && a_unique.len() <= 24);

    let hex_file = temp.path("custom.hex");
    fs::write(&hex_file, "#000000\n#ffffff\n#ff0000\n").unwrap();
    let hex_out = temp.path("custom.png");
    assert_success(&run(&[
        path_str(&input),
        "--width",
        "48",
        "--scale",
        "1",
        "--palette",
        path_str(&hex_file),
        "-o",
        path_str(&hex_out),
    ]));
    let h_img = image::open(&hex_out).unwrap().to_rgb8();
    let allowed: HashSet<[u8; 3]> = [[0, 0, 0], [255, 255, 255], [255, 0, 0]].into();
    for px in h_img.pixels() {
        assert!(allowed.contains(&px.0), "unexpected color {:?}", px.0);
    }
}

#[test]
fn invalid_cli_calls_exit_nonzero() {
    let temp = TempDir::new("invalid");
    let input = temp.path("in.png");
    write_test_photo(&input, 32, 32);
    let txt_out = temp.path("out.txt");
    let missing = temp.path("missing.png");

    for args in [
        vec![path_str(&input), "-o", path_str(&txt_out)],
        vec![path_str(&missing), "-o", "out.png"],
        vec![path_str(&input), "--width", "0"],
        vec![path_str(&input), "--colors", "1"],
        vec![path_str(&input), "--colors", "257"],
        vec![path_str(&input), "--colors", "16", "--palette", "pico8"],
        vec![path_str(&input), "--dither-strength", "1.5"],
        vec![path_str(&input), "--fps", "0"],
        vec![path_str(&input), "--stability", "1.2"],
    ] {
        let out = run(&args);
        assert!(!out.status.success(), "args={args:?} unexpectedly passed");
    }
}

fn has_ffmpeg() -> bool {
    Command::new("ffmpeg")
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn synth_noisy_video_with_audio(path: &Path) {
    let status = Command::new("ffmpeg")
        .args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x506880:s=160x120:r=12:d=1.0,noise=alls=8:allf=t+u,drawbox=x=20+t*80:y=40:w=28:h=28:color=0xf04030:t=fill",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
        ])
        .arg(path)
        .status()
        .unwrap();
    assert!(status.success(), "ffmpeg test video synthesis failed");
}

fn decode_raw_frames(path: &Path, width: u32, height: u32) -> Vec<Vec<u8>> {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .unwrap();
    assert!(out.status.success(), "ffmpeg decode failed");
    let frame_bytes = (width as usize) * (height as usize) * 3;
    out.stdout
        .chunks_exact(frame_bytes)
        .map(|c| c.to_vec())
        .collect()
}

fn static_corner_flip_count(frames: &[Vec<u8>], w: u32, _h: u32) -> usize {
    let mut flips = 0_usize;
    // Top-right corner (x in 120..w, y in 0..30) is untouched by the moving box.
    for pair in frames.windows(2) {
        for y in 0..30_usize {
            for x in 120..w as usize {
                let off = (y * w as usize + x) * 3;
                if pair[0][off..off + 3] != pair[1][off..off + 3] {
                    flips += 1;
                }
            }
        }
    }
    flips
}

#[test]
fn video_and_gif_conversion_preserves_audio_and_reduces_flicker() {
    if !has_ffmpeg() {
        return;
    }
    let temp = TempDir::new("video-e2e");
    let src_mp4 = temp.path("input.mp4");
    synth_noisy_video_with_audio(&src_mp4);

    let out_stable = temp.path("stable.mp4");
    assert_success(&run(&[
        path_str(&src_mp4),
        "--width",
        "64",
        "--colors",
        "16",
        "--scale",
        "4",
        "--stability",
        "0.5",
        "-o",
        path_str(&out_stable),
    ]));

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height",
            "-of",
            "default=noprint_wrappers=1",
        ])
        .arg(&out_stable)
        .output()
        .unwrap();
    assert_success(&probe);
    let probe_txt = String::from_utf8_lossy(&probe.stdout);
    assert!(probe_txt.contains("width=256"), "probe={probe_txt}");
    assert!(probe_txt.contains("height=192"), "probe={probe_txt}");
    assert!(
        probe_txt.contains("codec_type=audio"),
        "expected audio stream: {probe_txt}"
    );

    let out_no_audio = temp.path("no_audio.mp4");
    assert_success(&run(&[
        path_str(&src_mp4),
        "--width",
        "64",
        "--colors",
        "16",
        "--scale",
        "4",
        "--stability",
        "0.0",
        "--no-audio",
        "-o",
        path_str(&out_no_audio),
    ]));
    let probe_na = Command::new("ffprobe")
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
        .arg(&out_no_audio)
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&probe_na.stdout).contains("codec_type=audio"));

    let frames_stable = decode_raw_frames(&out_stable, 256, 192);
    let frames_unstable = decode_raw_frames(&out_no_audio, 256, 192);
    assert!(frames_stable.len() >= 10 && frames_unstable.len() >= 10);
    let flips_stable = static_corner_flip_count(&frames_stable, 256, 192);
    let flips_unstable = static_corner_flip_count(&frames_unstable, 256, 192);
    assert!(
        flips_stable < flips_unstable,
        "expected stability=0.5 ({flips_stable}) < stability=0.0 ({flips_unstable})"
    );

    let out_gif = temp.path("out.gif");
    assert_success(&run(&[
        path_str(&src_mp4),
        "--width",
        "64",
        "--colors",
        "16",
        "--scale",
        "2",
        "-o",
        path_str(&out_gif),
    ]));
    assert!(out_gif.is_file());
    let gif_img = image::open(&out_gif).unwrap().to_rgb8();
    assert_eq!(gif_img.width(), 128);
    assert_eq!(gif_img.height(), 96);
}

fn http_get(addr: &str, path: &str) -> (String, Vec<u8>) {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let mut stream = TcpStream::connect(addr).unwrap();
    let req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let headers = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = raw[split + 4..].to_vec();
    (headers, body)
}

#[test]
fn web_studio_serves_ui_state_and_live_preview() {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;

    let temp = TempDir::new("web-ui");
    let input = temp.path("sample.png");
    write_test_photo(&input, 160, 120);

    let mut child = Command::new(bin())
        .args(["--ui", "--no-open", "--port", "0", path_str(&input)])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let stdout = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout);
    let mut first_line = String::new();
    reader.read_line(&mut first_line).unwrap();
    let addr = first_line
        .trim()
        .strip_prefix("Pixel Studio running at http://")
        .expect("expected startup URL")
        .to_owned();

    let (h_root, b_root) = http_get(&addr, "/");
    assert!(h_root.starts_with("HTTP/1.1 200 OK"), "headers={h_root}");
    let html = String::from_utf8_lossy(&b_root);
    assert!(html.contains("Pixel Studio"));

    let (h_state, b_state) = http_get(&addr, "/api/state");
    assert!(h_state.starts_with("HTTP/1.1 200 OK"));
    let state_json = String::from_utf8_lossy(&b_state);
    assert!(state_json.contains("sample.png"), "state={state_json}");

    let (h_prev, b_prev) = http_get(&addr, "/api/preview?style=abstract");
    assert!(h_prev.starts_with("HTTP/1.1 200 OK"), "headers={h_prev}");
    assert!(h_prev.contains("X-Palette-Hex:"), "headers={h_prev}");
    assert!(h_prev.contains("X-Pixel-Colors:"), "headers={h_prev}");
    assert!(b_prev.starts_with(b"\x89PNG\r\n\x1a\n"));

    let _ = child.kill();
    let _ = child.wait();
}
