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
    ] {
        let out = run(&args);
        assert!(!out.status.success(), "args={args:?} unexpectedly passed");
    }
}
