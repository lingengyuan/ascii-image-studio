#!/usr/bin/env python3
"""Deterministic photo and video quality verification for ascii-image-studio."""

from __future__ import annotations

import hashlib
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent.parent
BIN = REPO_ROOT / "target" / "release" / "ascii-image-studio"

PHOTO_SAMPLES = [
    ("landscape", REPO_ROOT / "docs" / "landscape-original.jpg"),
    ("portrait", REPO_ROOT / "samples" / "portrait.jpg"),
    ("lineart", REPO_ROOT / "samples" / "lineart.jpg"),
    ("high-texture", REPO_ROOT / "samples" / "high-texture.png"),
    ("low-contrast", REPO_ROOT / "samples" / "low-contrast.png"),
]


def srgb_to_oklab(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, np.power(np.maximum((c + 0.055) / 1.055, 0.0), 2.4))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_, m_, s_ = np.cbrt(l), np.cbrt(m), np.cbrt(s)
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_out = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_out], axis=-1).astype(np.float32)


def sobel_corr(lab_ref: np.ndarray, lab_ren: np.ndarray) -> float:
    gx1 = cv2.Sobel(lab_ref[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(lab_ref[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    m1 = np.hypot(gx1, gy1).reshape(-1)
    gx2 = cv2.Sobel(lab_ren[..., 0], cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(lab_ren[..., 0], cv2.CV_32F, 0, 1, ksize=3)
    m2 = np.hypot(gx2, gy2).reshape(-1)
    if np.std(m1) <= 1e-8 or np.std(m2) <= 1e-8:
        return 0.0
    return float(np.corrcoef(m1, m2)[0, 1])


def orphan_ratio_pct(rgb: np.ndarray) -> float:
    h, w, _ = rgb.shape
    r32 = rgb.astype(np.int32)
    key = (r32[..., 0] << 16) | (r32[..., 1] << 8) | r32[..., 2]
    padded = np.full((h + 2, w + 2), -1, dtype=np.int32)
    padded[1:-1, 1:-1] = key
    same = (
        (padded[0:h, 1 : w + 1] == key)
        | (padded[2 : h + 2, 1 : w + 1] == key)
        | (padded[1 : h + 1, 0:w] == key)
        | (padded[1 : h + 1, 2 : w + 2] == key)
    )
    return float(np.mean(~same) * 100.0)


def verify_photos(tmp: Path) -> None:
    print("## Photo Benchmark (V1 Realistic, 3 runs each)\n")
    print("| sample | grid | colors | Oklab dE | Sobel corr | orphan % | median ms | deterministic |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")

    for name, src in PHOTO_SAMPLES:
        out_path = tmp / f"{name}.png"
        hashes = []
        times_ms = []
        for _ in range(3):
            t0 = time.perf_counter()
            res = subprocess.run([str(BIN), str(src), "-o", str(out_path)], check=True, capture_output=True, text=True)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            hashes.append(hashlib.sha256(out_path.read_bytes()).hexdigest())

        det = len(set(hashes)) == 1
        assert det, f"{name}: non-deterministic output"

        m = re.search(r"\((\d+)x(\d+) @ (\d+)x, (\d+) colors\)", res.stdout)
        assert m, f"unexpected CLI output: {res.stdout}"
        gw, gh, scale, reported_colors = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        assert reported_colors <= 48, f"{name}: colors={reported_colors} > 48"

        ren_full = np.array(Image.open(out_path).convert("RGB"), dtype=np.uint8)
        assert ren_full.shape[:2] == (gh * scale, gw * scale)
        # Sample exact pixel centers to recover the logical grid.
        ren_grid = ren_full[::scale, ::scale]

        src_rgb = np.array(ImageOps.exif_transpose(Image.open(src)).convert("RGB"), dtype=np.uint8)
        ref_grid = cv2.resize(src_rgb, (gw, gh), interpolation=cv2.INTER_AREA)

        lab_ren = srgb_to_oklab(ren_grid)
        lab_ref = srgb_to_oklab(ref_grid)
        de = float(np.mean(np.linalg.norm(lab_ren - lab_ref, axis=-1)))
        sc = sobel_corr(lab_ref, lab_ren)
        orp = orphan_ratio_pct(ren_grid)
        med = statistics.median(times_ms)

        assert de < 0.05, f"{name}: Oklab dE too high ({de:.4f})"
        assert sc > 0.85, f"{name}: Sobel corr too low ({sc:.4f})"

        print(f"| {name} | {gw}x{gh} | {reported_colors} | {de:.4f} | {sc:.4f} | {orp:.2f}% | {med:.1f} | yes |")


def decode_frames(path: Path, w: int, h: int) -> list[np.ndarray]:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    fb = w * h * 3
    return [np.frombuffer(raw[i : i + fb], dtype=np.uint8).reshape(h, w, 3) for i in range(0, len(raw) - fb + 1, fb)]


def verify_video(tmp: Path) -> None:
    src_mp4 = tmp / "synth.mp4"
    w, h, fps = 192, 144, 15
    # 2s @ 15fps = 30 frames: shot 1 (0..14) cool blue-gray noisy bg + moving orange square;
    # shot 2 (15..29) warm sunset-tan noisy bg + moving dark square.
    rng = np.random.default_rng(7)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", str(src_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    src_frames: list[np.ndarray] = []
    for f in range(30):
        base_color = np.array([78, 102, 130], dtype=np.int16) if f < 15 else np.array([210, 150, 95], dtype=np.int16)
        noise = rng.integers(-9, 10, size=(h, w, 3), dtype=np.int16)
        frame = np.clip(base_color + noise, 0, 255).astype(np.uint8)
        # Moving high-contrast box in bottom half (y in 80..112)
        bx = 16 + (f % 15) * 10
        box_color = (240, 75, 40) if f < 15 else (35, 30, 50)
        frame[80:112, bx : bx + 28] = box_color
        src_frames.append(frame)
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0

    out_unstable = tmp / "out_s0.mp4"
    out_stable = tmp / "out_s05.mp4"
    out_gif = tmp / "out.gif"

    subprocess.run(
        [str(BIN), str(src_mp4), "--width", "96", "--colors", "24", "--scale", "4", "--stability", "0.0", "-o", str(out_unstable)],
        check=True, capture_output=True, text=True,
    )
    res_stable = subprocess.run(
        [str(BIN), str(src_mp4), "--width", "96", "--colors", "24", "--scale", "4", "--stability", "0.5", "-o", str(out_stable)],
        check=True, capture_output=True, text=True,
    )
    assert "2 shot(s)" in res_stable.stdout, f"expected 2 shots at scene cut, got: {res_stable.stdout}"

    subprocess.run(
        [str(BIN), str(src_mp4), "--width", "96", "--colors", "24", "--scale", "2", "-o", str(out_gif)],
        check=True, capture_output=True, text=True,
    )
    gif_img = Image.open(out_gif)
    assert getattr(gif_img, "n_frames", 1) >= 20

    f0 = decode_frames(out_unstable, 96 * 4, 72 * 4)
    f5 = decode_frames(out_stable, 96 * 4, 72 * 4)
    assert len(f0) == 30 and len(f5) == 30

    # Static upper band (y < 70 * 4) excludes moving box (y >= 80/2 * 4 = 160). Check within each shot.
    def static_flip_pct(frames: list[np.ndarray]) -> float:
        diffs = 0
        total = 0
        for idx_pair in list(range(0, 14)) + list(range(15, 29)):
            a = frames[idx_pair][:140, :]
            b = frames[idx_pair + 1][:140, :]
            diffs += int(np.any(a != b, axis=-1).sum())
            total += a.shape[0] * a.shape[1]
        return diffs / total * 100.0

    flip_0 = static_flip_pct(f0)
    flip_5 = static_flip_pct(f5)
    assert flip_5 < flip_0 * 0.65, f"expected strong flicker reduction: s0={flip_0:.2f}%, s0.5={flip_5:.2f}%"

    # Check moving-box edge preservation on frame 10 (no ghosting)
    ref_small = cv2.resize(src_frames[10], (96, 72), interpolation=cv2.INTER_AREA)
    ren_small = f5[10][::4, ::4]
    box_sobel = sobel_corr(srgb_to_oklab(ref_small), srgb_to_oklab(ren_small))
    assert box_sobel > 0.85, f"moving object edge corr too low: {box_sobel:.4f}"

    print("\n## Video Anti-Flicker & Scene-Cut Check\n")
    print(f"- Static-region frame-to-frame flip rate: `stability=0.0` = **{flip_0:.2f}%** vs `stability=0.5` = **{flip_5:.2f}%**")
    print(f"- Scene cut detection: **2 shot(s)**")
    print(f"- Moving-box Sobel edge corr (frame 10): **{box_sobel:.4f}**")
    print(f"- GIF frames decoded: **{getattr(gif_img, 'n_frames', 1)}**")


def main() -> int:
    if not BIN.is_file():
        print(f"Release binary missing at {BIN}; run `cargo build --release` first.", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="verify-pixel-") as td:
        tmp = Path(td)
        verify_photos(tmp)
        verify_video(tmp)
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
