# ASCII Image Studio

将照片或视频转换为保留主体细节、光影层次与真实色彩的像素风格作品。

> 原 ASCII 终端字符画版本已归档至 Git 标签 `v0.1-ascii-archive`。

## 环境要求

Rust 1.88 或更高版本（edition 2024）。

## 构建与使用

```bash
cargo build --release
./target/release/ascii-image-studio photo.jpg
```

未指定 `-o` 时，默认在当前目录输出 `<文件名>-pixel.png`。

```bash
./target/release/ascii-image-studio photo.jpg --style balanced -o portrait.png
./target/release/ascii-image-studio photo.jpg --width 160 --colors 32 --dither blue-noise -o out.png
./target/release/ascii-image-studio photo.jpg --palette endesga32 -o retro.png
./target/release/ascii-image-studio clip.mp4 -o clip-pixel.mp4
./target/release/ascii-image-studio clip.mp4 --fps 12 --stability 0.6 -o clip-pixel.gif
```

处理视频或 GIF 时需本机已安装 `ffmpeg` 与 `ffprobe`；仅处理静态图片时不依赖外部程序。

### 风格预设（`--style`）

| 预设 | 逻辑宽度 | 色板 | 抖动 | 适用场景 |
| --- | ---: | --- | --- | --- |
| `realistic`（默认） | 192 px | 48 色自适应 Oklab | Bayer 4x4（强度 0.45） | 人物神态、风景光影与写实细节 |
| `balanced` | 144 px | 32 色自适应 Oklab | 16x16 蓝噪声（强度 0.50） | 均衡像素颗粒与柔和渐变过渡 |
| `abstract` | 96 px | 24 色自适应 Oklab | 无抖动（Gerstner SLIC 超像素） | 手绘点绘感与大块面轮廓抽象 |
| `retro` | 128 px | ENDESGA-32 固定色板 | Bayer 4x4（强度 0.60） | 复古游戏风格色调 |

### 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-o, --output` | `<文件名>-pixel.png/.mp4/.gif` | 图片支持 `.png`、`.webp`、`.jpg`、`.jpeg`、`.bmp`；视频支持 `.mp4`、`.mov`、`.mkv`、`.webm`、`.gif` |
| `--style` | `realistic` | 预设风格：`realistic`、`balanced`、`abstract`、`retro` |
| `-w, --width` | 按预设（192） | 逻辑像素列数，覆盖预设宽度 |
| `-c, --colors` | 按预设（48） | 自适应色板颜色数量（2 到 256），与 `--palette` 互斥 |
| `--palette` | 无 | 内置色板（`endesga32`、`pico8`、`gameboy`）或 `.hex` 色板文件 |
| `--dither` | 按预设（`bayer`） | 过渡带抖动算法：`none`、`bayer`、`blue-noise` |
| `--dither-strength` | 按预设（0.45） | 过渡带抖动强度（0.0 到 1.0） |
| `-s, --scale` | 自动 | 整数最近邻放大倍数（图片约 960 px 宽，视频偶数倍约 1280 px，GIF 约 640 px） |
| `--no-cleanup` | 关闭 | 禁用对比度保护的孤立 1x1 像素清理 |
| `--fps` | 源帧率（GIF 上限 15） | 视频输出帧率（1.0 到 240.0） |
| `--stability` | `0.5` | 视频时序抗闪烁强度（0.0 关闭，1.0 最强） |
| `--no-audio` | 关闭 | 视频输出不保留音轨 |
| `--ui` | 关闭 | 启动本地网页实时调参预览界面 |
| `--port` | `7860` | 本地网页服务端口（`0` 为随机空闲端口） |
| `--no-open` | 关闭 | 启动网页界面时不自动打开浏览器 |

### 本地网页预览界面（`--ui`）

```bash
./target/release/ascii-image-studio --ui
./target/release/ascii-image-studio --ui photo.jpg
```

支持拖拽或选择本地照片与视频、实时切换 `写实 V1` / `均衡 V2` / `超像素 V3` / `复古 V4` 预设、拖动分割线对照原图、点选或导出 `.hex` 色板，并直接导出 PNG、WebP、MP4 或 GIF。

## 处理管线

1. **EXIF 方向校正与预平滑**：解码时应用 EXIF 旋转，在 Oklab 前先按 4 倍工作宽度做双边滤波保边降噪，并在 Oklab 明度通道做轻量非锐化。
2. **区域下采样**：按精确覆盖面积缩放到目标逻辑像素网格。
3. **重要性加权 Oklab 色板提取**：结合色度与明度梯度权重在 Oklab 空间执行确定性 K-means++ 聚类，保住眼神光等高对比小面积关键色。
4. **过渡带受控有序抖动**：只在近邻色板色过渡带按阈值矩阵混合，平坦区域保持整洁色块，高对比边界不产生棋盘噪点。
5. **孤立像素清理与整数放大**：清理低对比 1x1 孤立杂点并保留高对比细节，最后按整数倍最近邻放大导出。
6. **视频时序一致性**：对自适应色板先做镜头切分与镜头锁定色板提取，再结合运动门控 Oklab 时序平滑、色板滞回防闪烁与偶数倍 `yuv420p` 对齐编码。

## 示例

默认预设（`realistic`：192 px 宽、48 色 Oklab、5x 最近邻放大）：

| 原图 | 像素风格 |
| --- | --- |
| ![风景原图](docs/landscape-original.jpg) | ![风景像素图](docs/landscape-pixel.png) |
| ![人像原图](samples/portrait.jpg) | ![人像像素图](docs/portrait-pixel.png) |

## 开发与验证

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --all-targets --all-features
python3 scripts/verify_pixel.py
```

CI 在推送和拉取请求时运行上述检查并构建 Linux x86_64、macOS arm64、macOS x86_64 与 Windows x86_64 二进制，配置见 `.github/workflows/ci.yml`。

## 许可

代码按 MIT 许可发布。示例图片取自 Wikimedia Commons：

- 人像：[Migrant Mother](https://commons.wikimedia.org/wiki/File:Migrant_Mother_%28LOC_fsa.8b29516%29.jpg)，作者 Dorothea Lange（美国国会图书馆），Public domain。
- 风景：[Backlit Margarita Island Sunset in Las Guevaras, Venezuela](https://commons.wikimedia.org/wiki/File:Backlit_Margarita_Island_Sunset_in_Las_Guevaras,_Venezuela_CaptureNX2.jpg)，作者 Wilfredor，CC0 1.0。
