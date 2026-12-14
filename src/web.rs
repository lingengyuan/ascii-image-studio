use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Cursor, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use image::{ImageFormat, RgbImage};

use crate::config::{DitherMode, PaletteSpec, PixelConfig, ScaleMode, StylePreset, VideoConfig};
use crate::grid::{BuiltinPalette, RgbGrid};
use crate::pipeline;
use crate::video::{self, VideoInfo};

const STUDIO_HTML: &str = include_str!("../web/studio.html");
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_UPLOAD_BYTES: u64 = 512 * 1024 * 1024;
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct UiOptions {
    pub initial_input: Option<PathBuf>,
    pub port: u16,
    pub open_browser: bool,
}

struct StudioTempDir(PathBuf);

impl StudioTempDir {
    fn new() -> Result<Self> {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("pixel-studio-{}-{unique}", std::process::id()));
        fs::create_dir_all(&path)
            .with_context(|| format!("无法创建临时目录 {}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for StudioTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct MediaSession {
    id: String,
    filename: String,
    is_video: bool,
    source_path: PathBuf,
    preview_rgb: RgbGrid,
    original_png: Vec<u8>,
    video_info: Option<VideoInfo>,
}

struct StudioState {
    temp_dir: StudioTempDir,
    session: Option<MediaSession>,
}

impl StudioState {
    fn load_into_session(&mut self, path: &Path, display_name: &str) -> Result<()> {
        let id = format!("s{}", NEXT_ID.fetch_add(1, Ordering::Relaxed));
        let is_video = video::is_video_input(path);
        let (preview_rgb, video_info) = if is_video {
            let info = video::probe_video(path)?;
            let frame = extract_video_preview_frame(path, &info)?;
            (frame, Some(info))
        } else {
            (pipeline::load_rgb_grid(path)?, None)
        };

        let original_png = encode_rgb_grid_png(&preview_rgb)?;
        self.session = Some(MediaSession {
            id,
            filename: display_name.to_owned(),
            is_video,
            source_path: path.to_path_buf(),
            preview_rgb,
            original_png,
            video_info,
        });
        Ok(())
    }

    fn session_json(&self) -> String {
        let Some(ref s) = self.session else {
            return "{\"session\":null}".to_owned();
        };
        let (w, h, fps) = match &s.video_info {
            Some(info) => (info.width, info.height, info.fps),
            None => (s.preview_rgb.width, s.preview_rgb.height, 0.0),
        };
        format!(
            "{{\"session\":{{\"id\":{},\"filename\":{},\"is_video\":{},\"width\":{w},\"height\":{h},\"fps\":{fps:.3}}}}}",
            json_escape(&s.id),
            json_escape(&s.filename),
            s.is_video
        )
    }
}

pub fn serve_ui(opts: &UiOptions) -> Result<()> {
    let temp_dir = StudioTempDir::new()?;
    let mut state = StudioState {
        temp_dir,
        session: None,
    };
    if let Some(ref path) = opts.initial_input {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("input");
        state.load_into_session(path, name)?;
    }

    let addr = SocketAddr::from(([127, 0, 0, 1], opts.port));
    let listener = TcpListener::bind(addr).with_context(|| format!("无法监听本地端口 {addr}"))?;
    let local_addr = listener.local_addr()?;
    let url = format!("http://{local_addr}");
    println!("Pixel Studio running at {url}");
    let _ = std::io::stdout().flush();

    if opts.open_browser {
        open_browser_url(&url);
    }

    let shared = Arc::new(Mutex::new(state));
    for stream in listener.incoming() {
        let Ok(stream) = stream else {
            continue;
        };
        let shared_ref = Arc::clone(&shared);
        std::thread::spawn(move || {
            let _ = handle_connection(stream, &shared_ref);
        });
    }
    Ok(())
}

fn open_browser_url(url: &str) {
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(url).spawn();
    #[cfg(target_os = "linux")]
    let _ = Command::new("xdg-open").arg(url).spawn();
    #[cfg(target_os = "windows")]
    let _ = Command::new("cmd").args(["/C", "start", url]).spawn();
}

fn handle_connection(stream: TcpStream, shared: &Arc<Mutex<StudioState>>) -> Result<()> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader.read_line(&mut request_line)?;
    if n == 0 {
        return Ok(());
    }

    let mut parts = request_line
        .trim_end_matches(['\r', '\n'])
        .split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("/");

    let mut total_header_bytes = n;
    let mut content_length: u64 = 0;
    loop {
        let mut line = String::new();
        let bytes = reader.read_line(&mut line)?;
        total_header_bytes += bytes;
        if total_header_bytes > MAX_HEADER_BYTES {
            let mut stream = reader.into_inner();
            return send_json_error(&mut stream, 431, "请求头过大");
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if bytes == 0 || trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':')
            && name.trim().eq_ignore_ascii_case("content-length")
            && let Ok(len) = val.trim().parse::<u64>()
        {
            content_length = len;
        }
    }

    let (path, query_str) = raw_target.split_once('?').unwrap_or((raw_target, ""));
    let query = parse_query(query_str);

    if method == "POST" && path == "/api/upload" {
        if content_length == 0 || content_length > MAX_UPLOAD_BYTES {
            let mut stream = reader.into_inner();
            return send_json_error(&mut stream, 400, "上传文件大小超出限制（最大 512 MB）");
        }
        let raw_name = query
            .get("name")
            .map(String::as_str)
            .unwrap_or("upload.bin");
        let safe_name = sanitize_filename(raw_name);
        let dest_path = {
            let guard = shared.lock().unwrap();
            let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            guard.temp_dir.0.join(format!("upload_{seq}_{safe_name}"))
        };

        {
            let file = File::create(&dest_path)?;
            let mut writer = BufWriter::new(file);
            let mut limited = reader.by_ref().take(content_length);
            let copied = std::io::copy(&mut limited, &mut writer)?;
            writer.flush()?;
            if copied != content_length {
                let mut stream = reader.into_inner();
                return send_json_error(&mut stream, 400, "上传数据不完整");
            }
        }

        let mut stream = reader.into_inner();
        let mut guard = shared.lock().unwrap();
        return match guard.load_into_session(&dest_path, &safe_name) {
            Ok(()) => send_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &[],
                guard.session_json().as_bytes(),
            ),
            Err(err) => send_json_error(&mut stream, 400, &format!("{err:#}")),
        };
    }

    // Drain any small unused body before responding
    if content_length > 0 && content_length <= 65536 {
        let _ = std::io::copy(
            &mut reader.by_ref().take(content_length),
            &mut std::io::sink(),
        );
    }
    let mut stream = reader.into_inner();

    match (method, path) {
        ("GET", "/") => send_response(
            &mut stream,
            200,
            "OK",
            "text/html; charset=utf-8",
            &[("Cache-Control", "no-store")],
            STUDIO_HTML.as_bytes(),
        ),
        ("GET", "/api/state") => {
            let json = shared.lock().unwrap().session_json();
            send_response(
                &mut stream,
                200,
                "OK",
                "application/json; charset=utf-8",
                &[("Cache-Control", "no-store")],
                json.as_bytes(),
            )
        }
        ("GET", "/api/original") => {
            let png = {
                let guard = shared.lock().unwrap();
                match &guard.session {
                    Some(s) if query.get("id").is_none_or(|id| id == &s.id) => {
                        s.original_png.clone()
                    }
                    _ => return send_json_error(&mut stream, 404, "未找到对应媒体会话"),
                }
            };
            send_response(
                &mut stream,
                200,
                "OK",
                "image/png",
                &[("Cache-Control", "no-store")],
                &png,
            )
        }
        ("GET", "/api/preview") => handle_preview(&mut stream, shared, &query),
        ("POST", "/api/export") => handle_export(&mut stream, shared, &query),
        _ => send_json_error(&mut stream, 404, "接口不存在"),
    }
}

fn handle_preview(
    stream: &mut TcpStream,
    shared: &Arc<Mutex<StudioState>>,
    query: &HashMap<String, String>,
) -> Result<()> {
    let preview_rgb = {
        let guard = shared.lock().unwrap();
        match &guard.session {
            Some(s) if query.get("id").is_none_or(|id| id == &s.id) => s.preview_rgb.clone(),
            _ => return send_json_error(stream, 404, "未找到对应媒体会话"),
        }
    };

    let (cfg, _) = match parse_configs_from_query(query) {
        Ok(c) => c,
        Err(err) => return send_json_error(stream, 400, &format!("{err:#}")),
    };

    let t0 = Instant::now();
    let grid = match pipeline::pixelize(&preview_rgb, &cfg) {
        Ok(g) => g,
        Err(err) => return send_json_error(stream, 500, &format!("{err:#}")),
    };
    let scale = cfg.scale.resolve(grid.width);
    let rendered = match grid.render_rgb_image(scale) {
        Ok(img) => img,
        Err(err) => return send_json_error(stream, 500, &format!("{err:#}")),
    };
    let mut png_bytes = Vec::new();
    if let Err(err) = rendered.write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png) {
        return send_json_error(stream, 500, &format!("编码预览图失败: {err}"));
    }
    let elapsed_ms = t0.elapsed().as_millis();

    let mut used = vec![false; grid.palette.colors_rgb.len()];
    for &idx in &grid.indices {
        if let Some(slot) = used.get_mut(usize::from(idx)) {
            *slot = true;
        }
    }
    let hex_list: Vec<String> = grid
        .palette
        .colors_rgb
        .iter()
        .zip(used)
        .filter(|&(_, active)| active)
        .map(|(c, _)| format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2]))
        .collect();

    let w_str = grid.width.to_string();
    let h_str = grid.height.to_string();
    let c_str = hex_list.len().to_string();
    let s_str = scale.to_string();
    let ms_str = elapsed_ms.to_string();
    let hex_joined = hex_list.join(",");

    let headers = [
        ("Cache-Control", "no-store"),
        ("X-Pixel-Width", w_str.as_str()),
        ("X-Pixel-Height", h_str.as_str()),
        ("X-Pixel-Colors", c_str.as_str()),
        ("X-Pixel-Scale", s_str.as_str()),
        ("X-Render-Ms", ms_str.as_str()),
        ("X-Palette-Hex", hex_joined.as_str()),
    ];
    send_response(stream, 200, "OK", "image/png", &headers, &png_bytes)
}

fn handle_export(
    stream: &mut TcpStream,
    shared: &Arc<Mutex<StudioState>>,
    query: &HashMap<String, String>,
) -> Result<()> {
    let (is_video, source_path, preview_rgb, temp_base, filename) = {
        let guard = shared.lock().unwrap();
        match &guard.session {
            Some(s) if query.get("id").is_none_or(|id| id == &s.id) => (
                s.is_video,
                s.source_path.clone(),
                s.preview_rgb.clone(),
                guard.temp_dir.0.clone(),
                s.filename.clone(),
            ),
            _ => return send_json_error(stream, 404, "未找到对应媒体会话"),
        }
    };

    let (cfg, video_cfg) = match parse_configs_from_query(query) {
        Ok(c) => c,
        Err(err) => return send_json_error(stream, 400, &format!("{err:#}")),
    };

    let format = query
        .get("format")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| if is_video { "mp4".into() } else { "png".into() });

    let (mime, ext) = match format.as_str() {
        "png" if !is_video => ("image/png", "png"),
        "webp" if !is_video => ("image/webp", "webp"),
        "mp4" if is_video => ("video/mp4", "mp4"),
        "gif" if is_video => ("image/gif", "gif"),
        _ => return send_json_error(stream, 400, "导出格式与当前媒体类型不匹配"),
    };

    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let out_path = temp_base.join(format!("export_{seq}.{ext}"));

    let export_res: Result<()> = if is_video {
        video::process_video(&source_path, &out_path, &cfg, &video_cfg).map(|_| ())
    } else {
        let grid = pipeline::pixelize(&preview_rgb, &cfg)?;
        let scale = cfg.scale.resolve(grid.width);
        pipeline::save_pixel_grid(&grid, scale, &out_path).map(|_| ())
    };

    if let Err(err) = export_res {
        let _ = fs::remove_file(&out_path);
        return send_json_error(stream, 500, &format!("{err:#}"));
    }

    let bytes = fs::read(&out_path);
    let _ = fs::remove_file(&out_path);
    let bytes = match bytes {
        Ok(b) => b,
        Err(err) => return send_json_error(stream, 500, &format!("读取导出文件失败: {err}")),
    };

    let stem = Path::new(&filename)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let disp = format!("attachment; filename=\"{stem}-pixel.{ext}\"");
    send_response(
        stream,
        200,
        "OK",
        mime,
        &[
            ("Cache-Control", "no-store"),
            ("Content-Disposition", disp.as_str()),
        ],
        &bytes,
    )
}

fn parse_configs_from_query(query: &HashMap<String, String>) -> Result<(PixelConfig, VideoConfig)> {
    let preset = match query
        .get("style")
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("balanced") => StylePreset::Balanced,
        Some("abstract") => StylePreset::Abstract,
        Some("retro") => StylePreset::Retro,
        _ => StylePreset::Realistic,
    };
    let mut cfg = PixelConfig::from_preset(preset);

    if let Some(w_str) = query.get("width") {
        let w: u32 = w_str.parse().context("width 必须是正整数")?;
        cfg.width = NonZeroU32::new(w).context("width 必须大于 0")?;
    }
    if let Some(pal_str) = query.get("palette") {
        match pal_str.to_ascii_lowercase().as_str() {
            "endesga32" => cfg.palette = PaletteSpec::Builtin(BuiltinPalette::Endesga32),
            "pico8" => cfg.palette = PaletteSpec::Builtin(BuiltinPalette::Pico8),
            "gameboy" => cfg.palette = PaletteSpec::Builtin(BuiltinPalette::Gameboy),
            other => bail!("不支持的色板名称: {other}"),
        }
    } else if let Some(c_str) = query.get("colors") {
        let colors: u16 = c_str.parse().context("colors 必须是整数")?;
        ensure!((2..=256).contains(&colors), "colors 必须在 2 到 256 之间");
        cfg.palette = PaletteSpec::Adaptive(colors);
    }

    if let Some(d_str) = query.get("dither") {
        cfg.dither = match d_str.to_ascii_lowercase().as_str() {
            "none" => DitherMode::None,
            "bayer" => DitherMode::Bayer4,
            "blue-noise" => DitherMode::BlueNoise16,
            other => bail!("不支持的抖动算法: {other}"),
        };
    }
    if let Some(s_str) = query.get("strength") {
        let s: f32 = s_str.parse().context("strength 必须是浮点数")?;
        ensure!(
            s.is_finite() && (0.0..=1.0).contains(&s),
            "strength 必须在 0.0 到 1.0 之间"
        );
        cfg.dither_strength = s;
    }
    if let Some(c_str) = query.get("cleanup") {
        cfg.orphan_cleanup = c_str != "0" && !c_str.eq_ignore_ascii_case("false");
    }
    if let Some(sc_str) = query.get("scale") {
        let sc: u32 = sc_str.parse().context("scale 必须是正整数")?;
        cfg.scale = ScaleMode::Fixed(NonZeroU32::new(sc).context("scale 必须大于 0")?);
    }

    let mut video_cfg = VideoConfig::default();
    if let Some(stab_str) = query.get("stability") {
        let stab: f32 = stab_str.parse().context("stability 必须是浮点数")?;
        ensure!(
            stab.is_finite() && (0.0..=1.0).contains(&stab),
            "stability 必须在 0.0 到 1.0 之间"
        );
        video_cfg.stability = stab;
    }
    if let Some(fps_str) = query.get("fps") {
        let fps: f64 = fps_str.parse().context("fps 必须是浮点数")?;
        ensure!(
            fps.is_finite() && (1.0..=240.0).contains(&fps),
            "fps 必须在 1.0 到 240.0 之间"
        );
        video_cfg.fps = Some(fps);
    }
    if let Some(a_str) = query.get("audio") {
        video_cfg.include_audio = a_str != "0" && !a_str.eq_ignore_ascii_case("false");
    }

    Ok((cfg, video_cfg))
}

fn extract_video_preview_frame(path: &Path, info: &VideoInfo) -> Result<RgbGrid> {
    let scale_vf = format!("scale={}:{}", info.width, info.height);
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-vframes", "1", "-vf", &scale_vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|err| {
            if err.kind() == ErrorKind::NotFound {
                anyhow::anyhow!("未找到 ffmpeg，处理视频或 GIF 前请先安装 FFmpeg")
            } else {
                anyhow::anyhow!("无法启动 ffmpeg 提取预览帧: {err}")
            }
        })?;
    if !out.status.success() {
        bail!(
            "ffmpeg 提取视频预览帧失败: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let expected = (info.width as usize) * (info.height as usize) * 3;
    ensure!(out.stdout.len() >= expected, "视频首帧像素数据不完整");
    let pixels = out.stdout[..expected].as_chunks::<3>().0.to_vec();
    RgbGrid::new(info.width, info.height, pixels)
}

fn encode_rgb_grid_png(grid: &RgbGrid) -> Result<Vec<u8>> {
    let raw: Vec<u8> = grid.pixels.iter().flat_map(|p| *p).collect();
    let img = RgbImage::from_raw(grid.width, grid.height, raw).context("构造原始预览图失败")?;
    let mut bytes = Vec::new();
    img.write_to(&mut Cursor::new(&mut bytes), ImageFormat::Png)
        .context("编码原始预览 PNG 失败")?;
    Ok(bytes)
}

fn send_json_error(stream: &mut TcpStream, code: u16, msg: &str) -> Result<()> {
    let reason = match code {
        400 => "Bad Request",
        404 => "Not Found",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    };
    let body = format!("{{\"error\":{}}}", json_escape(msg));
    send_response(
        stream,
        code,
        reason,
        "application/json; charset=utf-8",
        &[("Cache-Control", "no-store")],
        body.as_bytes(),
    )
}

fn send_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    content_type: &str,
    extra_headers: &[(&str, &str)],
    body: &[u8],
) -> Result<()> {
    let mut head = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    for (k, v) in extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn parse_query(query: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        map.insert(percent_decode(k), percent_decode(v));
    }
    map
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = &input[i + 1..i + 3];
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn sanitize_filename(raw: &str) -> String {
    let base = Path::new(raw)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("upload.bin");
    let cleaned: String = base
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() || cleaned.starts_with('.') {
        "upload.bin".to_owned()
    } else {
        cleaned
    }
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 2);
    out.push('"');
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
