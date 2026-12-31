<#
    write-aero-upscale.ps1
    Writes the Aero Upscale v1.0.0 Cargo workspace (5 source files and an empty models folder).
    It only creates files: it does not run cargo or ffmpeg. Files with the same names are overwritten.
#>
param(
    [string]$Root = 'C:\Users\jhenn\Aero-Upscale'
)

$ErrorActionPreference = 'Stop'
$Root = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Root)
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Write-ProjectFile {
    param([string]$RelativePath, [string]$Content)
    $path = Join-Path $Root $RelativePath
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $path) | Out-Null
    [System.IO.File]::WriteAllText($path, $Content.Replace("`r`n", "`n") + "`n", $utf8NoBom)
    Write-Host "  wrote $path"
}

Write-ProjectFile 'Cargo.toml' @'
[workspace]
members = ["crates/upscale-core", "crates/aero-upscale-app"]
resolver = "2"

[profile.release]
opt-level = 3
lto = "thin"
codegen-units = 1

# Keep the pixel loops usable in debug builds too.
[profile.dev.package.upscale-core]
opt-level = 3
'@

Write-ProjectFile 'crates\upscale-core\Cargo.toml' @'
[package]
name = "upscale-core"
version = "1.0.0"
edition = "2021"

[dependencies]
rayon = "1.10"
# Both ort crates are pinned: later release candidates change the API.
# load-dynamic means no native ONNX library is needed to build or link.
ort = { version = "=2.0.0-rc.9", default-features = false, features = ["ndarray", "load-dynamic", "directml"] }
ort-sys = { version = "=2.0.0-rc.9", default-features = false }
'@

Write-ProjectFile 'crates\upscale-core\src\lib.rs' @'
//! Aero Upscale core: FFmpeg video I/O, the Edge-Sharp Studio upscaler and the ONNX DirectML backend.

use ort::execution_providers::DirectMLExecutionProvider;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use rayon::prelude::*;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

pub const CANCELLED: &str = "Cancelled";
const TILE: usize = 256;
const OVERLAP: usize = 16;

// ---------------------------------------------------------------- types

#[derive(Clone)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

#[derive(Clone)]
pub struct VideoInfo {
    pub width: usize,
    pub height: usize,
    pub fps_num: u32,
    pub fps_den: u32,
    pub duration: f64,
    pub frame_count: usize,
    pub has_audio: bool,
    pub bt709: bool,
}

impl VideoInfo {
    pub fn fps(&self) -> f64 {
        f64::from(self.fps_num) / f64::from(self.fps_den)
    }

    fn rate(&self) -> String {
        format!("{}/{}", self.fps_num, self.fps_den)
    }

    fn frame_bytes(&self) -> usize {
        self.width * self.height * 3
    }

    fn scale_filter(&self) -> String {
        let matrix = if self.bt709 { "bt709" } else { "bt601" };
        format!("scale=w={}:h={}:in_color_matrix={matrix},format=rgb24", self.width, self.height)
    }
}

/// Slider values as shown in the UI: percentages, with grain limited to 0..30.
#[derive(Clone, Copy)]
pub struct Settings {
    pub sharpen: f32,
    pub denoise: f32,
    pub dehalo: f32,
    pub grain: f32,
    pub crispness: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { sharpen: 35.0, denoise: 15.0, dehalo: 25.0, grain: 0.0, crispness: 30.0 }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Target {
    X2,
    X4,
    FullHd,
    Uhd,
}

impl Target {
    pub const ALL: [Target; 4] = [Target::X2, Target::X4, Target::FullHd, Target::Uhd];

    pub fn label(self) -> &'static str {
        match self {
            Target::X2 => "2x",
            Target::X4 => "4x",
            Target::FullHd => "1080p",
            Target::Uhd => "4K UHD",
        }
    }

    /// Output size for a source size. Always even, as 4:2:0 video requires.
    pub fn dimensions(self, width: usize, height: usize) -> (usize, usize) {
        match self {
            Target::X2 => (even(width as f64 * 2.0), even(height as f64 * 2.0)),
            Target::X4 => (even(width as f64 * 4.0), even(height as f64 * 4.0)),
            Target::FullHd => fit_box(width, height, 1920, 1080),
            Target::Uhd => fit_box(width, height, 3840, 2160),
        }
    }
}

fn even(value: f64) -> usize {
    ((value / 2.0).round() as usize).max(1) * 2
}

/// Scales `width x height` to fit a `long x short` box that follows the source orientation.
pub fn fit_box(width: usize, height: usize, long: usize, short: usize) -> (usize, usize) {
    let (box_w, box_h) = if width >= height { (long, short) } else { (short, long) };
    let scale = (box_w as f64 / width as f64).min(box_h as f64 / height as f64);
    (even(width as f64 * scale), even(height as f64 * scale))
}

// ---------------------------------------------------------------- timecode

/// Non-drop-frame `MM:SS:FF` timecode.
pub fn format_timecode(frame: usize, fps: f64) -> String {
    let rate = (fps.round() as usize).max(1);
    let seconds = frame / rate;
    format!("{:02}:{:02}:{:02}", seconds / 60, seconds % 60, frame % rate)
}

/// Accepts `MM:SS:FF`, `MM:SS` or plain seconds such as `3.5`.
pub fn parse_timecode(text: &str, fps: f64) -> Option<usize> {
    let rate = (fps.round() as usize).max(1);
    let number = |part: &str| part.parse::<u32>().ok().map(|v| v as usize);
    let parts: Vec<&str> = text.trim().split(':').collect();
    match parts[..] {
        [seconds] => {
            let value: f64 = seconds.parse().ok()?;
            (value >= 0.0).then(|| (value * fps).round() as usize)
        }
        [m, s] => Some((number(m)? * 60 + number(s)?) * rate),
        [m, s, f] => Some((number(m)? * 60 + number(s)?) * rate + number(f)?),
        _ => None,
    }
}

// ---------------------------------------------------------------- FFmpeg input

fn tool(name: &str) -> Command {
    let mut cmd = Command::new(name);
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn capture(mut cmd: Command, name: &str) -> Result<Vec<u8>, String> {
    let out = cmd.output().map_err(|e| format!("Could not run {name}: {e}. Is FFmpeg on PATH?"))?;
    if !out.status.success() {
        return Err(format!("{name} failed: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(out.stdout)
}

fn parse_rate(text: &str) -> Option<(u32, u32)> {
    let (num, den) = text.split_once('/')?;
    let (num, den) = (num.parse::<u32>().ok()?, den.parse::<u32>().ok()?);
    (num > 0 && den > 0).then_some((num, den))
}

pub fn probe(path: &Path) -> Result<VideoInfo, String> {
    let mut video = tool("ffprobe");
    video
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg("stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,color_space:stream_tags=rotate:stream_side_data=rotation:format=duration")
        .args(["-of", "default=noprint_wrappers=1"])
        .arg(path);
    let text = String::from_utf8_lossy(&capture(video, "ffprobe")?).into_owned();

    let mut width = 0_usize;
    let mut height = 0_usize;
    let mut frames = 0_usize;
    let mut duration = 0.0_f64;
    let mut rotation = 0.0_f64;
    let mut average = None;
    let mut nominal = None;
    let mut color_space = String::new();
    for line in text.lines() {
        let Some((key, value)) = line.trim().split_once('=') else { continue };
        match key {
            "width" => width = value.parse().unwrap_or(0),
            "height" => height = value.parse().unwrap_or(0),
            "nb_frames" => frames = value.parse().unwrap_or(0),
            "duration" if duration <= 0.0 => duration = value.parse().unwrap_or(0.0),
            "rotation" | "TAG:rotate" => rotation = value.parse().unwrap_or(rotation),
            "avg_frame_rate" => average = parse_rate(value),
            "r_frame_rate" => nominal = parse_rate(value),
            "color_space" => color_space = value.to_string(),
            _ => {}
        }
    }
    if width == 0 || height == 0 {
        return Err("No video stream found".into());
    }
    // FFmpeg auto-rotates on decode, so the frames arrive with swapped sides.
    if (rotation.abs() % 180.0 - 90.0).abs() < 1.0 {
        std::mem::swap(&mut width, &mut height);
    }
    let (fps_num, fps_den) = average.or(nominal).ok_or_else(|| "Unknown frame rate".to_string())?;
    let fps = f64::from(fps_num) / f64::from(fps_den);
    let frame_count = if frames > 0 { frames } else { (duration * fps).round() as usize }.max(1);
    if duration <= 0.0 {
        duration = frame_count as f64 / fps;
    }

    let mut audio = tool("ffprobe");
    audio
        .args(["-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0"])
        .arg(path);
    let has_audio = !String::from_utf8_lossy(&capture(audio, "ffprobe")?).trim().is_empty();

    let bt709 = match color_space.as_str() {
        "bt709" => true,
        "smpte170m" | "bt470bg" => false,
        _ => width.min(height) >= 720,
    };
    Ok(VideoInfo { width, height, fps_num, fps_den, duration, frame_count, has_audio, bt709 })
}

/// Decodes a single frame for scrubbing.
pub fn decode_frame(path: &Path, info: &VideoInfo, index: usize) -> Result<RgbFrame, String> {
    // Containers often over-report the frame count, so step back a little at the tail.
    for back in [0_usize, 1, 2, 4, 8] {
        let time = (index.saturating_sub(back) as f64 - 0.25).max(0.0) / info.fps();
        let mut cmd = tool("ffmpeg");
        cmd.args(["-v", "error", "-ss"]).arg(format!("{time:.6}")).arg("-i").arg(path);
        cmd.args(["-map", "0:v:0", "-frames:v", "1", "-vf"]).arg(info.scale_filter());
        cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
        let mut data = capture(cmd, "ffmpeg")?;
        if data.len() >= info.frame_bytes() {
            data.truncate(info.frame_bytes());
            return Ok(RgbFrame { width: info.width, height: info.height, data });
        }
    }
    Err(format!("Could not decode frame {index}"))
}

fn decoder_command(path: &Path, info: &VideoInfo, start: usize) -> Command {
    let mut cmd = tool("ffmpeg");
    cmd.args(["-v", "error"]);
    if start > 0 {
        cmd.arg("-ss").arg(format!("{:.6}", (start as f64 - 0.25) / info.fps()));
    }
    cmd.arg("-i").arg(path);
    // A constant frame rate keeps variable-rate sources in sync with their audio.
    cmd.args(["-map", "0:v:0", "-vf"]).arg(format!("fps={},{}", info.rate(), info.scale_filter()));
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
    cmd
}

fn spawn_reader(mut stdout: ChildStdout, width: usize, height: usize, depth: usize) -> Receiver<RgbFrame> {
    let (tx, rx) = mpsc::sync_channel(depth);
    thread::spawn(move || loop {
        let mut data = vec![0_u8; width * height * 3];
        if stdout.read_exact(&mut data).is_err() || tx.send(RgbFrame { width, height, data }).is_err() {
            break;
        }
    });
    rx
}

// ---------------------------------------------------------------- real-time playback

pub enum Tick {
    Wait,
    Show(usize, RgbFrame),
    Ended,
}

/// Streams frames from FFmpeg and releases them on the wall clock, dropping late ones.
pub struct Player {
    child: Child,
    rx: Receiver<RgbFrame>,
    fps: f64,
    start: usize,
    next: usize,
    clock: Option<Instant>,
}

impl Player {
    pub fn start(path: &Path, info: &VideoInfo, start: usize) -> Result<Player, String> {
        let mut cmd = decoder_command(path, info, start);
        cmd.stderr(Stdio::null());
        let mut child = cmd.spawn().map_err(|e| format!("Could not run ffmpeg: {e}"))?;
        let Some(stdout) = child.stdout.take() else {
            return Err("ffmpeg has no output pipe".into());
        };
        let rx = spawn_reader(stdout, info.width, info.height, 8);
        Ok(Player { child, rx, fps: info.fps(), start, next: start, clock: None })
    }

    pub fn tick(&mut self) -> Tick {
        let due = match self.clock {
            Some(clock) => self.start + (clock.elapsed().as_secs_f64() * self.fps) as usize,
            None => self.start,
        };
        let mut latest = None;
        while self.next <= due {
            match self.rx.try_recv() {
                Ok(frame) => {
                    self.clock.get_or_insert_with(Instant::now);
                    latest = Some((self.next, frame));
                    self.next += 1;
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    if latest.is_none() {
                        return Tick::Ended;
                    }
                    break;
                }
            }
        }
        match latest {
            Some((index, frame)) => Tick::Show(index, frame),
            None => Tick::Wait,
        }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------- ONNX Runtime (DirectML)

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

/// Only explicit paths are tried: System32 ships an old onnxruntime.dll that must not be picked up.
fn find_runtime() -> Option<PathBuf> {
    const DLL: &str = "onnxruntime.dll";
    let from_env = std::env::var_os("ORT_DYLIB_PATH").map(PathBuf::from);
    let beside_exe = exe_dir().map(|dir| dir.join(DLL));
    let working = std::env::current_dir().ok().map(|dir| dir.join(DLL));
    [from_env, beside_exe, working].into_iter().flatten().find(|p| p.is_file())
}

fn init_runtime() -> Result<(), String> {
    static RUNTIME: OnceLock<Result<(), String>> = OnceLock::new();
    RUNTIME
        .get_or_init(|| {
            let library = find_runtime().ok_or_else(|| {
                "onnxruntime.dll not found next to aero-upscale.exe (use Microsoft.ML.OnnxRuntime.DirectML 1.20)".to_string()
            })?;
            let library = library.to_string_lossy().into_owned();
            // ort panics when the DLL is unusable, so turn that into an error message.
            std::panic::catch_unwind(move || ort::init_from(library).commit().map(|_| ()))
                .map_err(|_| "onnxruntime.dll could not be loaded (version 1.20 is required)".to_string())?
                .map_err(|e| e.to_string())
        })
        .clone()
}

fn build_session(path: &Path, gpu: bool) -> Result<Session, ort::Error> {
    let mut builder = Session::builder()?.with_optimization_level(GraphOptimizationLevel::Level3)?;
    if gpu {
        // DirectML does not support memory-pattern optimisation.
        builder = builder
            .with_memory_pattern(false)?
            .with_execution_providers([DirectMLExecutionProvider::default().build().error_on_failure()])?;
    }
    builder.commit_from_file(path)
}

/// `.onnx` files in `./models` and beside the executable, known Real-ESRGAN names first.
pub fn find_models() -> Vec<PathBuf> {
    const KNOWN: [&str; 2] = ["realesr-animevideov3.onnx", "realesrgan-x4plus.onnx"];
    let mut dirs = vec![PathBuf::from("models")];
    dirs.extend(exe_dir().map(|dir| dir.join("models")));
    let mut found: Vec<PathBuf> = dirs
        .iter()
        .filter_map(|dir| std::fs::read_dir(dir).ok())
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")))
        .collect();
    found.sort_by_key(|p| {
        let name = p.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        (KNOWN.iter().position(|k| *k == name).unwrap_or(KNOWN.len()), name)
    });
    found.dedup_by_key(|p| p.file_name().map(std::ffi::OsStr::to_os_string));
    found
}

pub struct AiModel {
    session: Mutex<Session>,
    pub name: String,
    pub on_gpu: bool,
}

impl AiModel {
    pub fn load(path: &Path) -> Result<AiModel, String> {
        init_runtime()?;
        let (session, on_gpu) = match build_session(path, true) {
            Ok(session) => (session, true),
            Err(_) => (build_session(path, false).map_err(|e| e.to_string())?, false),
        };
        let name = path
            .file_name()
            .map_or_else(|| String::from("model.onnx"), |n| n.to_string_lossy().into_owned());
        Ok(AiModel { session: Mutex::new(session), name, on_gpu })
    }

    /// Runs one NCHW tile and returns the scale factor and the RGB output.
    fn run_tile(&self, input: Vec<f32>) -> Result<(usize, Vec<u8>), String> {
        let shape = vec![1_i64, 3, TILE as i64, TILE as i64];
        let tensor = Tensor::from_array((shape, input)).map_err(|e| e.to_string())?;
        let session = self.session.lock().map_err(|_| "AI session is unavailable".to_string())?;
        let inputs = ort::inputs![tensor].map_err(|e| e.to_string())?;
        let outputs = session.run(inputs).map_err(|e| e.to_string())?;
        let (dims, data) = outputs[0].try_extract_raw_tensor::<f32>().map_err(|e| e.to_string())?;
        if dims.len() != 4 || dims[1] != 3 || dims[2] != dims[3] {
            return Err(format!("Unexpected model output shape {dims:?}"));
        }
        let side = dims[3] as usize;
        if side < TILE || side % TILE != 0 {
            return Err(format!("Unsupported model scale: {TILE} px in, {side} px out"));
        }
        let pixels = side * side;
        let mut rgb = vec![0_u8; pixels * 3];
        rgb.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
            for (c, value) in px.iter_mut().enumerate() {
                *value = (data[c * pixels + i] * 255.0).clamp(0.0, 255.0).round() as u8;
            }
        });
        Ok((side / TILE, rgb))
    }

    /// Tiled super-resolution with feathered seams, so VRAM use does not grow with frame size.
    pub fn upscale(&self, src: &RgbFrame, abort: &dyn Fn() -> bool) -> Result<RgbFrame, String> {
        let columns = tile_starts(src.width);
        let rows = tile_starts(src.height);
        let mut out: Option<RgbFrame> = None;
        let mut scale = 0;
        let mut covered_y = 0_usize;
        for &ty in &rows {
            let tile_h = TILE.min(src.height - ty);
            let mut strip: Vec<u8> = Vec::new();
            let mut covered_x = 0_usize;
            for &tx in &columns {
                if abort() {
                    return Err(CANCELLED.to_string());
                }
                let tile_w = TILE.min(src.width - tx);
                let (factor, tile) = self.run_tile(tile_input(src, tx, ty))?;
                scale = factor;
                let strip_width = src.width * scale;
                strip.resize(strip_width * tile_h * scale * 3, 0);
                let overlap = covered_x.saturating_sub(tx) * scale;
                for y in 0..tile_h * scale {
                    for x in 0..tile_w * scale {
                        let alpha = ramp(x, overlap);
                        let to = (y * strip_width + tx * scale + x) * 3;
                        let from = (y * TILE * scale + x) * 3;
                        for c in 0..3 {
                            strip[to + c] = mix(strip[to + c], tile[from + c], alpha);
                        }
                    }
                }
                covered_x = tx + tile_w;
            }
            let frame = out.get_or_insert_with(|| RgbFrame {
                width: src.width * scale,
                height: src.height * scale,
                data: vec![0; src.width * scale * src.height * scale * 3],
            });
            let overlap = covered_y.saturating_sub(ty) * scale;
            let row_bytes = frame.width * 3;
            let top = ty * scale;
            for (y, line) in strip.chunks_exact(row_bytes).enumerate() {
                let alpha = ramp(y, overlap);
                let start = (top + y) * row_bytes;
                for (old, &new) in frame.data[start..start + row_bytes].iter_mut().zip(line) {
                    *old = mix(*old, new, alpha);
                }
            }
            covered_y = ty + tile_h;
        }
        out.ok_or_else(|| "The AI model produced no output".to_string())
    }
}

fn tile_starts(length: usize) -> Vec<usize> {
    if length <= TILE {
        return vec![0];
    }
    let mut starts: Vec<usize> = (0..length - TILE).step_by(TILE - OVERLAP).collect();
    starts.push(length - TILE);
    starts
}

/// A 256x256 NCHW tile; edges are replicated when the frame is smaller.
fn tile_input(src: &RgbFrame, tx: usize, ty: usize) -> Vec<f32> {
    let mut input = vec![0.0_f32; 3 * TILE * TILE];
    for y in 0..TILE {
        let sy = (ty + y).min(src.height - 1);
        for x in 0..TILE {
            let sx = (tx + x).min(src.width - 1);
            let at = (sy * src.width + sx) * 3;
            for c in 0..3 {
                input[c * TILE * TILE + y * TILE + x] = f32::from(src.data[at + c]) / 255.0;
            }
        }
    }
    input
}

fn ramp(position: usize, overlap: usize) -> f32 {
    if position < overlap {
        (position as f32 + 0.5) / overlap as f32
    } else {
        1.0
    }
}

fn mix(old: u8, new: u8, alpha: f32) -> u8 {
    (f32::from(old) + (f32::from(new) - f32::from(old)) * alpha).round() as u8
}

// ---------------------------------------------------------------- Edge-Sharp Studio

/// Interleaved RGB in 0..255.
struct Img {
    w: usize,
    h: usize,
    px: Vec<f32>,
}

impl Img {
    fn from_frame(frame: &RgbFrame) -> Img {
        let px = frame.data.par_iter().map(|&v| f32::from(v)).collect();
        Img { w: frame.width, h: frame.height, px }
    }

    fn to_frame(&self) -> RgbFrame {
        let data = self.px.par_iter().map(|&v| v.clamp(0.0, 255.0).round() as u8).collect();
        RgbFrame { width: self.w, height: self.h, data }
    }

    fn luma(&self) -> Vec<f32> {
        self.px.par_chunks_exact(3).map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).collect()
    }
}

/// Joint bilateral filter: luma guides the weights, chroma is smoothed harder than luma.
fn denoise(img: &mut Img, strength: f32) {
    let (w, h) = (img.w, img.h);
    let luma = img.luma();
    let table = |sigma: f32| -> Vec<f32> {
        (0..256_i32).map(|d| (-((d * d) as f32) / (2.0 * sigma * sigma)).exp()).collect()
    };
    let luma_weight = table(2.0 + strength * 16.0);
    let chroma_weight = table(4.0 + strength * 32.0);
    let src = img.px.clone();
    img.px.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let center = y * w + x;
            let y0 = luma[center];
            let red0 = src[center * 3] - y0;
            let blue0 = src[center * 3 + 2] - y0;
            let mut sum_y = 0.0_f32;
            let mut total_y = 0.0_f32;
            let mut sum_red = 0.0_f32;
            let mut sum_blue = 0.0_f32;
            let mut total_c = 0.0_f32;
            for ny in y.saturating_sub(2)..(y + 3).min(h) {
                for nx in x.saturating_sub(2)..(x + 3).min(w) {
                    let n = ny * w + nx;
                    let lum = luma[n];
                    let red = src[n * 3] - lum;
                    let blue = src[n * 3 + 2] - lum;
                    let dy = (lum - y0).abs();
                    let dc = dy.max((red - red0).abs()).max((blue - blue0).abs());
                    let a = luma_weight[(dy as usize).min(255)];
                    let b = chroma_weight[(dc as usize).min(255)];
                    sum_y += lum * a;
                    total_y += a;
                    sum_red += red * b;
                    sum_blue += blue * b;
                    total_c += b;
                }
            }
            let lum = sum_y / total_y;
            let r = lum + sum_red / total_c;
            let b = lum + sum_blue / total_c;
            row[x * 3] = r;
            row[x * 3 + 1] = (lum - 0.2126 * r - 0.0722 * b) / 0.7152;
            row[x * 3 + 2] = b;
        }
    });
}

/// Pulls isolated over/undershoot (halos, mosquito noise) back into range, then softens block seams.
fn suppress_halos(img: &mut Img, strength: f32) {
    let (w, h) = (img.w, img.h);
    let luma = img.luma();
    img.px.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        if y == 0 || y + 1 >= h {
            return;
        }
        for x in 1..w.saturating_sub(1) {
            let c = y * w + x;
            let mut around = [
                luma[c - w - 1], luma[c - w], luma[c - w + 1], luma[c - 1],
                luma[c + 1], luma[c + w - 1], luma[c + w], luma[c + w + 1],
            ];
            around.sort_unstable_by(f32::total_cmp);
            let value = luma[c];
            let delta = (value.clamp(around[1], around[6]) - value) * strength;
            for channel in &mut row[x * 3..x * 3 + 3] {
                *channel += delta;
            }
        }
    });
    deblock(img, strength);
}

/// Softens small steps on the 8 px grid left by block-based compression.
fn deblock(img: &mut Img, strength: f32) {
    let w = img.w;
    let limit = 4.0 + strength * 14.0;
    img.px.par_chunks_mut(w * 3).for_each(|row| {
        for x in (8..w).step_by(8) {
            let (left, right) = row.split_at_mut(x * 3);
            for (a, b) in left[x * 3 - 3..].iter_mut().zip(&mut right[..3]) {
                soften(a, b, strength, limit);
            }
        }
    });
    let stride = w * 3;
    for y in (8..img.h).step_by(8) {
        let (above, below) = img.px.split_at_mut(y * stride);
        for (a, b) in above[(y - 1) * stride..].iter_mut().zip(&mut below[..stride]) {
            soften(a, b, strength, limit);
        }
    }
}

fn soften(a: &mut f32, b: &mut f32, strength: f32, limit: f32) {
    let step = *b - *a;
    if step.abs() < limit {
        *a += step * 0.25 * strength;
        *b -= step * 0.25 * strength;
    }
}

struct Taps {
    first: Vec<isize>,
    weights: Vec<f32>,
    count: usize,
    near: Vec<usize>,
}

fn kernel(x: f32, lanczos: bool) -> f32 {
    let x = x.abs();
    if lanczos {
        if x < 1e-6 {
            1.0
        } else if x < 3.0 {
            let px = std::f32::consts::PI * x;
            3.0 * px.sin() * (px / 3.0).sin() / (px * px)
        } else {
            0.0
        }
    } else if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

impl Taps {
    /// Lanczos-3 up to about 3x, Catmull-Rom beyond (it rings less at large factors).
    fn new(src: usize, dst: usize) -> Taps {
        let ratio = src as f32 / dst as f32;
        let lanczos = ratio > 0.34;
        let stretch = ratio.max(1.0);
        let radius: f32 = if lanczos { 3.0 } else { 2.0 };
        let support = radius * stretch;
        let count = support.ceil() as usize * 2;
        let mut first = Vec::with_capacity(dst);
        let mut weights = Vec::with_capacity(dst * count);
        let mut near = Vec::with_capacity(dst);
        for i in 0..dst {
            let center = (i as f32 + 0.5) * ratio - 0.5;
            let start = (center - support).floor() as isize + 1;
            let base = weights.len();
            weights.extend((0..count).map(|j| kernel(((start + j as isize) as f32 - center) / stretch, lanczos)));
            let sum: f32 = weights[base..].iter().sum();
            for weight in &mut weights[base..] {
                *weight /= sum;
            }
            first.push(start);
            near.push(center.floor().max(0.0) as usize);
        }
        Taps { first, weights, count, near }
    }

    fn index(&self, i: usize, j: usize, length: usize) -> usize {
        (self.first[i] + j as isize).clamp(0, length as isize - 1) as usize
    }
}

/// Separable resampling with an anti-ringing clamp (skipped when shrinking).
fn resample(src: &Img, w: usize, h: usize, clamp: f32) -> Img {
    let tx = Taps::new(src.w, w);
    let ty = Taps::new(src.h, h);
    let clamp_x = if src.w > w { 0.0 } else { clamp };
    let clamp_y = if src.h > h { 0.0 } else { clamp };

    let mut mid = vec![0.0_f32; w * src.h * 3];
    mid.par_chunks_mut(w * 3).zip(src.px.par_chunks(src.w * 3)).for_each(|(out, row)| {
        for (x, px) in out.chunks_exact_mut(3).enumerate() {
            let a = tx.near[x].min(src.w - 1) * 3;
            let b = (tx.near[x] + 1).min(src.w - 1) * 3;
            let mut sum = [0.0_f32; 3];
            for j in 0..tx.count {
                let at = tx.index(x, j, src.w) * 3;
                let weight = tx.weights[x * tx.count + j];
                for c in 0..3 {
                    sum[c] += row[at + c] * weight;
                }
            }
            for c in 0..3 {
                let (low, high) = (row[a + c].min(row[b + c]), row[a + c].max(row[b + c]));
                px[c] = sum[c] + (sum[c].clamp(low, high) - sum[c]) * clamp_x;
            }
        }
    });

    let mut px = vec![0.0_f32; w * h * 3];
    px.par_chunks_mut(w * 3).enumerate().for_each(|(y, out)| {
        for j in 0..ty.count {
            let sy = ty.index(y, j, src.h);
            let weight = ty.weights[y * ty.count + j];
            for (o, &v) in out.iter_mut().zip(&mid[sy * w * 3..(sy + 1) * w * 3]) {
                *o += v * weight;
            }
        }
        let a = ty.near[y].min(src.h - 1);
        let b = (ty.near[y] + 1).min(src.h - 1);
        let upper = &mid[a * w * 3..(a + 1) * w * 3];
        let lower = &mid[b * w * 3..(b + 1) * w * 3];
        for ((o, &p), &q) in out.iter_mut().zip(upper).zip(lower) {
            *o += (o.clamp(p.min(q), p.max(q)) - *o) * clamp_y;
        }
    });
    Img { w, h, px }
}

fn sample(px: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x as usize, y as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    std::array::from_fn(|c| {
        let at = |xx: usize, yy: usize| px[(yy * w + xx) * 3 + c];
        let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
        let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
        top + (bottom - top) * ty
    })
}

/// Sobel edge-directed pass: smooths along edges (anti-aliasing) and steepens across them (crispness).
fn refine_edges(img: &mut Img, smooth: f32, crisp: f32, reach: f32) {
    let (w, h) = (img.w, img.h);
    let luma = img.luma();
    let src = img.px.clone();
    img.px.par_chunks_mut(w * 3).enumerate().for_each(|(y, row)| {
        if y == 0 || y + 1 >= h {
            return;
        }
        for x in 1..w.saturating_sub(1) {
            let at = |dx: usize, dy: usize| luma[(y + dy - 1) * w + x + dx - 1];
            let gx = at(2, 0) + 2.0 * at(2, 1) + at(2, 2) - at(0, 0) - 2.0 * at(0, 1) - at(0, 2);
            let gy = at(0, 2) + 2.0 * at(1, 2) + at(2, 2) - at(0, 0) - 2.0 * at(1, 0) - at(2, 0);
            let magnitude = gx.hypot(gy);
            if magnitude < 40.0 {
                continue;
            }
            let edge = ((magnitude - 40.0) / 200.0).min(1.0);
            let (nx, ny) = (gx / magnitude * reach, gy / magnitude * reach);
            let (fx, fy) = (x as f32, y as f32);
            let along_a = sample(&src, w, h, fx - ny, fy + nx);
            let along_b = sample(&src, w, h, fx + ny, fy - nx);
            let front = sample(&src, w, h, fx + nx, fy + ny);
            let back = sample(&src, w, h, fx - nx, fy - ny);
            for c in 0..3 {
                let mut value = row[x * 3 + c];
                value += ((along_a[c] + along_b[c]) * 0.5 - value) * 0.5 * smooth * edge;
                let (low, high) = (front[c].min(back[c]), front[c].max(back[c]));
                let goal = if value - low > high - value { high } else { low };
                value += (goal - value) * 0.5 * crisp * edge;
                row[x * 3 + c] = value;
            }
        }
    });
}

fn box_blur(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let mut rows = vec![0.0_f32; w * h];
    rows.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out, row)| {
        for (x, o) in out.iter_mut().enumerate() {
            let window = &row[x.saturating_sub(radius)..(x + radius + 1).min(w)];
            *o = window.iter().sum::<f32>() / window.len() as f32;
        }
    });
    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, line)| {
        let (top, bottom) = (y.saturating_sub(radius), (y + radius + 1).min(h));
        for sy in top..bottom {
            for (o, &v) in line.iter_mut().zip(&rows[sy * w..(sy + 1) * w]) {
                *o += v;
            }
        }
        for o in line.iter_mut() {
            *o /= (bottom - top) as f32;
        }
    });
    out
}

/// Luminance-masked unsharp detail reconstruction, with coring so flat noise is left alone.
fn sharpen(img: &mut Img, amount: f32, radius: usize) {
    let luma = img.luma();
    let blur = box_blur(&luma, img.w, img.h, radius);
    img.px
        .par_chunks_mut(3)
        .zip(luma.par_iter().zip(blur.par_iter()))
        .for_each(|(px, (&y, &soft))| {
            let detail = y - soft;
            let coring = ((detail.abs() - 1.0) / 3.0).clamp(0.0, 1.0);
            let mask = (y / 40.0).clamp(0.0, 1.0) * ((255.0 - y) / 25.0).clamp(0.0, 1.0);
            let boost = (detail * amount * coring * mask).clamp(-28.0, 28.0);
            for channel in px {
                *channel += boost;
            }
        });
}

/// Deterministic monochrome grain: a frame index always gets the same pattern.
fn add_grain(img: &mut Img, amount: f32, frame: usize) {
    let w = img.w;
    img.px.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
        let mut n = ((i % w) as u32).wrapping_mul(0x9E37_79B1)
            ^ ((i / w) as u32).wrapping_mul(0x85EB_CA77)
            ^ (frame as u32).wrapping_mul(0xC2B2_AE3D);
        n = (n ^ (n >> 15)).wrapping_mul(0x2C1B_3C6D);
        n ^= n >> 13;
        let noise = (n & 0xFFFF) as f32 / 32767.5 - 1.0;
        for channel in px {
            *channel += noise * amount;
        }
    });
}

/// Runs the whole chain on one frame and returns an `out_w x out_h` result.
#[allow(clippy::too_many_arguments)]
pub fn process_frame(
    src: &RgbFrame,
    out_w: usize,
    out_h: usize,
    settings: &Settings,
    ai: Option<&AiModel>,
    index: usize,
    abort: &dyn Fn() -> bool,
) -> Result<RgbFrame, String> {
    let dehalo = settings.dehalo / 100.0;
    let crisp = settings.crispness / 100.0;
    let mut base = Img::from_frame(src);
    if settings.denoise > 0.0 {
        denoise(&mut base, settings.denoise / 100.0);
    }
    if dehalo > 0.0 {
        suppress_halos(&mut base, dehalo);
    }
    if let Some(model) = ai {
        base = Img::from_frame(&model.upscale(&base.to_frame(), abort)?);
    }
    let mut img = resample(&base, out_w, out_h, 0.5 + 0.5 * dehalo);
    let scale = (out_w as f32 / src.width as f32).max(1.0);
    let smooth = if ai.is_some() { 0.0 } else { 0.8 };
    if smooth + crisp > 0.0 {
        refine_edges(&mut img, smooth, crisp, (scale * 0.5).clamp(0.75, 2.0));
    }
    if settings.sharpen > 0.0 {
        let radius = ((scale * 0.6).round() as usize).clamp(1, 3);
        sharpen(&mut img, settings.sharpen / 100.0 * 1.6, radius);
    }
    if settings.grain > 0.0 {
        add_grain(&mut img, settings.grain * 0.6, index);
    }
    Ok(img.to_frame())
}

// ---------------------------------------------------------------- export

pub struct ExportJob {
    pub input: PathBuf,
    pub output: PathBuf,
    pub info: VideoInfo,
    pub width: usize,
    pub height: usize,
    pub settings: Settings,
    pub ai: Option<Arc<AiModel>>,
    pub copy_audio: bool,
}

fn pixel_format(encoder: &str) -> &'static str {
    if encoder == "libx264" {
        "yuv420p"
    } else {
        "nv12"
    }
}

fn encoder_args(encoder: &str) -> &'static [&'static str] {
    match encoder {
        "h264_nvenc" => &["-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0"],
        "h264_amf" => &["-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "18"],
        "h264_qsv" => &["-preset", "slow", "-global_quality", "18"],
        _ => &["-preset", "medium", "-crf", "16"],
    }
}

fn encoder_works(name: &str) -> bool {
    let mut cmd = tool("ffmpeg");
    cmd.args(["-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:r=30", "-frames:v", "5"]);
    cmd.args(["-c:v", name, "-pix_fmt", pixel_format(name), "-f", "null", "-"]);
    cmd.output().is_ok_and(|out| out.status.success())
}

/// First working H.264 encoder: NVENC, AMF, Quick Sync, then libx264.
pub fn detect_encoder() -> &'static str {
    static ENCODER: OnceLock<&str> = OnceLock::new();
    ENCODER.get_or_init(|| {
        ["h264_nvenc", "h264_amf", "h264_qsv"]
            .into_iter()
            .find(|name| encoder_works(name))
            .unwrap_or("libx264")
    })
}

fn drain(mut pipe: impl Read + Send + 'static) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let mut text = Vec::new();
        let _ = pipe.read_to_end(&mut text);
        String::from_utf8_lossy(&text).trim().to_string()
    })
}

/// Renders the whole video and returns the encoder that produced the file.
pub fn export(job: &ExportJob, cancel: &AtomicBool, progress: &mut dyn FnMut(usize)) -> Result<&'static str, String> {
    if job.output.exists() && std::fs::canonicalize(&job.output).ok() == std::fs::canonicalize(&job.input).ok() {
        return Err("The output file must not be the input video".into());
    }
    let extension = job.output.extension().and_then(|e| e.to_str()).unwrap_or("mp4");
    // Render beside the target, so a cancelled or failed run never destroys an existing file.
    let partial = job.output.with_extension(format!("partial.{extension}"));

    let mut encoder = detect_encoder();
    if job.width > 4096 || job.height > 4096 {
        encoder = "libx264"; // hardware H.264 stops at 4096 px
    }
    let mut copy = true;
    loop {
        match render(job, &partial, encoder, copy, cancel, progress) {
            Ok(()) => break,
            Err((frames, message)) => {
                let _ = std::fs::remove_file(&partial);
                let early = frames < 32 && !cancel.load(Ordering::Relaxed);
                if early && encoder != "libx264" {
                    encoder = "libx264";
                } else if early && copy && job.copy_audio && job.info.has_audio {
                    copy = false; // the source codec may not fit the container
                } else {
                    return Err(message);
                }
            }
        }
    }
    std::fs::rename(&partial, &job.output).map_err(|e| format!("Could not save the output: {e}"))?;
    Ok(encoder)
}

/// One encode attempt. An error carries the number of frames delivered before it.
fn render(
    job: &ExportJob,
    partial: &Path,
    encoder: &str,
    copy: bool,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize),
) -> Result<(), (usize, String)> {
    let fail = |message: String| (0_usize, message);
    let mut decode = decoder_command(&job.input, &job.info, 0);
    let mut decoder = decode.spawn().map_err(|e| fail(format!("Could not run ffmpeg: {e}")))?;

    let mut encode = tool("ffmpeg");
    encode.stdin(Stdio::piped()).stdout(Stdio::null());
    encode.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s"]);
    encode.arg(format!("{}x{}", job.width, job.height));
    encode.arg("-framerate").arg(job.info.rate()).args(["-i", "-"]);
    let audio = job.copy_audio && job.info.has_audio;
    if audio {
        encode.arg("-i").arg(&job.input);
    }
    encode.args(["-map", "0:v:0"]);
    if audio {
        encode.args(["-map", "1:a?", "-c:a"]).arg(if copy { "copy" } else { "aac" });
        if !copy {
            encode.args(["-b:a", "192k"]);
        }
    }
    encode.args(["-c:v", encoder]).args(encoder_args(encoder));
    encode.arg("-vf").arg(format!("scale=out_color_matrix=bt709:out_range=tv,format={}", pixel_format(encoder)));
    encode.args(["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]);
    let extension = partial.extension().and_then(|e| e.to_str()).unwrap_or_default().to_ascii_lowercase();
    if matches!(extension.as_str(), "mp4" | "mov" | "m4v") {
        encode.args(["-movflags", "+faststart"]);
    }
    encode.arg(partial);
    let mut writer_process = encode.spawn().map_err(|e| fail(format!("Could not run ffmpeg: {e}")))?;

    let (Some(source), Some(mut sink), Some(decoder_pipe), Some(encoder_pipe)) = (
        decoder.stdout.take(),
        writer_process.stdin.take(),
        decoder.stderr.take(),
        writer_process.stderr.take(),
    ) else {
        return Err(fail("FFmpeg pipes are unavailable".into()));
    };
    let decoder_log = drain(decoder_pipe);
    let encoder_log = drain(encoder_pipe);
    let frames = spawn_reader(source, job.info.width, job.info.height, 3);
    let (to_writer, pending) = mpsc::sync_channel::<Vec<u8>>(3);
    let writer = thread::spawn(move || {
        for data in pending {
            if sink.write_all(&data).is_err() {
                break;
            }
        }
    });

    let abort = || cancel.load(Ordering::Relaxed);
    let mut count = 0_usize;
    let mut error = None;
    for frame in frames {
        if abort() {
            error = Some(CANCELLED.to_string());
            break;
        }
        let ai = job.ai.as_deref();
        match process_frame(&frame, job.width, job.height, &job.settings, ai, count, &abort) {
            Ok(output) => {
                if to_writer.send(output.data).is_err() {
                    error = Some("The encoder stopped accepting frames".to_string());
                    break;
                }
            }
            Err(message) => {
                error = Some(message);
                break;
            }
        }
        count += 1;
        progress(count);
    }

    if error.is_some() {
        let _ = decoder.kill();
        let _ = writer_process.kill();
    }
    drop(to_writer);
    let _ = writer.join();
    let decoder_ok = decoder.wait().is_ok_and(|status| status.success());
    let encoder_ok = writer_process.wait().is_ok_and(|status| status.success());
    let decoder_log = decoder_log.join().unwrap_or_default();
    let encoder_log = encoder_log.join().unwrap_or_default();

    if let Some(message) = error {
        let detail = if message == CANCELLED || encoder_log.is_empty() {
            message
        } else {
            format!("{message}: {encoder_log}")
        };
        return Err((count, detail));
    }
    if !encoder_ok {
        return Err((count, format!("Encoder failed: {encoder_log}")));
    }
    if !decoder_ok || count == 0 {
        // Not an encoder problem, so report it without retrying.
        return Err((count.max(32), format!("Decoder failed: {decoder_log}")));
    }
    Ok(())
}
'@

Write-ProjectFile 'crates\aero-upscale-app\Cargo.toml' @'
[package]
name = "aero-upscale-app"
version = "1.0.0"
edition = "2021"

[[bin]]
name = "aero-upscale"
path = "src/main.rs"

[dependencies]
upscale-core = { path = "../upscale-core" }
eframe = "0.29"
egui = "0.29"
rfd = "0.15"
'@

Write-ProjectFile 'crates\aero-upscale-app\src\main.rs' @'
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use egui::{Align2, Color32, FontId, Margin, Rect, RichText, Stroke, TextureHandle, TextureOptions};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::sync::Arc;
use std::thread;
use std::time::Instant;
use upscale_core::{
    decode_frame, export, find_models, fit_box, format_timecode, parse_timecode, probe, process_frame,
    AiModel, ExportJob, Player, RgbFrame, Settings, Target, Tick, VideoInfo,
};

const OBSIDIAN: Color32 = Color32::from_rgb(0x0B, 0x0B, 0x0E);
const CHARCOAL: Color32 = Color32::from_rgb(0x14, 0x14, 0x19);
const BORDER: Color32 = Color32::from_rgb(0x26, 0x26, 0x30);
const ELEVATED: Color32 = Color32::from_rgb(0x1E, 0x1E, 0x26);
const RUBY: Color32 = Color32::from_rgb(0xE1, 0x1D, 0x48);
const RUBY_HOVER: Color32 = Color32::from_rgb(0xF4, 0x3F, 0x5E);
const MUTED: Color32 = Color32::from_rgb(0xA1, 0xA1, 0xAA);

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Aero Upscale")
            .with_inner_size([1360.0, 840.0])
            .with_min_inner_size([1080.0, 680.0]),
        ..Default::default()
    };
    eframe::run_native("Aero Upscale", options, Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx)))))
}

fn apply_theme(ctx: &egui::Context) {
    ctx.set_theme(egui::Theme::Dark);
    let mut v = egui::Visuals::dark();
    v.panel_fill = CHARCOAL;
    v.window_fill = CHARCOAL;
    v.extreme_bg_color = ELEVATED;
    v.selection.bg_fill = RUBY;
    v.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
    v.slider_trailing_fill = true;
    for w in [
        &mut v.widgets.noninteractive,
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.rounding = egui::Rounding::same(6.0);
        w.fg_stroke.color = Color32::WHITE;
        w.bg_fill = ELEVATED;
        w.weak_bg_fill = ELEVATED;
        w.bg_stroke = Stroke::new(1.0_f32, BORDER);
    }
    v.widgets.inactive.bg_fill = Color32::from_rgb(0x3A, 0x3A, 0x46);
    v.widgets.hovered.bg_fill = RUBY_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, RUBY_HOVER);
    v.widgets.active.bg_fill = RUBY;
    v.widgets.active.bg_stroke = Stroke::new(1.0_f32, RUBY);
    ctx.set_visuals(v);
}

// ---------------------------------------------------------------- background workers

struct SeekRequest {
    video: u64,
    path: PathBuf,
    info: VideoInfo,
    index: usize,
}

struct SeekResult {
    video: u64,
    frame: Result<RgbFrame, String>,
}

struct PreviewRequest {
    generation: u64,
    video: u64,
    source: Arc<RgbFrame>,
    width: usize,
    height: usize,
    settings: Settings,
    ai: Option<Arc<AiModel>>,
    index: usize,
}

struct PreviewResult {
    video: u64,
    result: Result<RgbFrame, String>,
    millis: f32,
}

/// Decodes scrub positions, skipping straight to the newest request.
fn spawn_seek_worker(ctx: egui::Context) -> (Sender<SeekRequest>, Receiver<SeekResult>) {
    let (tx, requests) = mpsc::channel::<SeekRequest>();
    let (results, rx) = mpsc::channel();
    thread::spawn(move || {
        while let Ok(first) = requests.recv() {
            let request = requests.try_iter().last().unwrap_or(first);
            let frame = decode_frame(&request.path, &request.info, request.index);
            if results.send(SeekResult { video: request.video, frame }).is_err() {
                break;
            }
            ctx.request_repaint();
        }
    });
    (tx, rx)
}

/// Upscales preview frames. A newer generation aborts an in-flight AI pass between tiles.
fn spawn_preview_worker(ctx: egui::Context, latest: Arc<AtomicU64>) -> (Sender<PreviewRequest>, Receiver<PreviewResult>) {
    let (tx, requests) = mpsc::channel::<PreviewRequest>();
    let (results, rx) = mpsc::channel();
    thread::spawn(move || {
        while let Ok(first) = requests.recv() {
            let r = requests.try_iter().last().unwrap_or(first);
            let started = Instant::now();
            let abort = || latest.load(Ordering::Relaxed) != r.generation;
            let result = process_frame(&r.source, r.width, r.height, &r.settings, r.ai.as_deref(), r.index, &abort);
            if r.ai.is_some() && abort() {
                continue;
            }
            let millis = started.elapsed().as_secs_f32() * 1000.0;
            if results.send(PreviewResult { video: r.video, result, millis }).is_err() {
                break;
            }
            ctx.request_repaint();
        }
    });
    (tx, rx)
}

// ---------------------------------------------------------------- application state

enum ExportMsg {
    Progress(usize),
    Done(Result<&'static str, String>),
}

struct ExportState {
    rx: Receiver<ExportMsg>,
    cancel: Arc<AtomicBool>,
    handle: thread::JoinHandle<()>,
    done: usize,
    total: usize,
    started: Instant,
    output: PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    Studio,
    Ai,
}

struct Video {
    path: PathBuf,
    info: VideoInfo,
}

struct App {
    video: Option<Video>,
    video_id: u64,
    frame: usize,
    source: Option<Arc<RgbFrame>>,
    before: Option<TextureHandle>,
    after: Option<TextureHandle>,
    player: Option<Player>,
    looping: bool,
    timecode: String,
    editing_timecode: bool,
    target: Target,
    settings: Settings,
    engine: Engine,
    model: Option<Arc<AiModel>>,
    model_loading: Option<Receiver<Result<AiModel, String>>>,
    models: Vec<PathBuf>,
    split: bool,
    wipe: f32,
    output: String,
    copy_audio: bool,
    export: Option<ExportState>,
    status: String,
    dirty: bool,
    preview_ms: f32,
    generation: Arc<AtomicU64>,
    seek_tx: Sender<SeekRequest>,
    seek_rx: Receiver<SeekResult>,
    preview_tx: Sender<PreviewRequest>,
    preview_rx: Receiver<PreviewResult>,
}

impl App {
    fn new(ctx: &egui::Context) -> Self {
        apply_theme(ctx);
        let generation = Arc::new(AtomicU64::new(0));
        let (seek_tx, seek_rx) = spawn_seek_worker(ctx.clone());
        let (preview_tx, preview_rx) = spawn_preview_worker(ctx.clone(), Arc::clone(&generation));
        App {
            video: None,
            video_id: 0,
            frame: 0,
            source: None,
            before: None,
            after: None,
            player: None,
            looping: false,
            timecode: String::new(),
            editing_timecode: false,
            target: Target::X2,
            settings: Settings::default(),
            engine: Engine::Studio,
            model: None,
            model_loading: None,
            models: Vec::new(),
            split: true,
            wipe: 0.5,
            output: String::new(),
            copy_audio: true,
            export: None,
            status: "Ready".into(),
            dirty: false,
            preview_ms: 0.0,
            generation,
            seek_tx,
            seek_rx,
            preview_tx,
            preview_rx,
        }
    }

    fn import(&mut self, path: PathBuf) {
        if self.export.is_some() {
            self.status = "Cancel the export before importing another video".into();
            return;
        }
        match probe(&path) {
            Ok(info) => {
                self.player = None;
                self.video_id += 1;
                self.source = None;
                self.before = None;
                self.after = None;
                let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                self.output = path.with_file_name(format!("{stem}_upscaled.mp4")).display().to_string();
                self.status = format!("{stem} | {:.2} fps | {} frames", info.fps(), info.frame_count);
                self.video = Some(Video { path, info });
                self.seek(0);
            }
            Err(e) => self.status = e,
        }
    }

    fn browse_video(&mut self) {
        let picked = rfd::FileDialog::new()
            .add_filter("Video", &["mp4", "mov", "mkv", "avi", "webm", "m4v"])
            .pick_file();
        if let Some(path) = picked {
            self.import(path);
        }
    }

    fn seek(&mut self, index: usize) {
        let Some(video) = &self.video else { return };
        self.player = None;
        self.frame = index.min(video.info.frame_count - 1);
        let _ = self.seek_tx.send(SeekRequest {
            video: self.video_id,
            path: video.path.clone(),
            info: video.info.clone(),
            index: self.frame,
        });
    }

    fn toggle_play(&mut self) {
        if self.player.take().is_some() {
            self.dirty = true; // re-render with the selected engine while paused
            return;
        }
        let Some(video) = &self.video else { return };
        let start = if self.frame + 1 >= video.info.frame_count { 0 } else { self.frame };
        match Player::start(&video.path, &video.info, start) {
            Ok(player) => self.player = Some(player),
            Err(e) => self.status = e,
        }
    }

    fn show_source(&mut self, ctx: &egui::Context, frame: RgbFrame) {
        set_texture(ctx, &mut self.before, "before", &frame);
        self.source = Some(Arc::new(frame));
        self.dirty = true;
    }

    fn active_model(&self) -> Option<Arc<AiModel>> {
        if self.engine == Engine::Ai {
            self.model.clone()
        } else {
            None
        }
    }

    fn request_preview(&mut self) {
        let (Some(video), Some(source)) = (&self.video, &self.source) else { return };
        let (tw, th) = self.target.dimensions(video.info.width, video.info.height);
        // Preview at no more than 1080p so the sliders stay responsive.
        let (width, height) = if tw.max(th) > 1920 || tw.min(th) > 1080 {
            fit_box(tw, th, 1920, 1080)
        } else {
            (tw, th)
        };
        let ai = if self.player.is_none() && self.export.is_none() { self.active_model() } else { None };
        let generation = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        let _ = self.preview_tx.send(PreviewRequest {
            generation,
            video: self.video_id,
            source: Arc::clone(source),
            width,
            height,
            settings: self.settings,
            ai,
            index: self.frame,
        });
        self.dirty = false;
    }

    fn load_model(&mut self, ctx: &egui::Context, path: PathBuf) {
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = tx.send(AiModel::load(&path));
            ctx.request_repaint();
        });
        self.model_loading = Some(rx);
        self.status = "Loading ONNX model...".into();
    }

    fn start_export(&mut self, ctx: &egui::Context) {
        let Some(video) = &self.video else { return };
        let output = PathBuf::from(self.output.trim());
        if output.as_os_str().is_empty() {
            self.status = "Choose an output file".into();
            return;
        }
        let (width, height) = self.target.dimensions(video.info.width, video.info.height);
        let total = video.info.frame_count;
        let job = ExportJob {
            input: video.path.clone(),
            output: output.clone(),
            info: video.info.clone(),
            width,
            height,
            settings: self.settings,
            ai: self.active_model(),
            copy_audio: self.copy_audio,
        };
        self.player = None;
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        let ctx = ctx.clone();
        let handle = thread::spawn(move || {
            let result = export(&job, &flag, &mut |done| {
                let _ = tx.send(ExportMsg::Progress(done));
                ctx.request_repaint();
            });
            let _ = tx.send(ExportMsg::Done(result));
            ctx.request_repaint();
        });
        self.export = Some(ExportState { rx, cancel, handle, done: 0, total, started: Instant::now(), output });
        self.status = "Exporting...".into();
    }

    fn poll(&mut self, ctx: &egui::Context) {
        while let Ok(result) = self.seek_rx.try_recv() {
            if result.video != self.video_id || self.player.is_some() {
                continue;
            }
            match result.frame {
                Ok(frame) => self.show_source(ctx, frame),
                Err(e) => self.status = e,
            }
        }

        let last = self.video.as_ref().map_or(0, |v| v.info.frame_count - 1);
        match self.player.as_mut().map(Player::tick) {
            Some(Tick::Show(index, frame)) => {
                self.frame = index.min(last);
                self.show_source(ctx, frame);
            }
            Some(Tick::Ended) => {
                self.player = None;
                if self.looping && self.frame > 0 {
                    self.frame = 0;
                    self.toggle_play();
                } else {
                    self.dirty = true;
                }
            }
            Some(Tick::Wait) | None => {}
        }
        if self.player.is_some() {
            ctx.request_repaint();
        }

        while let Ok(result) = self.preview_rx.try_recv() {
            if result.video != self.video_id {
                continue;
            }
            match result.result {
                Ok(frame) => {
                    self.preview_ms = result.millis;
                    set_texture(ctx, &mut self.after, "after", &frame);
                }
                Err(e) => self.status = e,
            }
        }

        match self.model_loading.as_ref().map(|rx| rx.try_recv()) {
            Some(Ok(Ok(model))) => {
                let device = if model.on_gpu { "DirectML" } else { "CPU" };
                self.status = format!("Loaded {} ({device})", model.name);
                self.model = Some(Arc::new(model));
                self.model_loading = None;
                self.dirty = true;
            }
            Some(Ok(Err(e))) => {
                self.status = e;
                self.model_loading = None;
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.status = "The model could not be loaded".into();
                self.model_loading = None;
            }
            Some(Err(TryRecvError::Empty)) | None => {}
        }

        let mut finished = None;
        if let Some(state) = &mut self.export {
            loop {
                match state.rx.try_recv() {
                    Ok(ExportMsg::Progress(done)) => state.done = done,
                    Ok(ExportMsg::Done(result)) => {
                        finished = Some(result);
                        break;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        finished = Some(Err("The export stopped unexpectedly".to_string()));
                        break;
                    }
                }
            }
        }
        if let Some(result) = finished {
            let output = self.export.take().map(|state| state.output).unwrap_or_default();
            self.status = match result {
                Ok(encoder) => format!("Exported {} with {encoder}", output.display()),
                Err(e) => e,
            };
            self.dirty = true;
        }
    }

    // ------------------------------------------------------------ header and transport

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;
            ui.label(RichText::new("AERO").color(RUBY).strong().size(18.0));
            ui.label(RichText::new("UPSCALE").color(Color32::WHITE).strong().size(18.0));
            ui.add_space(16.0);
            if ui.button("Import Video").clicked() {
                self.browse_video();
            }
            if let Some(video) = &self.video {
                let (w, h) = (video.info.width, video.info.height);
                let (tw, th) = self.target.dimensions(w, h);
                badge(ui, &format!("{w}x{h} \u{2192} {tw}x{th} ({})", factor(w, tw)));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add(egui::Label::new(RichText::new(&self.status).color(MUTED)).truncate())
                    .on_hover_text(&self.status);
            });
        });
    }

    fn transport(&mut self, ui: &mut egui::Ui) {
        let Some(video) = &self.video else {
            ui.vertical_centered(|ui| ui.label(RichText::new("No video loaded").color(MUTED)));
            return;
        };
        let (fps, last) = (video.info.fps(), video.info.frame_count - 1);
        let mut jump = None;
        let mut toggle = false;
        ui.horizontal(|ui| {
            if ui.button("|<").on_hover_text("First frame").clicked() {
                jump = Some(0);
            }
            if ui.button("<").on_hover_text("Back one frame").clicked() {
                jump = Some(self.frame.saturating_sub(1));
            }
            let play = if self.player.is_some() { "\u{23F8}" } else { "\u{25B6}" };
            let button = egui::Button::new(play).min_size(egui::vec2(38.0, 0.0));
            if ruby_button(ui, true, button).on_hover_text("Play / pause (Space)").clicked() {
                toggle = true;
            }
            if ui.button(">").on_hover_text("Forward one frame").clicked() {
                jump = Some(self.frame + 1);
            }
            if ui.button(">|").on_hover_text("Last frame").clicked() {
                jump = Some(last);
            }
            ui.toggle_value(&mut self.looping, "Loop");
            ui.separator();

            if !self.editing_timecode {
                self.timecode = format_timecode(self.frame, fps);
            }
            let edit = ui.add(
                egui::TextEdit::singleline(&mut self.timecode)
                    .desired_width(84.0)
                    .font(egui::TextStyle::Monospace),
            );
            self.editing_timecode = edit.has_focus();
            if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                match parse_timecode(&self.timecode, fps) {
                    Some(frame) => jump = Some(frame),
                    None => self.status = "Type MM:SS:FF or seconds".into(),
                }
            }
            ui.label(RichText::new(format!("/ {}", format_timecode(last, fps))).color(MUTED).monospace());
            ui.separator();
            ui.selectable_value(&mut self.split, true, "Split View");
            ui.selectable_value(&mut self.split, false, "Full Upscaled");
            ui.label(RichText::new(format!("{:.0} ms", self.preview_ms)).color(MUTED))
                .on_hover_text("Time taken by the last preview");
        });
        let mut position = self.frame;
        ui.spacing_mut().slider_width = (ui.available_width() - 16.0).max(100.0);
        if ui.add(egui::Slider::new(&mut position, 0..=last).show_value(false)).changed() {
            jump = Some(position);
        }
        if toggle {
            self.toggle_play();
        }
        if let Some(frame) = jump {
            self.seek(frame);
        }
    }

    // ------------------------------------------------------------ preview stage

    fn viewport(&mut self, ui: &mut egui::Ui) {
        let (response, painter) = ui.allocate_painter(ui.available_size(), egui::Sense::click_and_drag());
        let area = response.rect;
        painter.rect_filled(area, 0.0, OBSIDIAN);
        let (Some(video), Some(before)) = (&self.video, &self.before) else {
            let hint = if self.video.is_some() { "Decoding..." } else { "Drop a video here or click Import Video" };
            painter.text(area.center(), Align2::CENTER_CENTER, hint, FontId::proportional(18.0), MUTED);
            return;
        };
        let aspect = video.info.width as f32 / video.info.height as f32;
        let room = area.shrink(16.0);
        let width = room.width().min(room.height() * aspect);
        let image = Rect::from_center_size(room.center(), egui::vec2(width, width / aspect));
        let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
        let after = self.after.as_ref().unwrap_or(before);

        if !self.split {
            painter.image(after.id(), image, uv, Color32::WHITE);
            corner_label(&painter, image.right_top() + egui::vec2(-10.0, 10.0), Align2::RIGHT_TOP, "UPSCALED");
            return;
        }
        if response.dragged() || response.clicked() {
            if let Some(pointer) = response.interact_pointer_pos() {
                self.wipe = ((pointer.x - image.left()) / image.width()).clamp(0.0, 1.0);
            }
        }
        let x = image.left() + image.width() * self.wipe;
        painter.image(before.id(), image, uv, Color32::WHITE);
        let right = Rect::from_min_max(egui::pos2(x, image.top()), image.max);
        painter.with_clip_rect(right).image(after.id(), image, uv, Color32::WHITE);

        let line = [egui::pos2(x, image.top()), egui::pos2(x, image.bottom())];
        let glow = Color32::from_rgba_unmultiplied(0xE1, 0x1D, 0x48, 0x33);
        painter.line_segment(line, Stroke::new(9.0_f32, glow));
        painter.line_segment(line, Stroke::new(2.0_f32, RUBY));
        let knob = egui::pos2(x, image.center().y);
        painter.circle(knob, 14.0, RUBY, Stroke::new(2.0_f32, Color32::WHITE));
        painter.text(knob, Align2::CENTER_CENTER, "<>", FontId::proportional(12.0), Color32::WHITE);
        corner_label(&painter, image.left_top() + egui::vec2(10.0, 10.0), Align2::LEFT_TOP, "ORIGINAL");
        corner_label(&painter, image.right_top() + egui::vec2(-10.0, 10.0), Align2::RIGHT_TOP, "UPSCALED");
        let _ = response.on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
    }

    // ------------------------------------------------------------ inspector

    fn target_card(&mut self, ui: &mut egui::Ui) {
        let size = self.video.as_ref().map(|v| (v.info.width, v.info.height));
        card(ui, "UPSCALE TARGET", |ui| {
            let width = (ui.available_width() - ui.spacing().item_spacing.x) / 2.0;
            for pair in Target::ALL.chunks(2) {
                ui.horizontal(|ui| {
                    for &target in pair {
                        let text = match size {
                            Some((w, h)) => {
                                let (tw, th) = target.dimensions(w, h);
                                format!("{}\n{tw} x {th}", target.label())
                            }
                            None => format!("{}\n--", target.label()),
                        };
                        let button = egui::Button::new(text).min_size(egui::vec2(width, 42.0)).rounding(12.0);
                        if ruby_button(ui, self.target == target, button).clicked() {
                            self.target = target;
                            self.dirty = true;
                        }
                    }
                });
            }
        });
    }

    fn engine_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut load = None;
        card(ui, "UPSCALING ENGINE", |ui| {
            for (engine, label) in [
                (Engine::Studio, "Edge-Sharp Studio (Built-in)"),
                (Engine::Ai, "Real-ESRGAN AI (ONNX DirectML)"),
            ] {
                let button = egui::Button::new(label)
                    .min_size(egui::vec2(ui.available_width(), 28.0))
                    .rounding(12.0);
                if ruby_button(ui, self.engine == engine, button).clicked() && self.engine != engine {
                    self.engine = engine;
                    self.dirty = true;
                    if engine == Engine::Ai {
                        self.models = find_models();
                        if self.model.is_none() && self.model_loading.is_none() {
                            load = self.models.first().cloned();
                        }
                    }
                }
            }
            if self.engine != Engine::Ai {
                return;
            }
            ui.add_space(4.0);
            if ui.button("Browse Model...").clicked() {
                let picked = rfd::FileDialog::new().add_filter("ONNX model", &["onnx"]).pick_file();
                if picked.is_some() {
                    load = picked;
                }
            }
            for path in &self.models {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                if ui.small_button(name).clicked() {
                    load = Some(path.clone());
                }
            }
            match (&self.model, &self.model_loading) {
                (_, Some(_)) => {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label("Loading model...");
                    });
                }
                (Some(model), None) => {
                    let device = if model.on_gpu { "DirectML GPU" } else { "CPU" };
                    ui.label(RichText::new(format!("{} on {device}", model.name)).color(MUTED));
                    ui.label(RichText::new("AI preview runs while paused.").color(MUTED));
                }
                (None, None) => {
                    let note = "No .onnx model loaded. Using Edge-Sharp Studio until one is.";
                    ui.label(RichText::new(note).color(RUBY_HOVER));
                }
            }
        });
        if let Some(path) = load {
            self.load_model(ctx, path);
        }
    }

    fn detail_card(&mut self, ui: &mut egui::Ui) {
        card(ui, "DETAIL & RESTORATION", |ui| {
            let s = &mut self.settings;
            let mut changed = false;
            ui.spacing_mut().slider_width = ui.available_width() - 70.0;
            for (label, value, max) in [
                ("Sharpen / Detail", &mut s.sharpen, 100.0),
                ("Denoise", &mut s.denoise, 100.0),
                ("De-Halo / Compression Fix", &mut s.dehalo, 100.0),
                ("Film Grain", &mut s.grain, 30.0),
                ("Face / Line Crispness", &mut s.crispness, 100.0),
            ] {
                ui.label(RichText::new(label).color(MUTED));
                let slider = egui::Slider::new(value, 0.0..=max).suffix("%").fixed_decimals(0);
                changed |= ui.add(slider).changed();
            }
            self.dirty |= changed;
        });
    }

    fn export_card(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let mut start = false;
        card(ui, "EXPORT", |ui| {
            ui.label(RichText::new("Output file").color(MUTED));
            ui.add(egui::TextEdit::singleline(&mut self.output).desired_width(f32::INFINITY));
            if ui.button("Browse...").clicked() {
                let mut dialog = rfd::FileDialog::new().add_filter("Video", &["mp4", "mov", "mkv"]);
                let current = Path::new(&self.output);
                if let Some(dir) = current.parent().filter(|d| d.is_dir()) {
                    dialog = dialog.set_directory(dir);
                }
                if let Some(name) = current.file_name() {
                    dialog = dialog.set_file_name(name.to_string_lossy());
                }
                if let Some(path) = dialog.save_file() {
                    self.output = path.display().to_string();
                }
            }

            let has_audio = self.video.as_ref().is_some_and(|v| v.info.has_audio);
            ui.add_enabled(has_audio, egui::Checkbox::new(&mut self.copy_audio, "Copy Original Audio"));
            let note = match (&self.video, has_audio) {
                (None, _) => "Audio: waiting for a video",
                (_, true) if self.copy_audio => "Audio: will be copied",
                (_, true) => "Audio: excluded",
                (_, false) => "Audio: source has no audio track",
            };
            ui.label(RichText::new(note).color(MUTED));

            let too_large = self.video.as_ref().is_some_and(|v| {
                let (w, h) = self.target.dimensions(v.info.width, v.info.height);
                w > 8192 || h > 8192
            });
            if too_large {
                ui.label(RichText::new("H.264 tops out near 8192 px. Pick a smaller target.").color(RUBY_HOVER));
            }
            ui.add_space(6.0);

            if let Some(state) = &self.export {
                let fraction = state.done as f32 / state.total.max(1) as f32;
                let text = format!("{} / {} frames", state.done, state.total);
                ui.add(egui::ProgressBar::new(fraction.min(1.0)).text(text));
                let eta = if state.done == 0 {
                    "estimating...".to_string()
                } else {
                    let per_frame = state.started.elapsed().as_secs_f64() / state.done as f64;
                    let seconds = (per_frame * state.total.saturating_sub(state.done) as f64).round() as u64;
                    format!("{:02}:{:02}", seconds / 60, seconds % 60)
                };
                ui.label(RichText::new(format!("ETA {eta}")).color(MUTED));
                if ui.button("Cancel").clicked() {
                    state.cancel.store(true, Ordering::Relaxed);
                }
            } else {
                let ready = self.video.is_some() && !too_large && self.model_loading.is_none();
                let button = egui::Button::new(RichText::new("Export Upscaled Video").strong())
                    .min_size(egui::vec2(ui.available_width(), 40.0));
                ui.add_enabled_ui(ready, |ui| {
                    if ruby_button(ui, true, button).clicked() {
                        start = true;
                    }
                });
            }
        });
        if start {
            self.start_export(ctx);
        }
    }
}

// ---------------------------------------------------------------- widgets

fn set_texture(ctx: &egui::Context, slot: &mut Option<TextureHandle>, name: &str, frame: &RgbFrame) {
    let image = egui::ColorImage::from_rgb([frame.width, frame.height], &frame.data);
    match slot {
        Some(texture) => texture.set(image, TextureOptions::LINEAR),
        None => *slot = Some(ctx.load_texture(name, image, TextureOptions::LINEAR)),
    }
}

fn factor(from: usize, to: usize) -> String {
    let value = to as f32 / from as f32;
    if (value - value.round()).abs() < 0.01 {
        format!("{}x", value.round())
    } else {
        format!("{value:.2}x")
    }
}

fn badge(ui: &mut egui::Ui, text: &str) {
    egui::Frame::none()
        .fill(ELEVATED)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .rounding(10.0)
        .inner_margin(Margin::symmetric(10.0, 3.0))
        .show(ui, |ui| {
            ui.label(RichText::new(text).monospace());
        });
}

fn card(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::none()
        .fill(CHARCOAL)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .rounding(6.0)
        .inner_margin(Margin::same(12.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).strong());
            ui.add_space(6.0);
            add(ui);
        });
    ui.add_space(8.0);
}

/// A button that is ruby (with ruby hover) when selected.
fn ruby_button(ui: &mut egui::Ui, selected: bool, button: egui::Button<'_>) -> egui::Response {
    ui.scope(|ui| {
        if selected {
            let widgets = &mut ui.visuals_mut().widgets;
            widgets.inactive.weak_bg_fill = RUBY;
            widgets.hovered.weak_bg_fill = RUBY_HOVER;
            widgets.active.weak_bg_fill = RUBY;
        }
        ui.add(button)
    })
    .inner
}

fn corner_label(painter: &egui::Painter, anchor: egui::Pos2, align: Align2, text: &str) {
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(12.0), Color32::WHITE);
    let rect = align.anchor_rect(Rect::from_min_size(anchor, galley.size()));
    painter.rect_filled(rect.expand(5.0), 4.0, Color32::from_black_alpha(170));
    painter.galley(rect.min, galley, Color32::WHITE);
}

// ---------------------------------------------------------------- frame loop

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if let Some(path) = ctx.input(|i| i.raw.dropped_files.iter().find_map(|f| f.path.clone())) {
            self.import(path);
        }
        if !ctx.wants_keyboard_input() && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space)) {
            self.toggle_play();
        }
        self.poll(ctx);

        let bar = egui::Frame::none()
            .fill(CHARCOAL)
            .stroke(Stroke::new(1.0_f32, BORDER))
            .inner_margin(Margin::symmetric(12.0, 6.0));
        egui::TopBottomPanel::top("header").exact_height(42.0).frame(bar).show(ctx, |ui| self.header(ui));
        egui::SidePanel::right("inspector")
            .exact_width(330.0)
            .resizable(false)
            .frame(egui::Frame::none().fill(CHARCOAL).inner_margin(Margin::same(10.0)))
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.target_card(ui);
                    self.engine_card(ui, ctx);
                    self.detail_card(ui);
                    self.export_card(ui, ctx);
                });
            });
        egui::TopBottomPanel::bottom("transport").frame(bar).show(ctx, |ui| self.transport(ui));
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(OBSIDIAN))
            .show(ctx, |ui| self.viewport(ui));

        if self.dirty {
            self.request_preview();
        }
    }
}

impl Drop for App {
    fn drop(&mut self) {
        // Stop a running export so no ffmpeg process or partial file is left behind.
        if let Some(state) = self.export.take() {
            state.cancel.store(true, Ordering::Relaxed);
            let _ = state.handle.join();
        }
    }
}
'@

New-Item -ItemType Directory -Force -Path (Join-Path $Root 'models') | Out-Null
Write-Host ''
Write-Host "Done. Next: cd '$Root'; cargo build --release"