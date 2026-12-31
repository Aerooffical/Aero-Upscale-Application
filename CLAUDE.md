# Aero Upscale v1.0.0 — Topaz-Inspired AI & Edge-Directed 4K Video Upscaler

## Workspace Structure
Create a clean Cargo workspace at `C:\Users\jhenn\Aero-Upscale` with two crates:
1. `crates/upscale-core` (library crate)
2. `crates/aero-upscale-app` (binary crate, `[[bin]] name = "aero-upscale"`, `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]`)

## Visual Theme & Topaz-Inspired Studio Layout (Matching Aero Velocity)
- **Color Palette:**
  - Deep Obsidian Canvas: `#0B0B0E` (preview stage backdrop)
  - Charcoal Panels / Cards: `#141419` with `#262630` 1px borders and `6px` rounded corners
  - Elevated Controls / Inputs: `#1E1E26`
  - **Aero Ruby Primary Accent:** `#E11D48` (hover `#F43F5E`, glow `#E11D4833`) for active mode pills, Before/After wipe handle, playhead, and Export CTA
  - Typography: Pure white `#FFFFFF` primary labels/headings, `#A1A1AA` secondary labels
- **Layout Structure:**
  - **Top Header Bar (`42px`):** `AERO` (Ruby) + `UPSCALE` (White) studio wordmark, **Import Video** button (`rfd` native file dialog) alongside drag-and-drop, input ? output resolution pill badge (e.g. `1280x720 ? 3840x2160 (4x)`), and status readout.
  - **Center Split-Screen Before/After Viewport:**
    - Aspect-ratio-locked preview canvas showing the **Original (Before)** frame on the left and the **Live Upscaled Preview (After)** on the right, separated by an interactive draggable **Ruby vertical wipe slider (`0.0..=1.0`)** with a circular grab handle and `ORIGINAL` / `UPSCALED` corner labels (plus a toggle for `Split View` vs `Full Upscaled`).
    - **AE-Style Transport & Editable Timecode Bar** docked beneath the preview:
      - Transport buttons: `|<` (First Frame), `<` (-1 Frame), `? / ?` (Spacebar real-time playback), `>` (+1 Frame), `>|` (Last Frame), `Loop` toggle, interactive Ruby scrub slider, and clickable `MM:SS:FF` timecode box where typing a timestamp (`00:03:12` or `3.5`) and pressing `Enter` jumps directly to that frame.
  - **Right Inspector Sidebar (`330px`, Topaz-style card groups):**
    - **Card 1 — Upscale Target:** Scale pills (`2x`, `4x`, `1080p`, `4K UHD`) showing exact target pixel dimensions.
    - **Card 2 — Upscaling Engine:**
      - Mode selector: `Edge-Sharp Studio (Built-in)` vs `Real-ESRGAN AI (ONNX DirectML)`.
      - When `Real-ESRGAN AI` is selected, allow loading an `.onnx` model via `Browse Model...` (`rfd`) or auto-detecting models in `./models/` (`realesr-animevideov3.onnx`, `realesrgan-x4plus.onnx`), with automatic fallback notice to `Edge-Sharp Studio` if no `.onnx` file is loaded yet.
    - **Card 3 — Detail & Restoration:**
      - `Sharpen / Detail` (`0–100%`), `Denoise` (`0–100%`), `De-Halo / Compression Fix` (`0–100%`), `Film Grain` (`0–30%`), and `Face / Line Crispness` (`0–100%`).
    - **Card 4 — Export:** Custom output path (`Browse...` via `rfd`, default `<name>_upscaled.mp4`), audio copy status (`Copy Original Audio`), full-width Ruby **Export Upscaled Video** button, progress bar, ETA, and Cancel button.

## Core Engine (`crates/upscale-core`)
- **FFmpeg / FFprobe Pipeline:**
  - Probe video dimensions, FPS, duration, and audio presence via `ffprobe`.
  - Stream decoded RGB24 frames from `ffmpeg` stdout, process frames in parallel / tiled chunks, and pipe raw RGB24 frames directly into `ffmpeg` stdin while copying original audio (`-c:a copy` if audio stream exists).
  - Auto-detect hardware encoders in priority order (`256x256` probe): NVIDIA `h264_nvenc` ? AMD `h264_amf` ? Intel `h264_qsv` ? CPU `libx264` (`-crf 16`).
- **Built-In Edge-Sharp Studio Upscaler (`rayon` multi-threaded):**
  - Fast, artifact-free **Catmull-Rom / Lanczos-3** multi-tap spatial upsampling combined with **Sobel edge-directed anti-aliasing**, **bilateral chroma/luma denoising**, **de-ringing/de-halo clamping**, and **luminance-masked unsharp detail reconstruction** + optional deterministic grain.
  - Runs instantaneously on single preview frames (`<40ms`) whenever sliders or the Before/After wipe handle move, and processes full video streams smoothly.
- **ONNX Runtime DirectML Backend (`ort` crate, optional runtime `.onnx`):**
  - Support tiled inference (`256×256` tiles with `16px` overlap blending so 4K frames never run out of VRAM) via `ort` with DirectML (`ExecutionProvider::DirectML`) so NVIDIA, AMD, and Intel GPUs all accelerate `.onnx` super-resolution models natively on Windows.

## Technical Constraints
- Target Rust `edition = "2021"`, `eframe = "0.29"`, `egui = "0.29"`, `rayon = "1.10"`, `rfd = "0.15"`, `ort = { version = "2.0.0-rc.9", features = ["directml"] }` (or keep `ort` clean and self-contained with zero missing native DLL build failures).
- Use explicit `_f32` suffixes on `egui::Stroke::new` widths so `cargo build --release` compiles with zero warnings and zero placeholders.