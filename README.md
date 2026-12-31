# Aero-Upscale-Application (v1.0.0)
Hello, Aero here, I'm not gonna lie to you this is also vibe coded, no pride no sales pitch just honesty. So yeah that's why this isn't paid, just like all this on my github this will be subject to change, I will update this. And hopefully one day all these tools for editing will be human coded by me as soon as I learn how to code them (im currently taking coding classes 3 times a week, wish me luck!) Not trying to come off as arrogant or anything bad I just want free tools for the EffectCraft community, though this can be used by anyone provided they can run this (basically anyone in the world with a Windows PC). Enough filler here it is:

## What's Included?
* **Topaz-Inspired Ruby, Black & Grey Studio UI:** Sleek obsidian (`#0B0B0E`) preview stage, charcoal (`#141419`) inspector cards, crisp white typography, custom Aero Ruby emblem, and native Windows Open/Save file dialogs alongside drag-and-drop.
* **Interactive Before/After Split-Screen Wipe:** Drag the Ruby `<>` wipe slider live across your video to compare **ORIGINAL** vs **UPSCALED** side by side, or toggle **Full Upscaled** view.
* **Dual Upscaling Engines (Built-In + GPU AI):**
  * **Edge-Sharp Studio (Built-In):** Zero-setup multi-threaded Rust super-resolution with bilateral luma/chroma denoising, de-halo/de-ringing, Sobel edge-directed anti-aliasing, luminance detail reconstruction, and film grain.
  * **Real-ESRGAN AI (ONNX DirectML):** Tiled (`256×256` with overlap blending) neural super-resolution accelerated natively on **NVIDIA, AMD, and Intel GPUs** via DirectML when an `.onnx` model (such as `realesrgan-x4plus.onnx`) is loaded.
* **Flexible Resolution Targets:** Instant presets for **`2x`**, **`4x`**, **`1080p FHD`**, and **`4K UHD (2160p)`** with automatic original audio stream preservation.
* **Playable Transport & Editable Timecode Jumper:** Full playback controls (`|<`, `<`, `Spacebar` Play/Pause, `>`, `>|`, `Loop`) and a clickable `MM:SS:FF` timecode box where you can type any timestamp or seconds to jump directly to that frame.
* **Multi-GPU Hardware Encoding:** Automatically detects and uses NVIDIA (`h264_nvenc`), AMD (`h264_amf`), or Intel (`h264_qsv`) hardware encoding (with automatic CPU `libx264` fallback).

## How to Use:
1. Make sure **[FFmpeg](https://ffmpeg.org)** (`ffmpeg` and `ffprobe`) is installed and on your Windows `PATH` (`winget install -e --id Gyan.FFmpeg`).
2. Download **`Aero-Upscale-v1.0.0-Windows-x64.zip`** from the [Releases](../../releases) page, extract the entire folder (keep `onnxruntime.dll` and the `models/` folder next to the executable), and run **`aero-upscale.exe`**.
3. Drag and drop any `.mp4`, `.mov`, `.mkv`, or `.webm` clip onto the window, pick your target resolution (`2x`, `4x`, `1080p`, or `4K UHD`) and engine (**Real-ESRGAN AI** or **Edge-Sharp Studio**), tune your restoration sliders, and click **Export Upscaled Video**.
   * **Side Note:** **Real-ESRGAN AI (ONNX)** looks noticeably sharper and cleaner than **Edge-Sharp Studio** tbh—def use ONNX if your GPU supports it, and save **Edge-Sharp Studio** as a fast fallback!

## DISCLAIMER!
Version 1.0.0 is free, open-source, and actively evolving as I continue my coding classes. Bugs are to be expected, and it is currently not code-signed, though that may change in the future! Legal disclaimer: I am not copying nor am I claiming that this application is Topaz Video AI or Real-ESRGAN—they are simply used as inspiration and optional open-source model support. With that being said editors, have a nice time on Aero-Upscale, wish y'all a happy new year! to new beginnings my friends!
