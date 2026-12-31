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
const RUBY_EMBLEM_PNG: &[u8] = include_bytes!("../../../assets/aero-ruby.png");

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Aero Upscale")
        .with_inner_size([1360.0, 840.0])
        .with_min_inner_size([1080.0, 680.0]);
    if let Some((cw, ch, rgba)) = clean_ruby_rgba() {
        let side = cw.max(ch);
        let mut sq = vec![0u8; (side * side * 4) as usize];
        let ox = (side - cw) / 2;
        let oy = (side - ch) / 2;
        for y in 0..ch {
            for x in 0..cw {
                let src = ((y * cw + x) * 4) as usize;
                let dst = (((y + oy) * side + (x + ox)) * 4) as usize;
                sq[dst..dst + 4].copy_from_slice(&rgba[src..src + 4]);
            }
        }
        viewport = viewport.with_icon(egui::IconData { rgba: sq, width: side, height: side });
    }
    let options = eframe::NativeOptions { viewport, ..Default::default() };
    return eframe::run_native("Aero Upscale", options, Box::new(|cc| Ok(Box::new(App::new(&cc.egui_ctx)))));
    #[allow(unreachable_code)]
    let _unused = eframe::NativeOptions {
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
    emblem: Option<TextureHandle>,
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
            emblem: load_emblem(ctx),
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
            if let Some(tex) = &self.emblem {
                ui.add_space(4.0);
                let aspect = tex.aspect_ratio().max(0.2);
                ui.image((tex.id(), egui::vec2(26.0 * aspect, 26.0)));
            }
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

fn clean_ruby_rgba() -> Option<(u32, u32, Vec<u8>)> {
    let mut img = image::load_from_memory(RUBY_EMBLEM_PNG).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    let mut visited = vec![false; (w * h) as usize];
    let mut stack = Vec::new();
    let is_bg = |p: &image::Rgba<u8>| -> bool { p[3] < 20 || (p[0] > 235 && p[1] > 235 && p[2] > 235) };
    for x in 0..w {
        for y in [0, h.saturating_sub(1)] {
            let idx = (y * w + x) as usize;
            if !visited[idx] && is_bg(img.get_pixel(x, y)) { visited[idx] = true; stack.push((x, y)); }
        }
    }
    for y in 0..h {
        for x in [0, w.saturating_sub(1)] {
            let idx = (y * w + x) as usize;
            if !visited[idx] && is_bg(img.get_pixel(x, y)) { visited[idx] = true; stack.push((x, y)); }
        }
    }
    while let Some((cx, cy)) = stack.pop() {
        img.put_pixel(cx, cy, image::Rgba([0, 0, 0, 0]));
        for (dx, dy) in [(-1i32, 0), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as i32 + dx;
            let ny = cy as i32 + dy;
            if nx >= 0 && ny >= 0 && (nx as u32) < w && (ny as u32) < h {
                let ux = nx as u32;
                let uy = ny as u32;
                let idx = (uy * w + ux) as usize;
                if !visited[idx] && is_bg(img.get_pixel(ux, uy)) { visited[idx] = true; stack.push((ux, uy)); }
            }
        }
    }
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            if img.get_pixel(x, y)[3] > 10 {
                min_x = min_x.min(x); min_y = min_y.min(y); max_x = max_x.max(x); max_y = max_y.max(y);
            }
        }
    }
    if min_x <= max_x && min_y <= max_y {
        let (cw, ch) = (max_x - min_x + 1, max_y - min_y + 1);
        let cropped = image::imageops::crop_imm(&img, min_x, min_y, cw, ch).to_image();
        Some((cw, ch, cropped.into_raw()))
    } else {
        Some((w, h, img.into_raw()))
    }
}

fn load_emblem(ctx: &egui::Context) -> Option<TextureHandle> {
    let (w, h, rgba) = clean_ruby_rgba()?;
    let color = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
    Some(ctx.load_texture("aero_ruby_emblem", color, TextureOptions::LINEAR))
}