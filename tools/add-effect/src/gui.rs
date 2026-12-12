// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! Desktop window for the standalone test harness (egui via eframe).
//! Launched when the binary runs with no arguments or with `--gui`; the
//! CLI behaviour is unchanged when arguments are given.
//!
//! The window is a thin shell over the same cores the CLI uses:
//! YuNet detection + tracker (`face_mosaic`), the CPU pixelate
//! (`mosaic`), and `process_video`/`save_frame_image` from `main`.
//! Video export runs on a background thread with a progress bar.

use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use eframe::egui;

use crate::custom::{load_package, CustomPackage, CustomRenderer};
use crate::face_mosaic::tracker::TrackSample;
use crate::face_mosaic::{FaceBox, FaceDetector, FaceSelectionMode, FaceTracker};
use crate::frame::Frame;
use crate::mosaic::{draw_debug, EffectKind, FaceEffect, RegionGeometry, Shape};
use crate::position::{hit, Offset};
use crate::preset;
use crate::video::{self, VideoInfo};
use crate::{is_image_path, process_video, resolve_model, save_frame_image, track_config};

/// Where the pre-loaded custom package is expected, in priority order:
/// `$ADD_EFFECT_GUI_PACKAGE`, then `custom.white-paper-face` inside/beside
/// the project, then `$HOME/Downloads/custom.white-paper-face`.
fn default_package_candidate() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("ADD_EFFECT_GUI_PACKAGE") {
        if !dir.trim().is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    let mut candidates = vec![
        PathBuf::from("custom.white-paper-face"),
        PathBuf::from("../custom.white-paper-face"),
    ];
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(home).join("Downloads/custom.white-paper-face"));
    }

    candidates.into_iter().find(|dir| dir.is_dir())
}

/// Opens the GUI window (blocks until it is closed).
pub fn run() -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1280.0, 850.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Add Effect — YuNet Face Mosaic Test",
        options,
        Box::new(|cc| {
            setup_fonts(&cc.egui_ctx);
            let mut app = GuiApp::new(cc);
            // Convenience: ADD_EFFECT_GUI_OPEN=/path/to/file.jpg opens that
            // file immediately (also used for headless smoke screenshots).
            if let Ok(path) = std::env::var("ADD_EFFECT_GUI_OPEN") {
                app.load_path(PathBuf::from(path));
            }
            // Decide the initial effect stack, in priority order:
            // 1. `$ADD_EFFECT_GUI_PACKAGE` explicitly given -> that
            //    package (see `default_package_candidate`).
            // 2. The auto-saved preset (`app.preset_path`): the stack
            //    from the last session, custom packages included.
            // 3. The usual ~/Downloads/custom.white-paper-face folder.
            // Cases 1 and 3 replace the default Pixelate entry (like
            // the CLI renders a lone custom effect); a preset replaces
            // it with whatever was saved, even an empty stack.
            let explicit_package = std::env::var("ADD_EFFECT_GUI_PACKAGE")
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false);
            let mut preset_applied = false;
            if !explicit_package {
                let preset_path = app.preset_path.clone();
                match preset::load_preset_from(&preset_path) {
                    Ok(Some(loaded)) => {
                        app.effects_enabled = loaded.effects_enabled;
                        app.effects = loaded.effects;
                        preset_applied = true;
                        let stack_packages: Vec<Arc<CustomPackage>> = app
                            .effects
                            .iter()
                            .filter_map(|effect| match &effect.kind {
                                EffectKind::Custom(package) => Some(package.clone()),
                                _ => None,
                            })
                            .collect();
                        for package in stack_packages {
                            app.register_package(package);
                        }
                        app.log(format!(
                            "Đã nạp preset effect từ {} ({} effect)",
                            preset_path.display(),
                            app.effects.len()
                        ));
                        for warning in &loaded.warnings {
                            app.log(format!("Preset: {warning}"));
                        }
                        app.refresh_preview();
                    }
                    Ok(None) => {}
                    Err(error) => app.log(format!(
                        "Không đọc được preset {}: {error} — dùng mặc định",
                        preset_path.display()
                    )),
                }
            }
            if !preset_applied {
                if let Some(dir) = default_package_candidate() {
                    match load_package(&dir) {
                        Ok(package) => {
                            let name = package.name.clone();
                            let package = Arc::new(package);
                            app.register_package(package.clone());
                            app.effects = vec![FaceEffect::custom(package)];
                            app.log(format!("Đã nạp custom effect “{name}”: {}", dir.display()));
                            app.refresh_preview();
                        }
                        Err(error) => app.log(format!(
                            "Không nạp được custom effect {}: {error}",
                            dir.display()
                        )),
                    }
                }
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|error| error.to_string())
}

/// egui's bundled fonts lack Vietnamese glyphs (labels render as boxes),
/// so prefer a system font with full Vietnamese coverage when present.
/// Falls back silently to the bundled fonts.
fn setup_fonts(ctx: &egui::Context) {
    let mut definitions = egui::FontDefinitions::default();
    let mut loaded: Vec<(egui::FontFamily, &'static str, &'static str)> = Vec::new();
    for (family, name, path) in [
        (
            egui::FontFamily::Proportional,
            "dejavu",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ),
        (
            egui::FontFamily::Monospace,
            "dejavu-mono",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        ),
    ] {
        if let Ok(bytes) = std::fs::read(path) {
            definitions
                .font_data
                .insert(name.to_owned(), egui::FontData::from_owned(bytes));
            loaded.push((family, name, path));
        }
    }
    for (family, name, _) in loaded {
        definitions
            .families
            .entry(family)
            .or_default()
            .insert(0, name.to_owned());
    }
    ctx.set_fonts(definitions);
}

/// What an Effects-tab gallery tile does when clicked.
enum EffectTileKind {
    Builtin(EffectKind),
    Custom(Arc<CustomPackage>),
    AddFolder,
}

/// One square picker tile on the Effects page: illustration on top,
/// name below, click adds the effect to the stack.
struct EffectTile {
    name: String,
    thumb: Option<egui::TextureHandle>,
    kind: EffectTileKind,
}

fn builtin_tile_name(kind: &EffectKind) -> &'static str {
    match kind {
        EffectKind::Pixelate => "Pixelate",
        EffectKind::Blur => "Blur",
        EffectKind::BlackBox => "Black box",
        EffectKind::Darken => "Darken",
        EffectKind::Custom(_) => "Custom",
    }
}

/// Synthetic portrait used to render effect-picker thumbnails: running
/// each effect on this frame shows what it actually does.
fn demo_frame() -> Frame {
    const S: u32 = 240;
    let mut frame = Frame::black(S, S);
    for y in 0..S {
        let t = y as f32 / S as f32;
        let color = [
            (92.0 - 34.0 * t) as u8,
            (108.0 - 30.0 * t) as u8,
            (102.0 - 26.0 * t) as u8,
            255,
        ];
        for x in 0..S {
            frame.set_pixel(x, y, color);
        }
    }
    filled_ellipse(&mut frame, 120, 116, 88, 104, [28, 24, 28, 255]); // hair
    filled_ellipse(&mut frame, 120, 240, 112, 54, [238, 232, 216, 255]); // shirt
    filled_ellipse(&mut frame, 120, 198, 30, 34, [232, 192, 170, 255]); // neck
    filled_ellipse(&mut frame, 120, 120, 66, 84, [248, 216, 198, 255]); // face
    filled_ellipse(&mut frame, 88, 142, 16, 11, [244, 182, 166, 255]); // cheek
    filled_ellipse(&mut frame, 152, 142, 16, 11, [244, 182, 166, 255]); // cheek
    filled_ellipse(&mut frame, 96, 102, 12, 3, [70, 52, 44, 255]); // brow
    filled_ellipse(&mut frame, 144, 102, 12, 3, [70, 52, 44, 255]); // brow
    filled_ellipse(&mut frame, 96, 114, 7, 4, [32, 26, 26, 255]); // eye
    filled_ellipse(&mut frame, 144, 114, 7, 4, [32, 26, 26, 255]); // eye
    filled_ellipse(&mut frame, 120, 132, 3, 9, [214, 172, 152, 255]); // nose
    filled_ellipse(&mut frame, 120, 160, 13, 6, [206, 122, 112, 255]); // lips
    frame
}

fn filled_ellipse(frame: &mut Frame, cx: i32, cy: i32, rx: i32, ry: i32, color: [u8; 4]) {
    for y in (cy - ry)..=(cy + ry) {
        for x in (cx - rx)..=(cx + rx) {
            let dx = (x - cx) as f32 / rx.max(1) as f32;
            let dy = (y - cy) as f32 / ry.max(1) as f32;
            if dx * dx + dy * dy <= 1.0 && x >= 0 && y >= 0 {
                frame.set_pixel(x as u32, y as u32, color);
            }
        }
    }
}

/// Flat white-paper fallback illustration when the GPU renderer cannot
/// run a custom package for its thumbnail.
fn draw_flat_paper(frame: &mut Frame) {
    filled_ellipse(frame, 120, 124, 64, 80, [248, 248, 246, 255]);
    filled_ellipse(frame, 96, 112, 10, 10, [30, 28, 28, 255]);
    filled_ellipse(frame, 144, 112, 10, 10, [30, 28, 28, 255]);
    filled_ellipse(frame, 120, 154, 16, 5, [30, 28, 28, 255]);
}

fn demo_sample() -> TrackSample {
    TrackSample {
        time_secs: 0.0,
        cx: 0.5,
        cy: 0.5,
        width: 0.62,
        height: 0.74,
        landmarks: [
            [0.40, 0.44],
            [0.60, 0.44],
            [0.50, 0.53],
            [0.46, 0.63],
            [0.54, 0.63],
        ],
        score: 1.0,
        cut: false,
    }
}

fn demo_geometry() -> RegionGeometry {
    RegionGeometry {
        padding: 0.06,
        feather: 0.04,
        shape: Shape::Ellipse,
        rotation_offset_deg: 0.0,
        vertical_scale: 1.0,
        horizontal_scale: 1.0,
        taper: 0.0,
    }
}

fn builtin_thumb_frame(kind: &EffectKind) -> Frame {
    let mut frame = demo_frame();
    crate::mosaic::apply_effects(
        &mut frame,
        &[demo_sample()],
        &demo_geometry(),
        &[FaceEffect::new(kind.clone())],
    );
    frame
}

impl GuiApp {
    fn register_package(&mut self, package: Arc<CustomPackage>) {
        if !self
            .known_packages
            .iter()
            .any(|known| known.dir == package.dir)
        {
            self.known_packages.push(package);
        }
    }

    fn thumb_texture(&mut self, key: &str, frame: Frame) -> egui::TextureHandle {
        if let Some((_, texture)) = self.effect_thumbs.iter().find(|(k, _)| k == key) {
            return texture.clone();
        }
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [frame.width() as usize, frame.height() as usize],
            frame.pixels(),
        );
        let texture = self.ctx.load_texture(
            format!("effect-thumb-{key}"),
            image,
            egui::TextureOptions::LINEAR,
        );
        self.effect_thumbs.push((key.to_owned(), texture.clone()));
        texture
    }

    fn custom_thumb_frame(&mut self, package: &Arc<CustomPackage>) -> Frame {
        let mut frame = demo_frame();
        let effects = vec![FaceEffect::custom(package.clone())];
        match crate::apply_effect_stack(
            &mut frame,
            &[demo_sample()],
            &demo_geometry(),
            &effects,
            0.5,
            &mut self.custom_renderer,
        ) {
            Ok(()) => frame,
            Err(_) => {
                let mut fallback = demo_frame();
                draw_flat_paper(&mut fallback);
                fallback
            }
        }
    }

    /// The Effects-page picker tiles: builtins, every known custom
    /// package (pre-loaded, preset or picked folder), and the
    /// "add custom package from folder" tile last.
    fn effect_tiles(&mut self) -> Vec<EffectTile> {
        let mut packages = self.known_packages.clone();
        for effect in &self.effects {
            if let EffectKind::Custom(package) = &effect.kind {
                if !packages.iter().any(|known| known.dir == package.dir) {
                    packages.push(package.clone());
                }
            }
        }
        let mut tiles = Vec::new();
        for kind in [
            EffectKind::Pixelate,
            EffectKind::Blur,
            EffectKind::BlackBox,
            EffectKind::Darken,
        ] {
            let key = format!("builtin-{}", kind.cli_name());
            let thumb = self.thumb_texture(&key, builtin_thumb_frame(&kind));
            tiles.push(EffectTile {
                name: builtin_tile_name(&kind).to_owned(),
                thumb: Some(thumb),
                kind: EffectTileKind::Builtin(kind),
            });
        }
        for package in packages {
            let key = format!("custom-{}", package.dir.to_string_lossy());
            let frame = self.custom_thumb_frame(&package);
            let thumb = self.thumb_texture(&key, frame);
            tiles.push(EffectTile {
                name: package.name.clone(),
                thumb: Some(thumb),
                kind: EffectTileKind::Custom(package),
            });
        }
        tiles.push(EffectTile {
            name: "Thêm custom…".to_owned(),
            thumb: None,
            kind: EffectTileKind::AddFolder,
        });
        tiles
    }

    fn draw_effect_tile(&mut self, ui: &mut egui::Ui, tile: EffectTile) {
        let count = match &tile.kind {
            EffectTileKind::Builtin(kind) => self
                .effects
                .iter()
                .filter(|effect| &effect.kind == kind)
                .count(),
            EffectTileKind::Custom(package) => self
                .effects
                .iter()
                .filter(|effect| match &effect.kind {
                    EffectKind::Custom(other) => other.dir == package.dir,
                    _ => false,
                })
                .count(),
            EffectTileKind::AddFolder => 0,
        };
        let size = egui::vec2(140.0, 168.0);
        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
        let hovered = response.hovered();
        let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);
        let painter = ui.painter();
        let background = if hovered {
            egui::Color32::from_rgb(58, 58, 66)
        } else {
            egui::Color32::from_rgb(42, 42, 48)
        };
        painter.rect_filled(rect, 8.0, background);
        if count > 0 {
            painter.rect_stroke(
                rect,
                8.0,
                egui::Stroke::new(2.0, egui::Color32::from_rgb(90, 160, 255)),
            );
        }
        let image_rect =
            egui::Rect::from_min_size(rect.min + egui::vec2(8.0, 8.0), egui::vec2(124.0, 124.0));
        match &tile.thumb {
            Some(texture) => {
                painter.image(
                    texture.id(),
                    image_rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
            }
            None => {
                painter.text(
                    image_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    "+",
                    egui::FontId::proportional(56.0),
                    egui::Color32::from_rgb(150, 200, 255),
                );
            }
        }
        if count > 0 {
            let centre = rect.right_top() + egui::vec2(-15.0, 15.0);
            painter.circle_filled(centre, 11.0, egui::Color32::from_rgb(90, 160, 255));
            painter.text(
                centre,
                egui::Align2::CENTER_CENTER,
                format!("{count}"),
                egui::FontId::proportional(13.0),
                egui::Color32::from_rgb(10, 16, 28),
            );
        }
        painter.text(
            egui::pos2(rect.center().x, rect.bottom() - 15.0),
            egui::Align2::CENTER_CENTER,
            &tile.name,
            egui::FontId::proportional(14.0),
            egui::Color32::WHITE,
        );
        if response.clicked() {
            match tile.kind {
                EffectTileKind::Builtin(kind) => {
                    self.effects.push(FaceEffect::new(kind));
                }
                EffectTileKind::Custom(package) => {
                    self.effects.push(FaceEffect::custom(package));
                }
                EffectTileKind::AddFolder => {
                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                        match load_package(&dir) {
                            Ok(package) => {
                                let package = Arc::new(package);
                                self.register_package(package.clone());
                                self.effects.push(FaceEffect::custom(package));
                            }
                            Err(error) => {
                                self.log(format!("Không nạp được custom effect: {error}"))
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One slider row flanked by ◀ / ▶ stepper buttons that nudge the value
/// by `step` per click (left = subtract, right = add), clamped to
/// `range`. The slider itself also gets `step_by(step)`, so the ←/→ keys
/// in its number field move by the same fine step instead of egui's
/// coarse range-based amount — handy for dialling in the face-region
/// geometry by eye.
fn stepped_slider(
    ui: &mut egui::Ui,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    step: f64,
    label: &str,
) {
    let (min, max) = (*range.start(), *range.end());
    ui.horizontal(|ui| {
        if ui
            .small_button("◀")
            .on_hover_text(format!("Giảm {step}"))
            .clicked()
        {
            *value = (*value - step).clamp(min, max);
        }
        ui.add(egui::Slider::new(value, range).step_by(step).text(label));
        if ui
            .small_button("▶")
            .on_hover_text(format!("Tăng {step}"))
            .clicked()
        {
            *value = (*value + step).clamp(min, max);
        }
    });
}

/// Messages from the background video-export thread.
enum JobMsg {
    Progress(f32, String),
    Done(String),
    Failed(String),
}

/// Which page of the left panel is showing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuiTab {
    FaceRegion,
    Effects,
}

struct GuiApp {
    ctx: egui::Context,
    detector: Option<Arc<FaceDetector>>,
    model_status: String,

    input_path: Option<PathBuf>,
    path_text: String,
    output_text: String,
    is_video: bool,
    video_info: Option<VideoInfo>,
    ffmpeg: Option<PathBuf>,
    seek_secs: f64,

    src: Option<Frame>,
    preview_cache_1280: Option<Frame>,
    preview_cache_960: Option<Frame>,
    faces: Vec<FaceBox>,
    samples: Vec<TrackSample>,
    offsets: Vec<Offset>,
    dragging: Option<(usize, egui::Pos2, Offset)>,
    selected_face: Option<usize>,
    loaded_time: f64,
    faces_stale: bool,
    texture: Option<egui::TextureHandle>,
    preview_size: (u32, u32),
    tex_counter: u64,

    // User parameters (defaults mirror Concat's FaceMosaicState). The
    // face-region geometry is shared; effects form the ordered stack.
    effects: Vec<FaceEffect>,
    effects_enabled: bool,
    tab: GuiTab,
    /// Auto-saved effect preset file (see `preset.rs`); the stack is
    /// rewritten there whenever it changes.
    preset_path: PathBuf,
    /// Custom packages the gallery can offer as tiles: the pre-loaded
    /// default, preset-stack customs and any folder picked in the GUI
    /// (deduplicated by directory).
    known_packages: Vec<Arc<CustomPackage>>,
    /// Generated effect-picker thumbnails, keyed by tile key.
    effect_thumbs: Vec<(String, egui::TextureHandle)>,
    custom_renderer: Option<CustomRenderer>,
    padding: f64,
    feather: f64,
    shape: Shape,
    rotation_offset: f64,
    vertical_scale: f64,
    horizontal_scale: f64,
    taper: f64,
    preview_time: f64,
    playing: bool,
    last_tick: std::time::Instant,
    score: f32,
    nms: f32,
    smooth: f32,
    selection: FaceSelectionMode,
    sample_fps: u32,
    show_boxes: bool,

    running: bool,
    job_progress: f32,
    job_rx: Option<mpsc::Receiver<JobMsg>>,
    status: String,
    log_lines: Vec<String>,
}

impl GuiApp {
    fn new(cc: &eframe::CreationContext<'_>) -> GuiApp {
        let (detector, model_status) = match resolve_model(None) {
            Ok(path) => match FaceDetector::load(&path) {
                Ok(detector) => (
                    Some(Arc::new(detector)),
                    format!("YuNet sẵn sàng: {}", path.display()),
                ),
                Err(error) => (
                    None,
                    format!("Không nạp được model {}: {error}", path.display()),
                ),
            },
            Err(error) => (None, format!("Không tìm thấy model YuNet: {error}")),
        };
        GuiApp {
            ctx: cc.egui_ctx.clone(),
            detector,
            model_status,
            input_path: None,
            path_text: String::new(),
            output_text: String::new(),
            is_video: false,
            video_info: None,
            ffmpeg: None,
            seek_secs: 0.0,
            src: None,
            preview_cache_1280: None,
            preview_cache_960: None,
            faces: Vec::new(),
            samples: Vec::new(),
            offsets: vec![],
            dragging: None,
            selected_face: None,
            loaded_time: 0.0,
            faces_stale: false,
            texture: None,
            preview_size: (0, 0),
            tex_counter: 0,
            effects: vec![FaceEffect::new(EffectKind::Pixelate)],
            effects_enabled: std::env::var_os("ADD_EFFECT_GUI_NO_EFFECTS").is_none(),
            tab: if std::env::var("ADD_EFFECT_GUI_TAB").as_deref() == Ok("effects") {
                GuiTab::Effects
            } else {
                GuiTab::FaceRegion
            },
            preset_path: preset::preset_path(),
            known_packages: Vec::new(),
            effect_thumbs: Vec::new(),
            custom_renderer: None,
            padding: 0.18,
            feather: 0.04,
            shape: Shape::Ellipse,
            rotation_offset: std::env::var("ADD_EFFECT_GUI_ROTATION")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            vertical_scale: std::env::var("ADD_EFFECT_GUI_VSCALE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0),
            horizontal_scale: std::env::var("ADD_EFFECT_GUI_HSCALE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0),
            taper: std::env::var("ADD_EFFECT_GUI_TAPER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            preview_time: std::env::var("ADD_EFFECT_GUI_TIME")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0.0),
            playing: std::env::var_os("ADD_EFFECT_GUI_PLAY").is_some(),
            last_tick: std::time::Instant::now(),
            score: 0.6,
            nms: 0.3,
            smooth: 0.45,
            selection: FaceSelectionMode::All,
            sample_fps: 10,
            show_boxes: true,
            running: false,
            job_progress: 0.0,
            job_rx: None,
            status: "Chọn ảnh/video để bắt đầu.".to_owned(),
            log_lines: Vec::new(),
        }
    }

    fn log(&mut self, message: String) {
        self.status = message.clone();
        self.log_lines.push(message);
        if self.log_lines.len() > 40 {
            self.log_lines.remove(0);
        }
    }

    fn geometry(&self) -> RegionGeometry {
        RegionGeometry {
            padding: self.padding,
            feather: self.feather,
            shape: self.shape,
            rotation_offset_deg: self.rotation_offset,
            vertical_scale: self.vertical_scale,
            horizontal_scale: self.horizontal_scale,
            taper: self.taper,
        }
    }

    fn track_cfg(&self) -> crate::face_mosaic::TrackConfig {
        track_config(self.score, self.nms, self.smooth, self.selection)
    }

    fn load_path(&mut self, path: PathBuf) {
        self.input_path = Some(path.clone());
        self.path_text = path.display().to_string();
        self.texture = None;
        self.preview_cache_1280 = None;
        self.preview_cache_960 = None;
        self.faces.clear();
        self.samples.clear();
        self.offsets.clear();
        self.dragging = None;
        self.selected_face = None;
        self.src = None;
        self.loaded_time = 0.0;
        self.faces_stale = false;
        self.seek_secs = 0.0;
        self.is_video = !is_image_path(&path);
        self.video_info = None;
        self.output_text = suggested_output(&path, self.is_video);

        if self.is_video {
            let Some(ffmpeg) = video::find_ffmpeg() else {
                self.log("Video cần ffmpeg nhưng không tìm thấy (đặt $FFMPEG, ./tools/ffmpeg hoặc cài ffmpeg).".to_owned());
                return;
            };
            self.ffmpeg = Some(ffmpeg.clone());
            match video::probe(&ffmpeg, &path) {
                Ok(info) => {
                    self.log(format!(
                        "Video {}x{} @ {:.2} fps, dài {:.1}s — đang tải frame preview…",
                        info.width, info.height, info.fps, info.duration_secs
                    ));
                    self.video_info = Some(info);
                    if self.load_video_still_inner() {
                        self.detect_now();
                    }
                }
                Err(error) => self.log(format!("Không đọc được video: {error}")),
            }
        } else {
            match load_image_frame(&path) {
                Ok(frame) => {
                    self.src = Some(frame);
                    self.detect_now();
                }
                Err(error) => self.log(format!("Không mở được ảnh: {error}")),
            }
        }
    }

    /// Decodes the single still frame at `seek_secs` from the current video.
    fn load_video_still_inner(&mut self) -> bool {
        let (Some(ffmpeg), Some(input), Some(info)) = (
            self.ffmpeg.clone(),
            self.input_path.clone(),
            self.video_info,
        ) else {
            return false;
        };
        let expected = Frame::byte_len(info.width, info.height);
        let output = std::process::Command::new(&ffmpeg)
            .arg("-v")
            .arg("error")
            .arg("-ss")
            .arg(format!("{:.3}", self.seek_secs))
            .arg("-i")
            .arg(&input)
            .arg("-frames:v")
            .arg("1")
            .arg("-f")
            .arg("rawvideo")
            .arg("-pix_fmt")
            .arg("rgba")
            .arg("-")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .output();
        match output {
            Ok(output) if output.stdout.len() >= expected => {
                let mut pixels = output.stdout;
                pixels.truncate(expected);
                self.loaded_time = self.seek_secs;
                self.src = Some(Frame::new(info.width, info.height, pixels));
                self.preview_cache_1280 = None;
                self.preview_cache_960 = None;
                true
            }
            Ok(_) => {
                self.log(format!(
                    "ffmpeg không lấy được frame tại {:.1}s (quá cuối video?).",
                    self.seek_secs
                ));
                false
            }
            Err(error) => {
                self.log(format!("Không chạy được ffmpeg: {error}"));
                false
            }
        }
    }

    fn detect_now(&mut self) {
        let Some(src) = self.src.clone() else {
            return;
        };
        let Some(detector) = self.detector.clone() else {
            self.log("Chưa nạp được model YuNet — xem dòng model ở trên.".to_owned());
            return;
        };
        let track = self.track_cfg();
        match detector.detect(&src, track.score_threshold, track.nms_threshold) {
            Ok(faces) => {
                self.log(format!(
                    "Phát hiện {} mặt (score ≥ {:.2})",
                    faces.len(),
                    track.score_threshold
                ));
                for face in &faces {
                    self.log_lines.push(format!(
                        "  score={:.2} box=({:.3},{:.3}) {:.3}x{:.3}",
                        face.score, face.x, face.y, face.width, face.height
                    ));
                }
                self.faces = faces;
                self.faces_stale = false;
                self.recompute_samples();
                self.refresh_preview();
            }
            Err(error) => self.log(format!("Lỗi detect: {error}")),
        }
    }

    fn recompute_samples(&mut self) {
        let mut tracker = FaceTracker::new(self.track_cfg());
        tracker.push(0.0, &self.faces);
        self.samples = tracker.current_samples();
        self.offsets = vec![Offset::default(); self.samples.len()];
        self.dragging = None;
        self.selected_face = None;
    }

    fn processed_frame(&mut self) -> Result<Frame, String> {
        self.process_frame(false)
    }

    /// Preview variant: downscaled to at most 1280px per side so live
    /// playback and slider drags stay responsive on huge photos.
    /// Normalized samples make this resolution-independent; exports
    /// always go through the full-res `processed_frame`.
    fn preview_frame(&mut self) -> Result<Frame, String> {
        self.process_frame(true)
    }

    fn process_frame(&mut self, preview: bool) -> Result<Frame, String> {
        let mut frame = self
            .src
            .clone()
            .ok_or_else(|| "chưa nạp frame".to_owned())?;
        if preview {
            // Cache the downscaled source per size: resizing a huge
            // photo on every preview frame dominated playback cost.
            let (cache, max_side) = if self.playing {
                (&mut self.preview_cache_960, 960)
            } else {
                (&mut self.preview_cache_1280, 1280)
            };
            if cache.is_none() {
                *cache = Some(downscale_frame(&frame, max_side));
            }
            frame = cache.clone().expect("preview cache just filled");
        }
        // Video frames use the seek position; still images use the
        // scrub-able preview time so time-based effects (expression
        // cycles etc.) can be inspected without rendering a video.
        let time_secs = if self.is_video {
            self.loaded_time
        } else {
            self.preview_time
        };
        let samples: Vec<_> = self
            .samples
            .iter()
            .zip(&self.offsets)
            .map(|(&s, &d)| d.apply(s))
            .collect();
        if self.effects_enabled {
            crate::apply_effect_stack(
                &mut frame,
                &samples,
                &self.geometry(),
                &self.effects,
                time_secs,
                &mut self.custom_renderer,
            )?;
        }
        if self.show_boxes {
            draw_debug(&mut frame, &samples, &self.geometry());
        }
        Ok(frame)
    }

    fn refresh_preview(&mut self) {
        let frame = match self.preview_frame() {
            Ok(frame) => frame,
            Err(error) => {
                let message = format!("Lỗi áp effect: {error}");
                if self.status != message {
                    self.log(message);
                }
                return;
            }
        };
        let (width, height) = (frame.width(), frame.height());
        // egui textures are capped at 2048px per side; downscale only the
        // display copy (processing/export always use the full frame).
        const MAX_PREVIEW_SIDE: u32 = 2048;
        let (disp_w, disp_h, disp_pixels) = if width.max(height) > MAX_PREVIEW_SIDE {
            let scale = MAX_PREVIEW_SIDE as f32 / width.max(height) as f32;
            let (nw, nh) = (
                ((width as f32 * scale) as u32).max(1),
                ((height as f32 * scale) as u32).max(1),
            );
            match image::RgbaImage::from_raw(width, height, frame.pixels().to_vec()) {
                Some(buffer) => {
                    let resized = image::imageops::resize(
                        &buffer,
                        nw,
                        nh,
                        image::imageops::FilterType::Triangle,
                    );
                    (nw, nh, resized.into_raw())
                }
                None => (width, height, frame.pixels().to_vec()),
            }
        } else {
            (width, height, frame.pixels().to_vec())
        };
        let image = egui::ColorImage::from_rgba_unmultiplied(
            [disp_w as usize, disp_h as usize],
            &disp_pixels,
        );
        self.tex_counter += 1;
        self.preview_size = (disp_w, disp_h);
        // Reuse one handle and swap its image: allocating a fresh
        // egui texture per preview/playback frame churns the texture
        // atlas and can leave stale regions painted on screen.
        match &mut self.texture {
            Some(texture) => texture.set(image, egui::TextureOptions::LINEAR),
            None => {
                self.texture = Some(self.ctx.load_texture(
                    format!("preview-{}", self.tex_counter),
                    image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
    }

    fn export_image(&mut self) {
        let frame = match self.processed_frame() {
            Ok(frame) => frame,
            Err(error) => {
                self.log(format!("Xuất ảnh lỗi: {error}"));
                return;
            }
        };
        let output = PathBuf::from(self.output_text.trim());
        if output.as_os_str().is_empty() {
            self.log("Chưa nhập đường dẫn file output.".to_owned());
            return;
        }
        match save_frame_image(&frame, &output) {
            Ok(()) => self.log(format!("Đã xuất ảnh: {}", output.display())),
            Err(error) => self.log(format!("Xuất ảnh lỗi: {error}")),
        }
    }

    fn start_video_export(&mut self) {
        if self.running {
            return;
        }
        let (Some(input), Some(info), Some(ffmpeg)) = (
            self.input_path.clone(),
            self.video_info,
            self.ffmpeg.clone(),
        ) else {
            self.log("Chưa chọn video hợp lệ.".to_owned());
            return;
        };
        let output = PathBuf::from(self.output_text.trim());
        if output.as_os_str().is_empty() {
            self.log("Chưa nhập đường dẫn file output.".to_owned());
            return;
        }
        let track = self.track_cfg();
        let effects = if self.effects_enabled {
            self.effects.clone()
        } else {
            Vec::new()
        };
        let geometry = self.geometry();
        let show_boxes = self.show_boxes;
        let moved: Vec<_> = self
            .samples
            .iter()
            .copied()
            .zip(self.offsets.iter().copied())
            .filter(|(_, d)| *d != Offset::default())
            .collect();
        let placement = (!moved.is_empty()).then_some((self.loaded_time, moved));
        let sample_fps = self.sample_fps;
        let (tx, rx) = mpsc::channel::<JobMsg>();
        self.job_rx = Some(rx);
        self.running = true;
        self.job_progress = 0.0;
        self.log(format!("Đang xuất video → {} …", output.display()));
        std::thread::spawn(move || {
            let result = (|| -> Result<(u64, usize), String> {
                let model_path = resolve_model(None)?;
                let detector = FaceDetector::load(&model_path).map_err(|error| {
                    format!("không nạp được model {}: {error}", model_path.display())
                })?;
                let progress_tx = tx.clone();
                let mut renderer: Option<CustomRenderer> = None;
                process_video(
                    &detector,
                    &track,
                    &effects,
                    &geometry,
                    placement,
                    show_boxes,
                    sample_fps,
                    &ffmpeg,
                    info,
                    &input,
                    &output,
                    &mut renderer,
                    &mut |fraction, index, faces| {
                        if index % 15 == 0 {
                            let _ = progress_tx.send(JobMsg::Progress(
                                fraction as f32,
                                format!("frame {index}, bám {} mặt", faces),
                            ));
                        }
                    },
                )
            })();
            let _ = tx.send(match result {
                Ok((frames, tracks)) => JobMsg::Done(format!(
                    "Xuất xong {frames} frame, {tracks} track mặt → {}",
                    output.display()
                )),
                Err(error) => JobMsg::Failed(error),
            });
        });
    }

    fn poll_job(&mut self) {
        if !self.running {
            return;
        }
        let Some(rx) = self.job_rx.take() else {
            return;
        };
        while let Ok(message) = rx.try_recv() {
            match message {
                JobMsg::Progress(fraction, text) => {
                    self.job_progress = fraction;
                    self.status = text;
                }
                JobMsg::Done(text) => {
                    self.running = false;
                    self.job_progress = 1.0;
                    self.log(text);
                }
                JobMsg::Failed(error) => {
                    self.running = false;
                    self.log(format!("Xuất video lỗi: {error}"));
                }
            }
        }
        if self.running {
            self.job_rx = Some(rx);
            self.ctx
                .request_repaint_after(std::time::Duration::from_millis(150));
        }
    }
}

impl eframe::App for GuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_job();

        // Live playback clock (stills): Space toggles, time advances in
        // real time so boil jitter and expression cycles play like video.
        // consume_key keeps a focused button from also firing on Space.
        let now = std::time::Instant::now();
        if !ctx.wants_keyboard_input()
            && ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Space))
        {
            self.playing = !self.playing;
        }
        if self.playing && !self.is_video {
            // Frame-stepped clock: advance 1/30 per presented frame so a
            // slow frame slows the animation instead of skipping it.
            self.preview_time += 1.0 / 30.0;
            if self.preview_time >= 7.0 {
                self.preview_time %= 7.0;
            }
        }
        self.last_tick = now;

        // Snapshot parameters to react to slider changes below.
        let before = (
            self.padding,
            self.feather,
            self.shape,
            self.score,
            self.nms,
            self.selection,
            self.smooth,
            self.show_boxes,
            self.rotation_offset,
            self.vertical_scale,
            self.horizontal_scale,
            self.preview_time,
            self.taper,
        );
        let before_effects = self.effects.clone();
        let before_enabled = self.effects_enabled;

        egui::SidePanel::left("controls")
            .default_width(340.0)
            .resizable(true)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Add Effect — Face Mosaic");
                    ui.label(&self.model_status);
                    ui.separator();

                    if ui
                        .button("Chọn ảnh/video…")
                        .on_hover_text("Mở hộp thoại chọn file")
                        .clicked()
                    {
                        let picked = rfd::FileDialog::new()
                            .add_filter(
                                "Media",
                                &["png", "jpg", "jpeg", "webp", "bmp", "mp4", "mov", "mkv", "webm", "avi"],
                            )
                            .pick_file();
                        if let Some(path) = picked {
                            self.load_path(path);
                        }
                    }
                    ui.horizontal(|ui| {
                        ui.label("Đường dẫn:");
                        ui.text_edit_singleline(&mut self.path_text);
                        if ui.button("Mở").clicked() {
                            let path = PathBuf::from(self.path_text.trim());
                            if path.is_file() {
                                self.load_path(path);
                            } else {
                                self.log(format!("Không tìm thấy file: {}", path.display()));
                            }
                        }
                    });
                    if let Some(path) = &self.input_path {
                        ui.label(format!("Đang mở: {}", path.display()));
                    }
                    ui.separator();

                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(self.tab == GuiTab::FaceRegion, "Vùng che mặt")
                            .clicked()
                        {
                            self.tab = GuiTab::FaceRegion;
                        }
                        if ui
                            .selectable_label(self.tab == GuiTab::Effects, "Effects")
                            .clicked()
                        {
                            self.tab = GuiTab::Effects;
                        }
                    });
                    ui.separator();

                    if self.tab == GuiTab::FaceRegion {
                    ui.heading("Vùng che mặt");
                    if ui
                        .button("Đặt về mặc định")
                        .on_hover_text(
                            "Padding 0.18, Feather 0.04, Shape oval, Xoay 0°, \
                             Ép dọc/Hẹp ngang 1.0, Thon cằm 0",
                        )
                        .clicked()
                    {
                        self.padding = 0.18;
                        self.feather = 0.04;
                        self.shape = Shape::Ellipse;
                        self.rotation_offset = 0.0;
                        self.vertical_scale = 1.0;
                        self.horizontal_scale = 1.0;
                        self.taper = 0.0;
                    }
                    ui.label("Bấm ◀/▶ hai bên slider (hoặc ←/→ trong ô số) để cộng/trừ từng bước nhỏ.");
                    stepped_slider(ui, &mut self.padding, 0.0..=1.5, 0.01, "Padding");
                    stepped_slider(ui, &mut self.feather, 0.0..=0.5, 0.01, "Feather");
                    let shape_text = match self.shape {
                        Shape::Ellipse => "oval",
                        Shape::Rectangle => "rect",
                    };
                    egui::ComboBox::from_label("Shape")
                        .selected_text(shape_text)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.shape, Shape::Ellipse, "oval");
                            ui.selectable_value(&mut self.shape, Shape::Rectangle, "rect");
                        });
                    stepped_slider(
                        ui,
                        &mut self.rotation_offset,
                        -45.0..=45.0,
                        1.0,
                        "Xoay mặt thêm (°)",
                    );
                    stepped_slider(
                        ui,
                        &mut self.vertical_scale,
                        0.5..=1.5,
                        0.01,
                        "Ép dọc mặt (x)",
                    );
                    stepped_slider(
                        ui,
                        &mut self.horizontal_scale,
                        0.5..=1.5,
                        0.01,
                        "Chiều rộng mặt (x)",
                    );
                    stepped_slider(ui, &mut self.taper, 0.0..=0.8, 0.01, "Thon cằm (taper)");
                    ui.checkbox(&mut self.show_boxes, "Vẽ box + landmarks (debug)");
                    ui.separator();
                    } // tab: Vùng che mặt

                    if self.tab == GuiTab::Effects {
                    ui.heading("Effects trên mặt");
                    ui.label(
                        egui::RichText::new(format!(
                            "Preset tự lưu: {}",
                            self.preset_path.display()
                        ))
                        .small()
                        .color(egui::Color32::GRAY),
                    );
                    ui.checkbox(&mut self.effects_enabled, "Bật effect");
                    if !self.effects_enabled {
                        ui.colored_label(
                            egui::Color32::YELLOW,
                            "Đang tắt mọi effect — xem ảnh gốc để so sánh (xuất file cũng không áp effect).",
                        );
                    }
                    if !self.is_video {
                        ui.horizontal(|ui| {
                            let label = if self.playing {
                                "⏸ Dừng (Space)"
                            } else {
                                "▶ Chạy (Space)"
                            };
                            if ui.button(label).clicked() {
                                self.playing = !self.playing;
                                self.last_tick = std::time::Instant::now();
                            }
                            ui.add(
                                egui::Slider::new(&mut self.preview_time, 0.0..=7.0)
                                    .text("Thời gian hiệu ứng (giây)"),
                            );
                        });
                    }
                    ui.label(
                        egui::RichText::new("Chọn effect — bấm vào ô để thêm vào stack")
                            .strong(),
                    );
                    let tiles = self.effect_tiles();
                    let mut tiles_iter = tiles.into_iter();
                    loop {
                        let row: Vec<EffectTile> = tiles_iter.by_ref().take(2).collect();
                        if row.is_empty() {
                            break;
                        }
                        ui.horizontal(|ui| {
                            for tile in row {
                                self.draw_effect_tile(ui, tile);
                            }
                        });
                    }
                    ui.separator();
                    ui.label(
                        egui::RichText::new(format!(
                            "Đang áp dụng ({}) — chỉnh thông số từng effect:",
                            self.effects.len()
                        ))
                        .strong(),
                    );
                    if self.effects.is_empty() {
                        ui.label("Chưa có effect nào — bấm vào ô effect ở trên để thêm.");
                    }
                    let mut remove_idx: Option<usize> = None;
                    for (idx, eff) in self.effects.iter_mut().enumerate() {
                        ui.horizontal(|ui| {
                            let label = format!("#{} {}", idx + 1, eff.kind.label());
                            ui.checkbox(&mut eff.enabled, label);
                            if ui.button("Xóa").clicked() {
                                remove_idx = Some(idx);
                            }
                        });
                        if eff.kind.uses_size() {
                            let (range, text) = match eff.kind {
                                EffectKind::Pixelate => (2..=256, "Block size (px)"),
                                _ => (1..=64, "Radius (px)"),
                            };
                            ui.add(egui::Slider::new(&mut eff.size, range).text(text));
                        }
                        ui.add(egui::Slider::new(&mut eff.opacity, 0.0..=1.0).text("Opacity"));
                        if let EffectKind::Custom(package) = &eff.kind {
                            let package = Arc::clone(package);
                            for param in &package.params {
                                let value = eff
                                    .values
                                    .entry(param.key.clone())
                                    .or_insert(param.default);
                                if param.ty == "color" {
                                    ui.horizontal(|ui| {
                                        ui.label(&param.label);
                                        let mut color = packed_to_color32(*value);
                                        if egui::color_picker::color_edit_button_srgba(
                                            ui,
                                            &mut color,
                                            egui::color_picker::Alpha::Opaque,
                                        )
                                        .changed()
                                        {
                                            *value = color32_to_packed(color);
                                        }
                                    });
                                } else {
                                    ui.add(
                                        egui::Slider::new(value, param.min..=param.max)
                                            .text(&param.label),
                                    );
                                }
                            }
                        }
                    }
                    if let Some(idx) = remove_idx {
                        self.effects.remove(idx);
                    }
                    ui.label("Các effect áp lần lượt theo thứ tự trên lên vùng mặt bám được.");
                    ui.separator();
                    } // tab: Effects

                    ui.heading("Phát hiện & bám mặt");
                    ui.add(egui::Slider::new(&mut self.score, 0.0..=0.95).text("Score tối thiểu"));
                    ui.add(egui::Slider::new(&mut self.nms, 0.0..=0.9).text("NMS"));
                    ui.add(egui::Slider::new(&mut self.smooth, 0.05..=1.0).text("Smooth (tracker EMA)"));
                    let selection_text = match self.selection {
                        FaceSelectionMode::All => "Tất cả các mặt",
                        FaceSelectionMode::LargestOnly => "Chỉ mặt lớn nhất",
                    };
                    egui::ComboBox::from_label("Chọn mặt")
                        .selected_text(selection_text)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.selection, FaceSelectionMode::All, "Tất cả các mặt");
                            ui.selectable_value(
                                &mut self.selection,
                                FaceSelectionMode::LargestOnly,
                                "Chỉ mặt lớn nhất",
                            );
                        });
                    ui.add(egui::Slider::new(&mut self.sample_fps, 0..=60).text("Sample FPS (video, 0 = mọi frame)"));
                    let can_detect = self.src.is_some() && self.detector.is_some();
                    if ui
                        .add_enabled(can_detect, egui::Button::new("Phát hiện lại mặt"))
                        .clicked()
                    {
                        self.detect_now();
                    }
                    if self.faces_stale {
                        ui.colored_label(
                            egui::Color32::RED,
                            "Score/NMS đã đổi — bấm “Phát hiện lại mặt”.",
                        );
                    }
                    ui.label(format!(
                        "Mặt đang bám: {} (detect được: {})",
                        self.samples.len(),
                        self.faces.len()
                    ));
                    ui.separator();

                    if self.is_video {
                        if let Some(info) = self.video_info {
                            ui.heading("Preview video");
                            ui.label(format!(
                                "{}x{} @ {:.2} fps, dài {:.1}s",
                                info.width, info.height, info.fps, info.duration_secs
                            ));
                            ui.add(
                                egui::Slider::new(&mut self.seek_secs, 0.0..=info.duration_secs.max(0.01))
                                    .text("Mốc preview (giây)"),
                            );
                            if ui.button(format!("Tải frame tại {:.1}s", self.seek_secs)).clicked() {
                                if self.load_video_still_inner() {
                                    self.detect_now();
                                }
                            }
                            ui.separator();
                        }
                    }

                    ui.heading("Xuất kết quả");
                    ui.horizontal(|ui| {
                        ui.label("Output:");
                        ui.text_edit_singleline(&mut self.output_text);
                    });
                    let can_image = !self.is_video && self.src.is_some() && !self.running;
                    if ui
                        .add_enabled(can_image, egui::Button::new("Xuất ảnh đã che mặt"))
                        .clicked()
                    {
                        self.export_image();
                    }
                    let can_video = self.is_video && self.input_path.is_some() && !self.running;
                    if ui
                        .add_enabled(can_video, egui::Button::new("Xuất video đã che mặt"))
                        .clicked()
                    {
                        self.start_video_export();
                    }
                    if self.running {
                        ui.add(egui::ProgressBar::new(self.job_progress).show_percentage());
                        ui.label("Đang xuất video ở luồng nền, chỉnh thông số khác vẫn được…");
                    }
                    ui.separator();

                    ui.label(egui::RichText::new(&self.status).strong());
                    egui::ScrollArea::vertical()
                        .max_height(150.0)
                        .id_salt("log")
                        .show(ui, |ui| {
                            for line in &self.log_lines {
                                ui.label(egui::RichText::new(line).monospace().small());
                            }
                        });
                });
            });

        // React to parameter edits made in the panel above.
        let geometry_changed = before.0 != self.padding
            || before.1 != self.feather
            || before.2 != self.shape
            || before.7 != self.show_boxes
            || before.8 != self.rotation_offset
            || before.9 != self.vertical_scale
            || before.10 != self.horizontal_scale
            || before.11 != self.preview_time
            || before.12 != self.taper;
        let detect_changed = before.3 != self.score || before.4 != self.nms;
        let track_changed = before.5 != self.selection || before.6 != self.smooth;
        let effects_changed = before_effects != self.effects;
        let enabled_changed = before_enabled != self.effects_enabled;
        if effects_changed || enabled_changed {
            // Auto-save the whole stack as the one GUI preset, so the
            // next launch restores exactly what is shown (see preset.rs).
            if let Err(error) =
                preset::save_preset_to(&self.preset_path, self.effects_enabled, &self.effects)
            {
                self.log(format!("Không lưu được preset effect: {error}"));
            }
        }
        if detect_changed {
            self.faces_stale = true;
        }
        if track_changed && self.src.is_some() {
            if before.5 != self.selection {
                self.recompute_samples();
            }
            self.refresh_preview();
        } else if (geometry_changed || effects_changed || enabled_changed) && self.src.is_some() {
            self.refresh_preview();
        }

        let mut repaint = false;
        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(path) = &self.input_path {
                ui.label(egui::RichText::new(path.display().to_string()).strong());
            }
            if self.texture.is_some() {
                ui.horizontal_wrapped(|ui| {
                    ui.small("Kéo hiệu ứng để di chuyển • Bấm nền để ẩn/hiện khung");
                    if let Some(idx) = self.selected_face {
                        if ui
                            .add_enabled(
                                self.offsets[idx] != Offset::default(),
                                egui::Button::new(format!("Đặt lại mặt {}", idx + 1)),
                            )
                            .clicked()
                        {
                            self.offsets[idx] = Offset::default();
                            repaint = true;
                        }
                    }
                    if ui
                        .add_enabled(
                            self.offsets.iter().any(|d| *d != Offset::default()),
                            egui::Button::new("Đặt lại vị trí"),
                        )
                        .clicked()
                    {
                        self.offsets.fill(Offset::default());
                        self.dragging = None;
                        repaint = true;
                    }
                });
            }
            if let Some(texture) = &self.texture {
                // Paint the texture into a rect fitted to the panel
                // ourselves: egui's Image sizing misbehaves when the
                // texture size changes between preview resolutions.
                let (width, height) = self.preview_size;
                let avail = ui.available_rect_before_wrap();
                let scale = (avail.width() / width as f32)
                    .min(avail.height() / height as f32)
                    .max(0.01);
                let fit = egui::vec2(width as f32 * scale, height as f32 * scale);
                let rect = egui::Rect::from_center_size(avail.center(), fit);
                let response = ui.interact(
                    rect,
                    ui.id().with("preview-image"),
                    egui::Sense::click_and_drag(),
                );
                let movable = self.effects_enabled
                    && self.effects.iter().any(|e| {
                        e.enabled
                            && e.opacity > 0.0
                            && match &e.kind {
                                EffectKind::Custom(pkg) => pkg.track.as_deref() == Some("face"),
                                _ => true,
                            }
                    });
                let geometry = self.geometry();
                let pick = |p: egui::Pos2| {
                    let q = (p - rect.min) / fit;
                    self.samples
                        .iter()
                        .zip(&self.offsets)
                        .rposition(|(&s, &d)| {
                            movable
                                && hit(
                                    d.apply(s),
                                    geometry,
                                    [width as f64, height as f64],
                                    [q.x as f64, q.y as f64],
                                )
                        })
                };
                let hovered = response.hover_pos().and_then(pick);
                if response.clicked() {
                    self.selected_face = hovered;
                    if hovered.is_none() {
                        self.show_boxes = !self.show_boxes;
                        repaint = true;
                    }
                }
                if response.drag_started_by(egui::PointerButton::Primary) {
                    self.dragging = ctx
                        .input(|i| i.pointer.press_origin())
                        .and_then(|p| pick(p).map(|idx| (idx, p, self.offsets[idx])));
                    if let Some((idx, _, _)) = self.dragging {
                        self.selected_face = Some(idx);
                    }
                }
                if let (Some((idx, origin, start)), Some(p)) =
                    (self.dragging, response.interact_pointer_pos())
                {
                    let delta = (p - origin) / fit;
                    let s = self.samples[idx];
                    self.offsets[idx] = Offset(
                        (start.0 + delta.x as f64).clamp(-s.cx, 1.0 - s.cx),
                        (start.1 + delta.y as f64).clamp(-s.cy, 1.0 - s.cy),
                    );
                    repaint = true;
                }
                if response.drag_stopped() || !ctx.input(|i| i.pointer.primary_down()) {
                    self.dragging = None;
                }
                response.on_hover_cursor(if self.dragging.is_some() {
                    egui::CursorIcon::Grabbing
                } else if hovered.is_some() {
                    egui::CursorIcon::Grab
                } else {
                    egui::CursorIcon::PointingHand
                });
                ui.painter().image(
                    texture.id(),
                    rect,
                    egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                    egui::Color32::WHITE,
                );
                // Reserve the fitted area in the layout flow.
                ui.allocate_exact_size(fit, egui::Sense::hover());
            } else {
                ui.centered_and_justified(|ui| {
                    ui.label("Chưa chọn file.\nBấm “Chọn ảnh/video…” ở panel bên trái.");
                });
            }
        });
        if repaint && !(self.playing && !self.is_video) {
            ctx.request_repaint();
            if self.src.is_some() {
                self.refresh_preview();
            }
        }

        if self.playing && !self.is_video && self.src.is_some() {
            self.refresh_preview();
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
    }
}

/// Concat colour params pack RGBA into a u32 (`0xRRGGBBAA`) read as f64.
fn packed_to_color32(packed: f64) -> egui::Color32 {
    let p = packed.round().clamp(0.0, u32::MAX as f64) as u32;
    egui::Color32::from_rgba_unmultiplied(
        ((p >> 24) & 0xff) as u8,
        ((p >> 16) & 0xff) as u8,
        ((p >> 8) & 0xff) as u8,
        (p & 0xff) as u8,
    )
}

fn color32_to_packed(color: egui::Color32) -> f64 {
    let [r, g, b, a] = color.to_srgba_unmultiplied();
    ((u32::from(r) << 24) | (u32::from(g) << 16) | (u32::from(b) << 8) | u32::from(a)) as f64
}

fn downscale_frame(frame: &Frame, max_side: u32) -> Frame {
    let (width, height) = (frame.width(), frame.height());
    if width.max(height) <= max_side {
        return frame.clone();
    }
    let scale = max_side as f32 / width.max(height) as f32;
    let (nw, nh) = (
        ((width as f32 * scale) as u32).max(1),
        ((height as f32 * scale) as u32).max(1),
    );
    match image::RgbaImage::from_raw(width, height, frame.pixels().to_vec()) {
        Some(buffer) => {
            let resized =
                image::imageops::resize(&buffer, nw, nh, image::imageops::FilterType::Triangle);
            Frame::new(nw, nh, resized.into_raw())
        }
        None => frame.clone(),
    }
}

fn load_image_frame(path: &Path) -> Result<Frame, String> {
    let image = image::open(path)
        .map_err(|error| format!("không mở được {}: {error}", path.display()))?
        .to_rgba8();
    Ok(Frame::new(image.width(), image.height(), image.into_raw()))
}

fn suggested_output(input: &Path, is_video: bool) -> String {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_owned());
    let ext = if is_video { "mp4" } else { "png" };
    input
        .with_file_name(format!("{stem}-mosaic.{ext}"))
        .display()
        .to_string()
}
