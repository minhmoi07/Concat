// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//! `add-effect-test`: standalone harness for Concat's Auto Face Mosaic
//! feature (YuNet detection + multi-face tracking + pixelate), extracted
//! so it can be iterated on without building the whole editor.
//!
//! It intentionally contains *only* that feature: no timeline, no editor
//! UI, no GPU shader effects engine. Findings here (tracker parameters,
//! detection thresholds) port straight back because the YuNet/tracker
//! code is copied from Concat's `concat-vision` crate. See README.md.

// Copied upstream helpers (e.g. FaceBox::map_through_crop_flip) are kept
// verbatim even when this harness does not call them.
#![allow(dead_code)]

mod custom;
mod face_mosaic;
mod frame;
mod gui;
mod mosaic;
mod position;
mod preset;
mod video;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use custom::{load_package, CustomRenderer};
use face_mosaic::tracker::TrackSample;
use face_mosaic::{
    find_model, is_installed, model_candidates, FaceDetector, FaceSelectionMode, TrackConfig,
    YUNET_MODEL,
};
use frame::Frame;
use mosaic::{
    apply_effects, draw_debug, EffectKind, FaceEffect, MosaicParams, RegionGeometry, Shape,
};
use video::{FrameReader, FrameWriter};

struct Config {
    input: PathBuf,
    output: PathBuf,
    mosaic: MosaicParams,
    effects: Vec<FaceEffect>,
    preview_time: f64,
    score_threshold: f32,
    nms_threshold: f32,
    selection: FaceSelectionMode,
    smooth_alpha: f32,
    sample_fps: u32,
    model: Option<PathBuf>,
    show_boxes: bool,
}

const USAGE: &str = "\
add-effect-test — test YuNet face detection/tracking + pixelate mosaic

Usage: add-effect-test <input> <output> [options]
       add-effect-test [--gui]          open the desktop window

Input/output are images (.png/.jpg/.webp/...) or videos (.mp4/.mov/...).
Video needs an `ffmpeg` binary (PATH, $FFMPEG, or ./tools/ffmpeg).

Options:
  --block-size <px>      pixelate tile size in pixels (default 16)
  --effect <kind>        effect stacked on tracked faces, repeatable, in
                         order (pixelate|blur|black|darken); default is a
                         single pixelate at --block-size
  --effect-size <px>     size for blur effects (radius, default 12)
  --effect-package <dir> custom WGSL effect package folder (effect.toml +
                         .wgsl), repeatable, in stack order with --effect
  --effect-opacity <0..1> opacity of --effect entries (default 1)
  --padding <0..1.5>     extra fraction around each face box (default 0.18)
  --feather <0..0.5>     mosaic edge softness (default 0.04)
  --shape <oval|rect>    face region shape (default oval; `ellipse` also accepted)
  --rotation-offset <deg> extra roll added to the landmark-derived
                         rotation, + = clockwise (default 0)
  --vertical-scale <f>   squash region height for pitched faces
                         (1 = natural, 0.8 = 20% shorter; default 1)
  --horizontal-scale <f> narrow region sideways for tighter fit
                         (1 = natural, 0.9 = 10% narrower; default 1)
  --taper <f>            narrow region toward the chin (0 = oval,
                         0.45 = egg/V-line approximation; default 0)
  --time <secs>          effect clock for still images (default 0;
                         scrub to preview time-based animation)
  --score <0..1>         detector confidence threshold (default 0.6)
  --nms <0..1>           NMS IoU threshold (default 0.3)
  --selection <all|largest>  track all faces or only the largest (default all)
  --smooth <0..1>        tracker EMA smoothing (default 0.45)
  --sample-fps <n>       video only: run detection every n-th second
                         (0 = every frame; Concat uses 10)
  --model <path>         YuNet .onnx file (default: ./models/, $YUNET_MODEL,
                         or Concat's app-data folder)
  --show-boxes           draw padded face boxes + landmarks on the output
  --help                 this text
";

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.iter().any(|arg| arg == "--help" || arg == "-h") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    // No arguments (or explicit `--gui`) opens the desktop window; with
    // arguments the binary behaves as the original CLI tool.
    if argv.is_empty() || argv.iter().any(|arg| arg == "--gui") {
        return match gui::run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: could not open GUI: {error}");
                ExitCode::FAILURE
            }
        };
    }
    match parse_args(&argv) {
        Ok(config) => match run(&config) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("error: {error}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

fn parse_args(argv: &[String]) -> Result<Config, String> {
    enum PendingEffect {
        Builtin(EffectKind),
        Package(PathBuf),
    }
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut pending_effects: Vec<PendingEffect> = Vec::new();
    let mut effect_size: u32 = 12;
    let mut effect_opacity: f32 = 1.0;
    let mut config = Config {
        input: PathBuf::new(),
        output: PathBuf::new(),
        mosaic: MosaicParams::default(),
        effects: Vec::new(),
        preview_time: 0.0,
        score_threshold: 0.6,
        nms_threshold: 0.3,
        selection: FaceSelectionMode::All,
        smooth_alpha: 0.45,
        sample_fps: 0,
        model: None,
        show_boxes: false,
    };
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        let (key, inline_value) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k.to_owned(), Some(v.to_owned())),
            _ => (arg.clone(), None),
        };
        let take_value = |i: &mut usize| -> Result<String, String> {
            if let Some(value) = &inline_value {
                return Ok(value.clone());
            }
            *i += 1;
            argv.get(*i)
                .cloned()
                .ok_or_else(|| format!("option {key} needs a value"))
        };
        match key.as_str() {
            "--show-boxes" => config.show_boxes = true,
            "--block-size" => {
                let value = take_value(&mut i)?;
                let parsed: u32 = value
                    .parse()
                    .map_err(|_| format!("--block-size needs a number, got {value:?}"))?;
                config.mosaic.block_size = parsed.clamp(2, 256);
            }
            "--padding" => {
                config.mosaic.padding =
                    parse_f64(&take_value(&mut i)?, "--padding")?.clamp(0.0, 1.5)
            }
            "--feather" => {
                config.mosaic.feather =
                    parse_f64(&take_value(&mut i)?, "--feather")?.clamp(0.0, 0.5)
            }
            "--shape" => config.mosaic.shape = Shape::parse(&take_value(&mut i)?)?,
            "--rotation-offset" => {
                config.mosaic.rotation_offset_deg =
                    parse_f64(&take_value(&mut i)?, "--rotation-offset")?
            }
            "--time" => config.preview_time = parse_f64(&take_value(&mut i)?, "--time")?.max(0.0),
            "--taper" => {
                config.mosaic.taper = parse_f64(&take_value(&mut i)?, "--taper")?.clamp(0.0, 2.0)
            }
            "--vertical-scale" => {
                config.mosaic.vertical_scale =
                    parse_f64(&take_value(&mut i)?, "--vertical-scale")?.clamp(0.05, 3.0)
            }
            "--horizontal-scale" => {
                config.mosaic.horizontal_scale =
                    parse_f64(&take_value(&mut i)?, "--horizontal-scale")?.clamp(0.05, 3.0)
            }
            "--effect" => pending_effects.push(PendingEffect::Builtin(EffectKind::parse(
                &take_value(&mut i)?,
            )?)),
            "--effect-package" => {
                pending_effects.push(PendingEffect::Package(PathBuf::from(take_value(&mut i)?)))
            }
            "--effect-size" => {
                let value = take_value(&mut i)?;
                effect_size = value
                    .parse()
                    .map_err(|_| format!("--effect-size needs a number, got {value:?}"))?;
            }
            "--effect-opacity" => {
                effect_opacity = parse_f64(&take_value(&mut i)?, "--effect-opacity")? as f32;
            }
            "--score" => {
                config.score_threshold = parse_f64(&take_value(&mut i)?, "--score")? as f32
            }
            "--nms" => config.nms_threshold = parse_f64(&take_value(&mut i)?, "--nms")? as f32,
            "--smooth" => config.smooth_alpha = parse_f64(&take_value(&mut i)?, "--smooth")? as f32,
            "--sample-fps" => {
                let value = take_value(&mut i)?;
                config.sample_fps = value
                    .parse()
                    .map_err(|_| format!("--sample-fps needs a number, got {value:?}"))?;
            }
            "--selection" => {
                config.selection = match take_value(&mut i)?.as_str() {
                    "all" => FaceSelectionMode::All,
                    "largest" => FaceSelectionMode::LargestOnly,
                    other => {
                        return Err(format!(
                            "unknown --selection {other:?} (expected `all` or `largest`)"
                        ))
                    }
                };
            }
            "--model" => config.model = Some(PathBuf::from(take_value(&mut i)?)),
            _ if key.starts_with("--") => return Err(format!("unknown option {key}")),
            _ => positional.push(PathBuf::from(arg)),
        }
        i += 1;
    }
    if positional.len() != 2 {
        return Err(format!(
            "expected <input> <output>, got {} argument(s)",
            positional.len()
        ));
    }
    config.input = positional.remove(0);
    config.output = positional.remove(0);
    config.effects = if pending_effects.is_empty() {
        vec![config.mosaic.as_single_effect()]
    } else {
        let mut effects = Vec::with_capacity(pending_effects.len());
        for pending in &pending_effects {
            match pending {
                PendingEffect::Builtin(kind) => effects.push(FaceEffect {
                    size: match kind {
                        EffectKind::Pixelate => config.mosaic.block_size,
                        EffectKind::Blur => effect_size,
                        EffectKind::BlackBox | EffectKind::Darken | EffectKind::Custom(_) => 0,
                    },
                    kind: kind.clone(),
                    opacity: effect_opacity.clamp(0.0, 1.0),
                    enabled: true,
                    values: Default::default(),
                }),
                PendingEffect::Package(dir) => {
                    let package = load_package(dir).map_err(|error| {
                        format!("custom effect package {}: {error}", dir.display())
                    })?;
                    effects.push(FaceEffect::custom(std::sync::Arc::new(package)));
                }
            }
        }
        effects
    };
    Ok(config)
}

fn parse_f64(value: &str, option: &str) -> Result<f64, String> {
    value
        .parse()
        .map_err(|_| format!("{option} needs a number, got {value:?}"))
}

fn run(config: &Config) -> Result<(), String> {
    if !config.input.is_file() {
        return Err(format!("input not found: {}", config.input.display()));
    }
    let model_path = resolve_model(config.model.as_deref())?;
    let detector = FaceDetector::load(&model_path).map_err(|error| {
        format!(
            "could not load YuNet model {}: {error}",
            model_path.display()
        )
    })?;
    let track = track_config(
        config.score_threshold,
        config.nms_threshold,
        config.smooth_alpha,
        config.selection,
    );

    if is_image_path(&config.input) {
        run_image(config, &detector, &track)
    } else if is_image_path(&config.output) {
        Err(format!(
            "output {} looks like an image but input {} is a video",
            config.output.display(),
            config.input.display()
        ))
    } else {
        run_video(config, &detector, &track)
    }
}

/// Builds a tracker config from the user-facing parameters (shared by the
/// CLI and the GUI so both paths behave identically).
fn track_config(score: f32, nms: f32, smooth: f32, selection: FaceSelectionMode) -> TrackConfig {
    TrackConfig {
        score_threshold: score.clamp(0.0, 1.0),
        nms_threshold: nms.clamp(0.0, 1.0),
        smooth_alpha: smooth.clamp(0.05, 1.0),
        selection,
        ..TrackConfig::default()
    }
}

/// Saves one processed frame as an image (JPEG outputs are encoded as RGB
/// because JPEG has no alpha channel). Shared by CLI and GUI.
fn save_frame_image(frame: &Frame, output: &Path) -> Result<(), String> {
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
        }
    }
    let out = image::RgbaImage::from_raw(frame.width(), frame.height(), frame.pixels().to_vec())
        .ok_or_else(|| "internal error rebuilding output image".to_owned())?;
    let is_jpeg = matches!(
        output.extension().and_then(|ext| ext.to_str()),
        Some(ext) if ext.eq_ignore_ascii_case("jpg") || ext.eq_ignore_ascii_case("jpeg")
    );
    let result = if is_jpeg {
        image::DynamicImage::ImageRgba8(out).to_rgb8().save(output)
    } else {
        out.save(output)
    };
    result.map_err(|error| format!("could not write {}: {error}", output.display()))
}

fn resolve_model(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if !path.is_file() {
            return Err(format!("--model file not found: {}", path.display()));
        }
        return Ok(path.to_path_buf());
    }
    match find_model() {
        Some(path) if is_installed(&path) => Ok(path),
        Some(path) => Err(format!(
            "model file {} has the wrong size (expected {} bytes); re-download it",
            path.display(),
            YUNET_MODEL.bytes
        )),
        None => {
            let tried: Vec<String> = model_candidates()
                .iter()
                .map(|path| format!("  {}", path.display()))
                .collect();
            Err(format!(
                "YuNet model not found. Looked in:\n{}\nDownload it once with:\n  curl -L -o models/{} {}\n(expected sha256 {})",
                tried.join("\n"),
                YUNET_MODEL.file,
                YUNET_MODEL.upstream,
                YUNET_MODEL.sha256,
            ))
        }
    }
}

fn is_image_path(path: &Path) -> bool {
    match path.extension().and_then(|ext| ext.to_str()) {
        Some(ext) => matches!(
            ext.to_ascii_lowercase().as_str(),
            "png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tif" | "tiff" | "ico"
        ),
        None => false,
    }
}

fn run_image(config: &Config, detector: &FaceDetector, track: &TrackConfig) -> Result<(), String> {
    let image = image::open(&config.input)
        .map_err(|error| format!("could not open {}: {error}", config.input.display()))?
        .to_rgba8();
    let (width, height) = (image.width(), image.height());
    let mut frame = Frame::new(width, height, image.into_raw());

    let faces = detector.detect(&frame, track.score_threshold, track.nms_threshold)?;
    println!("detected {} face(s):", faces.len());
    for face in &faces {
        println!(
            "  score={:.2} box=({:.3},{:.3}) {:.3}x{:.3}",
            face.score, face.x, face.y, face.width, face.height
        );
    }

    let mut tracker = face_mosaic::FaceTracker::new(*track);
    tracker.push(0.0, &faces);
    let samples = tracker.current_samples();
    let mut renderer: Option<CustomRenderer> = None;
    apply_effect_stack(
        &mut frame,
        &samples,
        &config.mosaic.geometry(),
        &config.effects,
        config.preview_time,
        &mut renderer,
    )?;
    if config.show_boxes {
        draw_debug(&mut frame, &samples, &config.mosaic.geometry());
    }

    save_frame_image(&frame, &config.output)?;
    println!("wrote {}", config.output.display());
    Ok(())
}

fn run_video(config: &Config, detector: &FaceDetector, track: &TrackConfig) -> Result<(), String> {
    let ffmpeg = video::find_ffmpeg().ok_or_else(|| {
        "video input needs ffmpeg, but none was found ($FFMPEG, ./tools/ffmpeg, or $PATH).\n\
         Install it with `sudo apt install ffmpeg`, or drop a static build into ./tools/ffmpeg (see README.md)."
            .to_owned()
    })?;
    let info = video::probe(&ffmpeg, &config.input)?;
    println!(
        "video {}x{} @ {:.3} fps (ffmpeg: {})",
        info.width,
        info.height,
        info.fps,
        ffmpeg.display()
    );

    let started = Instant::now();
    let mut renderer: Option<CustomRenderer> = None;
    let (frames, track_count) = process_video(
        detector,
        track,
        &config.effects,
        &config.mosaic.geometry(),
        None,
        config.show_boxes,
        config.sample_fps,
        &ffmpeg,
        info,
        &config.input,
        &config.output,
        &mut renderer,
        &mut |_fraction, index, faces| {
            if index % 240 == 0 && index > 0 {
                eprintln!(
                    "  ...{index} frames, {faces} tracked face(s), {:.1}s elapsed",
                    started.elapsed().as_secs_f64()
                );
            }
        },
    )?;
    println!(
        "done: {frames} frames, {track_count} face track(s) total, {:.1}s, wrote {}",
        started.elapsed().as_secs_f64(),
        config.output.display()
    );
    Ok(())
}

/// Applies the whole effect stack (builtins on the CPU, custom WGSL
/// packages on the GPU) to one frame, in list order. `time_secs` is the
/// clip time handed to shaders as `frame.clip_time`. The GPU renderer
/// is created lazily on first custom effect.
fn apply_effect_stack(
    frame: &mut Frame,
    samples: &[TrackSample],
    geometry: &RegionGeometry,
    effects: &[FaceEffect],
    time_secs: f64,
    renderer: &mut Option<CustomRenderer>,
) -> Result<(), String> {
    for effect in effects.iter().filter(|effect| effect.enabled) {
        match &effect.kind {
            EffectKind::Custom(package) => {
                if renderer.is_none() {
                    *renderer = Some(
                        CustomRenderer::new()
                            .map_err(|error| format!("custom effect {}: {error}", package.id))?,
                    );
                }
                let active = renderer.as_mut().expect("renderer just created");
                active.apply(
                    frame,
                    package,
                    &effect.values,
                    samples,
                    geometry,
                    time_secs,
                    effect.opacity,
                )?;
            }
            _ => apply_effects(frame, samples, geometry, std::slice::from_ref(effect)),
        }
    }
    Ok(())
}

/// The shared video pipeline (CLI and GUI): decode → detect/track →
/// mosaic → encode. `progress` receives `(fraction 0..=1, frames_done,
/// tracked_faces)` after every frame; fraction is 0 when the container
/// duration is unknown. Returns `(frames_processed, tracks_found)`.
#[allow(clippy::too_many_arguments)]
fn process_video(
    detector: &FaceDetector,
    track: &TrackConfig,
    effects: &[FaceEffect],
    geometry: &RegionGeometry,
    placement: Option<(f64, Vec<(TrackSample, position::Offset)>)>,
    show_boxes: bool,
    sample_fps: u32,
    ffmpeg: &Path,
    info: video::VideoInfo,
    input: &Path,
    output: &Path,
    renderer: &mut Option<CustomRenderer>,
    progress: &mut dyn FnMut(f64, u64, usize),
) -> Result<(u64, usize), String> {
    let step: u64 = if sample_fps > 0 {
        ((info.fps / f64::from(sample_fps)).round() as u64).max(1)
    } else {
        1
    };
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
        }
    }

    // Match the still preview to stable IDs at its displayed time.
    // Replay the cached detections so IDs cannot change while exporting.
    let mut offsets = std::collections::HashMap::new();
    let mut cached = std::collections::VecDeque::new();
    if let Some((seconds, moved)) = placement {
        let mut preview = FrameReader::open(ffmpeg, input, info)?;
        let mut probe = face_mosaic::FaceTracker::new(*track);
        let end = (seconds * info.fps).round() as u64;
        for i in 0..=end {
            let Some(frame) = preview.next_frame()? else {
                break;
            };
            if i % step == 0 {
                let faces = detector.detect(&frame, track.score_threshold, track.nms_threshold)?;
                probe.push(i as f64 / info.fps.max(0.001), &faces);
                cached.push_back(faces);
            }
        }
        for (face, delta) in moved {
            let distance = |s: TrackSample| (face.cx - s.cx).hypot(face.cy - s.cy);
            let candidate = probe
                .identified_samples()
                .filter(|(id, _)| !offsets.contains_key(id))
                .min_by(|(_, a), (_, b)| distance(*a).total_cmp(&distance(*b)));
            match candidate {
                Some((id, s)) if distance(s) <= face.width.max(face.height).max(0.05) => {
                    offsets.insert(id, delta);
                }
                _ => {
                    return Err(
                        "Không khớp được mặt đã kéo. Hãy tải lại khung hình hoặc đặt lại vị trí."
                            .into(),
                    )
                }
            }
        }
    }
    let mut reader = FrameReader::open(ffmpeg, input, info)?;
    let mut writer = FrameWriter::open(ffmpeg, info, output)?;
    let mut tracker = face_mosaic::FaceTracker::new(*track);
    let total_frames = info.duration_secs * info.fps;
    let mut index: u64 = 0;
    while let Some(mut frame) = reader.next_frame()? {
        let at_secs = index as f64 / info.fps.max(0.001);
        if index % step == 0 {
            let faces = match cached.pop_front() {
                Some(found) => found,
                None => detector.detect(&frame, track.score_threshold, track.nms_threshold)?,
            };
            tracker.push(at_secs, &faces);
        }
        let samples: Vec<_> = tracker
            .identified_samples()
            .map(|(id, s)| offsets.get(&id).copied().unwrap_or_default().apply(s))
            .collect();
        apply_effect_stack(&mut frame, &samples, geometry, effects, at_secs, renderer)
            .map_err(|error| format!("frame {index}: {error}"))?;
        if show_boxes {
            draw_debug(&mut frame, &samples, geometry);
        }
        writer.write_frame(&frame)?;
        index += 1;
        let fraction = if total_frames > 0.0 {
            (index as f64 / total_frames).clamp(0.0, 1.0)
        } else {
            0.0
        };
        progress(fraction, index, samples.len());
    }
    if index == 0 {
        return Err(format!(
            "no frames decoded from {} — is it a valid video file?",
            input.display()
        ));
    }
    let tracks = tracker.finish();
    writer.finish()?;
    Ok((index, tracks.len()))
}
