// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Background face detection and tracking service for Auto Face Mosaic.
//!
//! Fetches YuNet (`face_detection_yunet_2023mar.onnx`) on first use with strict
//! SHA-256 verification, decodes a still image (1 frame) or video clip stretch
//! (default 10 fps) through `concat-media`, runs `concat-vision::face_mosaic`,
//! and returns tracked face trajectories ready for `Studio` to commit as
//! keyframed `MaskMode::None` masks linked to `concat.pixelate`.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use concat_core::Halt;
use concat_core::time::{FrameRate, Rational};
use concat_media::{DecodeOptions, Decoder, FrameSource};
use concat_vision::face_mosaic::{
    FaceDetector, FaceTrack, FaceTracker, TrackConfig, YUNET_MODEL, installed, model_file, yunet,
};

use crate::jobs::SingleFlight;

/// Default analysis cadence for video clips: 10 samples per second (0.1s step).
pub const DEFAULT_SAMPLE_FPS: u32 = 10;

/// What one face-mosaic analysis job covers.
#[derive(Clone, Debug)]
pub struct FaceMosaicRequest {
    /// Source media path on disk.
    pub media_path: String,
    /// Known source pixel dimensions `(width, height)`, or `(0, 0)` if unknown.
    pub media_size: (u32, u32),
    /// True for a still image (`ClipKind::Image`): decoded once (`limited_to(1)`).
    pub still: bool,
    /// Clip source in-point in seconds.
    pub source_start: f64,
    /// Span of source seconds covered by the clip (`duration * speed`).
    pub source_duration: f64,
    /// Sampling frame rate for video clips (default [`DEFAULT_SAMPLE_FPS`]).
    pub sample_fps: u32,
    /// Use the native frame rate when sampling every frame.
    pub native_rate: Option<(u32, u32)>,
    /// Clip crop `[left, top, right, bottom]` fractions removed before masking.
    pub crop: [f64; 4],
    /// Clip horizontal mirror flag.
    pub flip_h: bool,
    /// Clip vertical mirror flag.
    pub flip_v: bool,
    /// Detector and tracker configuration.
    pub config: TrackConfig,
}

/// Progress reported by [`FaceMosaicService::analyse`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Progress {
    /// Downloading the YuNet ONNX model on first use.
    Fetching {
        /// Bytes downloaded so far.
        received: u64,
        /// Expected total bytes.
        total: u64,
    },
    /// Analysing frames: `0..=1`.
    Analysing(f32),
}

/// Result returned when an analysis job finishes.
#[derive(Clone, Debug)]
pub struct FaceMosaicResult {
    /// Detected and tracked faces in post-crop, post-flip picture coordinates.
    pub tracks: Vec<FaceTrack>,
    /// Post-crop picture pixel dimensions used for aspect conversion.
    pub picture_size: (u32, u32),
    /// Sampling interval in seconds (`1.0 / sample_fps`).
    pub sample_step_secs: f64,
}

/// Long-lived host service caching the loaded YuNet detector and guarding
/// analysis runs with a [`SingleFlight`].
pub struct FaceMosaicService {
    gate: Arc<SingleFlight>,
    data: PathBuf,
    detector: Mutex<Option<Arc<FaceDetector>>>,
}

impl FaceMosaicService {
    /// Creates a service storing downloaded weights under `data`.
    pub fn new(data: &Path) -> FaceMosaicService {
        FaceMosaicService {
            gate: Arc::new(SingleFlight::new()),
            data: data.to_path_buf(),
            detector: Mutex::new(None),
        }
    }

    /// Whether a face-mosaic analysis job is currently running.
    pub fn is_busy(&self) -> bool {
        self.gate.is_busy()
    }

    /// Requests cancellation of the running analysis job.
    pub fn cancel(&self) {
        self.gate.cancel();
    }

    /// Whether the YuNet model is already downloaded on disk.
    pub fn installed(&self) -> bool {
        installed(&self.data)
    }

    fn detector(
        &self,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<Arc<FaceDetector>, Halt> {
        if let Some(loaded) = self
            .detector
            .lock()
            .map_err(|_| "face mosaic detector slot poisoned")?
            .as_ref()
        {
            return Ok(Arc::clone(loaded));
        }
        let file = model_file(&self.data);
        if !installed(&self.data) {
            fetch_yunet(&file, cancel, progress)?;
        }
        let loaded = Arc::new(FaceDetector::load(&file)?);
        *self
            .detector
            .lock()
            .map_err(|_| "face mosaic detector slot poisoned")? = Some(Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Runs face detection and tracking for `request`. Blocks for the whole run;
    /// invoke on a background worker thread.
    pub fn analyse(
        &self,
        request: &FaceMosaicRequest,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<FaceMosaicResult, Halt> {
        let job = self.gate.begin("face mosaic analysis")?;
        let cancel = job.cancel_handle();
        let detector = self.detector(&cancel, progress)?;

        let crop_w = (1.0 - request.crop[0] - request.crop[2]).clamp(0.1, 1.0);
        let crop_h = (1.0 - request.crop[1] - request.crop[3]).clamp(0.1, 1.0);
        let decode_dims = (request.media_size.0 > 0 && request.media_size.1 > 0)
            .then(|| yunet::decode_size(request.media_size.0, request.media_size.1));

        let mut tracker = FaceTracker::new(request.config);
        let mut src_size = request.media_size;

        if request.still {
            progress(Progress::Analysing(0.0));
            let mut options = DecodeOptions::default().limited_to(1);
            if let Some((w, h)) = decode_dims {
                options = options.scaled_to(w, h);
            }
            let mut decoder = Decoder::open(&request.media_path, &options)
                .map_err(|error| format!("{}: {error}", request.media_path))?;
            let frame = decoder
                .next_frame()
                .map_err(|error| error.to_string())?
                .ok_or_else(|| format!("{}: no picture to analyse", request.media_path))?;
            if src_size.0 == 0 || src_size.1 == 0 {
                src_size = (frame.width(), frame.height());
            }
            if job.cancelled() {
                return Err(Halt::Cancelled);
            }
            let raw = detector.detect(
                &frame,
                request.config.score_threshold,
                request.config.nms_threshold,
            )?;
            let mapped: Vec<_> = raw
                .iter()
                .filter_map(|face| {
                    face.map_through_crop_flip(request.crop, request.flip_h, request.flip_v)
                })
                .collect();
            tracker.push(0.0, &mapped);
            progress(Progress::Analysing(1.0));
            let picture_size = (
                ((f64::from(src_size.0) * crop_w).round() as u32).max(1),
                ((f64::from(src_size.1) * crop_h).round() as u32).max(1),
            );
            return Ok(FaceMosaicResult {
                tracks: tracker.finish(),
                picture_size,
                sample_step_secs: 1.0 / f64::from(DEFAULT_SAMPLE_FPS),
            });
        }

        let (num, den) = if request.sample_fps == 0 {
            request
                .native_rate
                .filter(|(n, d)| *n > 0 && *d > 0)
                .ok_or("Missing video frame rate. Choose a scan rate above zero.")?
        } else {
            (request.sample_fps.min(60), 1)
        };
        let fps = f64::from(num) / f64::from(den);
        let step = 1.0 / fps;
        let start_secs = request.source_start.max(0.0);
        let duration_secs = request.source_duration.max(step);
        let total_frames = ((duration_secs * fps).ceil() as u64).max(1);

        let mut options = DecodeOptions::default()
            .starting_at(Rational::approximate(start_secs).unwrap_or(Rational::ZERO))
            .at_rate(FrameRate::new(Rational::new(
                i64::from(num),
                i64::from(den),
            )))
            .limited_to(total_frames);
        if let Some((w, h)) = decode_dims {
            options = options.scaled_to(w, h);
        }

        let mut decoder = Decoder::open(&request.media_path, &options)
            .map_err(|error| format!("{}: {error}", request.media_path))?;

        progress(Progress::Analysing(0.0));
        let mut index = 0u64;
        while index < total_frames {
            if job.cancelled() {
                return Err(Halt::Cancelled);
            }
            let Some(frame) = decoder.next_frame().map_err(|error| error.to_string())? else {
                break;
            };
            if src_size.0 == 0 || src_size.1 == 0 {
                src_size = (frame.width(), frame.height());
            }
            let at = decoder
                .position()
                .map(|position| position.as_f64())
                .unwrap_or(start_secs + step * index as f64);
            let raw = detector.detect(
                &frame,
                request.config.score_threshold,
                request.config.nms_threshold,
            )?;
            let mapped: Vec<_> = raw
                .iter()
                .filter_map(|face| {
                    face.map_through_crop_flip(request.crop, request.flip_h, request.flip_v)
                })
                .collect();
            tracker.push(at, &mapped);
            index += 1;
            progress(Progress::Analysing(
                (index as f32 / total_frames as f32).clamp(0.0, 1.0),
            ));
        }

        progress(Progress::Analysing(1.0));
        let picture_size = (
            ((f64::from(src_size.0.max(1)) * crop_w).round() as u32).max(1),
            ((f64::from(src_size.1.max(1)) * crop_h).round() as u32).max(1),
        );
        Ok(FaceMosaicResult {
            tracks: tracker.finish(),
            picture_size,
            sample_step_secs: step,
        })
    }
}

fn fetch_yunet(
    file: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(Progress),
) -> Result<(), Halt> {
    concat_vision::runtime::ready()?;
    if let Some(parent) = file.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let partial = file.with_extension("part");
    progress(Progress::Fetching {
        received: 0,
        total: YUNET_MODEL.bytes,
    });
    crate::models::download(
        YUNET_MODEL.upstream,
        &partial,
        YUNET_MODEL.bytes,
        cancel,
        &mut |received, total| progress(Progress::Fetching { received, total }),
    )?;
    crate::models::verify(&partial, YUNET_MODEL.sha256).inspect_err(|_| {
        let _ = std::fs::remove_file(&partial);
    })?;
    std::fs::rename(&partial, file)
        .map_err(|error| format!("could not finish {}: {error}", file.display()))?;
    Ok(())
}
