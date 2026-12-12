// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! YuNet (`face_detection_yunet_2023mar.onnx`) preprocessing, decoding, NMS,
//! and ONNX Runtime inference wrapper.
//!
//! Copied verbatim from Concat's `concat-vision` (AGPL-3.0-or-later) for this
//! standalone test app; only the `FaceDetector` ONNX plumbing differs (there
//! is no Concat `runtime` module here - see the impl below).
//!
//! The model expects a fixed `[1, 3, 640, 640]` BGR `f32` tensor in `0..=255`
//! named `"input"`, and produces 12 output tensors:
//!
//! - `cls_8`, `cls_16`, `cls_32`: classification scores (`[1, N, 1]`)
//! - `obj_8`, `obj_16`, `obj_32`: objectness scores (`[1, N, 1]`)
//! - `bbox_8`, `bbox_16`, `bbox_32`: box offsets `(dx, dy, dw, dh)` (`[1, N, 4]`)
//! - `kps_8`, `kps_16`, `kps_32`: 5 facial landmarks (`[1, N, 10]`)
//!
//! Input frames of arbitrary aspect ratio are scaled and top-left padded
//! (letterboxed) into `640 × 640` (divisible by 32), then decoded boxes and
//! landmarks are mapped back into `[0..1]` coordinates of the original frame.

use std::path::Path;
use std::sync::Mutex;

use ort::session::Session;
use ort::value::Tensor;

use crate::frame::{Frame, BYTES_PER_PIXEL};

use super::FaceBox;

/// Fixed YuNet input width (divisible by 32).
pub const INPUT_WIDTH: u32 = 640;
/// Fixed YuNet input height (divisible by 32).
pub const INPUT_HEIGHT: u32 = 640;
/// Graph input tensor name in `face_detection_yunet_2023mar.onnx`.
pub const INPUT_NAME: &str = "input";
/// Feature-pyramid strides emitted by YuNet.
pub const STRIDES: [u32; 3] = [8, 16, 32];
/// All 12 output tensor names of `face_detection_yunet_2023mar.onnx`, grouped
/// as `[cls_*, obj_*, bbox_*, kps_*]`.
pub const OUTPUT_NAMES: [&str; 12] = [
    "cls_8", "cls_16", "cls_32", "obj_8", "obj_16", "obj_32", "bbox_8", "bbox_16", "bbox_32",
    "kps_8", "kps_16", "kps_32",
];

/// Geometry of the aspect-preserving top-left letterbox into `640 × 640`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Letterbox {
    /// Source frame width in pixels.
    pub src_w: u32,
    /// Source frame height in pixels.
    pub src_h: u32,
    /// Width of the scaled source inside the `640 × 640` canvas.
    pub scaled_w: u32,
    /// Height of the scaled source inside the `640 × 640` canvas.
    pub scaled_h: u32,
    /// Scale factor `scaled / src`.
    pub scale: f32,
}

impl Letterbox {
    /// Computes the aspect-preserving letterbox for a `src_w × src_h` frame
    /// into `INPUT_WIDTH × INPUT_HEIGHT`.
    pub fn for_size(src_w: u32, src_h: u32) -> Letterbox {
        let sw = src_w.max(1);
        let sh = src_h.max(1);
        let scale = (INPUT_WIDTH as f32 / sw as f32).min(INPUT_HEIGHT as f32 / sh as f32);
        let scaled_w = ((sw as f32 * scale).round() as u32).clamp(1, INPUT_WIDTH);
        let scaled_h = ((sh as f32 * scale).round() as u32).clamp(1, INPUT_HEIGHT);
        Letterbox {
            src_w: sw,
            src_h: sh,
            scaled_w,
            scaled_h,
            scale,
        }
    }
}

/// Optimal even decode size for a source of `src_w × src_h` so the decoder
/// does fast SIMD downscaling close to YuNet's `640` long edge before
/// letterboxing.
pub fn decode_size(src_w: u32, src_h: u32) -> (u32, u32) {
    let lb = Letterbox::for_size(src_w, src_h);
    let even = |v: u32| (v & !1).max(2);
    (even(lb.scaled_w), even(lb.scaled_h))
}

/// Converts an RGBA8 [`Frame`] into YuNet's `[1, 3, 640, 640]` NCHW BGR `f32`
/// tensor (`0.0..=255.0`), preserving aspect ratio with zero padding on the
/// right and bottom edges.
pub fn preprocess_rgba(frame: &Frame) -> (Vec<f32>, Letterbox) {
    let src_w = frame.width().max(1);
    let src_h = frame.height().max(1);
    let lb = Letterbox::for_size(src_w, src_h);
    let plane = (INPUT_WIDTH * INPUT_HEIGHT) as usize;
    let mut tensor = vec![0.0f32; 3 * plane];
    let pixels = frame.pixels();

    let (b_plane, rest) = tensor.split_at_mut(plane);
    let (g_plane, r_plane) = rest.split_at_mut(plane);

    let sx_step = src_w as f32 / lb.scaled_w as f32;
    let sy_step = src_h as f32 / lb.scaled_h as f32;

    for dy in 0..lb.scaled_h {
        let fy = ((dy as f32 + 0.5) * sy_step - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = fy.floor() as u32;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;
        let wy0 = 1.0 - wy;
        let dst_row = (dy * INPUT_WIDTH) as usize;
        let row0 = (y0 * src_w) as usize * BYTES_PER_PIXEL;
        let row1 = (y1 * src_w) as usize * BYTES_PER_PIXEL;

        for dx in 0..lb.scaled_w {
            let fx = ((dx as f32 + 0.5) * sx_step - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = fx.floor() as u32;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;
            let wx0 = 1.0 - wx;

            let i00 = row0 + x0 as usize * BYTES_PER_PIXEL;
            let i10 = row0 + x1 as usize * BYTES_PER_PIXEL;
            let i01 = row1 + x0 as usize * BYTES_PER_PIXEL;
            let i11 = row1 + x1 as usize * BYTES_PER_PIXEL;

            let w00 = wx0 * wy0;
            let w10 = wx * wy0;
            let w01 = wx0 * wy;
            let w11 = wx * wy;

            let r = f32::from(pixels[i00]) * w00
                + f32::from(pixels[i10]) * w10
                + f32::from(pixels[i01]) * w01
                + f32::from(pixels[i11]) * w11;
            let g = f32::from(pixels[i00 + 1]) * w00
                + f32::from(pixels[i10 + 1]) * w10
                + f32::from(pixels[i01 + 1]) * w01
                + f32::from(pixels[i11 + 1]) * w11;
            let b = f32::from(pixels[i00 + 2]) * w00
                + f32::from(pixels[i10 + 2]) * w10
                + f32::from(pixels[i01 + 2]) * w01
                + f32::from(pixels[i11 + 2]) * w11;

            let idx = dst_row + dx as usize;
            // YuNet expects BGR in 0..=255.
            b_plane[idx] = b;
            g_plane[idx] = g;
            r_plane[idx] = r;
        }
    }

    (tensor, lb)
}

/// Decodes YuNet's 12 output tensors (`cls`, `obj`, `bbox`, `kps` for strides
/// 8, 16, 32), filters by `sqrt(cls * obj) >= score_threshold`, maps boxes and
/// 5 landmarks back to `[0..1]` original-image coordinates, and runs NMS.
pub fn decode_outputs(
    outputs: &[&[f32]; 12],
    letterbox: Letterbox,
    score_threshold: f32,
    nms_threshold: f32,
) -> Vec<FaceBox> {
    let inv_w = 1.0 / letterbox.scaled_w.max(1) as f32;
    let inv_h = 1.0 / letterbox.scaled_h.max(1) as f32;
    let mut candidates = Vec::new();

    for (level, &stride) in STRIDES.iter().enumerate() {
        let cols = (INPUT_WIDTH / stride) as usize;
        let rows = (INPUT_HEIGHT / stride) as usize;
        let cells = cols * rows;
        let stride_f = stride as f32;

        let cls = outputs[level];
        let obj = outputs[3 + level];
        let bbox = outputs[6 + level];
        let kps = outputs[9 + level];

        if cls.len() < cells
            || obj.len() < cells
            || bbox.len() < cells * 4
            || kps.len() < cells * 10
        {
            continue;
        }

        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let cls_score = cls[idx].clamp(0.0, 1.0);
                let obj_score = obj[idx].clamp(0.0, 1.0);
                let score = (cls_score * obj_score).sqrt();
                if score < score_threshold {
                    continue;
                }

                let b_off = idx * 4;
                let cx = (c as f32 + bbox[b_off]) * stride_f;
                let cy = (r as f32 + bbox[b_off + 1]) * stride_f;
                let w = bbox[b_off + 2].clamp(-10.0, 10.0).exp() * stride_f;
                let h = bbox[b_off + 3].clamp(-10.0, 10.0).exp() * stride_f;

                let x1 = ((cx - w * 0.5) * inv_w).clamp(0.0, 1.0);
                let y1 = ((cy - h * 0.5) * inv_h).clamp(0.0, 1.0);
                let x2 = ((cx + w * 0.5) * inv_w).clamp(0.0, 1.0);
                let y2 = ((cy + h * 0.5) * inv_h).clamp(0.0, 1.0);
                let bw = x2 - x1;
                let bh = y2 - y1;
                if bw <= 1e-4 || bh <= 1e-4 {
                    continue;
                }

                let k_off = idx * 10;
                let mut landmarks = [[0.0f32; 2]; 5];
                for (i, lm) in landmarks.iter_mut().enumerate() {
                    let lx = ((c as f32 + kps[k_off + i * 2]) * stride_f * inv_w).clamp(0.0, 1.0);
                    let ly =
                        ((r as f32 + kps[k_off + i * 2 + 1]) * stride_f * inv_h).clamp(0.0, 1.0);
                    *lm = [lx, ly];
                }

                candidates.push(FaceBox {
                    x: x1,
                    y: y1,
                    width: bw,
                    height: bh,
                    score,
                    landmarks,
                });
            }
        }
    }

    nms(candidates, nms_threshold)
}

/// Greedy Non-Maximum Suppression sorted by descending confidence score.
pub fn nms(mut boxes: Vec<FaceBox>, iou_threshold: f32) -> Vec<FaceBox> {
    boxes.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<FaceBox> = Vec::with_capacity(boxes.len());
    for candidate in boxes {
        if kept
            .iter()
            .all(|chosen| chosen.iou(&candidate) <= iou_threshold)
        {
            kept.push(candidate);
        }
    }
    kept
}

/// Loaded YuNet ONNX Runtime detector (`Send + Sync`).
///
/// Standalone-app adaptation: Concat goes through its own `runtime::Model`
/// wrapper (accelerator selection per platform); here the `ort` session is
/// built directly, CPU provider only, mirroring Concat's `runtime::build`.
pub struct FaceDetector {
    model: Mutex<Session>,
}

impl FaceDetector {
    /// Loads `face_detection_yunet_2023mar.onnx` from disk with its fixed
    /// `640 × 640` input shape.
    pub fn load(path: &Path) -> Result<FaceDetector, String> {
        let bytes = std::fs::read(path)
            .map_err(|error| format!("could not read {}: {error}", path.display()))?;
        let threads = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .clamp(1, 8);
        let session = Session::builder()
            .map_err(|error| format!("onnx runtime: {error}"))?
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|error| format!("onnx runtime: {error}"))?
            .with_intra_threads(threads)
            .map_err(|error| format!("onnx runtime: {error}"))?
            .with_inter_threads(1)
            .map_err(|error| format!("onnx runtime: {error}"))?
            .commit_from_memory(&bytes)
            .map_err(|error| format!("yunet model: {error}"))?;
        Ok(FaceDetector {
            model: Mutex::new(session),
        })
    }

    /// Detects all faces in `frame` above `score_threshold`, applying NMS at
    /// `nms_threshold`.
    pub fn detect(
        &self,
        frame: &Frame,
        score_threshold: f32,
        nms_threshold: f32,
    ) -> Result<Vec<FaceBox>, String> {
        if frame.width() == 0 || frame.height() == 0 {
            return Err("face_mosaic: empty frame".to_owned());
        }
        let (tensor, letterbox) = preprocess_rgba(frame);
        let value: ort::session::SessionInputValue<'_> = Tensor::from_array((
            vec![1, 3, INPUT_HEIGHT as usize, INPUT_WIDTH as usize],
            tensor,
        ))
        .map_err(|error| format!("yunet input: {error}"))?
        .into();
        let fed: Vec<(
            std::borrow::Cow<'static, str>,
            ort::session::SessionInputValue<'_>,
        )> = vec![(INPUT_NAME.to_owned().into(), value)];
        // Hold the session lock until the outputs are copied out: in
        // ort 2.0-rc the answered outputs borrow the session.
        let owned: Vec<Vec<f32>> = {
            let mut session = self
                .model
                .lock()
                .map_err(|_| "face_mosaic: detector mutex poisoned".to_owned())?;
            let answered = session
                .run(fed)
                .map_err(|error| format!("yunet: {error}"))?;
            let mut owned = Vec::with_capacity(12);
            for name in OUTPUT_NAMES {
                let output = answered
                    .get(name)
                    .ok_or_else(|| format!("yunet: the model has no output {name:?}"))?;
                let (_shape, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|error| format!("yunet output {name}: {error}"))?;
                owned.push(data.to_vec());
            }
            owned
        };
        let slices: [&[f32]; 12] = std::array::from_fn(|i| owned[i].as_slice());
        Ok(decode_outputs(
            &slices,
            letterbox,
            score_threshold,
            nms_threshold,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_preserves_aspect_ratio_and_bgr_channel_order() {
        let mut frame = Frame::black(320, 180);
        for y in 0..180 {
            for x in 0..320 {
                frame.set_pixel(x, y, [10, 80, 200, 255]);
            }
        }
        let (tensor, lb) = preprocess_rgba(&frame);
        assert_eq!(lb.scaled_w, 640);
        assert_eq!(lb.scaled_h, 360);
        let plane = (INPUT_WIDTH * INPUT_HEIGHT) as usize;
        // Inside valid region: B=200, G=80, R=10.
        let inside = 100 * INPUT_WIDTH as usize + 100;
        assert!((tensor[inside] - 200.0).abs() < 1.0);
        assert!((tensor[plane + inside] - 80.0).abs() < 1.0);
        assert!((tensor[2 * plane + inside] - 10.0).abs() < 1.0);
        // Inside bottom zero-padding region: all channels 0.
        let padded = 500 * INPUT_WIDTH as usize + 100;
        assert_eq!(tensor[padded], 0.0);
        assert_eq!(tensor[plane + padded], 0.0);
        assert_eq!(tensor[2 * plane + padded], 0.0);
    }

    #[test]
    fn decode_outputs_uses_sqrt_cls_obj_and_extracts_five_landmarks() {
        let lb = Letterbox::for_size(1280, 720); // scaled 640x360
        let c8 = (INPUT_WIDTH / 8 * INPUT_HEIGHT / 8) as usize;
        let c16 = (INPUT_WIDTH / 16 * INPUT_HEIGHT / 16) as usize;
        let c32 = (INPUT_WIDTH / 32 * INPUT_HEIGHT / 32) as usize;

        let cls8 = vec![0.0f32; c8];
        let mut cls16 = vec![0.0f32; c16];
        let cls32 = vec![0.0f32; c32];
        let obj8 = vec![0.0f32; c8];
        let mut obj16 = vec![0.0f32; c16];
        let obj32 = vec![0.0f32; c32];
        let bbox8 = vec![0.0f32; c8 * 4];
        let mut bbox16 = vec![0.0f32; c16 * 4];
        let bbox32 = vec![0.0f32; c32 * 4];
        let kps8 = vec![0.0f32; c8 * 10];
        let mut kps16 = vec![0.0f32; c16 * 10];
        let kps32 = vec![0.0f32; c32 * 10];

        // Plant a face at stride 16, cell (col=20, row=11) -> (320px, 176px) in 640x360.
        let cols16 = (INPUT_WIDTH / 16) as usize;
        let idx = 11 * cols16 + 20;
        cls16[idx] = 0.81;
        obj16[idx] = 0.64; // sqrt(0.81 * 0.64) = 0.72
        bbox16[idx * 4] = 0.0;
        bbox16[idx * 4 + 1] = 0.25; // cy = 11.25 * 16 = 180px -> 0.5 of 360
        bbox16[idx * 4 + 2] = (8.0f32).ln(); // w = 8 * 16 = 128px -> 0.2 of 640
        bbox16[idx * 4 + 3] = (9.0f32).ln(); // h = 9 * 16 = 144px -> 0.4 of 360
                                             // Plant 5 landmarks around the cell centre.
        let offsets = [
            (-1.0, -1.0),
            (1.0, -1.0),
            (0.0, 0.25),
            (-0.8, 1.5),
            (0.8, 1.5),
        ];
        for (i, (kx, ky)) in offsets.into_iter().enumerate() {
            kps16[idx * 10 + i * 2] = kx;
            kps16[idx * 10 + i * 2 + 1] = ky;
        }

        // Plant an overlapping lower-confidence duplicate next door to test NMS.
        let dup = 11 * cols16 + 21;
        cls16[dup] = 0.60;
        obj16[dup] = 0.60;
        bbox16[dup * 4] = -0.8;
        bbox16[dup * 4 + 1] = 0.25;
        bbox16[dup * 4 + 2] = (8.0f32).ln();
        bbox16[dup * 4 + 3] = (9.0f32).ln();

        let outputs: [&[f32]; 12] = [
            &cls8, &cls16, &cls32, &obj8, &obj16, &obj32, &bbox8, &bbox16, &bbox32, &kps8, &kps16,
            &kps32,
        ];
        let faces = decode_outputs(&outputs, lb, 0.5, 0.3);
        assert_eq!(faces.len(), 1, "NMS should suppress overlapping duplicate");
        let f = faces[0];
        assert!((f.score - 0.72).abs() < 1e-4, "score={}", f.score);
        let (cx, cy) = f.center();
        assert!((cx - 0.5).abs() < 1e-4, "cx={cx}");
        assert!((cy - 0.5).abs() < 1e-4, "cy={cy}");
        assert!((f.width - 0.2).abs() < 1e-4, "w={}", f.width);
        assert!((f.height - 0.4).abs() < 1e-4, "h={}", f.height);
        // Nose landmark (index 2) at (20*16/640, 11.25*16/360) = (0.5, 0.5).
        assert!((f.landmarks[2][0] - 0.5).abs() < 1e-4);
        assert!((f.landmarks[2][1] - 0.5).abs() < 1e-4);
    }
}
