// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Automatic face detection and multi-face tracking for Auto Face Mosaic.
//!
//! Isolated in its own submodule so fork updates stay clean when rebasing
//! against upstream Concat. Provides:
//!
//! - [`model`]: Pinned YuNet ONNX model specification (`face_detection_yunet_2023mar.onnx`),
//!   kept outside upstream's `models/manifest.toml`.
//! - [`yunet`]: Fixed 640×640 letterbox preprocessing, 12-tensor output decoding
//!   (`cls`/`obj`/`bbox`/`kps` at strides 8, 16, 32 with `sqrt(cls * obj)` score
//!   and 5 facial landmarks), NMS, and the ONNX Runtime [`FaceDetector`] behind
//!   the `infer` feature.
//! - [`tracker`]: Multi-face tracker with micro-jitter deadzone, EMA smoothing,
//!   transient occlusion bridging, scene-cut discontinuity handling, and
//!   conversion into keyframed `concat_doc::model::Mask` items.

pub mod model;
pub mod tracker;
pub mod yunet;

pub use model::{FaceModelSpec, YUNET_MODEL, installed, model_file};
pub use tracker::{
    ClipMaskGeometry, FACE_MASK_PREFIX, FaceSelectionMode, FaceTrack, FaceTracker, TrackConfig,
    TrackSample, build_face_masks, face_roll_deg,
};
#[cfg(feature = "infer")]
pub use yunet::FaceDetector;

/// One detected face in normalized `[0..1]` image coordinates.
///
/// Coordinates are relative to the uncropped source image before transform:
/// `(0, 0)` is top-left and `(1, 1)` is bottom-right. Carries all five facial
/// landmarks from YuNet's `kps` outputs so future face effects (eyewear,
/// spotlight, beauty filters) can reuse the same detector output directly.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct FaceBox {
    /// Left edge as a fraction of image width, `0..=1`.
    pub x: f32,
    /// Top edge as a fraction of image height, `0..=1`.
    pub y: f32,
    /// Box width as a fraction of image width, `0..=1`.
    pub width: f32,
    /// Box height as a fraction of image height, `0..=1`.
    pub height: f32,
    /// Combined detection confidence `sqrt(cls * obj)`, `0..=1`.
    pub score: f32,
    /// Five facial landmarks in normalized `[0..1]` image coordinates:
    /// `[right_eye, left_eye, nose_tip, right_mouth_corner, left_mouth_corner]`.
    pub landmarks: [[f32; 2]; 5],
}

impl FaceBox {
    /// Centre `(cx, cy)` of the bounding box in `[0..1]` coordinates.
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    /// Normalized area `width * height`.
    pub fn area(&self) -> f32 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    /// Intersection-over-Union with `other`, in `0..=1`.
    pub fn iou(&self, other: &FaceBox) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.width).min(other.x + other.width);
        let y2 = (self.y + self.height).min(other.y + other.height);
        let inter_w = (x2 - x1).max(0.0);
        let inter_h = (y2 - y1).max(0.0);
        let inter = inter_w * inter_h;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = self.area() + other.area() - inter;
        if union <= 1e-9 { 0.0 } else { inter / union }
    }

    /// Maps this box and its landmarks from raw source `[0..1]` coordinates
    /// into post-crop, post-flip picture `[0..1]` coordinates (the space
    /// Concat's `Mask` evaluates in).
    ///
    /// `crop` is `[left, top, right, bottom]` fractions removed from each edge.
    /// Returns `None` if the face lies completely outside the cropped region.
    pub fn map_through_crop_flip(
        &self,
        crop: [f64; 4],
        flip_h: bool,
        flip_v: bool,
    ) -> Option<FaceBox> {
        let left = crop[0].clamp(0.0, 1.0) as f32;
        let top = crop[1].clamp(0.0, 1.0) as f32;
        let right = crop[2].clamp(0.0, 1.0) as f32;
        let bottom = crop[3].clamp(0.0, 1.0) as f32;
        let span_x = (1.0 - left - right).max(0.1);
        let span_y = (1.0 - top - bottom).max(0.1);

        let mut x1 = (self.x - left) / span_x;
        let mut y1 = (self.y - top) / span_y;
        let mut x2 = (self.x + self.width - left) / span_x;
        let mut y2 = (self.y + self.height - top) / span_y;

        x1 = x1.clamp(0.0, 1.0);
        y1 = y1.clamp(0.0, 1.0);
        x2 = x2.clamp(0.0, 1.0);
        y2 = y2.clamp(0.0, 1.0);
        if x2 - x1 <= 1e-4 || y2 - y1 <= 1e-4 {
            return None;
        }

        if flip_h {
            let nx1 = 1.0 - x2;
            let nx2 = 1.0 - x1;
            x1 = nx1;
            x2 = nx2;
        }
        if flip_v {
            let ny1 = 1.0 - y2;
            let ny2 = 1.0 - y1;
            y1 = ny1;
            y2 = ny2;
        }

        let mut landmarks = [[0.0f32; 2]; 5];
        for (dst, &[lx, ly]) in landmarks.iter_mut().zip(&self.landmarks) {
            let mut mx = ((lx - left) / span_x).clamp(0.0, 1.0);
            let mut my = ((ly - top) / span_y).clamp(0.0, 1.0);
            if flip_h {
                mx = 1.0 - mx;
            }
            if flip_v {
                my = 1.0 - my;
            }
            *dst = [mx, my];
        }

        if flip_h ^ flip_v {
            // An improper reflection swaps anatomical left/right in viewer
            // space; keeping viewer-left at index 0/3 preserves roll angle
            // sign across all flip combinations.
            landmarks.swap(0, 1);
            landmarks.swap(3, 4);
        }

        Some(FaceBox {
            x: x1,
            y: y1,
            width: x2 - x1,
            height: y2 - y1,
            score: self.score,
            landmarks,
        })
    }
}
