// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Pinned specification for the on-demand YuNet face detection model.
//!
//! Kept in this isolated module rather than upstream's `models/manifest.toml`
//! and `concat-vision/src/models.rs` so upstream model additions never cause
//! merge conflicts or break `scripts/models.py --check`.

use std::path::{Path, PathBuf};

/// Metadata describing the downloadable face detection ONNX file.
#[derive(Clone, Copy, Debug)]
pub struct FaceModelSpec {
    /// Local filename inside `<app_data>/cutout-models/`.
    pub file: &'static str,
    /// Commit-pinned upstream download URL.
    pub upstream: &'static str,
    /// Expected size in bytes.
    pub bytes: u64,
    /// Verified lowercase hex SHA-256 digest.
    pub sha256: &'static str,
    /// Licence of the model weights.
    pub licence: &'static str,
}

/// OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`), MIT licensed,
/// static `[1, 3, 640, 640]` input, ~232 KB.
pub const YUNET_MODEL: FaceModelSpec = FaceModelSpec {
    file: "face-detection-yunet-2023mar.onnx",
    upstream: "https://github.com/opencv/opencv_zoo/raw/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    bytes: 232_589,
    sha256: "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    licence: "MIT",
};

/// Path where the downloaded YuNet model lives under app `data`.
pub fn model_file(data: &Path) -> PathBuf {
    crate::models::models_dir(data).join(YUNET_MODEL.file)
}

/// Whether the YuNet model is already on disk with the expected file size.
pub fn installed(data: &Path) -> bool {
    std::fs::metadata(model_file(data))
        .is_ok_and(|meta| meta.is_file() && meta.len() == YUNET_MODEL.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yunet_spec_is_pinned_and_complete() {
        const { assert!(YUNET_MODEL.bytes > 0) };
        assert_eq!(YUNET_MODEL.sha256.len(), 64);
        assert!(YUNET_MODEL.upstream.starts_with("https://"));
        assert!(!installed(Path::new("/nonexistent/concat-test-dir")));
    }
}
