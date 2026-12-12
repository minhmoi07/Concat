// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! Pinned specification for the on-demand YuNet face detection model,
//! adapted from Concat's `concat-vision` (AGPL-3.0-or-later): the metadata
//! is identical, but the file lookup searches this app's own `models/`
//! folder (and, as a convenience, Concat's app-data folder) instead of
//! Concat's `cutout-models` directory.

use std::path::{Path, PathBuf};

/// Metadata describing the downloadable face detection ONNX file.
#[derive(Clone, Copy, Debug)]
pub struct FaceModelSpec {
    /// Local filename.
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

/// Candidate locations for the model file, in search order:
/// `$YUNET_MODEL`, `./models/`, next to the executable (both `models/` and
/// `../models/`), then Concat's app-data folder if it happens to be there.
pub fn model_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_path) = std::env::var("YUNET_MODEL") {
        if !env_path.is_empty() {
            candidates.push(PathBuf::from(env_path));
        }
    }
    candidates.push(PathBuf::from("models").join(YUNET_MODEL.file));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("models").join(YUNET_MODEL.file));
            candidates.push(dir.join("..").join("models").join(YUNET_MODEL.file));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".local/share/app.concat.editor/cutout-models")
                .join(YUNET_MODEL.file),
        );
    }
    candidates
}

/// The first candidate that exists on disk, if any.
pub fn find_model() -> Option<PathBuf> {
    model_candidates().into_iter().find(|path| path.is_file())
}

/// Whether `path` is the YuNet model (correct file size).
pub fn is_installed(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() == YUNET_MODEL.bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yunet_spec_is_pinned_and_complete() {
        const { assert!(YUNET_MODEL.bytes > 0) };
        assert_eq!(YUNET_MODEL.sha256.len(), 64);
        assert!(YUNET_MODEL.upstream.starts_with("https://"));
        assert!(!is_installed(Path::new("/nonexistent/test-dir/model.onnx")));
    }
}
