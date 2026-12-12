// SPDX-License-Identifier: AGPL-3.0-or-later
//! Positions are offsets in source-image fractions, independent of preview zoom.
use crate::face_mosaic::tracker::{face_roll_deg, TrackSample};
use crate::mosaic::{RegionGeometry, Shape};

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Offset(pub f64, pub f64);

impl Offset {
    pub fn apply(self, mut sample: TrackSample) -> TrackSample {
        sample.cx += self.0;
        sample.cy += self.1;
        sample
    }
}

pub fn hit(sample: TrackSample, geometry: RegionGeometry, size: [f64; 2], point: [f64; 2]) -> bool {
    let [w, h] = size;
    let dx = (point[0] - sample.cx) * w;
    let dy = (point[1] - sample.cy) * h;
    let (sin, cos) = (face_roll_deg(&sample.landmarks, w, h) + geometry.rotation_offset_deg)
        .to_radians()
        .sin_cos();
    let pad = 0.5 * (1.0 + geometry.padding);
    let y = (-dx * sin + dy * cos) / (sample.height * h * pad * geometry.vertical_scale).max(1e-6);
    let x = (dx * cos + dy * sin) * crate::mosaic::jaw_factor(y, geometry.taper)
        / (sample.width * w * pad * geometry.horizontal_scale).max(1e-6);
    match geometry.shape {
        Shape::Ellipse => x * x + y * y <= 1.0,
        Shape::Rectangle => x.abs().max(y.abs()) <= 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn drag_tracks_the_moved_ellipse_and_reset_preserves_landmarks() {
        let face = TrackSample {
            cx: 0.3,
            cy: 0.4,
            width: 0.2,
            height: 0.3,
            landmarks: [[0.0; 2]; 5],
            score: 1.0,
            cut: false,
            time_secs: 0.0,
        };
        let moved = Offset(0.4, 0.1).apply(face);
        let geometry = RegionGeometry::default();
        assert!(hit(moved, geometry, [1600., 900.], [0.7, 0.5]));
        assert!(!hit(moved, geometry, [1600., 900.], [0.3, 0.4]));
        assert_eq!(Offset::default().apply(face), face);
        assert_eq!(moved.landmarks, face.landmarks);
    }
}
