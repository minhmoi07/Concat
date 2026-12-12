// SPDX-License-Identifier: AGPL-3.0-or-later
//! Track-wide adjustments. Each mask remembers its own previous factors,
//! so switching clips, undoing or reopening never applies a factor twice.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Region {
    pub padding: f64,
    pub feather: f64,
    pub width: f64,
    pub height: f64,
    pub angle: f64,
    pub taper: f64,
    pub rect: bool,
}

impl Default for Region {
    fn default() -> Self {
        Self {
            padding: 0.18,
            feather: 0.04,
            width: 1.,
            height: 1.,
            angle: 0.,
            taper: 0.,
            rect: false,
        }
    }
}
impl Region {
    pub fn from_mask(m: &Mask) -> Self {
        let field = |key, default| m.residual.face_value(key, default);
        Self {
            padding: field("facePadding", 0.18).clamp(0., 1.5),
            feather: m.feather.value,
            width: field("faceWidth", 1.).clamp(0.5, 1.5),
            height: field("faceHeight", 1.).clamp(0.5, 1.5),
            angle: field("faceAngle", 0.).clamp(-45., 45.),
            taper: field("faceTaper", 0.).clamp(0., 0.8),
            rect: matches!(
                m.source,
                MaskSource::Shape {
                    shape: MaskShape::Rectangle,
                    ..
                }
            ),
        }
    }

    pub fn shape(self) -> MaskShape {
        if self.rect {
            MaskShape::Rectangle
        } else {
            MaskShape::Circle
        }
    }

    pub fn adjust(&mut self, key: &str, v: f64) {
        match key {
            "width" => self.width = v.clamp(0.5, 1.5),
            "height" => self.height = v.clamp(0.5, 1.5),
            "angle" => self.angle = v.clamp(-45., 45.),
            "taper" => self.taper = v.clamp(0., 0.8),
            "padding" => self.padding = v.clamp(0., 1.5),
            "feather" => self.feather = v.clamp(0., 0.5),
            "shape" => self.rect = v > 0.5,
            "reset" => *self = Self::default(),
            _ => {}
        }
    }
    pub fn apply(self, m: &mut Mask) {
        let old = Self::from_mask(m);
        let ratio = (1. + self.padding) / (1. + old.padding);
        if let MaskSource::Shape {
            shape,
            width,
            height,
            roundness,
        } = &mut m.source
        {
            if *shape != self.shape() {
                *shape = self.shape();
                *roundness = Animated::fixed(if self.rect { 0.18 } else { 0. });
            }
            scale_animated(width, ratio * self.width / old.width);
            scale_animated(height, ratio * self.height / old.height);
        }
        shift(&mut m.rotation, self.angle - old.angle);
        if self.feather != old.feather {
            m.feather = Animated::fixed(self.feather);
        }
        for (key, v) in [
            ("facePadding", self.padding),
            ("faceWidth", self.width),
            ("faceHeight", self.height),
            ("faceAngle", self.angle),
            ("faceTaper", self.taper),
        ] {
            m.residual.set_face_value(key, v);
        }
    }
}

fn shift(channel: &mut Animated<f64>, by: f64) {
    channel.value += by;
    for k in &mut channel.keys {
        k.value += by;
    }
}

fn scale_animated(channel: &mut Animated<f64>, factor: f64) {
    channel.value *= factor;
    for k in &mut channel.keys {
        k.value *= factor;
    }
}

pub(in crate::studio) fn move_face(m: &mut Mask, dx: f64, dy: f64) {
    if dx == 0. && dy == 0. {
        return;
    }
    shift(&mut m.x, dx);
    shift(&mut m.y, dy);
    for (name, delta) in [("faceDx", dx), ("faceDy", dy)] {
        m.residual
            .set_face_value(name, m.residual.face_value(name, 0.) + delta);
    }
}

pub(super) fn reset_position(m: &mut Mask) {
    move_face(
        m,
        -m.residual.face_value("faceDx", 0.),
        -m.residual.face_value("faceDy", 0.),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resetting_keeps_the_detected_angle_and_centre() {
        let mut mask = Mask::circle("mk1".parse().unwrap());
        mask.rotation.value = 17.;
        mask.x.value = 0.23;
        let mut r = Region::default();
        r.angle = 12.;
        r.width = 0.75;
        r.apply(&mut mask);
        r.apply(&mut mask);
        assert_eq!(mask.rotation.value, 29.);
        move_face(&mut mask, 0.12, 0.08);
        reset_position(&mut mask);
        assert!((mask.x.value - 0.23).abs() < 1e-9);
        Region::default().apply(&mut mask);
        assert_eq!(mask.rotation.value, 17.);
    }
}
