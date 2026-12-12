// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! CPU effects over tracked faces.
//!
//! This is the standalone stand-in for Concat's face-tracked effects
//! (`track = "face"` packages bound to per-face masks, `concat.pixelate`
//! by default, rendered on the GPU there). An ordered stack of
//! [`FaceEffect`]s is applied to every tracked face region (the
//! [`RegionGeometry`]: padding, shape, feather, rolled by the face roll
//! angle), mirroring `studio::FaceMosaicState`:
//!
//! - `padding`: fraction added around the face box (`0.18` default);
//!   width/height scale by `1.0 + padding`, as in `build_face_masks`.
//! - `feather`: mask edge softness (`0.04` default), the normalized band
//!   between the shape edge and full opacity.
//! - `shape`: ellipse (Concat's `MaskShape::Circle`, the default) or
//!   rectangle.
//!
//! Effect kinds (each rendered into a full-frame buffer, then blended
//! inside the face regions at the effect's opacity):
//! - `Pixelate`: block-average tiles (Concat's `concat.pixelate`),
//!   tile size in source pixels.
//! - `Blur`: separable box blur, `size` = radius in pixels.
//! - `BlackBox`: solid black.
//! - `Darken`: frame scaled to 25% brightness.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::custom::CustomPackage;
use crate::face_mosaic::tracker::{face_roll_deg, TrackSample};
use crate::frame::{Frame, BYTES_PER_PIXEL};

/// Region shape around a face (Concat `MaskShape::Circle` / `Rectangle`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    Ellipse,
    Rectangle,
}

impl Shape {
    pub fn parse(text: &str) -> Result<Shape, String> {
        match text.to_ascii_lowercase().as_str() {
            "ellipse" | "circle" | "oval" => Ok(Shape::Ellipse),
            "rect" | "rectangle" | "box" | "square" => Ok(Shape::Rectangle),
            other => Err(format!(
                "unknown --shape {other:?} (expected `ellipse` or `rect`)"
            )),
        }
    }
}

/// Geometry shared by all face effects (the Concat mask's padding/shape/
/// feather, independent of which effect is bound to it).
#[derive(Clone, Copy, Debug)]
pub struct RegionGeometry {
    /// Extra fraction around each face box (`0.18` = 18%).
    pub padding: f64,
    /// Edge softness `0..=0.5` (fraction of the shape half-size).
    pub feather: f64,
    /// Region shape.
    pub shape: Shape,
    /// Manual extra roll in degrees added to the landmark-derived roll
    /// (positive = effect rotates clockwise in the picture). The
    /// automatic roll is Concat's eye-line angle; pitched/turned faces
    /// often need a few degrees of manual correction by eye.
    pub rotation_offset_deg: f64,
    /// Vertical squash of the region (`1.0` = natural box height).
    /// A face pitched toward the camera projects shorter vertically;
    /// values below 1 approximate that foreshortening in 2D.
    pub vertical_scale: f64,
    /// Horizontal squash of the region (`1.0` = natural box width).
    /// Values below 1 narrow the oval sideways for a tighter fit.
    pub horizontal_scale: f64,
    /// Egg taper (`0.0` = plain ellipse): narrows the region toward the
    /// bottom so it follows a V-line jaw instead of a round face oval.
    /// YuNet has no jaw contour, so this is a parametric approximation
    /// the user dials in by eye; the effect's own drawing still decides
    /// its final silhouette inside the mask.
    pub taper: f64,
}

impl Default for RegionGeometry {
    fn default() -> Self {
        RegionGeometry {
            padding: 0.18,
            feather: 0.04,
            shape: Shape::Ellipse,
            rotation_offset_deg: 0.0,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            taper: 0.0,
        }
    }
}

/// One effect in the stack applied to tracked faces.
#[derive(Clone, PartialEq, Debug)]
pub enum EffectKind {
    Pixelate,
    Blur,
    BlackBox,
    Darken,
    /// A custom WGSL package loaded from a folder (see `custom.rs`);
    /// rendered on the GPU by the stack orchestrator in `main`.
    Custom(Arc<CustomPackage>),
}

impl EffectKind {
    pub fn label(&self) -> String {
        match self {
            EffectKind::Pixelate => "Pixelate (mosaic)".to_owned(),
            EffectKind::Blur => "Blur (làm mờ)".to_owned(),
            EffectKind::BlackBox => "Black box (hộp đen)".to_owned(),
            EffectKind::Darken => "Darken (làm tối)".to_owned(),
            EffectKind::Custom(package) => format!("{} (custom)", package.name),
        }
    }

    /// Short CLI name.
    pub fn cli_name(&self) -> String {
        match self {
            EffectKind::Pixelate => "pixelate".to_owned(),
            EffectKind::Blur => "blur".to_owned(),
            EffectKind::BlackBox => "black".to_owned(),
            EffectKind::Darken => "darken".to_owned(),
            EffectKind::Custom(package) => package.id.clone(),
        }
    }

    pub fn parse(text: &str) -> Result<EffectKind, String> {
        match text.to_ascii_lowercase().as_str() {
            "pixelate" | "mosaic" => Ok(EffectKind::Pixelate),
            "blur" => Ok(EffectKind::Blur),
            "black" | "blackbox" | "black-box" => Ok(EffectKind::BlackBox),
            "darken" | "dim" => Ok(EffectKind::Darken),
            other => Err(format!(
                "unknown effect {other:?} (expected pixelate, blur, black or darken)"
            )),
        }
    }

    /// Default `size` for a fresh effect of this kind.
    pub fn default_size(&self) -> u32 {
        match self {
            EffectKind::Pixelate => 16,
            EffectKind::Blur => 12,
            EffectKind::BlackBox | EffectKind::Darken | EffectKind::Custom(_) => 0,
        }
    }

    /// Whether this kind uses the `size` parameter (tile size / radius).
    pub fn uses_size(&self) -> bool {
        matches!(self, EffectKind::Pixelate | EffectKind::Blur)
    }
}

/// One stacked effect instance: kind + parameters + on/off.
#[derive(Clone, PartialEq, Debug)]
pub struct FaceEffect {
    pub kind: EffectKind,
    /// Pixelate tile size (px) or blur radius (px); ignored by other kinds.
    pub size: u32,
    /// Blend strength inside the face region, `0..=1`. For custom
    /// packages this scales the host intensity.
    pub opacity: f32,
    pub enabled: bool,
    /// Parameter values for custom packages (empty for builtins).
    pub values: BTreeMap<String, f64>,
}

impl FaceEffect {
    pub fn new(kind: EffectKind) -> FaceEffect {
        FaceEffect {
            size: kind.default_size(),
            kind,
            opacity: 1.0,
            enabled: true,
            values: BTreeMap::new(),
        }
    }

    /// A fresh instance of a loaded custom package at its defaults.
    pub fn custom(package: Arc<CustomPackage>) -> FaceEffect {
        let values = package.default_values();
        FaceEffect {
            kind: EffectKind::Custom(package),
            size: 0,
            opacity: 1.0,
            enabled: true,
            values,
        }
    }
}

/// Legacy single-effect parameter set (the CLI's original `--block-size`
/// etc.), kept as a convenience wrapper over one pixelate effect.
#[derive(Clone, Copy, Debug)]
pub struct MosaicParams {
    /// Pixelate tile size in source pixels.
    pub block_size: u32,
    /// Extra fraction around each face box (`0..=0.6` typical).
    pub padding: f64,
    /// Edge softness `0..=0.5` (fraction of the shape half-size).
    pub feather: f64,
    /// Region shape.
    pub shape: Shape,
    /// Manual extra roll in degrees (see `RegionGeometry`).
    pub rotation_offset_deg: f64,
    /// Vertical squash factor (see `RegionGeometry`).
    pub vertical_scale: f64,
    /// Horizontal squash factor (see `RegionGeometry`).
    pub horizontal_scale: f64,
    /// Egg taper (see `RegionGeometry`).
    pub taper: f64,
}

impl Default for MosaicParams {
    fn default() -> Self {
        MosaicParams {
            block_size: 16,
            padding: 0.18,
            feather: 0.04,
            shape: Shape::Ellipse,
            rotation_offset_deg: 0.0,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            taper: 0.0,
        }
    }
}

impl MosaicParams {
    pub fn geometry(&self) -> RegionGeometry {
        RegionGeometry {
            padding: self.padding,
            feather: self.feather,
            shape: self.shape,
            rotation_offset_deg: self.rotation_offset_deg,
            vertical_scale: self.vertical_scale,
            horizontal_scale: self.horizontal_scale,
            taper: self.taper,
        }
    }

    pub fn as_single_effect(&self) -> FaceEffect {
        FaceEffect {
            kind: EffectKind::Pixelate,
            size: self.block_size,
            opacity: 1.0,
            enabled: true,
            values: BTreeMap::new(),
        }
    }
}

/// Applies the single legacy pixelate effect (CLI default behaviour).
pub fn apply_mosaic(frame: &mut Frame, samples: &[TrackSample], params: &MosaicParams) {
    apply_effects(
        frame,
        samples,
        &params.geometry(),
        &[params.as_single_effect()],
    );
}

/// Applies every enabled effect in `effects`, in order, to each tracked
/// face region. Each effect renders from the current frame, so stacking
/// behaves like Concat's effect list on a clip.
pub fn apply_effects(
    frame: &mut Frame,
    samples: &[TrackSample],
    geometry: &RegionGeometry,
    effects: &[FaceEffect],
) {
    if samples.is_empty() || frame.width() == 0 || frame.height() == 0 {
        return;
    }
    let (width, height) = (frame.width(), frame.height());
    for effect in effects
        .iter()
        .filter(|effect| effect.enabled && !matches!(effect.kind, EffectKind::Custom(_)))
    {
        let source = frame.pixels().to_vec();
        let rendered = render_effect_buffer(&source, width, height, effect);
        let out = frame.pixels_mut();
        for sample in samples {
            composite_face(
                &source,
                &rendered,
                out,
                width,
                height,
                sample,
                geometry,
                effect.opacity,
            );
        }
    }
}

/// Renders one effect over the whole frame (region masking happens in
/// [`composite_face`], like Concat's shader + per-effect mask).
fn render_effect_buffer(src: &[u8], width: u32, height: u32, effect: &FaceEffect) -> Vec<u8> {
    match effect.kind {
        EffectKind::Pixelate => pixelate_all(src, width, height, effect.size.max(1)),
        EffectKind::Blur => box_blur(src, width, height, effect.size),
        EffectKind::BlackBox => {
            let mut dst = src.to_vec();
            for pixel in dst.chunks_exact_mut(BYTES_PER_PIXEL) {
                pixel[0] = 0;
                pixel[1] = 0;
                pixel[2] = 0;
            }
            dst
        }
        EffectKind::Darken => {
            let mut dst = src.to_vec();
            for pixel in dst.chunks_exact_mut(BYTES_PER_PIXEL) {
                pixel[0] = (f32::from(pixel[0]) * 0.25) as u8;
                pixel[1] = (f32::from(pixel[1]) * 0.25) as u8;
                pixel[2] = (f32::from(pixel[2]) * 0.25) as u8;
            }
            dst
        }
        // Custom packages run on the GPU in the stack orchestrator
        // (`main::apply_effect_stack`), never through this CPU path.
        EffectKind::Custom(_) => src.to_vec(),
    }
}

/// A copy of the buffer with every `block × block` tile replaced by its
/// average colour (clamped at the right/bottom edges).
fn pixelate_all(src: &[u8], width: u32, height: u32, block: u32) -> Vec<u8> {
    let block = block.max(1) as i64;
    let w = width as i64;
    let h = height as i64;
    let mut dst = src.to_vec();
    let mut by = 0i64;
    while by < h {
        let y2 = (by + block).min(h);
        let mut bx = 0i64;
        while bx < w {
            let x2 = (bx + block).min(w);
            let (mut r, mut g, mut b, mut n) = (0u64, 0u64, 0u64, 0u64);
            for y in by..y2 {
                let row = y as usize * width as usize * BYTES_PER_PIXEL;
                for x in bx..x2 {
                    let i = row + x as usize * BYTES_PER_PIXEL;
                    r += u64::from(src[i]);
                    g += u64::from(src[i + 1]);
                    b += u64::from(src[i + 2]);
                    n += 1;
                }
            }
            let (r, g, b) = (
                (r / n.max(1)) as u8,
                (g / n.max(1)) as u8,
                (b / n.max(1)) as u8,
            );
            for y in by..y2 {
                let row = y as usize * width as usize * BYTES_PER_PIXEL;
                for x in bx..x2 {
                    let i = row + x as usize * BYTES_PER_PIXEL;
                    dst[i] = r;
                    dst[i + 1] = g;
                    dst[i + 2] = b;
                }
            }
            bx = x2;
        }
        by = y2;
    }
    dst
}

/// Separable box blur (horizontal then vertical prefix-sum passes),
/// radius in pixels, edges clamped. Alpha is copied through.
fn box_blur(src: &[u8], width: u32, height: u32, radius: u32) -> Vec<u8> {
    let r = i64::from(radius.max(1));
    let w = width as i64;
    let h = height as i64;
    if w <= 0 || h <= 0 {
        return src.to_vec();
    }
    // Horizontal pass.
    let mut tmp = src.to_vec();
    let mut prefix = vec![0i64; ((w + 1) * 3) as usize];
    for y in 0..h {
        let row = y as usize * width as usize * BYTES_PER_PIXEL;
        for c in 0..3 {
            prefix[c] = 0;
        }
        for x in 0..w {
            let i = row + x as usize * BYTES_PER_PIXEL;
            for c in 0..3 {
                prefix[(x + 1) as usize * 3 + c] =
                    prefix[x as usize * 3 + c] + i64::from(src[i + c]);
            }
        }
        for x in 0..w {
            let lo = (x - r).max(0);
            let hi = (x + r).min(w - 1);
            let count = (hi - lo + 1).max(1);
            let dst = row + x as usize * BYTES_PER_PIXEL;
            for c in 0..3 {
                let sum = prefix[(hi + 1) as usize * 3 + c] - prefix[lo as usize * 3 + c];
                tmp[dst + c] = (sum / count) as u8;
            }
        }
    }
    // Vertical pass.
    let mut dst = src.to_vec();
    let mut prefix = vec![0i64; ((h + 1) * 3) as usize];
    for x in 0..w {
        for c in 0..3 {
            prefix[c] = 0;
        }
        for y in 0..h {
            let i = (y as usize * width as usize + x as usize) * BYTES_PER_PIXEL;
            for c in 0..3 {
                prefix[(y + 1) as usize * 3 + c] =
                    prefix[y as usize * 3 + c] + i64::from(tmp[i + c]);
            }
        }
        for y in 0..h {
            let lo = (y - r).max(0);
            let hi = (y + r).min(h - 1);
            let count = (hi - lo + 1).max(1);
            let dst_i = (y as usize * width as usize + x as usize) * BYTES_PER_PIXEL;
            for c in 0..3 {
                let sum = prefix[(hi + 1) as usize * 3 + c] - prefix[lo as usize * 3 + c];
                dst[dst_i + c] = (sum / count) as u8;
            }
        }
    }
    dst
}

/// Blends the rendered effect buffer into `out` inside one face's padded,
/// roll-rotated region, feathering the edge and scaling by `opacity`.
fn composite_face(
    original: &[u8],
    rendered: &[u8],
    out: &mut [u8],
    width: u32,
    height: u32,
    sample: &TrackSample,
    geometry: &RegionGeometry,
    opacity: f32,
) {
    let pic_w = f64::from(width.max(1));
    let pic_h = f64::from(height.max(1));
    let pad_scale = 1.0 + geometry.padding.max(0.0);
    let half_w = (sample.width * pad_scale * geometry.horizontal_scale * pic_w * 0.5).max(1.0);
    let half_h =
        (sample.height * pad_scale * geometry.vertical_scale.max(0.05) * pic_h * 0.5).max(1.0);
    let cx = sample.cx * pic_w;
    let cy = sample.cy * pic_h;
    let roll = face_roll_deg(&sample.landmarks, pic_w, pic_h).to_radians()
        + geometry.rotation_offset_deg.to_radians();
    let (sin, cos) = roll.sin_cos();
    // Inverse-rotate pixel offsets by -roll into the face's local frame.
    let band = geometry.feather.clamp(0.0, 0.95);
    let strength = f64::from(opacity.clamp(0.0, 1.0));
    if strength <= 0.0 {
        return;
    }

    let reach = half_w.hypot(half_h).ceil() as i64 + 1;
    let x_lo = ((cx - reach as f64).floor() as i64).max(0);
    let x_hi = ((cx + reach as f64).ceil() as i64).min(width as i64 - 1);
    let y_lo = ((cy - reach as f64).floor() as i64).max(0);
    let y_hi = ((cy + reach as f64).ceil() as i64).min(height as i64 - 1);

    for y in y_lo..=y_hi {
        for x in x_lo..=x_hi {
            let dx = x as f64 + 0.5 - cx;
            let dy = y as f64 + 0.5 - cy;
            let lx = dx * cos + dy * sin;
            let ly = -dx * sin + dy * cos;
            let ny = ly / half_h;
            // Soft-U taper: narrow most at jaw level, then relax toward
            // the bottom so the chin stays rounded instead of pointed.
            let nx = lx / half_w * jaw_factor(ny, geometry.taper);
            let q = match geometry.shape {
                Shape::Ellipse => (nx * nx + ny * ny).sqrt(),
                Shape::Rectangle => nx.abs().max(ny.abs()),
            };
            let alpha = edge_alpha(q, band) * strength;
            if alpha <= 0.0 {
                continue;
            }
            let i = (y as usize * width as usize + x as usize) * BYTES_PER_PIXEL;
            for c in 0..3 {
                let src = f64::from(original[i + c]);
                let eff = f64::from(rendered[i + c]);
                out[i + c] = (src + (eff - src) * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

pub fn jaw_factor(y: f64, taper: f64) -> f64 {
    1.0 + taper * (smoothstep_f64(-0.4, 0.35, y) - 0.55 * smoothstep_f64(0.35, 1.0, y))
}

fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-9)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Opacity of the effect at normalized shape distance `q` (0 at centre,
/// 1 at the edge): full inside `1 - band`, smoothstep down to 0 at `1`.
fn edge_alpha(q: f64, band: f64) -> f64 {
    if q >= 1.0 {
        return 0.0;
    }
    if band <= 1e-6 || q <= 1.0 - band {
        return 1.0;
    }
    let t = (1.0 - q) / band; // 0 at edge -> 1 at inner boundary
    t * t * (3.0 - 2.0 * t)
}

/// Draws each face's padded axis-aligned box (green) and 5 landmarks
/// (red dots) for eyeballing detection quality under `--show-boxes`.
pub fn draw_debug(frame: &mut Frame, samples: &[TrackSample], geometry: &RegionGeometry) {
    let pic_w = i64::from(frame.width().max(1));
    let pic_h = i64::from(frame.height().max(1));
    let pad_scale = 1.0 + geometry.padding.max(0.0);
    for sample in samples {
        let cx = sample.cx * pic_w as f64;
        let cy = sample.cy * pic_h as f64;
        let half_w = sample.width * pad_scale * geometry.horizontal_scale * pic_w as f64 * 0.5;
        let half_h =
            sample.height * pad_scale * geometry.vertical_scale.max(0.05) * pic_h as f64 * 0.5;
        let x1 = (cx - half_w).round() as i64;
        let x2 = (cx + half_w).round() as i64;
        let y1 = (cy - half_h).round() as i64;
        let y2 = (cy + half_h).round() as i64;
        draw_rect_outline(frame, x1, y1, x2, y2, [0, 230, 0, 255]);
        for [lx, ly] in sample.landmarks {
            let px = (f64::from(lx) * pic_w as f64).round() as i64;
            let py = (f64::from(ly) * pic_h as f64).round() as i64;
            for dy in -2i64..=2 {
                for dx in -2i64..=2 {
                    if dx * dx + dy * dy <= 4 {
                        set_clamped(frame, px + dx, py + dy, [255, 0, 0, 255]);
                    }
                }
            }
        }
    }
}

fn draw_rect_outline(frame: &mut Frame, x1: i64, y1: i64, x2: i64, y2: i64, color: [u8; 4]) {
    let thickness = 2i64;
    for t in 0..thickness {
        for x in x1..=x2 {
            set_clamped(frame, x, y1 + t, color);
            set_clamped(frame, x, y2 - t, color);
        }
        for y in y1..=y2 {
            set_clamped(frame, x1 + t, y, color);
            set_clamped(frame, x2 - t, y, color);
        }
    }
}

fn set_clamped(frame: &mut Frame, x: i64, y: i64, color: [u8; 4]) {
    if x < 0 || y < 0 || x >= i64::from(frame.width()) || y >= i64::from(frame.height()) {
        return;
    }
    frame.set_pixel(x as u32, y as u32, color);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(cx: f64, cy: f64, w: f64, h: f64) -> TrackSample {
        TrackSample {
            time_secs: 0.0,
            cx,
            cy,
            width: w,
            height: h,
            landmarks: [[0.4, 0.4], [0.6, 0.4], [0.5, 0.5], [0.45, 0.6], [0.55, 0.6]],
            score: 0.9,
            cut: false,
        }
    }

    fn half_white_frame() -> Frame {
        let mut pixels = vec![0u8; 64 * 64 * BYTES_PER_PIXEL];
        for y in 0..64 {
            for x in 0..64 {
                let i = (y * 64 + x) * BYTES_PER_PIXEL;
                let v = if x < 32 { 255 } else { 0 };
                pixels[i] = v;
                pixels[i + 1] = v;
                pixels[i + 2] = v;
                pixels[i + 3] = 255;
            }
        }
        Frame::new(64, 64, pixels)
    }

    fn pixel(frame: &Frame, x: usize, y: usize) -> u8 {
        frame.pixels()[(y * 64 + x) * BYTES_PER_PIXEL]
    }

    #[test]
    fn pixelate_replaces_face_centre_with_block_average() {
        let mut frame = half_white_frame();
        let params = MosaicParams {
            block_size: 16,
            padding: 0.0,
            feather: 0.0,
            shape: Shape::Rectangle,
            rotation_offset_deg: 0.0,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            taper: 0.0,
        };
        apply_mosaic(&mut frame, &[sample(0.5, 0.5, 0.5, 0.5)], &params);
        // Block x=32..48 is fully black, so centre becomes black.
        assert_eq!(pixel(&frame, 32, 32), 0);
        // Just outside the rectangle (x=8) stays white.
        assert_eq!(pixel(&frame, 8, 32), 255);
    }

    #[test]
    fn feather_softens_the_edge() {
        assert_eq!(edge_alpha(0.0, 0.04), 1.0);
        assert_eq!(edge_alpha(1.0, 0.04), 0.0);
        let mid = edge_alpha(0.98, 0.04);
        assert!(mid > 0.0 && mid < 1.0, "mid={mid}");
        assert_eq!(edge_alpha(1.5, 0.04), 0.0);
    }

    #[test]
    fn black_box_covers_face_centre_at_full_opacity() {
        let mut frame = half_white_frame();
        let geometry = RegionGeometry {
            padding: 0.0,
            feather: 0.0,
            shape: Shape::Rectangle,
            rotation_offset_deg: 0.0,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            taper: 0.0,
        };
        apply_effects(
            &mut frame,
            &[sample(0.5, 0.5, 0.5, 0.5)],
            &geometry,
            &[FaceEffect::new(EffectKind::BlackBox)],
        );
        assert_eq!(pixel(&frame, 32, 32), 0);
        assert_eq!(pixel(&frame, 8, 32), 255);
    }

    #[test]
    fn blur_softens_a_sharp_edge() {
        let mut frame = half_white_frame();
        let geometry = RegionGeometry {
            padding: 0.0,
            feather: 0.0,
            shape: Shape::Rectangle,
            rotation_offset_deg: 0.0,
            vertical_scale: 1.0,
            horizontal_scale: 1.0,
            taper: 0.0,
        };
        let blur = FaceEffect {
            kind: EffectKind::Blur,
            size: 8,
            opacity: 1.0,
            enabled: true,
            values: BTreeMap::new(),
        };
        apply_effects(
            &mut frame,
            &[sample(0.5, 0.5, 0.5, 0.5)],
            &geometry,
            &[blur],
        );
        // x=30 is inside the face region just left of the white/black edge:
        // blur must pull it away from pure white, without reaching black.
        let near_edge = pixel(&frame, 30, 32);
        assert!(near_edge < 255 && near_edge > 60, "near_edge={near_edge}");
    }

    #[test]
    fn disabled_effects_leave_frame_unchanged() {
        let mut frame = half_white_frame();
        let mut effect = FaceEffect::new(EffectKind::BlackBox);
        effect.enabled = false;
        apply_effects(
            &mut frame,
            &[sample(0.5, 0.5, 0.5, 0.5)],
            &RegionGeometry::default(),
            &[effect],
        );
        assert_eq!(pixel(&frame, 32, 32), 0); // was black already (right half)
        assert_eq!(pixel(&frame, 24, 32), 255); // untouched white
    }
}
