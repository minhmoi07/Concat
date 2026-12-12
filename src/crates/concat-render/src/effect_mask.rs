// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Per-effect masking for GPU shader passes.
//!
//! When a [`ShaderPass`](concat_core::ShaderPass) carries an [`EffectMask`],
//! the effect renders into a scratch texture and this module blends the
//! treated pixels over the untouched input strictly inside the mask's
//! coverage, reusing the compositor's analytic SDF math (`MASK_WGSL`) and
//! two-input transition pass infrastructure.

use std::sync::{Arc, OnceLock};

use concat_core::mask::StackedMask;
use concat_core::shader::{EffectMask, TransitionPass};

/// Cache key under which the effect-mask blend pipeline is stored in
/// `WgpuCompositor::transitions`.
const EFFECT_MASK_KEY: &str = "concat.effect-mask/1";

/// Fragment shader blending `from_texture` (untouched picture) with
/// `to_texture` (treated picture) using one analytic shape mask.
const EFFECT_MASK_BODY_WGSL: &str = r#"
struct Frame {
    @align(16) size: vec2<f32>,
    time: f32,
    progress: f32,
}

struct Params {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

@group(0) @binding(0) var from_texture: texture_2d<f32>;
@group(0) @binding(1) var from_sampler: sampler;
@group(0) @binding(2) var to_texture: texture_2d<f32>;
@group(0) @binding(3) var to_sampler: sampler;
@group(1) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(1) var<uniform> params: Params;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VsOut {
    let x = f32(i32(index & 1u) * 4 - 1);
    let y = f32(i32(index >> 1u) * 4 - 1);
    var out: VsOut;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, 1.0 - (y + 1.0) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let base = textureSampleLevel(from_texture, from_sampler, in.uv, 0.0);
    let treated = textureSampleLevel(to_texture, to_sampler, in.uv, 0.0);
    var coverage = mask_coverage_grown(params.a, params.b, params.c, in.uv, params.d.y);
    if (params.d.z > 0.0) {
        // Apply taper only to the coverage. Artwork stays in the original
        // rotated mask coordinates, so eyes and mouths do not warp.
        let a = params.a;
        let b = params.b;
        let c = params.c;
        let delta = (in.uv - vec2<f32>(0.5) - b.xy) * c.zw;
        let local = vec2<f32>(dot(delta, c.xy), dot(delta, vec2<f32>(-c.y,c.x)));
        let y = local.y / b.w;
        let jaw = smoothstep(-0.4, 0.35, y) - 0.55 * smoothstep(0.35, 1.0, y);
        let p = vec2<f32>(local.x * (1.0 + params.d.z * jaw), local.y);
        let dist = mask_distance(a.x,p,b.zw,a.w) - params.d.y;
        let inside = 1.0 - smoothstep(-a.z * 0.5, a.z * 0.5, dist);
        coverage = select(inside,1.0-inside,a.y > 0.5);
    }
    let weight = clamp(coverage * params.d.x, 0.0, 1.0);
    return mix(base, treated, weight);
}
"#;

/// Returns the complete WGSL module combining `MASK_WGSL` and the blend pass.
fn shader_source() -> Arc<str> {
    static SOURCE: OnceLock<Arc<str>> = OnceLock::new();
    Arc::clone(
        SOURCE.get_or_init(|| format!("{}{EFFECT_MASK_BODY_WGSL}", crate::gpu::MASK_WGSL).into()),
    )
}

/// Returns `true` when `mask` has zero effective weight everywhere, so the
/// masked shader pass can be skipped with zero GPU work.
pub(crate) fn is_silent(mask: &EffectMask) -> bool {
    match mask {
        EffectMask::Shape(stacked) => !stacked.opacity.is_finite() || stacked.opacity <= 0.0,
    }
}

/// Computes `(center_x, center_y, width, height)` in `0..1` layer UV space for
/// the shader's `frame.mask_rect` uniform. Unmasked passes receive the full
/// layer `(0.5, 0.5, 1.0, 1.0)`.
pub(crate) fn mask_rect(width: u32, height: u32, mask: Option<&EffectMask>) -> [f32; 4] {
    let Some(mask) = mask else {
        return [0.5, 0.5, 1.0, 1.0];
    };
    match mask {
        EffectMask::Shape(stacked) => {
            let w = width.max(1) as f32;
            let h = height.max(1) as f32;
            let short = w.min(h);
            let cx = if stacked.shape.x.is_finite() {
                (0.5 + stacked.shape.x as f32).clamp(-1.0, 2.0)
            } else {
                0.5
            };
            let cy = if stacked.shape.y.is_finite() {
                (0.5 + stacked.shape.y as f32).clamp(-1.0, 2.0)
            } else {
                0.5
            };
            let uw = if stacked.shape.width.is_finite() {
                ((stacked.shape.width as f32) * short / w).clamp(1e-4, 4.0)
            } else {
                1.0
            };
            let uh = if stacked.shape.height.is_finite() {
                ((stacked.shape.height as f32) * short / h).clamp(1e-4, 4.0)
            } else {
                1.0
            };
            [cx, cy, uw, uh]
        }
    }
}

/// Returns the active mask's clockwise rotation in radians for
/// `frame.mask_rotation`, or `0.0` when unmasked or non-finite.
pub(crate) fn mask_rotation(mask: Option<&EffectMask>) -> f32 {
    let Some(mask) = mask else {
        return 0.0;
    };
    match mask {
        EffectMask::Shape(stacked) => {
            if stacked.shape.rotation.is_finite() {
                (stacked.shape.rotation as f32).to_radians()
            } else {
                0.0
            }
        }
    }
}

/// Packs one [`StackedMask`] into the 64-byte uniform layout expected by
/// [`EFFECT_MASK_BODY_WGSL`].
pub(crate) fn pack_shape_params(width: u32, height: u32, stacked: &StackedMask) -> Vec<u8> {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let pixel = 1.0 / w.min(h);
    let packed = stacked.shape.uniform(w, h, pixel);
    let opacity = if stacked.opacity.is_finite() {
        (stacked.opacity as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let expand = if stacked.expand.is_finite() {
        (stacked.expand as f32).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let d = [
        opacity,
        expand,
        stacked.face_taper.clamp(0.0, 0.8) as f32,
        0.0f32,
    ];
    let mut bytes = Vec::with_capacity(64);
    for vec in [packed.a, packed.b, packed.c, d] {
        for value in vec {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// Builds the two-input blend pass for `mask` over a texture of `width` × `height`.
pub(crate) fn blend_pass(width: u32, height: u32, mask: &EffectMask) -> TransitionPass {
    let params = match mask {
        EffectMask::Shape(stacked) => pack_shape_params(width, height, stacked),
    };
    TransitionPass {
        key: EFFECT_MASK_KEY.to_owned(),
        source: shader_source(),
        params,
        progress: 1.0,
        lut: None,
        xfade: None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use concat_core::frame::Frame;
    use concat_core::mask::{MaskMode, MaskShape, ShapeMask, StackedMask};
    use concat_core::shader::EffectMask;

    use super::*;
    use crate::compositor::Compositor;
    use crate::gpu::WgpuCompositor;
    use crate::plan::{FramePlan, PlannedLayer, detached_clip};

    fn checkerboard(width: u32, height: u32) -> Frame {
        let mut frame = Frame::black(width, height);
        for y in 0..height {
            for x in 0..width {
                let dark = (x + y) % 2 == 0;
                let color = if dark {
                    [20, 20, 20, 255]
                } else {
                    [240, 40, 40, 255]
                };
                frame.set_pixel(x, y, color);
            }
        }
        frame
    }

    fn center_circle(opacity: f64, invert: bool) -> EffectMask {
        EffectMask::Shape(StackedMask {
            shape: ShapeMask {
                shape: MaskShape::Circle,
                x: 0.0,
                y: 0.0,
                width: 0.5,
                height: 0.5,
                rotation: 0.0,
                roundness: 0.0,
                feather: 0.0,
                invert,
            },
            mode: MaskMode::None,
            opacity,
            expand: 0.0,
            face_taper: 0.0,
        })
    }

    #[test]
    fn silent_mask_detection_and_uniform_layout() {
        assert!(is_silent(&center_circle(0.0, false)));
        assert!(is_silent(&center_circle(-0.5, false)));
        assert!(is_silent(&center_circle(f64::NAN, false)));
        assert!(!is_silent(&center_circle(0.5, false)));
        assert!(!is_silent(&center_circle(1.0, true)));

        let EffectMask::Shape(stacked) = center_circle(0.75, false);
        let bytes = pack_shape_params(128, 64, &stacked);
        assert_eq!(bytes.len(), 64);
        let opacity = f32::from_le_bytes(bytes[48..52].try_into().expect("f32"));
        assert!((opacity - 0.75).abs() < 1e-6);
    }

    #[test]
    fn masked_pixelate_only_affects_inside_shape_and_skips_when_silent() {
        let Some(mut gpu) = WgpuCompositor::new() else {
            return;
        };
        let src = Arc::new(checkerboard(64, 64));
        let catalogue = concat_effects::Catalogue::builtin();
        let pkg = catalogue.get("concat.pixelate").expect("concat.pixelate");
        let params = BTreeMap::from([("size".to_owned(), 16.0)]);
        let mut pass = pkg.pass(&params, None).expect("pixelate pass");
        pass.mask = Some(center_circle(1.0, false));

        let mut layer = PlannedLayer::picture(detached_clip(), Arc::clone(&src));
        layer.effects = vec![pass.clone()];
        let plan = FramePlan {
            width: 64,
            height: 64,
            time: concat_core::time::Rational::ZERO,
            output: concat_core::frame::Signal::Sdr,
            canvas: [0, 0, 0, 255],
            layers: vec![layer],
            treatments: Vec::new(),
        };
        let out = gpu.render(&plan);

        // Corner (2, 2) is outside the centre circle: must stay untouched checkerboard.
        let corner_a = out.pixel(2, 2).expect("pixel");
        let corner_b = out.pixel(3, 2).expect("pixel");
        assert_ne!(
            corner_a[0], corner_b[0],
            "outside mask should remain unpixelated"
        );
        assert!((i32::from(corner_a[0]) - 20).abs() <= 4);
        assert!((i32::from(corner_b[0]) - 240).abs() <= 4);

        // Centre (32, 32) and (33, 32) are inside the circle: pixelated into uniform average.
        let mid_a = out.pixel(32, 32).expect("pixel");
        let mid_b = out.pixel(33, 32).expect("pixel");
        assert!(
            (i32::from(mid_a[0]) - i32::from(mid_b[0])).abs() <= 2,
            "inside mask should be uniformly pixelated: {mid_a:?} vs {mid_b:?}"
        );
        assert!(
            mid_a[0] > 80 && mid_a[0] < 210,
            "pixelated average should lie between dark and bright: {mid_a:?}"
        );

        // Silent mask (opacity = 0): centre must remain untouched checkerboard.
        pass.mask = Some(center_circle(0.0, false));
        let mut silent_plan = plan.clone();
        silent_plan.layers[0].effects = vec![pass.clone()];
        let silent_out = gpu.render(&silent_plan);
        let s_a = silent_out.pixel(32, 32).expect("pixel");
        let s_b = silent_out.pixel(33, 32).expect("pixel");
        assert_ne!(s_a[0], s_b[0], "zero-opacity effect mask must skip effect");

        // Inverted mask: corner is pixelated while centre stays untouched.
        pass.mask = Some(center_circle(1.0, true));
        let mut inv_plan = plan;
        inv_plan.layers[0].effects = vec![pass];
        let inv_out = gpu.render(&inv_plan);
        let ic_a = inv_out.pixel(2, 2).expect("pixel");
        let ic_b = inv_out.pixel(3, 2).expect("pixel");
        assert!(
            (i32::from(ic_a[0]) - i32::from(ic_b[0])).abs() <= 2,
            "inverted mask should pixelate corners: {ic_a:?} vs {ic_b:?}"
        );
        let im_a = inv_out.pixel(32, 32).expect("pixel");
        let im_b = inv_out.pixel(33, 32).expect("pixel");
        assert_ne!(
            im_a[0], im_b[0],
            "inverted mask should leave centre untouched"
        );
    }

    #[test]
    fn mask_rect_converts_shape_mask_to_uv_bounds() {
        assert_eq!(mask_rect(1920, 1080, None), [0.5, 0.5, 1.0, 1.0]);

        let mask = EffectMask::Shape(StackedMask {
            shape: ShapeMask {
                shape: MaskShape::Circle,
                x: -0.25,
                y: -0.2,
                width: 0.5,  // 540px on 1920x1080 -> 540/1920 = 0.28125
                height: 0.4, // 432px on 1920x1080 -> 432/1080 = 0.4
                rotation: 0.0,
                roundness: 0.0,
                feather: 0.0,
                invert: false,
            },
            mode: MaskMode::None,
            opacity: 1.0,
            expand: 0.0,
            face_taper: 0.0,
        });
        let r = mask_rect(1920, 1080, Some(&mask));
        assert!((r[0] - 0.25).abs() < 1e-5);
        assert!((r[1] - 0.30).abs() < 1e-5);
        assert!((r[2] - (540.0 / 1920.0)).abs() < 1e-5);
        assert!((r[3] - 0.40).abs() < 1e-5);

        // Portrait 1080x1920: short side is width (1080).
        let p = mask_rect(1080, 1920, Some(&mask));
        assert!((p[2] - 0.50).abs() < 1e-5);
        assert!((p[3] - (432.0 / 1920.0)).abs() < 1e-5);
    }

    #[test]
    fn masked_shader_receives_mask_rect_and_mask_uv_on_gpu() {
        let Some(mut gpu) = WgpuCompositor::new() else {
            return;
        };
        let manifest_toml = r#"
format = 2
[effect]
id = "test.mask-uv-probe"
name = "Mask UV Probe"
kind = "effect"
track = "face"
[[param]]
key = "dummy"
label = "Dummy"
min = 0
max = 1
default = 1
[wgsl]
entry = "effect.wgsl"
space = "display"
"#;
        let wgsl = r#"
struct Params { dummy: f32 }
fn effect(uv: vec2<f32>) -> vec4<f32> {
    let p = mask_uv(uv);
    // Paint pure green right around mask_uv = (0, 0), red elsewhere.
    let at_center = step(length(p), 0.35);
    return vec4<f32>(1.0 - at_center, at_center, 0.0, 1.0);
}
"#;
        let manifest = concat_effects::Manifest::parse(manifest_toml).expect("valid manifest");
        assert_eq!(
            manifest.effect.track,
            Some(concat_effects::TrackTarget::Face)
        );
        let shader = concat_effects::Shader::compile(&manifest, wgsl).expect("probe compiles");
        let mut pass = shader.pass(&BTreeMap::new(), &manifest.params, 1.0, None, None);
        // Place circle mask centred at UV (0.25, 0.25) -> x = -0.25, y = -0.25.
        pass.mask = Some(EffectMask::Shape(StackedMask {
            shape: ShapeMask {
                shape: MaskShape::Circle,
                x: -0.25,
                y: -0.25,
                width: 0.4,
                height: 0.4,
                rotation: 0.0,
                roundness: 0.0,
                feather: 0.0,
                invert: false,
            },
            mode: MaskMode::None,
            opacity: 1.0,
            expand: 0.0,
            face_taper: 0.0,
        }));

        let frame = Arc::new(Frame::black(64, 64));
        let mut layer = PlannedLayer::picture(detached_clip(), frame);
        layer.effects = vec![pass];
        let plan = FramePlan {
            width: 64,
            height: 64,
            time: concat_core::time::Rational::ZERO,
            output: concat_core::frame::Signal::Sdr,
            canvas: [0, 0, 0, 255],
            layers: vec![layer],
            treatments: Vec::new(),
        };

        let out = gpu.render(&plan);
        // Pixel (16, 16) is UV (0.25, 0.25) -> exact centre of the off-centre mask!
        let center_px = out.pixel(16, 16).expect("pixel");
        assert!(
            center_px[1] > 200 && center_px[0] < 30,
            "off-centre mask centre should read mask_uv ≈ (0,0) and turn green: {center_px:?}"
        );
        // Pixel (48, 48) is outside the mask -> untouched black.
        let outside_px = out.pixel(48, 48).expect("pixel");
        assert!(
            outside_px[0] < 10 && outside_px[1] < 10,
            "outside mask should stay untouched: {outside_px:?}"
        );
    }

    #[test]
    fn rotated_mask_tilts_mask_uv_in_pixel_space_on_non_square_image() {
        let Some(mut gpu) = WgpuCompositor::new() else {
            return;
        };
        let manifest_toml = r#"
format = 2
[effect]
id = "test.mask-rot-probe"
name = "Mask Rot Probe"
kind = "effect"
track = "face"
[[param]]
key = "dummy"
label = "Dummy"
min = 0
max = 1
default = 1
[wgsl]
entry = "effect.wgsl"
space = "display"
"#;
        // Paint bright green in the local upper half (mask_uv.y < 0) and bright
        // red in the local lower half (mask_uv.y >= 0).
        let wgsl = r#"
struct Params { dummy: f32 }
fn effect(uv: vec2<f32>) -> vec4<f32> {
    let p = mask_uv(uv);
    let top = step(p.y, 0.0);
    return vec4<f32>(1.0 - top, top, 0.0, 1.0);
}
"#;
        let manifest = concat_effects::Manifest::parse(manifest_toml).expect("valid manifest");
        let shader = concat_effects::Shader::compile(&manifest, wgsl).expect("probe compiles");
        let mut pass = shader.pass(&BTreeMap::new(), &manifest.params, 1.0, None, None);
        // Portrait 64x128 frame, circle mask centred at (32, 64), rotated +90° clockwise:
        // local "top" (mask_uv.y < 0) rotates to the RIGHT half of the screen (x > 32),
        // local "bottom" (mask_uv.y > 0) rotates to the LEFT half of the screen (x < 32).
        pass.mask = Some(EffectMask::Shape(StackedMask {
            shape: ShapeMask {
                shape: MaskShape::Circle,
                x: 0.0,
                y: 0.0,
                width: 0.6,
                height: 0.8,
                rotation: 90.0,
                roundness: 0.0,
                feather: 0.0,
                invert: false,
            },
            mode: MaskMode::None,
            opacity: 1.0,
            expand: 0.0,
            face_taper: 0.0,
        }));

        let frame = Arc::new(Frame::black(64, 128));
        let mut layer = PlannedLayer::picture(detached_clip(), frame);
        layer.effects = vec![pass];
        let plan = FramePlan {
            width: 64,
            height: 128,
            time: concat_core::time::Rational::ZERO,
            output: concat_core::frame::Signal::Sdr,
            canvas: [0, 0, 0, 255],
            layers: vec![layer],
            treatments: Vec::new(),
        };

        let out = gpu.render(&plan);
        // (44, 64) is right of centre -> local top -> green.
        let right_px = out.pixel(44, 64).expect("pixel");
        assert!(
            right_px[1] > 200 && right_px[0] < 30,
            "rotated +90° CW should put local top on right (green): {right_px:?}"
        );
        // (20, 64) is left of centre -> local bottom -> red.
        let left_px = out.pixel(20, 64).expect("pixel");
        assert!(
            left_px[0] > 200 && left_px[1] < 30,
            "rotated +90° CW should put local bottom on left (red): {left_px:?}"
        );
    }
}
