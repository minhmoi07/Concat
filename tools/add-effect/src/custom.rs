// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! Custom WGSL effect packages (Concat manifest format 2), run by a
//! minimal wgpu host re-implementing the part of Concat's shader
//! contract (`concat-effects/src/shader.rs`) that face-tracked display /
//! linear packages actually touch:
//!
//! - the `Frame` uniform (`size`, `time`, `intensity`, `clip_time`,
//!   `mask_rotation`, `mask_rect`) plus two host-side extras
//!   (`mask_shape`, `mask_feather`) used to restrict the effect to the
//!   face region the way Concat's per-effect mask texture does,
//! - `sample(uv)` reading the current frame texture at level 0,
//! - `mask_uv(uv)` copied from Concat, and the `hash` / `to_display` /
//!   `from_display` helpers.
//!
//! The frame is 8-bit sRGB bytes, so `sample` hands the shader display-
//! encoded values directly: exact for `space = "display"` packages at
//! full intensity (there is no linear round-trip), and an approximation
//! for `space = "linear"` ones. The LUT / reveal-map bindings, the
//! display library helpers beyond the few below, multi-pass packages
//! and `space = "log"` are not supported yet and fail with a clear
//! message instead of silently misrendering.
//!
//! Rendering is per face: the package runs full-frame with that face's
//! `mask_rect`, the result is read back to CPU, and the next face /
//! effect starts from it - semantically the same stack order as the
//! editor, at test-tool performance.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use crate::face_mosaic::tracker::{face_roll_deg, TrackSample};
use crate::frame::Frame;
use crate::mosaic::{RegionGeometry, Shape};

// ── package model ─────────────────────────────────────────────────────

/// One knob declared in `effect.toml`'s `[[param]]` list.
#[derive(Clone, PartialEq, Debug)]
pub struct ParamDef {
    pub key: String,
    pub label: String,
    /// Manifest type: `number` (default), `int`, `color`, …
    pub ty: String,
    pub min: f64,
    pub max: f64,
    pub default: f64,
}

/// One field of the WGSL `Params` struct, in declaration order.
#[derive(Clone, PartialEq, Debug)]
pub struct ParamField {
    pub name: String,
    /// WGSL type text, e.g. `f32`, `i32`, `vec4<f32>`.
    pub ty: String,
}

/// Colour space the package's shader works in (`[wgsl] space`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Space {
    Display,
    Linear,
}

/// A parsed custom effect package: manifest + WGSL body + param layout.
#[derive(Clone, PartialEq, Debug)]
pub struct CustomPackage {
    pub dir: PathBuf,
    pub id: String,
    pub name: String,
    /// Manifest effect kind (`effect`, `filter`, …).
    pub kind: String,
    /// Manifest `track` (`Some("face")` for face-tracked packages).
    pub track: Option<String>,
    /// Manifest `[effect] intensity` param key, if any.
    pub intensity_key: Option<String>,
    pub space: Space,
    pub params: Vec<ParamDef>,
    pub fields: Vec<ParamField>,
    body: String,
}

impl CustomPackage {
    /// Every manifest parameter at its default (clamped to its range).
    pub fn default_values(&self) -> BTreeMap<String, f64> {
        self.params
            .iter()
            .map(|param| (param.key.clone(), clamp_param(param, param.default)))
            .collect()
    }

    fn param(&self, key: &str) -> Option<&ParamDef> {
        self.params.iter().find(|param| param.key == key)
    }

    /// The host mix factor Concat would use (`frame.intensity` before the
    /// instance opacity): a filter's intensity knob over 100, else 1.
    pub fn base_intensity(&self, values: &BTreeMap<String, f64>) -> f32 {
        if self.kind != "filter" {
            return 1.0;
        }
        let key = self.intensity_key.as_deref().unwrap_or("intensity");
        let value = self
            .param(key)
            .map(|param| clamp_param(param, values.get(key).copied().unwrap_or(param.default)))
            .unwrap_or(100.0);
        (value / 100.0).clamp(0.0, 1.0) as f32
    }

    /// Packs parameter values into the `Params` uniform layout (WGSL
    /// uniform alignment rules, computed from the struct declaration).
    pub fn pack_params(&self, values: &BTreeMap<String, f64>) -> Result<Vec<u8>, String> {
        let mut buffer: Vec<u8> = Vec::new();
        let ensure = |buffer: &mut Vec<u8>, end: usize| {
            if buffer.len() < end {
                buffer.resize(end, 0);
            }
        };
        let mut cursor = 0usize;
        for field in &self.fields {
            let (align, size) = field_layout(&field.ty)?;
            let offset = align_up(cursor, align);
            cursor = offset + size;
            ensure(&mut buffer, offset + size);
            let Some(param) = self.param(&field.name) else {
                continue; // undeclared field stays zero, as in Concat
            };
            let value = clamp_param(
                param,
                values.get(&param.key).copied().unwrap_or(param.default),
            );
            let slot = &mut buffer[offset..offset + size];
            match field.ty.as_str() {
                "f32" => slot.copy_from_slice(&(value as f32).to_le_bytes()),
                "i32" => slot.copy_from_slice(&(value.round() as i32).to_le_bytes()),
                "u32" => slot.copy_from_slice(&(value.round() as u32).to_le_bytes()),
                "vec4<f32>" => {
                    let packed = value.round().clamp(0.0, u32::MAX as f64) as u32;
                    for (i, component) in slot.chunks_exact_mut(4).enumerate() {
                        let byte = (packed >> (24 - 8 * i)) & 0xff;
                        component.copy_from_slice(&(byte as f32 / 255.0).to_le_bytes());
                    }
                }
                other => {
                    return Err(format!(
                        "package {}: unsupported Params field type {other:?} for `{}`",
                        self.id, field.name
                    ));
                }
            }
        }
        buffer.resize(align_up(cursor, 16), 0);
        Ok(buffer)
    }

    /// The stitched WGSL source: host preamble + package body + draw stages.
    fn stitched(&self) -> String {
        format!("{HOST_HEAD}\n{}\n{VERTEX}\n{FRAGMENT}", self.body)
    }
}

fn clamp_param(param: &ParamDef, value: f64) -> f64 {
    if param.max >= param.min {
        value.clamp(param.min, param.max)
    } else {
        value
    }
}

fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) / align * align
}

/// Pixel rectangle to rasterize for one face region: the rotated mask
/// bounds inflated by a spray margin, clamped to the frame.
fn region_rect(
    width: u32,
    height: u32,
    cx: f64,
    cy: f64,
    w_frac: f64,
    h_frac: f64,
    rotation: f64,
) -> (u32, u32, u32, u32) {
    let (w, h) = (f64::from(width), f64::from(height));
    let half_w = w_frac * w * 0.5;
    let half_h = h_frac * h * 0.5;
    let (sin, cos) = (rotation.sin().abs(), rotation.cos().abs());
    let rx = half_w * cos + half_h * sin;
    let ry = half_w * sin + half_h * cos;
    let margin = half_w.min(half_h) * 0.45 + 4.0;
    let x0 = ((cx * w - rx - margin).floor() as i64).clamp(0, i64::from(width));
    let y0 = ((cy * h - ry - margin).floor() as i64).clamp(0, i64::from(height));
    let x1 = ((cx * w + rx + margin).ceil() as i64).clamp(x0, i64::from(width));
    let y1 = ((cy * h + ry + margin).ceil() as i64).clamp(y0, i64::from(height));
    (
        x0 as u32,
        y0 as u32,
        (x1 - x0).max(1) as u32,
        (y1 - y0).max(1) as u32,
    )
}

/// `(alignment, size)` of a supported `Params` field type in a uniform block.
fn field_layout(ty: &str) -> Result<(usize, usize), String> {
    match ty {
        "f32" | "i32" | "u32" | "bool" => Ok((4, 4)),
        "vec2<f32>" | "vec2<i32>" | "vec2<u32>" => Ok((8, 8)),
        "vec3<f32>" | "vec4<f32>" | "vec3<i32>" | "vec4<i32>" | "vec4<u32>" => Ok((16, 16)),
        other => Err(format!("unsupported Params field type {other:?}")),
    }
}

// ── loading ───────────────────────────────────────────────────────────

/// Loads a package folder (`effect.toml` + its WGSL entry).
pub fn load_package(dir: &Path) -> Result<CustomPackage, String> {
    let manifest_path = dir.join("effect.toml");
    let manifest_text = std::fs::read_to_string(&manifest_path)
        .map_err(|error| format!("không đọc được {}: {error}", manifest_path.display()))?;
    // The entry filename is inside the manifest, so read it leniently
    // first to fetch the body, then parse everything properly.
    let table: toml::Table = manifest_text
        .parse()
        .map_err(|error| format!("{}: effect.toml không hợp lệ: {error}", dir.display()))?;
    let entry = table
        .get("wgsl")
        .and_then(|wgsl| wgsl.get("entry"))
        .and_then(|entry| entry.as_str())
        .unwrap_or("effect.wgsl")
        .to_owned();
    let body_path = dir.join(&entry);
    let body = std::fs::read_to_string(&body_path)
        .map_err(|error| format!("không đọc được {}: {error}", body_path.display()))?;
    parse_package(dir.to_path_buf(), &manifest_text, &body)
}

fn parse_package(dir: PathBuf, manifest_text: &str, body: &str) -> Result<CustomPackage, String> {
    let table: toml::Table = manifest_text
        .parse()
        .map_err(|error| format!("effect.toml không hợp lệ: {error}"))?;
    let format = table.get("format").and_then(value_i64).unwrap_or(0);
    if format != 2 {
        return Err(format!(
            "package chỉ hỗ trợ manifest format 2 (đây là format {format})"
        ));
    }
    let effect = table
        .get("effect")
        .and_then(|value| value.as_table())
        .ok_or_else(|| "effect.toml thiếu bảng [effect]".to_owned())?;
    let get_str = |table: &toml::Table, key: &str| {
        table
            .get(key)
            .and_then(|value| value.as_str())
            .map(str::to_owned)
    };
    let id = get_str(effect, "id").ok_or_else(|| "[effect] thiếu id".to_owned())?;
    let name = get_str(effect, "name").unwrap_or_else(|| id.clone());
    let kind = get_str(effect, "kind").unwrap_or_else(|| "effect".to_owned());
    let track = get_str(effect, "track");
    let intensity_key = get_str(effect, "intensity");

    let mut params = Vec::new();
    if let Some(list) = table.get("param").and_then(|value| value.as_array()) {
        for (index, item) in list.iter().enumerate() {
            let Some(param) = item.as_table() else {
                return Err(format!("[[param]] #{index} không phải một bảng"));
            };
            let Some(key) = get_str(param, "key") else {
                return Err(format!("[[param]] #{index} thiếu key"));
            };
            let ty = get_str(param, "type").unwrap_or_else(|| "number".to_owned());
            // Colour params pack RGBA into a u32; without explicit bounds
            // their range is the full u32, not 0..=1.
            let (default_min, default_max) = if ty == "color" {
                (0.0, u32::MAX as f64)
            } else {
                (0.0, 1.0)
            };
            params.push(ParamDef {
                label: get_str(param, "label").unwrap_or_else(|| key.clone()),
                ty,
                min: value_f64(param.get("min")).unwrap_or(default_min),
                max: value_f64(param.get("max")).unwrap_or(default_max),
                default: value_f64(param.get("default")).unwrap_or(0.0),
                key,
            });
        }
    }

    let Some(wgsl) = table.get("wgsl").and_then(|value| value.as_table()) else {
        return Err(format!(
            "package {id} không có [wgsl] — app test chỉ chạy được package có shader WGSL"
        ));
    };
    if let Some(passes) = wgsl.get("pass").and_then(|value| value.as_array()) {
        if !passes.is_empty() {
            return Err(format!(
                "package {id}: multi-pass chưa được hỗ trợ trong app test"
            ));
        }
    }
    let space = match get_str(wgsl, "space").as_deref() {
        None | Some("linear") => Space::Linear,
        Some("display") => Space::Display,
        Some("log") => {
            return Err(format!(
                "package {id}: space = \"log\" chưa được hỗ trợ trong app test"
            ));
        }
        Some(other) => return Err(format!("package {id}: space lạ {other:?}")),
    };

    let fields = parse_params_struct(body)
        .ok_or_else(|| format!("package {id}: effect.wgsl thiếu `struct Params`"))?;
    let package = CustomPackage {
        dir,
        id: id.clone(),
        name,
        kind,
        track,
        intensity_key,
        space,
        params,
        fields,
        body: body.to_owned(),
    };
    // Manifest params must land on struct fields of a compatible type.
    for param in &package.params {
        let Some(field) = package.fields.iter().find(|field| field.name == param.key) else {
            return Err(format!(
                "package {id}: param `{}` không có trường cùng tên trong Params",
                param.key
            ));
        };
        let compatible = match (param.ty.as_str(), field.ty.as_str()) {
            ("color", "vec4<f32>") => true,
            ("color", _) => false,
            (_, "f32" | "i32" | "u32") => true,
            _ => false,
        };
        if !compatible {
            return Err(format!(
                "package {id}: param `{}` ({}:{}) không khớp kiểu trường Params ({})",
                param.key, param.ty, param.default, field.ty
            ));
        }
        let _ = field_layout(&field.ty).map_err(|error| format!("package {id}: {error}"))?;
    }
    for field in &package.fields {
        field_layout(&field.ty).map_err(|error| format!("package {id}: {error}"))?;
    }
    Ok(package)
}

fn value_i64(value: &toml::Value) -> Option<i64> {
    match value {
        toml::Value::Integer(i) => Some(*i),
        toml::Value::Float(f) => Some(*f as i64),
        _ => None,
    }
}

fn value_f64(value: Option<&toml::Value>) -> Option<f64> {
    match value {
        Some(toml::Value::Float(f)) => Some(*f),
        Some(toml::Value::Integer(i)) => Some(*i as f64),
        _ => None,
    }
}

/// Parses `struct Params { name: ty, … }` fields out of a WGSL body.
fn parse_params_struct(body: &str) -> Option<Vec<ParamField>> {
    let start = body.find("struct Params")?;
    let open = body[start..].find('{')? + start;
    let close = body[open..].find('}')? + open;
    let inner = &body[open + 1..close];
    let mut fields = Vec::new();
    for line in inner.lines() {
        let line = line.split("//").next().unwrap_or("");
        let Some((name_part, ty_part)) = line.split_once(':') else {
            continue;
        };
        let name = name_part.split_whitespace().last().unwrap_or("").trim();
        let ty: String = ty_part.chars().filter(|c| !c.is_whitespace()).collect();
        let ty = ty.trim_end_matches(',').to_owned();
        if name.is_empty() || ty.is_empty() {
            continue;
        }
        fields.push(ParamField {
            name: name.to_owned(),
            ty,
        });
    }
    if fields.is_empty() {
        None
    } else {
        Some(fields)
    }
}

// ── host stitching (adapted from Concat's concat-effects shader.rs) ──

const HOST_HEAD: &str = r#"// ── the host's half of the contract (standalone wgpu host) ──
struct Frame {
    @align(16) size: vec2<f32>,
    time: f32,
    intensity: f32,
    clip_time: f32,
    mask_rotation: f32,
    mask_rect: vec4<f32>,
    // Host extras for the standalone app: 0 = ellipse, 1 = rectangle,
    // 2 = unmasked; feather is the normalized edge band.
    mask_shape: f32,
    mask_feather: f32,
    // Sub-rectangle rendering: the pass target is only the face region,
    // so fragment uv (0..1 over the target) maps back to full-frame uv
    // via uv_offset + uv * uv_scale before anything samples or draws.
    uv_offset: vec2<f32>,
    uv_scale: vec2<f32>,
    // Egg taper: narrows the coverage ellipse toward the bottom
    // (V-line jaw approximation on the host side).
    mask_taper: f32,
}

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var source_sampler: sampler;
@group(1) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(1) var<uniform> params: Params;

/// Normalized local coordinates inside `frame.mask_rect`, rotated with
/// `frame.mask_rotation`: `(0, 0)` at the mask's centre, `(-1, -1)` to
/// `(1, 1)` at its rotated bounding box.
fn mask_uv(uv: vec2<f32>) -> vec2<f32> {
    let delta_px = (uv - frame.mask_rect.xy) * frame.size;
    let c = cos(frame.mask_rotation);
    let s = sin(frame.mask_rotation);
    let rot_px = vec2<f32>(
        delta_px.x * c + delta_px.y * s,
        -delta_px.x * s + delta_px.y * c,
    );
    let half_px = max(frame.mask_rect.zw * frame.size * 0.5, vec2<f32>(1e-4));
    return rot_px / half_px;
}

/// The layer's colour at `uv`. The standalone host's texture holds
/// display-encoded 8-bit values, so this is the display space the
/// package reads; linear-space packages read the same values as-is.
fn sample(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(source, source_sampler, uv, 0.0);
}

/// A hash in 0..1 from a point and a seed (Concat's integer mix).
fn hash(p: vec2<f32>, seed: f32) -> f32 {
    var h = bitcast<u32>(p.x) ^ (bitcast<u32>(p.y) * 0x9e3779b9u) ^ (bitcast<u32>(seed) * 0x85ebca6bu);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h >> 8u) / 16777216.0;
}

/// Light into the display encoding (extended BT.1886 2.4 gamma).
fn to_display(rgb: vec3<f32>) -> vec3<f32> {
    return sign(rgb) * pow(abs(rgb), vec3<f32>(1.0 / 2.4));
}

/// The display encoding back into light.
fn from_display(encoded: vec3<f32>) -> vec3<f32> {
    return sign(encoded) * pow(abs(encoded), vec3<f32>(2.4));
}
"#;

const VERTEX: &str = r#"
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
"#;

const FRAGMENT: &str = r#"
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = frame.uv_offset + in.uv * frame.uv_scale;
    let base = textureSampleLevel(source, source_sampler, uv, 0.0);
    let treated = effect(uv);
    // Restrict to the active face region like Concat's per-effect mask:
    // full inside the shape, feathered at its edge, nothing outside.
    let m = mask_uv(uv);
    let tw = 1.0 + frame.mask_taper
        * (smoothstep(-0.4, 0.35, m.y) - 0.55 * smoothstep(0.35, 1.0, m.y));
    let em = vec2<f32>(m.x * tw, m.y);
    let q = select(length(em), max(abs(em.x), abs(em.y)), frame.mask_shape > 0.5);
    let band = max(frame.mask_feather, 0.001);
    var cov = 1.0 - smoothstep(1.0 - band, 1.0 + band, q);
    cov = select(cov, 1.0, frame.mask_shape > 1.5);
    let a = clamp(frame.intensity, 0.0, 1.0) * clamp(cov, 0.0, 1.0);
    return vec4<f32>(mix(base.rgb, treated.rgb, a), base.a);
}
"#;

// ── GPU runner ────────────────────────────────────────────────────────

struct Pipeline {
    pipeline: wgpu::RenderPipeline,
}

/// A wgpu device plus compiled package pipelines, created lazily on
/// first use (the CLI/GUI only pay for a GPU context when a custom
/// effect actually runs).
pub struct CustomRenderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: HashMap<String, Pipeline>,
}

impl CustomRenderer {
    pub fn new() -> Result<CustomRenderer, String> {
        // Vulkan/Metal/DX12 only: enumerating the GL backend panics inside
        // wgpu-hal when the GUI's own glow context already exists.
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = {
            #[cfg(target_os = "macos")]
            {
                wgpu::Backends::METAL
            }
            #[cfg(target_os = "windows")]
            {
                wgpu::Backends::DX12
            }
            #[cfg(not(any(target_os = "macos", target_os = "windows")))]
            {
                wgpu::Backends::VULKAN
            }
        };
        let instance = wgpu::Instance::new(descriptor);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|error| format!("không tìm thấy GPU adapter: {error}"))?;
        if std::env::var_os("ADD_EFFECT_DEBUG_GPU").is_some() {
            let info = adapter.get_info();
            eprintln!(
                "[gpu] adapter={} backend={:?} type={:?}",
                info.name, info.backend, info.device_type
            );
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("add-effect-test custom effects"),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|error| format!("không mở được GPU device: {error}"))?;
        Ok(CustomRenderer {
            device,
            queue,
            pipelines: HashMap::new(),
        })
    }

    fn pipeline(&mut self, package: &CustomPackage) -> Result<wgpu::RenderPipeline, String> {
        let key = format!("{}@{}", package.id, package.dir.display());
        if !self.pipelines.contains_key(&key) {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&package.id),
                    source: wgpu::ShaderSource::Wgsl(package.stitched().into()),
                });
            let pipeline = self
                .device
                .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&package.id),
                    layout: None,
                    vertex: wgpu::VertexState {
                        module: &module,
                        entry_point: Some("vs_main"),
                        compilation_options: Default::default(),
                        buffers: &[],
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &module,
                        entry_point: Some("fs_main"),
                        compilation_options: Default::default(),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: wgpu::TextureFormat::Rgba8Unorm,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                    }),
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: None,
                    multisample: wgpu::MultisampleState::default(),
                    multiview_mask: None,
                    cache: None,
                });
            if let Some(error) = pollster::block_on(scope.pop()) {
                return Err(format!(
                    "shader của package {} ({}) không biên dịch được: {error}",
                    package.id,
                    package.dir.display()
                ));
            }
            self.pipelines.insert(key.clone(), Pipeline { pipeline });
        }
        Ok(self
            .pipelines
            .get(&key)
            .expect("pipeline just inserted")
            .pipeline
            .clone())
    }

    /// Runs `package` over `frame`: once per tracked face for
    /// `track = "face"` packages, once full-frame otherwise.
    /// `opacity` scales the host intensity like the builtin effects.
    pub fn apply(
        &mut self,
        frame: &mut Frame,
        package: &CustomPackage,
        values: &BTreeMap<String, f64>,
        samples: &[TrackSample],
        geometry: &RegionGeometry,
        time_secs: f64,
        opacity: f32,
    ) -> Result<(), String> {
        let params_bytes = package.pack_params(values)?;
        let intensity = package.base_intensity(values) * opacity.clamp(0.0, 1.0);

        struct Region {
            cx: f64,
            cy: f64,
            w: f64,
            h: f64,
            rotation: f64,
            shape: f32,
        }
        let regions: Vec<Region> = if package.track.as_deref() == Some("face") {
            let (pic_w, pic_h) = (
                f64::from(frame.width().max(1)),
                f64::from(frame.height().max(1)),
            );
            let pad = 1.0 + geometry.padding.max(0.0);
            samples
                .iter()
                .map(|sample| Region {
                    cx: sample.cx,
                    cy: sample.cy,
                    w: sample.width * pad * geometry.horizontal_scale.max(0.05),
                    h: sample.height * pad * geometry.vertical_scale.max(0.05),
                    rotation: face_roll_deg(&sample.landmarks, pic_w, pic_h).to_radians()
                        + geometry.rotation_offset_deg.to_radians(),
                    shape: match geometry.shape {
                        Shape::Ellipse => 0.0,
                        Shape::Rectangle => 1.0,
                    },
                })
                .collect()
        } else {
            vec![Region {
                cx: 0.5,
                cy: 0.5,
                w: 1.0,
                h: 1.0,
                rotation: 0.0,
                shape: 2.0, // unmasked
            }]
        };

        for region in &regions {
            self.render_region(
                frame,
                package,
                &params_bytes,
                intensity,
                time_secs,
                region.cx,
                region.cy,
                region.w,
                region.h,
                region.rotation,
                region.shape,
                geometry.feather,
                geometry.taper,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn render_region(
        &mut self,
        frame: &mut Frame,
        package: &CustomPackage,
        params_bytes: &[u8],
        intensity: f32,
        time_secs: f64,
        cx: f64,
        cy: f64,
        w_frac: f64,
        h_frac: f64,
        rotation: f64,
        shape: f32,
        feather: f64,
        taper: f64,
    ) -> Result<(), String> {
        let (width, height) = (frame.width(), frame.height());
        if width == 0 || height == 0 {
            return Ok(());
        }
        let error_scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = match self.pipeline(package) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                let _ = pollster::block_on(error_scope.pop());
                return Err(error);
            }
        };
        // Rasterize only the face region into a region-sized target
        // (see `region_rect`); the fragment shader maps its uv back to
        // full-frame coordinates via the frame block's uv_offset/scale.
        let (rx0, ry0, rw, rh) = region_rect(width, height, cx, cy, w_frac, h_frac, rotation);
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let make_texture = |usage: wgpu::TextureUsages| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("custom effect IO"),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage,
                view_formats: &[],
            })
        };
        let source_tex =
            make_texture(wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST);
        let out_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("custom effect region"),
            size: wgpu::Extent3d {
                width: rw,
                height: rh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &source_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            frame.pixels(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            extent,
        );
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("custom effect sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // Frame uniform: Concat's layout plus our mask_shape/mask_feather.
        // The struct is 72 bytes; wgpu wants the binding size rounded up
        // to a multiple of 16.
        let mut frame_bytes = vec![0u8; 80];
        let put_f32 = |bytes: &mut [u8], offset: usize, value: f32| {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        };
        // Concat's Frame layout (see concat-render gpu.rs frame_block):
        // size(0,4) time(8) intensity(12) clip_time(16) mask_rotation(20),
        // pad(24,28), mask_rect(32..48), then our host extras.
        put_f32(&mut frame_bytes, 0, width as f32);
        put_f32(&mut frame_bytes, 4, height as f32);
        put_f32(&mut frame_bytes, 8, time_secs as f32);
        put_f32(&mut frame_bytes, 12, intensity);
        put_f32(&mut frame_bytes, 16, time_secs as f32); // clip_time
        put_f32(&mut frame_bytes, 20, rotation as f32);
        for (i, component) in [cx, cy, w_frac, h_frac].iter().enumerate() {
            put_f32(&mut frame_bytes, 32 + i * 4, *component as f32);
        }
        put_f32(&mut frame_bytes, 48, shape);
        put_f32(&mut frame_bytes, 52, feather as f32);
        put_f32(&mut frame_bytes, 56, rx0 as f32 / width as f32);
        put_f32(&mut frame_bytes, 60, ry0 as f32 / height as f32);
        put_f32(&mut frame_bytes, 64, rw as f32 / width as f32);
        put_f32(&mut frame_bytes, 68, rh as f32 / height as f32);
        put_f32(&mut frame_bytes, 72, taper as f32);
        if std::env::var_os("ADD_EFFECT_DEBUG_GPU").is_some() {
            let read_f32 =
                |off: usize| f32::from_le_bytes(frame_bytes[off..off + 4].try_into().unwrap());
            eprintln!(
                "[gpu-debug] {} params[0..4]={:?} frame size=({},{}) intensity={} clip_time={} rotation_rad={} mask_rect=({},{},{},{}) shape={} feather={}",
                package.id,
                params_bytes[0..4].iter().map(|b| *b).collect::<Vec<u8>>(),
                read_f32(0),
                read_f32(4),
                read_f32(12),
                read_f32(16),
                read_f32(20),
                read_f32(32),
                read_f32(36),
                read_f32(40),
                read_f32(44),
                read_f32(48),
                read_f32(52),
            );
        }
        let frame_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("custom effect frame"),
            size: frame_bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&frame_buffer, 0, &frame_bytes);
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("custom effect params"),
            size: params_bytes.len().max(16) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&params_buffer, 0, params_bytes);

        let source_bindings = pipeline.get_bind_group_layout(0);
        let source_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom effect source"),
            layout: &source_bindings,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &source_tex.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let uniform_bindings = pipeline.get_bind_group_layout(1);
        let uniform_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom effect uniforms"),
            layout: &uniform_bindings,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: frame_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params_buffer.as_entire_binding(),
                },
            ],
        });

        let pitch = align_up(rw as usize * 4, 256);
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("custom effect readback"),
            size: (pitch * rh as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("custom effect"),
            });
        {
            let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("custom effect pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &out_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &source_group, &[]);
            pass.set_bind_group(1, &uniform_group, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &out_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch as u32),
                    rows_per_image: Some(rh),
                },
            },
            wgpu::Extent3d {
                width: rw,
                height: rh,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([encoder.finish()]);
        if let Some(error) = pollster::block_on(error_scope.pop()) {
            return Err(format!(
                "custom effect {}: GPU validation: {error}",
                package.id
            ));
        }

        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let mut mapped = false;
        for _ in 0..200 {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_millis(100)),
            });
            match rx.try_recv() {
                Ok(Ok(())) => {
                    mapped = true;
                    break;
                }
                Ok(Err(error)) => {
                    return Err(format!(
                        "custom effect {}: đọc GPU lỗi: {error}",
                        package.id
                    ));
                }
                Err(mpsc::TryRecvError::Empty) => continue,
                Err(mpsc::TryRecvError::Disconnected) => break,
            }
        }
        if !mapped {
            return Err(format!(
                "custom effect {}: GPU không phản hồi khi đọc kết quả",
                package.id
            ));
        }
        let data = slice
            .get_mapped_range()
            .map_err(|_| format!("custom effect {}: không đọc được kết quả GPU", package.id))?;
        let region_row_bytes = rw as usize * 4;
        let frame_row_bytes = width as usize * 4;
        let region_offset = |row: usize| (ry0 as usize + row) * frame_row_bytes + rx0 as usize * 4;
        if std::env::var_os("ADD_EFFECT_DEBUG_GPU").is_some() {
            let mut differing = 0usize;
            for row in 0..rh as usize {
                let src_row = &data[row * pitch..row * pitch + region_row_bytes];
                let start = region_offset(row);
                let dst_row = &frame.pixels()[start..start + region_row_bytes];
                differing += src_row.iter().zip(dst_row).filter(|(a, b)| a != b).count();
            }
            eprintln!(
                "[gpu-debug] {} differing bytes after render: {differing} (region {rw}x{rh} of {width}x{height})",
                package.id
            );
        }
        let pixels = frame.pixels_mut();
        for row in 0..rh as usize {
            let src_row = &data[row * pitch..row * pitch + region_row_bytes];
            let start = region_offset(row);
            pixels[start..start + region_row_bytes].copy_from_slice(src_row);
        }
        drop(data);
        readback.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI_MANIFEST: &str = r#"
format = 2

[effect]
id = "test.mini"
name = "Mini"
version = 1
kind = "effect"
track = "face"

[[param]]
key = "amount"
label = "Amount"
min = 0
max = 100
default = 50

[[param]]
key = "tint"
label = "Tint"
type = "color"
default = 4294902015

[wgsl]
entry = "effect.wgsl"
space = "display"
"#;

    const MINI_BODY: &str = r#"
struct Params {
    amount: f32,
    tint: vec4<f32>,
}
fn effect(uv: vec2<f32>) -> vec4<f32> { return params.tint; }
"#;

    #[test]
    fn parses_manifest_and_params_struct() {
        let package = parse_package(PathBuf::from("/tmp/mini"), MINI_MANIFEST, MINI_BODY)
            .expect("synthetic package parses");
        assert_eq!(package.id, "test.mini");
        assert_eq!(package.track.as_deref(), Some("face"));
        assert_eq!(package.space, Space::Display);
        assert_eq!(
            package.fields,
            vec![
                ParamField {
                    name: "amount".into(),
                    ty: "f32".into()
                },
                ParamField {
                    name: "tint".into(),
                    ty: "vec4<f32>".into()
                },
            ]
        );
        let values = package.default_values();
        assert_eq!(values["amount"], 50.0);
    }

    #[test]
    fn packs_params_with_uniform_alignment() {
        let package = parse_package(PathBuf::from("/tmp/mini"), MINI_MANIFEST, MINI_BODY)
            .expect("synthetic package parses");
        let bytes = package
            .pack_params(&package.default_values())
            .expect("packs");
        // amount f32 at 0, padding to tint vec4 at 16, total rounded to 32.
        assert_eq!(bytes.len(), 32);
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 50.0);
        // 4294902015 = 0xFFFF00FF -> (r,g,b,a) = (1, 1, 0, 1)
        let tint: Vec<f32> = (0..4)
            .map(|i| f32::from_le_bytes(bytes[16 + i * 4..20 + i * 4].try_into().unwrap()))
            .collect();
        assert_eq!(tint, vec![1.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn rejects_unsupported_space_and_missing_wgsl() {
        let log_manifest = MINI_MANIFEST.replace("display", "log");
        assert!(parse_package(PathBuf::from("/tmp/mini"), &log_manifest, MINI_BODY).is_err());
        let no_wgsl = "format = 2\n\n[effect]\nid = \"x.y\"\nname = \"Y\"\n";
        assert!(parse_package(PathBuf::from("/tmp/mini"), no_wgsl, MINI_BODY).is_err());
    }
}
