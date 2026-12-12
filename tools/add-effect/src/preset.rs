// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors
//!
//! Auto-saved GUI effect-stack preset (one preset, TOML on disk).
//!
//! The GUI saves the whole effect stack (builtin kinds + custom package
//! folders + per-effect size/opacity/enabled/values, plus the global
//! "effects enabled" switch) to a preset file whenever it changes, and
//! loads it back on startup. Format is plain TOML so it stays readable
//! and hand-editable:
//!
//! ```toml
//! effects_enabled = true
//!
//! [[effect]]
//! kind = "pixelate"
//! size = 20
//! opacity = 1.0
//! enabled = true
//!
//! [[effect]]
//! kind = "custom"
//! package_dir = "/path/to/custom.white-paper-face"
//! size = 0
//! opacity = 1.0
//! enabled = true
//!
//! [effect.values]
//! amount = 100
//! ```

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::custom::load_package;
use crate::mosaic::{EffectKind, FaceEffect};

/// A preset as loaded from disk: the stack plus any non-fatal problems
/// (e.g. a custom package folder that no longer exists — that entry is
/// skipped, the rest of the stack still loads).
pub struct LoadedPreset {
    pub effects_enabled: bool,
    pub effects: Vec<FaceEffect>,
    pub warnings: Vec<String>,
}

/// Where the preset lives: `$ADD_EFFECT_GUI_PRESET` wins, then an
/// existing `./effects-preset.json` in the working directory (project
/// local preset), otherwise `$XDG_CONFIG_HOME/add-effect/` (or
/// `~/.config/add-effect/`), falling back to the working directory.
pub fn preset_path() -> PathBuf {
    if let Ok(path) = std::env::var("ADD_EFFECT_GUI_PRESET") {
        if !path.trim().is_empty() {
            return PathBuf::from(path);
        }
    }
    let local = PathBuf::from("effects-preset.json");
    if local.exists() {
        return local;
    }
    match config_dir() {
        Some(dir) => dir.join("add-effect").join("effects-preset.json"),
        None => local,
    }
}

fn config_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            return Some(PathBuf::from(xdg));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return Some(PathBuf::from(home).join(".config"));
        }
    }
    None
}

/// Serializes the stack to the preset TOML text.
pub fn preset_to_toml(effects_enabled: bool, effects: &[FaceEffect]) -> String {
    let mut out =
        String::from("# Add Effect — preset stack effect (GUI tự lưu khi sửa, sửa tay được)\n");
    out.push_str(&format!("effects_enabled = {effects_enabled}\n"));
    for effect in effects {
        out.push_str("\n[[effect]]\n");
        match &effect.kind {
            EffectKind::Custom(package) => {
                out.push_str("kind = \"custom\"\n");
                out.push_str(&format!(
                    "package_dir = {}\n",
                    toml_string(&package.dir.to_string_lossy())
                ));
            }
            builtin => {
                out.push_str(&format!("kind = {}\n", toml_string(&builtin.cli_name())));
            }
        }
        out.push_str(&format!("size = {}\n", effect.size));
        out.push_str(&format!("opacity = {}\n", effect.opacity));
        out.push_str(&format!("enabled = {}\n", effect.enabled));
        if !effect.values.is_empty() {
            out.push_str("\n[effect.values]\n");
            for (key, value) in &effect.values {
                out.push_str(&format!("{} = {value}\n", toml_key(key)));
            }
        }
    }
    out
}

/// Saves the stack to `path`, creating parent directories as needed.
pub fn save_preset_to(
    path: &Path,
    effects_enabled: bool,
    effects: &[FaceEffect],
) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("tạo thư mục {}: {error}", parent.display()))?;
        }
    }
    std::fs::write(path, preset_to_toml(effects_enabled, effects))
        .map_err(|error| format!("ghi {}: {error}", path.display()))
}

/// Loads the preset at `path`: `Ok(None)` when the file does not exist,
/// `Err` when it exists but cannot be parsed at all.
pub fn load_preset_from(path: &Path) -> Result<Option<LoadedPreset>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("đọc {}: {error}", path.display()))?;
    let root: toml::Table = text
        .parse()
        .map_err(|error| format!("{} không hợp lệ: {error}", path.display()))?;
    let effects_enabled = root
        .get("effects_enabled")
        .and_then(toml::Value::as_bool)
        .unwrap_or(true);
    let mut effects = Vec::new();
    let mut warnings = Vec::new();
    let entries = root
        .get("effect")
        .and_then(toml::Value::as_array)
        .cloned()
        .unwrap_or_default();
    for (index, entry) in entries.iter().enumerate() {
        let table = match entry.as_table() {
            Some(table) => table,
            None => {
                warnings.push(format!("effect #{} không phải bảng, bỏ qua", index + 1));
                continue;
            }
        };
        let kind_text = table
            .get("kind")
            .and_then(toml::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let size = table
            .get("size")
            .and_then(toml::Value::as_integer)
            .unwrap_or(0)
            .max(0) as u32;
        let opacity = table
            .get("opacity")
            .and_then(value_as_f64)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0) as f32;
        let enabled = table
            .get("enabled")
            .and_then(toml::Value::as_bool)
            .unwrap_or(true);
        let mut values = BTreeMap::new();
        if let Some(table_values) = table.get("values").and_then(toml::Value::as_table) {
            for (key, value) in table_values {
                if let Some(number) = value_as_f64(value) {
                    values.insert(key.clone(), number);
                }
            }
        }
        let built = if kind_text == "custom" {
            let dir_text = table
                .get("package_dir")
                .and_then(toml::Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if dir_text.is_empty() {
                warnings.push(format!(
                    "effect #{} là custom nhưng thiếu package_dir, bỏ qua",
                    index + 1
                ));
                continue;
            }
            match load_package(Path::new(&dir_text)) {
                Ok(package) => {
                    let known: Vec<String> = package
                        .params
                        .iter()
                        .map(|param| param.key.clone())
                        .collect();
                    let mut effect = FaceEffect::custom(Arc::new(package));
                    for (key, value) in values {
                        if known.contains(&key) {
                            effect.values.insert(key, value);
                        }
                    }
                    Some(effect)
                }
                Err(error) => {
                    warnings.push(format!(
                        "effect #{} custom {} nạp lỗi ({error}), bỏ qua",
                        index + 1,
                        dir_text
                    ));
                    None
                }
            }
        } else {
            match EffectKind::parse(&kind_text) {
                Ok(kind) => {
                    let mut effect = FaceEffect::new(kind);
                    effect.values = values;
                    Some(effect)
                }
                Err(error) => {
                    warnings.push(format!("effect #{} bỏ qua: {error}", index + 1));
                    None
                }
            }
        };
        if let Some(mut effect) = built {
            effect.size = size;
            effect.opacity = opacity;
            effect.enabled = enabled;
            effects.push(effect);
        }
    }
    Ok(Some(LoadedPreset {
        effects_enabled,
        effects,
        warnings,
    }))
}

fn value_as_f64(value: &toml::Value) -> Option<f64> {
    match value {
        toml::Value::Float(number) => Some(*number),
        toml::Value::Integer(number) => Some(*number as f64),
        _ => None,
    }
}

fn toml_string(text: &str) -> String {
    // Rust's Debug string escaping matches TOML basic strings closely
    // enough for the paths/ids this preset stores.
    format!("{text:?}")
}

fn toml_key(key: &str) -> String {
    if !key.is_empty()
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        key.to_owned()
    } else {
        toml_string(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mosaic::EffectKind;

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

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "add-effect-preset-test-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn builtin_stack_roundtrips_through_toml() {
        let dir = temp_dir("builtin");
        let path = dir.join("preset.toml");
        let pixelate = FaceEffect {
            kind: EffectKind::Pixelate,
            size: 20,
            opacity: 0.5,
            enabled: false,
            values: BTreeMap::new(),
        };
        let blur = FaceEffect::new(EffectKind::Blur);
        save_preset_to(&path, false, &[pixelate.clone(), blur.clone()]).expect("save preset");
        let loaded = load_preset_from(&path)
            .expect("load preset")
            .expect("preset exists");
        assert!(!loaded.effects_enabled);
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        assert_eq!(loaded.effects, vec![pixelate, blur]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_stack_roundtrips_through_toml() {
        let dir = temp_dir("custom");
        let pkg_dir = dir.join("pkg");
        std::fs::create_dir_all(&pkg_dir).expect("pkg dir");
        std::fs::write(pkg_dir.join("effect.toml"), MINI_MANIFEST).expect("manifest");
        std::fs::write(pkg_dir.join("effect.wgsl"), MINI_BODY).expect("wgsl");
        let package = load_package(&pkg_dir).expect("mini package loads");
        let mut custom = FaceEffect::custom(Arc::new(package));
        custom.opacity = 0.25;
        custom.values.insert("amount".to_owned(), 73.0);
        custom.values.insert("unknown_key".to_owned(), 3.0);
        let path = dir.join("preset.toml");
        save_preset_to(&path, true, &[custom]).expect("save preset");
        let loaded = load_preset_from(&path)
            .expect("load preset")
            .expect("preset exists");
        assert_eq!(loaded.effects.len(), 1);
        let effect = &loaded.effects[0];
        assert!(matches!(effect.kind, EffectKind::Custom(_)));
        assert_eq!(effect.opacity, 0.25);
        assert_eq!(effect.values["amount"], 73.0);
        // Unknown keys are dropped on load; declared defaults survive.
        assert!(!effect.values.contains_key("unknown_key"));
        assert!(effect.values.contains_key("tint"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_file_is_none_and_garbage_is_error() {
        let dir = temp_dir("missing");
        assert!(load_preset_from(&dir.join("nope.toml"))
            .expect("missing loads")
            .is_none());
        let path = dir.join("bad.toml");
        std::fs::write(&path, "not [= valid toml").expect("write garbage");
        assert!(load_preset_from(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
