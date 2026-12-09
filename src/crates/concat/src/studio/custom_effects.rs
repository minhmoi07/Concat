// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Importing and deleting custom user effect packages under `<config>/effects/`.
//!
//! Supports importing either a single effect package folder (containing
//! `effect.toml`) or an effect pack folder containing multiple package
//! subfolders, validating each package before installing and hot-reloading
//! the catalogue via [`Studio::reload_packages`].

use std::path::{Path, PathBuf};

use concat_effects::{Catalogue, Package, package_folders};

use super::*;

/// Wires the `CustomEffects` Slint global callbacks into `Shell`'s `Studio`.
pub fn wire(app: &App) {
    let custom = app.global::<CustomEffects>();
    custom.on_import_packages(Studio::import_effect_packages);
    custom.on_remove_package(|id| {
        crate::host::Shell::with(|shell, app| {
            shell.studio.borrow_mut().remove_effect_package(id.as_str());
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
}

impl Studio {
    /// Opens a native folder picker (with the studio unborrowed) so the user
    /// can select either a single effect package folder or a pack folder
    /// containing multiple effect packages.
    pub fn import_effect_packages() {
        crate::host::after_dialog(
            || crate::platform::pick_folder("Import Effect Package or Pack Folder", ""),
            |studio, _, _, folder| studio.import_effect_folder(&folder),
        );
    }

    /// Validates and installs one package folder or a pack of package folders
    /// into `AppDirs::effects()`, then hot-reloads the catalogue.
    pub fn import_effect_folder(&mut self, picked: &Path) {
        let candidates = discover_packages(picked);
        if candidates.is_empty() {
            self.notify(
                "No effect.toml found in the selected folder or its subfolders",
                true,
            );
            return;
        }

        let effects_dir = self.host.dirs.effects();
        if let Err(error) = std::fs::create_dir_all(&effects_dir) {
            self.notify(
                &format!(
                    "Could not create effects folder {}: {error}",
                    effects_dir.display()
                ),
                true,
            );
            return;
        }

        let mut imported = 0usize;
        let mut errors: Vec<String> = Vec::new();
        for src in candidates {
            match install_package(&effects_dir, &src) {
                Ok(id) => {
                    self.look_art.borrow_mut().remove(&id);
                    imported += 1;
                }
                Err(error) => errors.push(error),
            }
        }

        if imported == 0 {
            let reason = errors
                .first()
                .map(String::as_str)
                .unwrap_or("invalid effect package");
            self.notify(&format!("Could not import effect: {reason}"), true);
            return;
        }

        let failed = self.reload_packages(false);
        if failed > 0 {
            return;
        }
        if !errors.is_empty() {
            self.warn(&format!(
                "Imported {imported} {}, {} skipped ({})",
                if imported == 1 { "effect" } else { "effects" },
                errors.len(),
                errors[0]
            ));
        } else {
            self.notify(
                &format!(
                    "Imported {imported} custom {}",
                    if imported == 1 { "effect" } else { "effects" }
                ),
                false,
            );
        }
    }

    /// Permanently deletes a user-installed custom effect package from
    /// `AppDirs::effects()` and reloads the catalogue. Built-in packages are
    /// never removed.
    pub fn remove_effect_package(&mut self, id: &str) {
        let Some(package) = Catalogue::builtin().get(id) else {
            return;
        };
        let Some(folder) = package.folder.clone() else {
            self.notify("Built-in effects cannot be deleted", true);
            return;
        };
        let name = package.manifest.effect.name.clone();
        let pkg_id = package.id().to_owned();

        let effects_root = match self.host.dirs.effects().canonicalize() {
            Ok(root) => root,
            Err(error) => {
                self.notify(&format!("Could not locate effects folder: {error}"), true);
                return;
            }
        };
        let target = match folder.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                self.notify(&format!("Could not locate effect folder: {error}"), true);
                return;
            }
        };
        if !target.starts_with(&effects_root) || target == effects_root {
            self.notify(
                "Refused to delete folder outside custom effects directory",
                true,
            );
            return;
        }

        if let Err(error) = std::fs::remove_dir_all(&target) {
            self.notify(&format!("Could not delete \"{name}\": {error}"), true);
            return;
        }

        self.look_art.borrow_mut().remove(&pkg_id);
        self.prefs.favourites.retain(|fav| fav != &pkg_id);
        self.prefs.save(&self.host.dirs);
        self.reload_packages(false);
        self.notify(&format!("Deleted custom effect \"{name}\""), false);
    }
}

/// Returns `[picked]` if `picked` itself contains `effect.toml`, otherwise
/// lists immediate subfolders containing `effect.toml`.
fn discover_packages(picked: &Path) -> Vec<PathBuf> {
    if picked.join("effect.toml").is_file() {
        return vec![picked.to_path_buf()];
    }
    package_folders(picked).unwrap_or_default()
}

/// Validates `src` as a user effect package and copies it into
/// `effects_dir/<id>/`. Replaces any existing user package with the same id.
fn install_package(effects_dir: &Path, src: &Path) -> Result<String, String> {
    let package = Package::from_folder(src).map_err(|error| error.to_string())?;
    let id = package.id().to_owned();
    if id.starts_with("concat.") {
        return Err(format!(
            "{id}: user packages must use an author.name id (not `concat.`)"
        ));
    }
    if id.contains('/') || id.contains('\\') || id.contains("..") {
        return Err(format!("{id}: invalid package id"));
    }
    if Catalogue::builtin()
        .get(&id)
        .is_some_and(|existing| existing.folder.is_none())
    {
        return Err(format!("{id}: collides with a built-in package"));
    }

    let dest = effects_dir.join(&id);
    if dest.exists() {
        // Avoid self-copy if user picked the already-installed folder inside `effects_dir`.
        if src
            .canonicalize()
            .ok()
            .zip(dest.canonicalize().ok())
            .is_some_and(|(a, b)| a == b)
        {
            return Ok(id);
        }
        std::fs::remove_dir_all(&dest)
            .map_err(|error| format!("could not replace {}: {error}", dest.display()))?;
    }
    copy_dir_recursive(src, &dest)?;
    Ok(id)
}

/// Recursively copies plain files and subdirectories from `src` to `dst`,
/// skipping symlinks and hidden dotfiles (`.git`, `.DS_Store`, etc.).
fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst)
        .map_err(|error| format!("could not create {}: {error}", dst.display()))?;
    let entries = std::fs::read_dir(src)
        .map_err(|error| format!("could not read {}: {error}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|error| format!("could not read entry: {error}"))?;
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let kind = entry
            .file_type()
            .map_err(|error| format!("could not inspect {}: {error}", entry.path().display()))?;
        let from = entry.path();
        let to = dst.join(&name);
        if kind.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if kind.is_file() {
            std::fs::copy(&from, &to)
                .map_err(|error| format!("could not copy {}: {error}", from.display()))?;
        }
    }
    Ok(())
}
