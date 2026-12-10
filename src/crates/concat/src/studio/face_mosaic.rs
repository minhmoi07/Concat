// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 Concat contributors

//! Studio controller for Auto Face Mosaic.
//!
//! Runs face detection/tracking on a background worker via
//! [`concat_host::FaceMosaicService`] and commits the resulting per-face
//! keyframed `MaskMode::None` masks + `concat.pixelate` effects in a single
//! `Command::UpdateClip` transaction (one Undo/Redo step).

use std::collections::HashSet;

use concat_core::Halt;
use concat_doc::model::{Animated, Effect, EffectId, Entry, Mask, MaskId, MaskShape, MaskSource};
use concat_host::face_mosaic::{DEFAULT_SAMPLE_FPS, Progress as FaceProgress};
use concat_host::{FaceMosaicRequest, FaceMosaicResult};
use concat_vision::face_mosaic::{
    ClipMaskGeometry, FACE_MASK_PREFIX, FaceSelectionMode, TrackConfig, build_face_masks,
};

use super::*;

/// UI state owned by [`Studio`] for the Auto Face Mosaic section.
pub struct FaceMosaicState {
    /// Whether a background detection job is currently running.
    pub busy: bool,
    /// True while downloading the YuNet ONNX model on first use.
    pub fetching: bool,
    /// Current download or analysis fraction `0..=1`.
    pub progress: f32,
    /// All faces vs. largest face only.
    pub mode: FaceSelectionMode,
    /// Pixelate tile size in pixels (`2..=64`).
    pub block_size: f64,
    /// Padding fraction added around each face box (`0..=0.6`).
    pub padding: f64,
    /// Mask edge feather (`0..=0.5`).
    pub feather: f64,
    /// Shape (`MaskShape::Circle` for ellipse, `MaskShape::Rectangle` for box).
    pub shape: MaskShape,
}

impl Default for FaceMosaicState {
    fn default() -> Self {
        FaceMosaicState {
            busy: false,
            fetching: false,
            progress: 0.0,
            mode: FaceSelectionMode::All,
            block_size: 16.0,
            padding: 0.18,
            feather: 0.04,
            shape: MaskShape::Circle,
        }
    }
}

fn is_auto_face_mask(mask: &Mask) -> bool {
    mask.name.starts_with(FACE_MASK_PREFIX)
}

fn is_riding_shape_mask(mask: &Mask) -> bool {
    matches!(
        &mask.source,
        MaskSource::Shape { shape, .. } if !matches!(shape, MaskShape::Unknown(_))
    ) && !matches!(mask.mode, concat_doc::model::MaskMode::Unknown(_))
}

fn auto_face_mask_indices(clip: &Item) -> Vec<usize> {
    clip.masks
        .iter()
        .filter_map(Entry::known)
        .filter(|m| is_riding_shape_mask(m))
        .enumerate()
        .filter_map(|(idx, m)| is_auto_face_mask(m).then_some(idx))
        .collect()
}

/// Returns `true` when `package_id` declares `track = "face"` in `effect.toml`.
pub(crate) fn is_face_tracked_package(package_id: &str) -> bool {
    concat_effects::Catalogue::builtin()
        .get(package_id)
        .is_some_and(|pkg| pkg.manifest.effect.track == Some(concat_effects::TrackTarget::Face))
}

fn placeholder_effect_id(n: u64) -> EffectId {
    format!("fx{}", n.max(1))
        .parse()
        .expect("valid placeholder effect id")
}

/// Wires the `FaceMosaic` Slint global callbacks into `Shell`'s `Studio`.
pub fn wire(app: &App) {
    let fm = app.global::<FaceMosaic>();
    fm.on_detect(|| {
        crate::host::Shell::with(|shell, app| {
            shell.studio.borrow_mut().face_mosaic_detect();
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
    fm.on_cancel(|| {
        crate::host::Shell::with(|shell, app| {
            shell.studio.borrow_mut().face_mosaic_cancel();
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
    fm.on_clear(|| {
        crate::host::Shell::with(|shell, app| {
            shell.studio.borrow_mut().face_mosaic_clear();
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
    fm.on_set_mode(|mode| {
        crate::host::Shell::with(|shell, app| {
            shell.studio.borrow_mut().face_mosaic_set_mode(mode);
            shell.studio.borrow().publish_face_mosaic(&app);
        });
    });
    fm.on_set_block_size(|size| {
        crate::host::Shell::with(|shell, app| {
            shell
                .studio
                .borrow_mut()
                .face_mosaic_set_block_size(f64::from(size));
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
    fm.on_set_padding(|padding| {
        crate::host::Shell::with(|shell, app| {
            shell
                .studio
                .borrow_mut()
                .face_mosaic_set_padding(f64::from(padding));
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
    fm.on_set_feather(|feather| {
        crate::host::Shell::with(|shell, app| {
            shell
                .studio
                .borrow_mut()
                .face_mosaic_set_feather(f64::from(feather));
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
    fm.on_set_shape(|shape| {
        crate::host::Shell::with(|shell, app| {
            shell.studio.borrow_mut().face_mosaic_set_shape(shape);
            shell.studio.borrow().publish(&app, &shell.models);
        });
    });
}

impl Studio {
    /// Returns the first selected visual clip (`Video` or `Image`), if any.
    fn face_mosaic_target(&self) -> Option<(String, ItemId, &Item)> {
        let id = self.edit_targets().into_iter().next()?;
        let item_id = doc_view::parse::<ItemId>(&id)?;
        let clip = self.clip(&id)?;
        let kind = self.kind(clip);
        matches!(kind, Kind::Video | Kind::Image).then_some((id, item_id, clip))
    }

    /// Returns the selected visual clip, or — when nothing is selected — the
    /// topmost visible `Video`/`Image` clip covering `at_seconds`.
    fn face_target_or_at(&self, at_seconds: Option<f64>) -> Option<(String, ItemId, &Item)> {
        if let Some(selected) = self.face_mosaic_target() {
            return Some(selected);
        }
        let at = at_seconds?;
        for lane_id in doc_view::lanes(self.doc()).into_iter().rev() {
            if doc_view::lane(self.doc(), lane_id).is_some_and(|lane| !lane.visible) {
                continue;
            }
            for (item_id, clip) in doc_view::on_lane(self.doc(), lane_id) {
                if !matches!(self.kind(clip), Kind::Video | Kind::Image) {
                    continue;
                }
                let start = doc_view::start_s(clip);
                let end = doc_view::end_s(clip);
                if at >= start - 1e-6 && at <= end + 1e-6 {
                    return Some((item_id.to_string(), item_id, clip));
                }
            }
        }
        None
    }

    /// Returns `(lane_index, clip_start_secs, auto_face_mask_indices)` for the
    /// active visual clip when it already carries YuNet `Auto Face` masks.
    /// Used so single-click audition previews of `track = "face"` effects stay
    /// constrained strictly inside the detected face masks.
    pub(crate) fn face_audition_target(&self) -> Option<(usize, f64, Vec<usize>)> {
        let (_, _, clip) = self.face_target_or_at(Some(f64::from(self.preview_time().max(0.0))))?;
        let mask_indices = auto_face_mask_indices(clip);
        if mask_indices.is_empty() {
            return None;
        }
        let lane_index = doc_view::lanes(self.doc())
            .iter()
            .position(|lane| *lane == clip.lane)?;
        Some((lane_index, doc_view::start_s(clip), mask_indices))
    }

    /// Publishes current Auto Face Mosaic state to the `FaceMosaic` global.
    pub fn publish_face_mosaic(&self, app: &App) {
        let fm = app.global::<FaceMosaic>();
        let face_count = self
            .face_mosaic_target()
            .map(|(_, _, clip)| {
                clip.masks
                    .iter()
                    .filter_map(Entry::known)
                    .filter(|m| is_auto_face_mask(m))
                    .count() as i32
            })
            .unwrap_or(0);
        fm.set_busy(self.face_mosaic.busy);
        fm.set_fetching(self.face_mosaic.fetching);
        fm.set_progress(self.face_mosaic.progress);
        fm.set_face_count(face_count);
        fm.set_mode(match self.face_mosaic.mode {
            FaceSelectionMode::All => 0,
            FaceSelectionMode::LargestOnly => 1,
        });
        fm.set_block_size(self.face_mosaic.block_size as f32);
        fm.set_padding(self.face_mosaic.padding as f32);
        fm.set_feather(self.face_mosaic.feather as f32);
        fm.set_shape(match self.face_mosaic.shape {
            MaskShape::Rectangle => 1,
            _ => 0,
        });
    }

    /// Applies a face-tracked effect package (`track = "face"` in `effect.toml`)
    /// to the selected clip (or the topmost visual clip at `at_seconds` when
    /// none is selected). Reuses existing `Auto Face` masks immediately when
    /// present; otherwise runs YuNet face tracking in the background and binds
    /// the effect once detection finishes.
    pub fn apply_face_tracked_effect(&mut self, package_id: &str) {
        self.apply_face_tracked_effect_at(package_id, Some(f64::from(self.playhead.max(0.0))));
    }

    /// [`Self::apply_face_tracked_effect`] with an explicit timeline fallback
    /// instant `at_seconds` (for double-click, `+`, or drag-and-drop).
    pub fn apply_face_tracked_effect_at(&mut self, package_id: &str, at_seconds: Option<f64>) {
        self.audition = None;
        let Some((clip_id, item_id, clip)) = self.face_target_or_at(at_seconds) else {
            self.notify("Select a video or image clip first", true);
            return;
        };
        let existing_face_masks: Vec<MaskId> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .filter(|m| is_auto_face_mask(m))
            .map(|m| m.id)
            .collect();
        let needs_select = self.face_mosaic_target().is_none();
        let existing_effects = if existing_face_masks.is_empty() {
            None
        } else {
            let face_mask_set: HashSet<MaskId> = existing_face_masks.iter().copied().collect();
            Some(
                clip.effects
                    .iter()
                    .filter_map(Entry::known)
                    .filter(|e| {
                        !(e.package == package_id
                            && e.mask.is_some_and(|mid| face_mask_set.contains(&mid)))
                    })
                    .cloned()
                    .collect::<Vec<_>>(),
            )
        };
        if needs_select {
            self.selection = vec![clip_id];
        }
        let Some(mut effects) = existing_effects else {
            self.face_mosaic_detect_for(package_id);
            return;
        };

        let count = existing_face_masks.len();
        for (idx, mask_id) in existing_face_masks.into_iter().enumerate() {
            let mut effect = Effect::new(placeholder_effect_id(900_001 + idx as u64), package_id);
            effect.mask = Some(mask_id);
            if package_id == "concat.pixelate" {
                effect.params.insert(
                    "size".to_owned(),
                    Animated::fixed(Some(self.face_mosaic.block_size.clamp(2.0, 64.0))),
                );
            }
            effects.push(effect);
        }

        self.apply(Command::UpdateClip {
            item: item_id,
            patch: ItemPatch {
                effects: Some(effects),
                ..ItemPatch::default()
            },
        });
        self.request_preview();
        self.inspector_jump = (self.inspector_jump.0 + 1, "Effects", "Effects");
        let label = concat_effects::Catalogue::builtin()
            .get(package_id)
            .map(|pkg| pkg.manifest.effect.name.clone())
            .unwrap_or_else(|| package_id.to_owned());
        self.notify(
            &format!(
                "Applied {label} to {count} {}",
                if count == 1 { "face" } else { "faces" }
            ),
            false,
        );
    }

    /// Starts background face detection and tracking for the selected clip,
    /// binding `concat.pixelate` to each detected face.
    pub fn face_mosaic_detect(&mut self) {
        self.face_mosaic_detect_for("concat.pixelate");
    }

    /// Starts background face detection and tracking for the selected clip and
    /// binds `package_id` to each detected face mask.
    fn face_mosaic_detect_for(&mut self, package_id: &str) {
        if self.face_mosaic.busy || self.host.face_mosaic.is_busy() {
            return;
        }
        let Some((clip_id, item_id, clip)) = self.face_mosaic_target() else {
            self.notify("Select a video or image clip first", true);
            return;
        };
        let Some(media) = doc_view::media_of(self.doc(), clip) else {
            self.notify("Selected clip has no media file", true);
            return;
        };
        let package_id = package_id.to_owned();
        let still = self.kind(clip) == Kind::Image;
        let media_size = media
            .size
            .map(|s| (s.width.get(), s.height.get()))
            .unwrap_or((0, 0));
        let source_start = doc_view::in_point_s(clip);
        let speed = doc_view::speed(clip).max(0.0625);
        let source_duration = doc_view::covered(clip).map_or_else(
            || doc_view::len_s(clip) * speed,
            |(_, span)| doc_view::dur_secs(span).abs(),
        );
        let crop = clip
            .picture
            .crop
            .map_or([0.0; 4], |c| [c.left, c.top, c.right, c.bottom]);
        let request = FaceMosaicRequest {
            media_path: media.path.clone(),
            media_size,
            still,
            source_start,
            source_duration,
            sample_fps: DEFAULT_SAMPLE_FPS,
            crop,
            flip_h: clip.picture.flip_h,
            flip_v: clip.picture.flip_v,
            config: TrackConfig {
                selection: self.face_mosaic.mode,
                ..TrackConfig::default()
            },
        };

        let clip_offset = clip.offset;
        let clip_len = clip.len;
        let padding = self.face_mosaic.padding;
        let feather = self.face_mosaic.feather;
        let shape = self.face_mosaic.shape.clone();
        let block_size = self.face_mosaic.block_size;

        self.face_mosaic.busy = true;
        self.face_mosaic.fetching = false;
        self.face_mosaic.progress = 0.0;

        let service = Arc::clone(&self.host.face_mosaic);
        let epoch = crate::host::project_epoch();
        spawn_long_in_project(
            move || {
                let mut last = (false, -1.0f32);
                let result = service.analyse(&request, &mut |step| {
                    let now = match step {
                        FaceProgress::Fetching { received, total } => {
                            (true, received as f32 / total.max(1) as f32)
                        }
                        FaceProgress::Analysing(fraction) => (false, fraction),
                    };
                    if now.0 != last.0 || now.1 - last.1 >= 0.01 {
                        last = now;
                        on_ui_in_project(epoch, move |studio, app, _| {
                            studio.face_mosaic.fetching = now.0;
                            studio.face_mosaic.progress = now.1;
                            studio.publish_face_mosaic(app);
                        });
                    }
                });
                (
                    clip_id,
                    item_id,
                    package_id,
                    still,
                    clip_offset,
                    clip_len,
                    source_start,
                    speed,
                    padding,
                    feather,
                    shape,
                    block_size,
                    result,
                )
            },
            |studio,
             _,
             _,
             (
                clip_id,
                item_id,
                package_id,
                still,
                clip_offset,
                clip_len,
                source_start,
                speed,
                padding,
                feather,
                shape,
                block_size,
                result,
            )| {
                studio.face_mosaic.busy = false;
                studio.face_mosaic.fetching = false;
                studio.face_mosaic.progress = 0.0;
                match result {
                    Ok(done) => studio.apply_face_mosaic_result(
                        &clip_id,
                        item_id,
                        &package_id,
                        still,
                        clip_offset,
                        clip_len,
                        source_start,
                        speed,
                        padding,
                        feather,
                        shape,
                        block_size,
                        done,
                    ),
                    Err(Halt::Cancelled) => {
                        studio.notify("Face tracking cancelled", false);
                    }
                    Err(Halt::Failed(error)) => {
                        studio.notify(&format!("Face tracking failed: {error}"), true);
                    }
                }
            },
        );
    }

    fn apply_face_mosaic_result(
        &mut self,
        clip_id: &str,
        item_id: ItemId,
        package_id: &str,
        still: bool,
        clip_offset: Tick,
        clip_len: TickLen,
        source_start_secs: f64,
        speed: f64,
        padding: f64,
        feather: f64,
        shape: MaskShape,
        block_size: f64,
        result: FaceMosaicResult,
    ) {
        if result.tracks.is_empty() {
            self.notify("No faces detected in this clip", false);
            return;
        }
        let Some(clip) = self.clip(clip_id).cloned() else {
            return;
        };

        let geom = ClipMaskGeometry {
            picture_width: f64::from(result.picture_size.0.max(1)),
            picture_height: f64::from(result.picture_size.1.max(1)),
            padding,
            feather,
            shape,
            still,
            clip_offset,
            clip_len,
            source_start_secs,
            speed,
            sample_step_secs: result.sample_step_secs,
        };

        // Strip previous Auto Face Mosaic masks & their linked pixelate effects,
        // keeping every user-created mask and effect untouched.
        let old_face_mask_ids: HashSet<MaskId> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .filter(|m| is_auto_face_mask(m))
            .map(|m| m.id)
            .collect();

        let mut masks: Vec<Mask> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .filter(|m| !old_face_mask_ids.contains(&m.id))
            .cloned()
            .collect();
        let mut effects: Vec<Effect> = clip
            .effects
            .iter()
            .filter_map(Entry::known)
            .filter(|e| !e.mask.is_some_and(|mid| old_face_mask_ids.contains(&mid)))
            .cloned()
            .collect();

        // Mint distinct high placeholder IDs; `UpdateClip` mints real IDs and
        // remaps `effect.mask` links atomically in a single undo step.
        let new_masks = build_face_masks(&result.tracks, &geom, 900_001);
        let count = new_masks.len();
        for (idx, mask) in new_masks.into_iter().enumerate() {
            let mut effect = Effect::new(placeholder_effect_id(900_001 + idx as u64), package_id);
            effect.mask = Some(mask.id);
            if package_id == "concat.pixelate" {
                effect.params.insert(
                    "size".to_owned(),
                    Animated::fixed(Some(block_size.clamp(2.0, 64.0))),
                );
            }
            masks.push(mask);
            effects.push(effect);
        }

        self.apply(Command::UpdateClip {
            item: item_id,
            patch: ItemPatch {
                masks: Some(masks),
                effects: Some(effects),
                ..ItemPatch::default()
            },
        });
        self.request_preview();
        if package_id != "concat.pixelate" {
            self.inspector_jump = (self.inspector_jump.0 + 1, "Effects", "Effects");
        }
        let label = concat_effects::Catalogue::builtin()
            .get(package_id)
            .map(|pkg| pkg.manifest.effect.name.clone())
            .unwrap_or_else(|| package_id.to_owned());
        self.notify(
            &format!(
                "Applied {label} to {count} {}",
                if count == 1 { "face" } else { "faces" }
            ),
            false,
        );
    }

    /// Cancels any running face-mosaic analysis job.
    pub fn face_mosaic_cancel(&mut self) {
        self.host.face_mosaic.cancel();
    }

    /// Removes all Auto Face Mosaic masks and linked pixelate effects from the
    /// selected clip without touching user-created masks or effects.
    pub fn face_mosaic_clear(&mut self) {
        let Some((_, item_id, clip)) = self.face_mosaic_target() else {
            return;
        };
        let face_mask_ids: HashSet<MaskId> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .filter(|m| is_auto_face_mask(m))
            .map(|m| m.id)
            .collect();
        if face_mask_ids.is_empty() {
            return;
        }
        let masks: Vec<Mask> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .filter(|m| !face_mask_ids.contains(&m.id))
            .cloned()
            .collect();
        let effects: Vec<Effect> = clip
            .effects
            .iter()
            .filter_map(Entry::known)
            .filter(|e| !e.mask.is_some_and(|mid| face_mask_ids.contains(&mid)))
            .cloned()
            .collect();
        self.apply(Command::UpdateClip {
            item: item_id,
            patch: ItemPatch {
                masks: Some(masks),
                effects: Some(effects),
                ..ItemPatch::default()
            },
        });
        self.request_preview();
    }

    /// Sets face selection mode (`0` = All faces, `1` = Largest face only).
    pub fn face_mosaic_set_mode(&mut self, mode: i32) {
        self.face_mosaic.mode = if mode == 1 {
            FaceSelectionMode::LargestOnly
        } else {
            FaceSelectionMode::All
        };
    }

    /// Updates mosaic block size (`2..=64` px) live on existing auto-face effects.
    pub fn face_mosaic_set_block_size(&mut self, size: f64) {
        let size = size.clamp(2.0, 64.0).round();
        self.face_mosaic.block_size = size;
        let Some((_, item_id, clip)) = self.face_mosaic_target() else {
            return;
        };
        let face_mask_ids: HashSet<MaskId> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .filter(|m| is_auto_face_mask(m))
            .map(|m| m.id)
            .collect();
        if face_mask_ids.is_empty() {
            return;
        }
        let mut effects: Vec<Effect> = clip
            .effects
            .iter()
            .filter_map(Entry::known)
            .cloned()
            .collect();
        let mut changed = false;
        for effect in &mut effects {
            if effect.package == "concat.pixelate"
                && effect.mask.is_some_and(|mid| face_mask_ids.contains(&mid))
            {
                effect
                    .params
                    .insert("size".to_owned(), Animated::fixed(Some(size)));
                changed = true;
            }
        }
        if changed {
            self.apply(Command::UpdateClip {
                item: item_id,
                patch: ItemPatch {
                    effects: Some(effects),
                    ..ItemPatch::default()
                },
            });
            self.request_preview();
        }
    }

    /// Updates padding (`0..=0.6`) live by rescaling existing auto-face mask sizes.
    pub fn face_mosaic_set_padding(&mut self, padding: f64) {
        let old = self.face_mosaic.padding.clamp(0.0, 0.6);
        let new = padding.clamp(0.0, 0.6);
        self.face_mosaic.padding = new;
        let ratio = (1.0 + new) / (1.0 + old).max(1e-4);
        if (ratio - 1.0).abs() < 1e-6 {
            return;
        }
        self.edit_auto_face_masks(|mask| {
            if let MaskSource::Shape { width, height, .. } = &mut mask.source {
                scale_animated(width, ratio);
                scale_animated(height, ratio);
            }
        });
    }

    /// Updates mask edge feather (`0..=0.5`) live on existing auto-face masks.
    pub fn face_mosaic_set_feather(&mut self, feather: f64) {
        let feather = feather.clamp(0.0, 0.5);
        self.face_mosaic.feather = feather;
        self.edit_auto_face_masks(|mask| {
            mask.feather = Animated::fixed(feather);
        });
    }

    /// Updates mask shape (`0` = Ellipse / Circle, `1` = Rounded Rectangle) live.
    pub fn face_mosaic_set_shape(&mut self, shape: i32) {
        let next = if shape == 1 {
            MaskShape::Rectangle
        } else {
            MaskShape::Circle
        };
        let roundness = if next == MaskShape::Rectangle {
            0.18
        } else {
            0.0
        };
        self.face_mosaic.shape = next.clone();
        self.edit_auto_face_masks(|mask| {
            if let MaskSource::Shape {
                shape: s,
                roundness: r,
                ..
            } = &mut mask.source
            {
                *s = next.clone();
                *r = Animated::fixed(roundness);
            }
        });
    }

    fn edit_auto_face_masks(&mut self, mut edit: impl FnMut(&mut Mask)) {
        let Some((_, item_id, clip)) = self.face_mosaic_target() else {
            return;
        };
        let mut masks: Vec<Mask> = clip
            .masks
            .iter()
            .filter_map(Entry::known)
            .cloned()
            .collect();
        let mut changed = false;
        for mask in &mut masks {
            if is_auto_face_mask(mask) {
                edit(mask);
                changed = true;
            }
        }
        if changed {
            self.apply(Command::UpdateClip {
                item: item_id,
                patch: ItemPatch {
                    masks: Some(masks),
                    ..ItemPatch::default()
                },
            });
            self.request_preview();
        }
    }
}

fn scale_animated(channel: &mut Animated<f64>, factor: f64) {
    channel.value = (channel.value * factor).clamp(0.01, 4.0);
    for key in &mut channel.keys {
        key.value = (key.value * factor).clamp(0.01, 4.0);
    }
}
