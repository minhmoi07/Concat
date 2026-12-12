// SPDX-License-Identifier: AGPL-3.0-or-later
//! Small face-only view of the clip's real effect chain.
use super::*;
use std::collections::BTreeMap;

pub(super) fn bypassed(effects: &[Effect], mask: MaskId) -> bool {
    effects
        .iter()
        .any(|e| e.mask == Some(mask) && e.residual.face_value("faceBypass", 0.) != 0.)
}

fn ids(clip: &Item) -> Vec<MaskId> {
    clip.masks
        .iter()
        .filter_map(Entry::known)
        .filter(|m| is_auto_face_mask(m))
        .map(|m| m.id)
        .collect()
}

#[derive(serde::Serialize, serde::Deserialize)]
struct SavedLayer {
    package: String,
    enabled: bool,
    mix: f64,
    params: BTreeMap<String, f64>,
}

impl Studio {
    pub(super) fn publish_layers(&self, app: &App) {
        let fm = app.global::<FaceMosaic>();
        let clip = self.face_mosaic_target().map(|(_, _, c)| c);
        let masks = clip.map(ids).unwrap_or_default();
        let effects = clip
            .map(|c| doc_view::chain(&c.effects))
            .unwrap_or_default();
        let cat = Catalogue::builtin();
        let mut layers = Vec::new();
        let mut bypass = false;
        for (i, e) in effects.iter().enumerate() {
            let Some(face) = masks.iter().position(|id| Some(*id) == e.mask) else {
                continue;
            };
            let label = cat
                .get(&e.package)
                .map(|p| p.manifest.effect.name.as_str())
                .unwrap_or(&e.package);
            let title = if masks.len() > 1 {
                format!("#{} · {label}", face + 1)
            } else {
                label.to_owned()
            };
            let (size_key, default) = match e.package.as_str() {
                "concat.pixelate" => ("size", 16.),
                "concat.gaussian-blur" => ("radius", 10.),
                _ => ("", 0.),
            };
            bypass |= e.residual.face_value("faceBypass", 0.) != 0.;
            layers.push(FaceLayer {
                index: i as i32,
                title: title.into(),
                active: e.enabled,
                mix: e.residual.face_value("faceMix", 1.) as f32,
                size: e
                    .params
                    .get(size_key)
                    .and_then(|p| p.value)
                    .unwrap_or(default) as f32,
                pixel: size_key == "size",
            });
        }
        let mut tiles = Vec::new();
        for id in [
            "concat.pixelate",
            "concat.gaussian-blur",
            "concat.face-black-box",
            "concat.face-darken",
        ]
        .into_iter()
        .chain(
            cat.packages()
                .filter(|pkg| {
                    pkg.manifest.effect.track == Some(concat_effects::TrackTarget::Face)
                        && !matches!(pkg.id(), "concat.face-black-box" | "concat.face-darken")
                })
                .map(|p| p.id()),
        ) {
            let Some(pkg) = cat.get(id) else { continue };
            let count = effects
                .iter()
                .filter(|e| e.package == id && e.mask.is_some() && e.mask == masks.first().copied())
                .count();
            tiles.push(FaceTile {
                package: id.into(),
                title: pkg.manifest.effect.name.as_str().into(),
                art: package_art(pkg, &self.look_art, &self.card_paths),
                count: count as i32,
            });
        }
        let state = &self.face_mosaic;
        sync(&state.layers, layers);
        sync(&state.tiles, tiles);
        fm.set_layers(state.layers.clone().into());
        fm.set_tiles(state.tiles.clone().into());
        fm.set_bypassed(bypass);
    }

    fn face_preset_path(&self) -> std::path::PathBuf {
        self.host.dirs.config.join("face-stack.json")
    }

    pub(super) fn face_layer_edit(&mut self, index: i32, op: &str, value: f32) {
        self.flush_commit();
        let Some((_, item, clip)) = self.face_mosaic_target() else {
            return;
        };
        let masks = ids(clip);
        if masks.is_empty() {
            return;
        }
        let mut effects = doc_view::chain_owned(&clip.effects);
        let tracked = |e: &Effect| e.mask.is_some_and(|id| masks.contains(&id));
        let i = index as usize;
        match op {
            "details" => {
                self.inspector_jump = (self.inspector_jump.0 + 1, "Effects", "Effects");
                return;
            }
            "save" => {
                let saved: Vec<_> = effects
                    .iter()
                    .filter(|e| e.mask == Some(masks[0]))
                    .map(|e| SavedLayer {
                        package: e.package.clone(),
                        enabled: e.enabled,
                        mix: e.residual.face_value("faceMix", 1.),
                        params: e
                            .params
                            .iter()
                            .filter_map(|(k, p)| {
                                Some((
                                    k.clone(),
                                    p.value.or_else(|| p.keys.first().map(|key| key.value))?,
                                ))
                            })
                            .collect(),
                    })
                    .collect();
                if saved.is_empty() {
                    self.notify("Face 1 has no effects to save", true);
                    return;
                }
                let ok = serde_json::to_vec_pretty(&saved)
                    .ok()
                    .is_some_and(|bytes| std::fs::write(self.face_preset_path(), bytes).is_ok());
                self.notify(
                    if ok {
                        "Saved face preset"
                    } else {
                        "Could not save face preset"
                    },
                    !ok,
                );
                return;
            }
            "load" => {
                let Some(saved) = std::fs::read(self.face_preset_path())
                    .ok()
                    .and_then(|data| serde_json::from_slice::<Vec<SavedLayer>>(&data).ok())
                else {
                    self.notify("Save a face preset first", true);
                    return;
                };
                if saved.is_empty()
                    || saved
                        .iter()
                        .any(|s| Catalogue::builtin().get(&s.package).is_none())
                {
                    self.notify(
                        "Import the missing effect packages before applying this preset",
                        true,
                    );
                    return;
                }
                effects.retain(|e| !tracked(e));
                for m in &masks {
                    for s in &saved {
                        let mut e = Effect::new(
                            placeholder_effect_id(900001 + effects.len() as u64),
                            s.package.clone(),
                        );
                        e.mask = Some(*m);
                        e.enabled = s.enabled;
                        e.residual.set_face_value("faceMix", s.mix.clamp(0., 1.));
                        e.params = s
                            .params
                            .iter()
                            .map(|(k, v)| (k.clone(), Animated::fixed(Some(*v))))
                            .collect();
                        effects.push(e);
                    }
                }
            }
            "bypass" => {
                let off = masks.iter().any(|id| bypassed(&effects, *id));
                for e in effects.iter_mut().filter(|e| tracked(e)) {
                    e.residual
                        .set_face_value("faceBypass", if off { 0. } else { 1. });
                }
            }
            _ => {
                if !effects.get(i).is_some_and(tracked) {
                    return;
                }
                match op {
                    "toggle" => effects[i].enabled = !effects[i].enabled,
                    "remove" => {
                        effects.remove(i);
                    }
                    "mix" => effects[i]
                        .residual
                        .set_face_value("faceMix", f64::from(value.clamp(0., 1.))),
                    "size" => {
                        let (key, lo, hi) = if effects[i].package == "concat.pixelate" {
                            ("size", 2., 256.)
                        } else {
                            ("radius", 1., 50.)
                        };
                        effects[i].params.insert(
                            key.to_owned(),
                            Animated::fixed(Some(f64::from(value.round().clamp(lo, hi)))),
                        );
                    }
                    _ => return,
                }
            }
        }
        let command = Command::UpdateClip {
            item,
            patch: ItemPatch {
                effects: Some(effects),
                ..Default::default()
            },
        };
        if matches!(op, "mix" | "size") {
            self.apply_within(&format!("face:{item}:{i}:{op}"), command);
        } else {
            self.apply(command);
        }
        self.request_preview();
    }
}
