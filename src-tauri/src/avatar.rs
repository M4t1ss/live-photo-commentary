//! Avatar models and the camelCase configuration the frontend reads: bundled
//! and user-uploaded GLB files, each optionally paired with a YAML
//! configuration file (bones, visemes, emotion tags, animations).

use std::path::{Path, PathBuf};

pub const DEFAULT_NAME: &str = "default";

/// Bundled models under `model_dir`, plus user-uploaded ones under `user_dir`.
pub struct AvatarModels {
    model_dir: PathBuf,
    user_dir: PathBuf,
}

impl AvatarModels {
    pub fn new(model_dir: PathBuf, user_dir: PathBuf) -> Result<AvatarModels, String> {
        std::fs::create_dir_all(&user_dir).map_err(|e| e.to_string())?;
        Ok(AvatarModels { model_dir, user_dir })
    }

    pub fn user_dir(&self) -> &Path {
        &self.user_dir
    }

    /// `default`, then bundled `*.glb` stems (except `model`, the active
    /// model's copy) sorted, then `user/<stem>` for user models, sorted.
    pub fn list_names(&self) -> Vec<String> {
        let mut result = vec![DEFAULT_NAME.to_string()];
        result.extend(glb_stems(&self.model_dir).into_iter().filter(|stem| stem != "model"));
        result.extend(glb_stems(&self.user_dir).into_iter().map(|stem| format!("user/{stem}")));
        result
    }

    /// Returns `(glb_path, yaml_path)`; `yaml_path` falls back to
    /// `model_dir/model.yaml` when `name`'s own YAML file doesn't exist.
    pub fn resolve(&self, name: &str) -> (PathBuf, PathBuf) {
        let fallback_yaml = self.model_dir.join("model.yaml");
        if name.is_empty() || name == DEFAULT_NAME {
            return (self.model_dir.join("model.glb"), fallback_yaml);
        }
        if let Some(stem) = name.strip_prefix("user/") {
            let yaml_path = self.user_dir.join(format!("{stem}.yaml"));
            let yaml_path = if yaml_path.exists() { yaml_path } else { fallback_yaml };
            return (self.user_dir.join(format!("{stem}.glb")), yaml_path);
        }
        let yaml_path = self.model_dir.join(format!("{name}.yaml"));
        let yaml_path = if yaml_path.exists() { yaml_path } else { fallback_yaml };
        (self.model_dir.join(format!("{name}.glb")), yaml_path)
    }

    /// Stores a GLB/VRM file in the user models directory, sanitizing its
    /// stem to `[A-Za-z0-9_-]`. Returns the model name (`user/<stem>`).
    pub fn save_user_model(&self, filename: &str, data: &[u8]) -> Result<String, String> {
        std::fs::create_dir_all(&self.user_dir).map_err(|e| e.to_string())?;
        let stem = user_stem(filename);
        std::fs::write(self.user_dir.join(format!("{stem}.glb")), data).map_err(|e| e.to_string())?;
        Ok(format!("user/{stem}"))
    }

    /// Stores the configuration of a user model as `<stem>.yaml`, next to its
    /// `<stem>.glb`, which must exist already (the stem is sanitized as for the
    /// model, so `My Model.vrm` and `My Model.yaml` belong together). Refuses
    /// anything that is not a YAML mapping, so a typo cannot leave a model that
    /// fails to load. Returns the model name (`user/<stem>`).
    pub fn save_user_yaml(&self, filename: &str, data: &[u8]) -> Result<String, String> {
        let stem = user_stem(filename);
        if !self.user_dir.join(format!("{stem}.glb")).exists() {
            return Err(format!(
                "There is no model \"{stem}\" to give this configuration to; drop the .glb or .vrm file with it"
            ));
        }
        let text = std::str::from_utf8(data).map_err(|_| "The configuration is not UTF-8 text".to_string())?;
        let value: serde_yaml_ng::Value =
            serde_yaml_ng::from_str(text).map_err(|e| format!("The configuration is not valid YAML: {e}"))?;
        if !value.is_mapping() {
            return Err("The configuration must be a YAML mapping (key: value lines)".to_string());
        }
        std::fs::write(self.user_dir.join(format!("{stem}.yaml")), data).map_err(|e| e.to_string())?;
        Ok(format!("user/{stem}"))
    }

    /// Where uploaded `.vrma` animations go: inside the user models folder,
    /// which the asset scope already covers, and which no model listing reads.
    pub fn user_animations_dir(&self) -> PathBuf {
        self.user_dir.join("animations")
    }

    /// The file names of the uploaded animations, sorted. A model's YAML names an
    /// animation by file name, and an uploaded file wins over a bundled one with
    /// the same name.
    pub fn user_animation_names(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(self.user_animations_dir())
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .filter_map(|e| e.file_name().to_str().map(str::to_string))
            .filter(|name| has_extension(name, &["vrma"]))
            .collect();
        names.sort();
        names
    }

    /// Stores a VRM animation under its own file name (the YAML refers to it by that
    /// name, so it is kept as it is, with the extension in lower case). Refuses a file
    /// that is not a `.vrma`, and a name that is not a plain file name.
    pub fn save_user_animation(&self, filename: &str, data: &[u8]) -> Result<(), String> {
        // The raw string, not `Path`: what counts as a directory part depends on the platform.
        let stem = filename.rsplit_once('.').map_or(filename, |(stem, _)| stem);
        let plain = !stem.is_empty()
            && !stem.starts_with('.')
            && !stem.chars().any(|c| c.is_control() || "\\/:*?\"<>|".contains(c));
        if !plain {
            return Err(format!("\"{filename}\" is not a usable file name for an animation"));
        }
        if !is_vrma(data) {
            return Err(format!("\"{filename}\" is not a VRM animation (.vrma) file"));
        }
        let dir = self.user_animations_dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join(format!("{stem}.vrma")), data).map_err(|e| e.to_string())
    }

    /// What `upload_model` stores, by extension: `.yaml`/`.yml` is a model's
    /// configuration, `.vrma` an animation, anything else a model. Returns the
    /// name of the model that was stored or configured (`None` for an animation).
    pub fn save_upload(&self, filename: &str, data: &[u8]) -> Result<Option<String>, String> {
        if has_extension(filename, &["yaml", "yml"]) {
            self.save_user_yaml(filename, data).map(Some)
        } else if has_extension(filename, &["vrma"]) {
            self.save_user_animation(filename, data).map(|()| None)
        } else {
            self.save_user_model(filename, data).map(Some)
        }
    }

    /// The keys of the resolved YAML's `tags` mapping; `[]` if there is none.
    pub fn tag_names(&self, name: &str) -> Result<Vec<String>, String> {
        let (_, yaml_path) = self.resolve(name);
        if !yaml_path.exists() {
            return Ok(Vec::new());
        }
        let raw = load_merged_yaml(&yaml_path)?;
        Ok(raw
            .get("tags")
            .and_then(|t| t.as_object())
            .map(|m| m.keys().cloned().collect())
            .unwrap_or_default())
    }

    /// The camelCase mapping the frontend consumes; `{}` if `name` has no
    /// YAML file.
    pub fn model_config(&self, name: &str) -> Result<serde_json::Value, String> {
        let (_, yaml_path) = self.resolve(name);
        if !yaml_path.exists() {
            return Ok(serde_json::json!({}));
        }
        let raw = load_merged_yaml(&yaml_path)?;
        Ok(build_model_config(&raw))
    }
}

/// Moves user model files from the old Python backend's `user_models/`
/// directory to `new_dir`, if `new_dir` doesn't exist yet (one-time
/// migration, mirrored by `promptsets::migrate`).
pub fn migrate_user_models(old_dir: &Path, new_dir: &Path) -> Result<(), String> {
    if new_dir.exists() || !old_dir.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(new_dir).map_err(|e| e.to_string())?;
    for entry in std::fs::read_dir(old_dir).map_err(|e| e.to_string())? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.is_file() {
            let dest = new_dir.join(path.file_name().expect("file should have a name"));
            std::fs::rename(&path, &dest).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Sorted stems of the `*.glb` files directly inside `dir` (`[]` if `dir`
/// doesn't exist).
fn glb_stems(dir: &Path) -> Vec<String> {
    let mut stems: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let path = e.path();
            if path.extension().and_then(|e| e.to_str()) != Some("glb") {
                return None;
            }
            path.file_stem().and_then(|s| s.to_str()).map(str::to_string)
        })
        .collect();
    stems.sort();
    stems
}

/// Whether `filename` ends in one of `extensions`, ignoring case.
fn has_extension(filename: &str, extensions: &[&str]) -> bool {
    // Not `Path::extension`: for ".vrma" that is nothing, and the file would be taken for a model.
    filename.rsplit_once('.').is_some_and(|(_, e)| extensions.iter().any(|x| e.eq_ignore_ascii_case(x)))
}

/// Whether `data` is a VRM animation: a glTF binary whose JSON chunk names the
/// `VRMC_vrm_animation` extension.
fn is_vrma(data: &[u8]) -> bool {
    const EXTENSION: &[u8] = b"VRMC_vrm_animation";
    if data.len() < 20 || &data[0..4] != b"glTF" || &data[16..20] != b"JSON" {
        return false;
    }
    let length = u32::from_le_bytes([data[12], data[13], data[14], data[15]]) as usize;
    data.get(20..20usize.saturating_add(length)).is_some_and(|json| json.windows(EXTENSION.len()).any(|w| w == EXTENSION))
}

/// The name a user file is stored under: its stem, sanitized.
fn user_stem(filename: &str) -> String {
    sanitize_stem(Path::new(filename).file_stem().and_then(|s| s.to_str()).unwrap_or("model"))
}

/// Replaces every character outside `[A-Za-z0-9_-]` with `_`.
fn sanitize_stem(stem: &str) -> String {
    stem.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect()
}

/// Parses a YAML file and resolves its `<<` merge keys (used by `viseme_map`
/// to reuse base shapes), returning the result as JSON.
fn load_merged_yaml(path: &Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let raw: serde_yaml_ng::Value = serde_yaml_ng::from_str(&text).map_err(|e| e.to_string())?;
    let merged = resolve_merge_keys(raw);
    serde_json::to_value(&merged).map_err(|e| e.to_string())
}

/// Resolves YAML's `<<` merge keys bottom-up. `serde_yaml_ng` expands
/// anchors/aliases on parse but, like most YAML libraries, leaves `<<` as a
/// literal mapping key, which the frontend would otherwise see.
///
/// Per the merge key spec: a mapping's own keys always win; of the merge
/// sources (its mapping, or each mapping in its sequence), an earlier source
/// wins over a later one for the same key.
fn resolve_merge_keys(value: serde_yaml_ng::Value) -> serde_yaml_ng::Value {
    use serde_yaml_ng::Value;
    match value {
        Value::Sequence(seq) => Value::Sequence(seq.into_iter().map(resolve_merge_keys).collect()),
        Value::Mapping(map) => {
            let merge_key = Value::String("<<".to_string());
            let mut own = serde_yaml_ng::Mapping::new();
            let mut merge_sources: Option<Value> = None;
            for (k, v) in map {
                let v = resolve_merge_keys(v);
                if k == merge_key {
                    merge_sources = Some(v);
                } else {
                    own.insert(k, v);
                }
            }

            let mut result = serde_yaml_ng::Mapping::new();
            if let Some(sources) = merge_sources {
                let sources = match sources {
                    Value::Sequence(seq) => seq,
                    other => vec![other],
                };
                for source in sources {
                    if let Value::Mapping(source_map) = source {
                        for (k, v) in source_map {
                            result.entry(k).or_insert(v);
                        }
                    }
                }
            }
            for (k, v) in own {
                result.insert(k, v); // a mapping's own keys always win over its merge sources
            }
            Value::Mapping(result)
        }
        other => other,
    }
}

/// Builds the camelCase JSON `model_config` sends to the frontend from a
/// parsed, merge-key-resolved avatar YAML. Each key keeps its meaning under its
/// camelCase name (`jaw_bone` is `jawBone`, `animations.walk_in` is
/// `walkInAnimation`); a key the YAML lacks is `null` unless it has a default
/// below.
fn build_model_config(raw: &serde_json::Value) -> serde_json::Value {
    let get = |key: &str| raw.get(key).cloned().unwrap_or(serde_json::Value::Null);
    let get_or = |key: &str, default: serde_json::Value| raw.get(key).cloned().unwrap_or(default);
    let animations = raw.get("animations").cloned().unwrap_or_else(|| serde_json::json!({}));
    let anim = |key: &str| animations.get(key).cloned().unwrap_or(serde_json::Value::Null);

    serde_json::json!({
        "jawBone": get("jaw_bone"),
        "jawAxis": get_or("jaw_axis", serde_json::json!("x")),
        "minJawAngle": get_or("min_jaw_angle", serde_json::json!(0.0)),
        "maxJawAngle": get_or("max_jaw_angle", serde_json::json!(0.15)),
        "neckBone": get("neck_bone"),
        "maxNeckAngle": get_or("max_neck_angle", serde_json::json!(0.3)),
        "headBone": get("head_bone"),
        "maxHeadAngle": get_or("max_head_angle", serde_json::json!(0.5)),
        "leftEyeBone": get("left_eye_bone"),
        "rightEyeBone": get("right_eye_bone"),
        "maxEyeAngle": get_or("max_eye_angle", serde_json::json!(0.4)),
        "maxEnvelopeDuration": get_or("max_envelope_duration", serde_json::json!(0.3)),
        "visemeMap": get_or("viseme_map", serde_json::json!({})),
        "blink": get("blink"),
        "tags": get_or("tags", serde_json::json!({})),
        "walkInAnimation": anim("walk_in"),
        "walkOutAnimation": anim("walk_out"),
        "helloAnimation": anim("hello"),
        "goodbyeAnimation": anim("goodbye"),
        "idleAnimation": anim("idle"),
        "lonelyAnimation": anim("lonely"),
        "dancingAnimation": anim("dancing"),
        "talkingAnimation": anim("talking"),
        "gazeSpeed": get_or("gaze_speed", serde_json::json!(4.0)),
        "gazeSuspension": get("gaze_suspension"),
        "lighting": get("lighting"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dirs(name: &str) -> (PathBuf, PathBuf) {
        let base = std::env::temp_dir().join(format!("lpc-avatar-test-{name}-{}", std::process::id()));
        let model_dir = base.join("models");
        let user_dir = base.join("user_models");
        std::fs::create_dir_all(&model_dir).unwrap();
        (model_dir, user_dir)
    }

    #[test]
    fn list_names_excludes_the_model_stem_and_sorts_each_group() {
        let (model_dir, user_dir) = temp_dirs("list");
        for name in ["model", "zeta", "alpha"] {
            std::fs::write(model_dir.join(format!("{name}.glb")), b"").unwrap();
        }
        std::fs::create_dir_all(&user_dir).unwrap();
        for name in ["bravo", "charlie"] {
            std::fs::write(user_dir.join(format!("{name}.glb")), b"").unwrap();
        }
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();
        assert_eq!(
            models.list_names(),
            vec!["default", "alpha", "zeta", "user/bravo", "user/charlie"]
        );
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn resolve_falls_back_to_the_bundled_model_yaml() {
        let (model_dir, user_dir) = temp_dirs("resolve");
        std::fs::write(model_dir.join("model.yaml"), "neck_bone: fallback").unwrap();
        std::fs::write(model_dir.join("named.glb"), b"").unwrap();
        std::fs::write(model_dir.join("named.yaml"), "neck_bone: own").unwrap();
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();

        let (glb, yaml) = models.resolve(DEFAULT_NAME);
        assert_eq!(glb, model_dir.join("model.glb"));
        assert_eq!(yaml, model_dir.join("model.yaml"));

        // Has its own YAML.
        let (glb, yaml) = models.resolve("named");
        assert_eq!(glb, model_dir.join("named.glb"));
        assert_eq!(yaml, model_dir.join("named.yaml"));

        // No YAML of its own: falls back to model_dir/model.yaml.
        let (glb, yaml) = models.resolve("no-yaml");
        assert_eq!(glb, model_dir.join("no-yaml.glb"));
        assert_eq!(yaml, model_dir.join("model.yaml"));

        // User model, with its own YAML.
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::write(user_dir.join("mine.yaml"), "neck_bone: mine").unwrap();
        let (glb, yaml) = models.resolve("user/mine");
        assert_eq!(glb, user_dir.join("mine.glb"));
        assert_eq!(yaml, user_dir.join("mine.yaml"));

        // User model without its own YAML: falls back to model_dir/model.yaml.
        let (glb, yaml) = models.resolve("user/no-yaml");
        assert_eq!(glb, user_dir.join("no-yaml.glb"));
        assert_eq!(yaml, model_dir.join("model.yaml"));

        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn save_user_model_sanitizes_the_stem_and_returns_its_name() {
        let (model_dir, user_dir) = temp_dirs("save");
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();
        let name = models.save_user_model("My Model! (v2).glb", b"glb-bytes").unwrap();
        assert_eq!(name, "user/My_Model___v2_");
        assert_eq!(std::fs::read(user_dir.join("My_Model___v2_.glb")).unwrap(), b"glb-bytes");
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn a_dropped_yaml_becomes_the_configuration_of_the_model_with_the_same_name() {
        let (model_dir, user_dir) = temp_dirs("upload-yaml");
        std::fs::write(model_dir.join("model.yaml"), "neck_bone: default_neck\n").unwrap();
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();

        // The model first, as the page sends them, then its configuration; `.yml` and a
        // name with characters that get sanitized pair up like the model's own.
        let mine = Some("user/My_Model___v2_".to_string());
        assert_eq!(models.save_upload("My Model! (v2).vrm", b"glb-bytes").unwrap(), mine);
        let yaml = "neck_bone: my_neck\nanimations:\n  idle: Idle\n";
        assert_eq!(models.save_upload("My Model! (v2).YML", yaml.as_bytes()).unwrap(), mine);

        let config = models.model_config("user/My_Model___v2_").unwrap();
        assert_eq!(config["neckBone"], serde_json::json!("my_neck"));
        assert_eq!(config["idleAnimation"], serde_json::json!("Idle"));
        assert_eq!(models.list_names(), vec!["default", "user/My_Model___v2_"], "a yaml is not a model of its own");
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn a_yaml_is_refused_without_its_model_or_when_it_is_not_a_mapping() {
        let (model_dir, user_dir) = temp_dirs("upload-yaml-refused");
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();

        let err = models.save_upload("ghost.yaml", b"neck_bone: x\n").unwrap_err();
        assert!(err.contains("no model \"ghost\""), "{err}");
        assert!(!user_dir.join("ghost.yaml").exists());

        models.save_upload("real.glb", b"glb-bytes").unwrap();
        models.save_upload("real.yaml", b"neck_bone: kept\n").unwrap();
        assert!(models.save_upload("real.yaml", b"neck_bone: [unclosed\n").unwrap_err().contains("not valid YAML"));
        assert!(models.save_upload("real.yaml", b"- just\n- a list\n").unwrap_err().contains("mapping"));
        assert!(models.save_upload("real.yaml", &[0xff, 0xfe, 0x00]).unwrap_err().contains("UTF-8"));
        assert_eq!(std::fs::read_to_string(user_dir.join("real.yaml")).unwrap(), "neck_bone: kept\n", "a refused file changes nothing");
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    /// The start of a `.vrma`: a glTF binary whose JSON names the VRM animation extension.
    fn fake_vrma() -> Vec<u8> {
        let json = br#"{"extensions":{"VRMC_vrm_animation":{}}}  "#;
        let mut data = b"glTF".to_vec();
        data.extend(2u32.to_le_bytes());
        data.extend((20 + json.len() as u32).to_le_bytes());
        data.extend((json.len() as u32).to_le_bytes());
        data.extend(b"JSON");
        data.extend(json);
        data
    }

    #[test]
    fn an_uploaded_vrma_keeps_its_name_and_is_listed_apart_from_the_models() {
        let (model_dir, user_dir) = temp_dirs("upload-vrma");
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();
        assert_eq!(models.user_animation_names(), Vec::<String>::new(), "no folder yet is no animations");

        // Spaces and brackets stay, as the YAML will name the file exactly so; the extension is
        // lower-cased. It is not a model, so there is nothing to make active.
        assert_eq!(models.save_upload("Dancing Running Man (1).VRMA", &fake_vrma()).unwrap(), None);
        assert_eq!(models.save_upload("Idle.vrma", &fake_vrma()).unwrap(), None);
        assert_eq!(models.user_animation_names(), vec!["Dancing Running Man (1).vrma", "Idle.vrma"]);
        assert!(models.user_animations_dir().join("Idle.vrma").exists());

        models.save_upload("hero.glb", b"glb-bytes").unwrap();
        assert_eq!(models.list_names(), vec!["default", "user/hero"], "the animations folder is not a model");
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn a_vrma_upload_is_refused_when_it_is_not_one_or_has_no_plain_name() {
        let (model_dir, user_dir) = temp_dirs("upload-vrma-refused");
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();

        assert!(models.save_upload("text.vrma", b"hello").unwrap_err().contains("not a VRM animation"));
        // A model is a glTF binary too, but without the animation extension.
        let mut model = fake_vrma();
        let at = model.windows(18).position(|w| w == b"VRMC_vrm_animation").unwrap();
        model[at..at + 18].copy_from_slice(b"VRMC_vrm_somethin_");
        assert!(models.save_upload("model.vrma", &model).unwrap_err().contains("not a VRM animation"));
        // A JSON chunk that claims to be longer than the file.
        let mut cut = fake_vrma();
        cut.truncate(40);
        assert!(models.save_upload("cut.vrma", &cut).is_err());

        // Not a plain file name: nothing, and nothing outside the animations folder, is written.
        for bad in [".vrma", "a:b.vrma", "what?.vrma", "../evil.vrma", "..\\evil.vrma", "dir/evil.vrma"] {
            assert!(models.save_upload(bad, &fake_vrma()).unwrap_err().contains("usable file name"), "{bad}");
        }
        assert_eq!(models.user_animation_names(), Vec::<String>::new(), "nothing refused was stored");
        assert!(!user_dir.join("evil.vrma").exists() && !user_dir.parent().unwrap().join("evil.vrma").exists());
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn tag_names_and_model_config_are_empty_without_a_yaml_file() {
        let (model_dir, user_dir) = temp_dirs("empty");
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();
        assert_eq!(models.tag_names(DEFAULT_NAME).unwrap(), Vec::<String>::new());
        assert_eq!(models.model_config(DEFAULT_NAME).unwrap(), serde_json::json!({}));
        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn model_config_resolves_merge_keys_fills_defaults_and_reads_tags() {
        let (model_dir, user_dir) = temp_dirs("config");
        std::fs::write(
            model_dir.join("model.yaml"),
            "neck_bone: J_Neck\n\
             max_neck_angle: 0.3\n\
             bases:\n\
             \x20 close_rounded: &close_rounded\n\
             \x20   Fcl_MTH_U: 0.85\n\
             viseme_map:\n\
             \x20 u:\n\
             \x20   <<: *close_rounded\n\
             \x20   Fcl_MTH_U: 0.90\n\
             tags:\n\
             \x20 neutral: {}\n\
             \x20 joy: { Fcl_BRW_Joy: 1.0 }\n\
             animations:\n\
             \x20 idle: Idle.vrma\n",
        )
        .unwrap();
        let models = AvatarModels::new(model_dir.clone(), user_dir.clone()).unwrap();

        let mut tags = models.tag_names(DEFAULT_NAME).unwrap();
        tags.sort();
        assert_eq!(tags, vec!["joy", "neutral"]);

        let config = models.model_config(DEFAULT_NAME).unwrap();
        assert_eq!(config["neckBone"], serde_json::json!("J_Neck"));
        assert_eq!(config["maxNeckAngle"], serde_json::json!(0.3));
        assert_eq!(config["jawBone"], serde_json::Value::Null);
        assert_eq!(config["maxJawAngle"], serde_json::json!(0.15)); // default
        assert_eq!(config["visemeMap"]["u"], serde_json::json!({ "Fcl_MTH_U": 0.90 }));
        assert_eq!(config["idleAnimation"], serde_json::json!("Idle.vrma"));
        assert_eq!(config["walkInAnimation"], serde_json::Value::Null);
        assert_eq!(config["gazeSpeed"], serde_json::json!(4.0)); // default

        std::fs::remove_dir_all(model_dir.parent().unwrap()).ok();
    }

    #[test]
    fn sanitize_stem_keeps_word_chars_and_hyphens() {
        assert_eq!(sanitize_stem("a b-c_d!e"), "a_b-c_d_e");
    }

    fn yaml(text: &str) -> serde_yaml_ng::Value {
        serde_yaml_ng::from_str(text).unwrap()
    }

    #[test]
    fn merge_keys_single_source_lets_own_keys_win() {
        // Spec example: a mapping's own keys override its merge source, but
        // keys the source has and the mapping doesn't are kept.
        let merged = resolve_merge_keys(yaml(
            "ref: &ref\n\
             \x20 merged_key: merged\n\
             \x20 added_key: merged\n\
             dict:\n\
             \x20 <<: *ref\n\
             \x20 top_key: given\n\
             \x20 merged_key: given\n",
        ));
        assert_eq!(
            merged["dict"],
            yaml("top_key: given\nmerged_key: given\nadded_key: merged\n")
        );
    }

    #[test]
    fn merge_keys_list_of_sources_resolves_in_first_wins_order() {
        // Spec example ("Override"): of several merge sources, the first in
        // the list wins over later ones for the same key; the mapping's own
        // keys win over all of them.
        let merged = resolve_merge_keys(yaml(
            "center: &CENTER { x: 1, y: 2 }\n\
             left: &LEFT { x: 0, y: 2 }\n\
             big: &BIG { r: 10 }\n\
             small: &SMALL { r: 1 }\n\
             result:\n\
             \x20 <<: [*BIG, *LEFT, *SMALL]\n\
             \x20 x: 1\n\
             \x20 label: center/big\n",
        ));
        assert_eq!(merged["result"], yaml("{ x: 1, y: 2, r: 10, label: center/big }"));
    }

    #[test]
    fn merge_keys_resolve_inside_nested_sequences() {
        let merged = resolve_merge_keys(yaml(
            "base: &base { a: 1 }\n\
             list:\n\
             \x20 - <<: *base\n\
             \x20   b: 2\n",
        ));
        assert_eq!(merged["list"][0], yaml("{ a: 1, b: 2 }"));
    }

    #[test]
    fn migrate_user_models_moves_files_once() {
        let old_dir = std::env::temp_dir().join(format!("lpc-avatar-migrate-old-{}", std::process::id()));
        let new_dir = std::env::temp_dir().join(format!("lpc-avatar-migrate-new-{}", std::process::id()));
        std::fs::remove_dir_all(&old_dir).ok();
        std::fs::remove_dir_all(&new_dir).ok();
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::write(old_dir.join("mine.glb"), b"glb").unwrap();
        std::fs::write(old_dir.join("mine.yaml"), "neck_bone: mine").unwrap();

        migrate_user_models(&old_dir, &new_dir).unwrap();
        assert!(new_dir.join("mine.glb").exists());
        assert!(new_dir.join("mine.yaml").exists());
        assert!(!old_dir.join("mine.glb").exists());

        std::fs::write(old_dir.join("other.glb"), b"glb").unwrap();
        migrate_user_models(&old_dir, &new_dir).unwrap(); // no-op: new_dir exists
        assert!(!new_dir.join("other.glb").exists());

        std::fs::remove_dir_all(&old_dir).ok();
        std::fs::remove_dir_all(&new_dir).ok();
    }

    #[test]
    fn loads_the_real_bundled_model_yaml_without_errors() {
        let real_model_dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("models");
        if !real_model_dir.join("model.yaml").exists() {
            eprintln!("skipping: {} not present on this machine", real_model_dir.display());
            return;
        }
        let models = AvatarModels::new(real_model_dir, std::env::temp_dir().join("lpc-avatar-unused")).unwrap();
        let config = models.model_config(DEFAULT_NAME).unwrap();
        // The repo's model.yaml sets these explicitly; see models/model.yaml.
        assert_eq!(config["neckBone"], serde_json::json!("J_Bip_C_Neck"));
        assert_eq!(config["maxEyeAngle"], serde_json::json!(0.15));
        assert_eq!(config["gazeSpeed"], serde_json::json!(4.0)); // not set: default
        assert!(config["visemeMap"]["u"]["Fcl_MTH_U"].as_f64().unwrap() > 0.0);
        let tags = models.tag_names(DEFAULT_NAME).unwrap();
        assert!(tags.contains(&"neutral".to_string()));
    }
}
