//! Tauri commands: one for each action the frontend can take. Replies are
//! return values; only `connect`'s initial burst and the pipeline's own events
//! go over the channel.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Serialize;
use tauri::State;
use tauri::ipc::Channel;

use crate::config::Config;
use crate::events::Event;
use crate::promptsets::{DEFAULT_NAME, Promptset};
use crate::state::AppState;

/// `{name, fields, names}`, the shape `load_promptset`/`delete_promptset`
/// return and send as `promptset_loaded`.
#[derive(Serialize)]
pub struct PromptsetPayload {
    pub name: String,
    pub fields: Promptset,
    pub names: Vec<String>,
}

/// `{name, names}`, what `upload_model` returns. `name` is the model that was
/// stored or configured, `null` for an uploaded animation.
#[derive(Serialize)]
pub struct UploadPayload {
    pub name: Option<String>,
    pub names: Vec<String>,
}

/// Stores the event channel, replacing any previous one (a page reload),
/// and sends the initial burst: `config`, `ready_state`, one `error` per
/// stored model error, `models` (once voice listing finishes) and
/// `promptset_loaded`. Reconnecting also stops the cycle (a page reload ends
/// the session).
#[tauri::command]
pub fn connect(state: State<'_, Arc<AppState>>, events: Channel<serde_json::Value>) -> Result<(), String> {
    state.stop_cycle();
    state.set_channel(events);

    let cfg = state.config();
    state.send(Event::Config { data: cfg.masked() });
    state.send_ready_state();
    for message in state.model_errors() {
        state.send(Event::Error { message });
    }

    let app_state = Arc::clone(state.inner());
    tauri::async_runtime::spawn(async move { app_state.send_models().await });

    let name = cfg.active_promptset;
    let fields = state.displayed_fields(&state.promptsets().load(&name)?);
    let names = state.promptsets().list_names()?;
    state.send(Event::PromptsetLoaded { name, fields, names });
    Ok(())
}

#[tauri::command]
pub fn get_config(state: State<'_, Arc<AppState>>) -> Config {
    state.config().masked()
}

/// Reloads the VLM and/or TTS exactly when `state::reload_triggers` says to.
#[tauri::command]
pub fn set_config(
    app: tauri::AppHandle,
    state: State<'_, Arc<AppState>>,
    data: serde_json::Map<String, serde_json::Value>,
    persist: bool,
) -> Result<Config, String> {
    let (old, new) = state.apply_config(&data)?;
    if persist {
        new.save(state.settings_path())?;
    }

    // The push-to-talk key follows the settings. A key that another program
    // has taken is reported, and the rest of the settings still apply.
    let (old_key, new_key) = (crate::voice::hotkey::effective(&old), crate::voice::hotkey::effective(&new));
    if old_key != new_key {
        let result = crate::voice::hotkey::apply(&app, old_key.as_deref(), new_key.as_deref());
        state.set_hotkey_error(result.err());
    }

    let triggers = crate::state::reload_triggers(&old, &new);
    let app_state = Arc::clone(state.inner());
    if triggers.vlm {
        let app_state = Arc::clone(&app_state);
        tauri::async_runtime::spawn(async move { app_state.reinit_describer().await });
    }
    // A VLM reload loads speech recognition after it, so then this is not needed.
    if triggers.asr && !triggers.vlm {
        let app_state = Arc::clone(&app_state);
        tauri::async_runtime::spawn(async move { app_state.reinit_asr().await });
    }
    if triggers.tts {
        tauri::async_runtime::spawn(async move { app_state.reinit_synthesizer().await });
    }
    // A new avatar model means every pre-generated message is made again, and
    // the prompts' `{tag}` placeholders change. A VLM/TTS reload re-applies the
    // prompts and re-runs pre-generation itself.
    if old.active_model != new.active_model {
        state.pipeline().discard_pregen_messages();
        if !triggers.vlm && !triggers.tts {
            state.apply_active_promptset_to_describer();
            Arc::clone(state.inner()).trigger_pregen();
        }
    }

    state.send(Event::Config { data: new.masked() });
    Ok(new.masked())
}

/// Lists Kokoro's voices and sends `models`.
#[tauri::command]
pub async fn get_models(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    state.send_models().await;
    Ok(())
}

#[tauri::command]
pub fn start_cycle(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    state.start_cycle();
    Ok(())
}

#[tauri::command]
pub fn stop_cycle(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    state.stop_cycle();
    Ok(())
}

#[tauri::command]
pub fn list_promptsets(state: State<'_, Arc<AppState>>) -> Result<Vec<String>, String> {
    state.promptsets().list_names()
}

/// Settings "OK": applies the given prompt fields to the live describer for
/// this session only, without saving them as a named promptset, then
/// re-triggers pre-generation.
#[tauri::command]
pub fn apply_prompts(state: State<'_, Arc<AppState>>, fields: HashMap<String, String>) -> Result<(), String> {
    Arc::clone(state.inner()).apply_prompt_override(&fields);
    Ok(())
}

#[tauri::command]
pub fn load_promptset(state: State<'_, Arc<AppState>>, name: Option<String>) -> Result<PromptsetPayload, String> {
    let name = name.map(|n| n.trim().to_string()).filter(|n| !n.is_empty()).unwrap_or_else(|| DEFAULT_NAME.to_string());
    let fields = Arc::clone(state.inner()).load_promptset(&name)?;
    let names = state.promptsets().list_names()?;
    Ok(PromptsetPayload { name, fields, names })
}

#[tauri::command]
pub fn save_promptset(state: State<'_, Arc<AppState>>, name: String, fields: Promptset) -> Result<Vec<String>, String> {
    let name = name.trim().to_string();
    if name.is_empty() || name == DEFAULT_NAME {
        return Err("Cannot save as 'default'".to_string());
    }
    state.promptsets().save(&name, &fields)?;
    if state.config().active_promptset == name {
        state.apply_active_promptset_to_describer();
    }
    state.promptsets().list_names()
}

#[tauri::command]
pub fn delete_promptset(state: State<'_, Arc<AppState>>, name: String) -> Result<PromptsetPayload, String> {
    let name = name.trim().to_string();
    if name.is_empty() || name == DEFAULT_NAME {
        return Err("Cannot delete 'default'".to_string());
    }
    let (active, fields) = Arc::clone(state.inner()).delete_promptset(&name)?;
    let names = state.promptsets().list_names()?;
    Ok(PromptsetPayload { name: active, fields, names })
}

/// Always ends with `system_tts_done` on the channel, also when there's
/// nothing to say (handled inside `Pipeline::synthesize_system`).
#[tauri::command]
pub fn synthesize(state: State<'_, Arc<AppState>>, text: String) -> Result<(), String> {
    state.pipeline().synthesize_system(text);
    Ok(())
}

/// Same `system_tts_done` guarantee as `synthesize`, for a pre-generated
/// message instead of ad-hoc text.
#[tauri::command]
pub fn play_system_message(state: State<'_, Arc<AppState>>, name: String) -> Result<(), String> {
    state.pipeline().play_system_message(&name);
    Ok(())
}

/// The active avatar model's camelCase configuration, plus the absolute
/// `modelPath`/`animationsDir` that the frontend passes to `convertFileSrc`.
#[tauri::command]
pub fn model_config(state: State<'_, Arc<AppState>>) -> Result<serde_json::Value, String> {
    let active = state.config().active_model;
    let mut config = state.avatar_models().model_config(&active)?;
    let (model_path, _) = state.avatar_models().resolve(&active);
    if let serde_json::Value::Object(map) = &mut config {
        map.insert("modelPath".to_string(), serde_json::json!(model_path));
        map.insert("animationsDir".to_string(), serde_json::json!(state.animations_dir()));
        // Uploaded animations: the folder, and the file names that are in it (they win over
        // a bundled file of the same name).
        map.insert("userAnimationsDir".to_string(), serde_json::json!(state.avatar_models().user_animations_dir()));
        map.insert("userAnimations".to_string(), serde_json::json!(state.avatar_models().user_animation_names()));
    }
    Ok(config)
}

#[tauri::command]
pub fn avatar_models(state: State<'_, Arc<AppState>>) -> Vec<String> {
    state.avatar_models().list_names()
}

#[tauri::command]
pub fn open_model_dir(app: tauri::AppHandle, state: State<'_, Arc<AppState>>) -> Result<(), String> {
    let dir = state.avatar_models().user_dir().to_path_buf();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    use tauri_plugin_opener::OpenerExt;
    app.opener().open_path(dir.to_string_lossy(), None::<&str>).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn upload_model(request: tauri::ipc::Request<'_>, state: State<'_, Arc<AppState>>) -> Result<UploadPayload, String> {
    let filename = request
        .headers()
        .get("X-Filename")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("model.glb")
        .to_string();
    let body = match request.body() {
        tauri::ipc::InvokeBody::Raw(bytes) => bytes.as_slice(),
        _ => return Err("expected a raw request body".to_string()),
    };
    let name = state.avatar_models().save_upload(&filename, body)?;
    let names = state.avatar_models().list_names();
    Ok(UploadPayload { name, names })
}

/// The frontend reports whether the avatar is speaking (its audio is playing),
/// so that voice input doesn't take the avatar's own voice for the user's.
#[tauri::command]
pub fn voice_set_speaking(state: State<'_, Arc<AppState>>, speaking: bool) {
    state.voice().send(crate::voice::controller::Input::Speaking(speaking));
}

/// The settings screen starts or stops asking for the microphone's level
/// (`voice_level` events) for its meter.
#[tauri::command]
pub fn voice_monitor(state: State<'_, Arc<AppState>>, on: bool) {
    state.voice().send(crate::voice::controller::Input::Monitor(on));
}

/// The microphones, the system default first, for the voice input settings.
#[tauri::command]
pub async fn list_input_devices() -> Result<Vec<crate::voice::audio::InputDevice>, String> {
    // Asking the audio system takes a moment.
    tauri::async_runtime::spawn_blocking(crate::voice::audio::list_input_devices).await.map_err(|e| e.to_string())
}

/// Where speech recognition runs (`{device: "GPU" | "CPU", detail}`: the GPU's
/// name, or why it is the CPU), or nothing while it is not loaded.
#[tauri::command]
pub fn asr_status(state: State<'_, Arc<AppState>>) -> Option<crate::voice::gpu::AsrStatus> {
    state.asr_status()
}

/// The speech recognition models to choose from.
#[tauri::command]
pub fn asr_models() -> Vec<&'static crate::voice::models::AsrModel> {
    crate::voice::models::MODELS.iter().collect()
}

/// Which GPU backend local models run on, and the state of the optional CUDA
/// backend, for the Settings "GPU acceleration" section.
#[tauri::command]
pub fn gpu_status(app: tauri::AppHandle) -> Result<crate::gpu::GpuStatus, String> {
    crate::gpu::status(&app)
}

/// Downloads and installs the CUDA backend (progress as `download_progress`
/// events), then reloads a local model so it runs on it.
#[tauri::command]
pub async fn download_cuda_backend(
    app: tauri::AppHandle,
    state: State<'_, Arc<AppState>>,
) -> Result<crate::gpu::GpuStatus, String> {
    let (Some(url), Some(sha256)) = (crate::cuda_backend::download_url(), crate::cuda_backend::SHA256) else {
        return Err("this build of the app cannot download the CUDA backend".to_string());
    };
    let root = crate::gpu::cuda_root(&app)?;
    let reporter = Arc::clone(state.inner());
    crate::cuda_backend::install(&root, &url, sha256, move |downloaded, total| {
        reporter.send(Event::DownloadProgress { file: "CUDA backend".to_string(), downloaded, total });
    })
    .await?;
    if state.config().vlm_provider.as_deref() == Some("local") {
        state.inner().reinit_describer().await;
    }
    crate::gpu::status(&app)
}

/// Deletes the downloaded CUDA backend; if it is in use, at the next start.
#[tauri::command]
pub fn remove_cuda_backend(app: tauri::AppHandle) -> Result<crate::gpu::GpuStatus, String> {
    crate::cuda_backend::remove(&crate::gpu::cuda_root(&app)?)?;
    crate::gpu::status(&app)
}

/// The size in bytes of the Python environment of versions before 0.2.0, if
/// it is still there and the user has not said to keep it: the frontend then
/// offers to delete it.
#[tauri::command]
pub async fn old_python_env(app: tauri::AppHandle, state: State<'_, Arc<AppState>>) -> Result<Option<u64>, String> {
    use tauri::Manager;
    let app_data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    let settings_path = state.settings_path().clone();
    // Adding up thousands of files takes a moment; not on the async runtime.
    tauri::async_runtime::spawn_blocking(move || crate::old_python::found(&app_data_dir, &settings_path))
        .await
        .map_err(|e| e.to_string())
}

/// Deletes the old Python environment (`keep` is `false`), or records that the
/// user wants to keep it and must not be asked again (`keep` is `true`).
#[tauri::command]
pub async fn answer_old_python_env(app: tauri::AppHandle, keep: bool) -> Result<(), String> {
    use tauri::Manager;
    let app_data_dir = app.path().app_data_dir().map_err(|e| e.to_string())?;
    tauri::async_runtime::spawn_blocking(move || {
        if keep { crate::old_python::keep(&app_data_dir) } else { crate::old_python::remove(&app_data_dir) }
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Opens the folder with the licences and notices that ship with the app
/// (`NOTICE.md`, the GPL text and source offer for `kokoro-espeak`, and the
/// licences of the Rust dependencies).
#[tauri::command]
pub fn open_licenses(app: tauri::AppHandle) -> Result<(), String> {
    use tauri::Manager;
    use tauri_plugin_opener::OpenerExt;
    // `tauri dev` doesn't copy the resources next to the executable; the same
    // files are in the repository.
    let dir = if cfg!(debug_assertions) {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..")
    } else {
        app.path().resource_dir().map_err(|e| e.to_string())?.join("licenses")
    };
    if !dir.is_dir() {
        return Err(format!("{} not found", dir.display()));
    }
    app.opener().open_path(dir.to_string_lossy(), None::<&str>).map_err(|e| e.to_string())
}
