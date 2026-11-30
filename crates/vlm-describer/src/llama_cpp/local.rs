//! Local models with llama.cpp, which runs GGUF models. Experimental.

use std::ffi::CString;
use std::num::NonZeroU32;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use image::DynamicImage;
use image::imageops::FilterType;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaChatTemplate, LlamaModel};
use llama_cpp_2::mtmd::{
    MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunkType, MtmdInputChunks, MtmdInputText,
    mtmd_default_marker,
};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;

use crate::describer::{CancelFn, Resume};
use crate::error::{Error, Result};
use crate::prompts::{Segment, segments};

/// Room for two full-screen screenshots, the history and the reply.
const CONTEXT_SIZE: u32 = 8192;
const BATCH_SIZE: u32 = 2048;
/// llama.cpp's default micro-batch size, the least we ever use.
const MIN_UBATCH_SIZE: u32 = 512;
/// How many times an image that does not fit is shrunk before giving up.
const MAX_SHRINKS: usize = 3;

/// Called once, with a message for the user, when something about the model
/// is not as they set it (for example, screenshots are being reduced).
pub type Notice = Arc<dyn Fn(&str) + Send + Sync>;

/// The micro-batch size for a model whose images take at most
/// `image_max_tokens` tokens (`None`: whatever the model itself allows).
///
/// Gemma's image tokens are decoded with non-causal attention, which needs the
/// whole image in one micro-batch (`n_ubatch`); if it does not fit, llama.cpp
/// aborts the whole process. Gemma 4 uses up to 1120 tokens for an image, and
/// llama.cpp's default micro-batch is only 512. A bigger micro-batch costs
/// video memory, so it follows the cap when there is one.
fn ubatch_size(image_max_tokens: Option<u32>) -> u32 {
    match image_max_tokens {
        None => BATCH_SIZE,
        Some(n) => n.max(MIN_UBATCH_SIZE).div_ceil(256).saturating_mul(256).min(BATCH_SIZE),
    }
}

/// The factor for an image's width and height that brings an image of
/// `tokens` tokens to under `limit` tokens (the token count follows the
/// pixel count, with a little room for rounding).
fn shrink_factor(tokens: usize, limit: u32) -> f64 {
    ((limit as f64 / tokens as f64).sqrt() * 0.95).min(0.95)
}
/// Video memory kept free beside the model and its context, for the image
/// encoder's working memory (on top of the `mmproj` file's own size).
const IMAGE_ENCODER_RESERVE: usize = 1 << 30;

/// How replies are generated. The defaults are the Python backend's
/// (`default_generation_args` in `local_describer.py`).
#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// The longest reply, in tokens.
    pub max_new_tokens: usize,
    pub temperature: f32,
    /// Keep only the smallest set of tokens whose probabilities add up to
    /// this much. `None` (or 1.0) keeps all.
    pub top_p: Option<f32>,
    /// Keep only the most likely tokens. `None` keeps all.
    pub top_k: Option<i32>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self { max_new_tokens: 200, temperature: 1.0, top_p: None, top_k: Some(50) }
    }
}

pub struct LlamaCpp {
    backend: LlamaBackend,
    model: LlamaModel,
    mtmd: MtmdContext,
    template: LlamaChatTemplate,
    /// How replies are generated.
    pub sampling: Sampling,
    /// The largest image, in tokens, that is decoded in one go (see
    /// [`ubatch_size`]).
    ubatch: u32,
    notice: Option<Notice>,
    /// Whether the notice about reduced screenshots has been given.
    notified: AtomicBool,
}

fn local_error(e: impl std::error::Error + Send + Sync + 'static) -> Error {
    Error::Local(Box::new(e))
}

impl LlamaCpp {
    /// Loads a GGUF model and its vision projector (`mmproj`) file.
    /// `gpu_layers` is 0 for CPU only. Otherwise llama.cpp offloads as many
    /// layers as fit into the GPU's free memory (after the context and the
    /// image encoder), if it was built with a GPU backend that is loaded;
    /// a model that doesn't fit entirely runs partly on the CPU instead of
    /// overflowing into system memory, which is far slower.
    ///
    /// Only one can exist at a time: llama.cpp's backend is global, so drop
    /// the previous one before loading another.
    pub fn new(model_path: &Path, mmproj_path: &Path, gpu_layers: u32) -> Result<Self> {
        Self::with_image_limit(model_path, mmproj_path, gpu_layers, None)
    }

    /// Like [`new`](Self::new), with images limited to `image_max_tokens`
    /// tokens (`None`: the model's own limit). Fewer tokens make a frame
    /// faster and use less video memory, but show less detail. Only models
    /// that scale an image to a token budget (Gemma 4, Qwen, ...) obey it.
    pub fn with_image_limit(
        model_path: &Path,
        mmproj_path: &Path,
        gpu_layers: u32,
        image_max_tokens: Option<u32>,
    ) -> Result<Self> {
        let ubatch = ubatch_size(image_max_tokens);
        // llama.cpp logs a lot to stderr; send it to `tracing` instead.
        llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
        let backend = LlamaBackend::init().map_err(local_error)?;
        let mut params = LlamaModelParams::default();
        let mut use_gpu = gpu_layers > 0;
        if use_gpu {
            let devices = super::backend_devices();
            match super::preferred_gpu(&devices) {
                Some(gpu) => {
                    log::info!("using {} {}", gpu.backend, gpu.description);
                    params = params.with_devices(&[gpu.index]).map_err(local_error)?;
                }
                None => use_gpu = false,
            }
        }
        let mut params = Box::pin(params);
        if use_gpu {
            use_gpu = fit_to_memory(params.as_mut(), model_path, mmproj_path, ubatch);
        }
        if !use_gpu {
            params = Box::pin(LlamaModelParams::default().with_n_gpu_layers(0));
        }
        let model = LlamaModel::load_from_file(&backend, model_path, &params).map_err(local_error)?;
        log::info!("model loaded with {} GPU layers", params.n_gpu_layers());
        let mtmd_params = MtmdContextParams {
            use_gpu: use_gpu && params.n_gpu_layers() != 0,
            image_max_tokens: image_max_tokens.map_or(-1, |n| n.min(i32::MAX as u32) as i32),
            ..MtmdContextParams::default()
        };
        let mmproj = mmproj_path.to_string_lossy();
        let mtmd = MtmdContext::init_from_file(&mmproj, &model, &mtmd_params).map_err(local_error)?;
        let template = model.chat_template(None).map_err(local_error)?;
        Ok(Self {
            backend,
            model,
            mtmd,
            template,
            sampling: Sampling::default(),
            ubatch,
            notice: None,
            notified: AtomicBool::new(false),
        })
    }

    /// Sets where messages for the user go (see [`Notice`]).
    pub fn with_notice(mut self, notice: Notice) -> Self {
        self.notice = Some(notice);
        self
    }

    /// Sets how replies are generated.
    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    /// Runs on the calling thread; llama.cpp is not async, so this blocks
    /// until the reply is complete. Call it from a thread of its own.
    ///
    /// `cancel` is checked before every token, so a cancelled reply stops
    /// within one token's time; evaluating the prompt and images (a second or
    /// so) can't be interrupted, so it is checked before and after that.
    ///
    /// The tokens written so far are kept in `resume`. Given the same one
    /// again, for the same prompt and images, the call feeds them back into
    /// its fresh context, as it does the prompt, and writes on from there.
    pub(crate) async fn prompt_model(
        &self,
        user_prompt: &str,
        images: &[&DynamicImage],
        system_prompt: Option<&str>,
        cancel: CancelFn<'_>,
        resume: &mut Resume,
    ) -> Result<String> {
        if cancel() {
            return Err(Error::Cancelled);
        }
        // Images are marked in the text and passed in the same order.
        // Without placeholders, the images come first (as in Python).
        let marker = mtmd_default_marker();
        let segments = segments(user_prompt);
        let mut text = String::new();
        let mut ordered: Vec<&DynamicImage> = Vec::new();
        if !segments.iter().any(|s| matches!(s, Segment::Image(_))) {
            for image in images {
                text.push_str(marker);
                ordered.push(image);
            }
            text.push_str(user_prompt);
        } else {
            for segment in segments {
                match segment {
                    Segment::Text(t) => text.push_str(t),
                    Segment::Image(i) => {
                        if let Some(image) = images.get(i) {
                            text.push_str(marker);
                            ordered.push(image);
                        }
                    }
                }
            }
        }

        let mut messages = Vec::new();
        if let Some(system_prompt) = system_prompt.filter(|s| !s.is_empty()) {
            messages.push(("system", system_prompt));
        }
        messages.push(("user", &text));
        let prompt = self.apply_chat_template(&messages)?;
        log::debug!("prompt: {prompt}");

        let chunks = self.tokenize_fitting(&prompt, &ordered)?;

        let mut context = self
            .model
            .new_context(&self.backend, context_params(self.ubatch))
            .map_err(local_error)?;
        if cancel() {
            return Err(Error::Cancelled);
        }
        let mut n_past = chunks
            .eval_chunks(&self.mtmd, &context, 0, 0, BATCH_SIZE as i32, true)
            .map_err(local_error)?;

        let mut sampler = sampler(&self.sampling);
        let vocab = self.model.vocab();
        let mut output = Vec::new();
        // What an earlier, cancelled call wrote goes in like the prompt did:
        // one decode, whose last token's logits the next token is sampled from.
        if !resume.tokens.is_empty() {
            let last = resume.tokens.len() - 1;
            let mut written = LlamaBatch::new(resume.tokens.len(), 1);
            for (i, &id) in resume.tokens.iter().enumerate() {
                let token = LlamaToken(id);
                written.add(token, n_past + i as i32, &[0], i == last).map_err(local_error)?;
                sampler.accept(token);
                output.extend(vocab.token_to_piece(token, false, None));
            }
            context.decode(&mut written).map_err(local_error)?;
            n_past += resume.tokens.len() as i32;
        }
        let mut batch = LlamaBatch::new(1, 1);
        for _ in resume.tokens.len()..self.sampling.max_new_tokens {
            if cancel() {
                return Err(Error::Cancelled);
            }
            let token = sampler.sample(&context, -1);
            sampler.accept(token);
            if vocab.is_eog(token) {
                break;
            }
            output.extend(vocab.token_to_piece(token, false, None));
            resume.tokens.push(token.0);
            batch.clear();
            batch.add(token, n_past, &[0], true).map_err(local_error)?;
            context.decode(&mut batch).map_err(local_error)?;
            n_past += 1;
        }
        // Finished: nothing left to carry on from.
        resume.tokens.clear();

        let text = String::from_utf8_lossy(&output).trim().to_string();
        if text.is_empty() {
            return Err(Error::EmptyResponse { provider: "llama.cpp" });
        }
        Ok(text)
    }

    /// Turns the prompt and its images into llama.cpp's chunks, making sure
    /// every image fits in one micro-batch, or llama.cpp aborts the whole
    /// process when it decodes it (see [`ubatch_size`]). An image that is too
    /// big (the model's own limit is above the micro-batch) is shrunk and
    /// tokenized again, up to `MAX_SHRINKS` times, with a notice the first
    /// time; if it still does not fit, that is an error that says what to
    /// change.
    fn tokenize_fitting(&self, prompt: &str, images: &[&DynamicImage]) -> Result<MtmdInputChunks> {
        let non_causal = self.mtmd.decode_use_non_causal();
        let mut scale = 1.0_f64;
        for attempt in 0..=MAX_SHRINKS {
            let bitmaps = images
                .iter()
                .map(|image| {
                    let rgb = if scale < 1.0 {
                        let width = ((image.width() as f64 * scale) as u32).max(1);
                        let height = ((image.height() as f64 * scale) as u32).max(1);
                        image.resize_exact(width, height, FilterType::Triangle).to_rgb8()
                    } else {
                        image.to_rgb8()
                    };
                    MtmdBitmap::from_image_data(rgb.width(), rgb.height(), rgb.as_raw())
                })
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(local_error)?;
            let bitmap_refs: Vec<&MtmdBitmap> = bitmaps.iter().collect();
            let chunks = self
                .mtmd
                .tokenize(
                    MtmdInputText { text: prompt.to_string(), add_special: true, parse_special: true },
                    &bitmap_refs,
                )
                .map_err(local_error)?;
            if !non_causal {
                return Ok(chunks);
            }
            let largest = (0..chunks.len())
                .filter_map(|i| chunks.get(i))
                .filter(|chunk| chunk.chunk_type() == MtmdInputChunkType::Image)
                .map(|chunk| chunk.n_tokens())
                .max()
                .unwrap_or(0);
            if largest <= self.ubatch as usize {
                return Ok(chunks);
            }
            if attempt == MAX_SHRINKS {
                return Err(Error::Local(
                    format!(
                        "an image takes {largest} tokens, but this model can take {} at once. Choose a lower \
                         'Image detail' in Settings, or set \"image_max_tokens\" in the model overrides",
                        self.ubatch
                    )
                    .into(),
                ));
            }
            scale *= shrink_factor(largest, self.ubatch);
            log::warn!("an image takes {largest} tokens, more than the {} that fit at once; shrinking it", self.ubatch);
            self.notify_once(images, scale);
        }
        unreachable!("the last attempt returns")
    }

    /// Tells the user, the first time only, that screenshots are being reduced.
    fn notify_once(&self, images: &[&DynamicImage], scale: f64) {
        let (Some(notice), Some(image)) = (&self.notice, images.first()) else { return };
        if self.notified.swap(true, Ordering::Relaxed) {
            return;
        }
        notice(&format!(
            "Screenshots are larger than this model can take at once, so they are reduced to about {}×{}. \
             'Image detail' in Settings sets how large they are.",
            (image.width() as f64 * scale) as u32,
            (image.height() as f64 * scale) as u32,
        ));
    }

    /// Formats `(role, content)` messages as a prompt. llama.cpp's own
    /// template engine only knows a fixed list of chat formats (not, e.g.,
    /// Gemma 4's), so other templates are rendered as Jinja, like Hugging
    /// Face's `apply_chat_template` does.
    fn apply_chat_template(&self, messages: &[(&str, &str)]) -> Result<String> {
        let chat = messages
            .iter()
            .map(|&(role, content)| LlamaChatMessage::new(role.into(), content.into()))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(local_error)?;
        if let Ok(prompt) = self.model.apply_chat_template(&self.template, &chat, true) {
            return Ok(prompt);
        }
        let template = self.template.to_str().map_err(local_error)?;
        render_jinja_template(template, messages).map_err(local_error)
    }
}

fn context_params(ubatch: u32) -> LlamaContextParams {
    LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(CONTEXT_SIZE))
        .with_n_batch(BATCH_SIZE)
        .with_n_ubatch(ubatch)
}

/// Lets llama.cpp choose how many layers go to the GPU so that the model, a
/// context and the image encoder fit into its free memory. Returns false if
/// there is no way to (including when there is no GPU), and the model should
/// run on the CPU.
fn fit_to_memory(params: Pin<&mut LlamaModelParams>, model_path: &Path, mmproj_path: &Path, ubatch: u32) -> bool {
    let Ok(path) = CString::new(model_path.to_string_lossy().as_bytes()) else {
        return false;
    };
    let mmproj_size = std::fs::metadata(mmproj_path).map_or(0, |m| m.len() as usize);
    let mut margins = vec![mmproj_size + IMAGE_ENCODER_RESERVE; llama_cpp_2::max_devices()];
    // ggml's `GGML_LOG_LEVEL_WARN`, for the fitting output. The type of ggml's
    // log levels (a C enum) is `i32` on Windows but `u32` elsewhere, and this
    // crate can't name it, so leave the literal to be inferred.
    let log_level = 3;
    match params.fit_params(&path, &mut context_params(ubatch), &mut margins, CONTEXT_SIZE, log_level) {
        Ok(_) => true,
        Err(e) => {
            log::warn!("model does not fit the GPU ({e}); using the CPU");
            false
        }
    }
}

/// Filters in the order Hugging Face's `generate` applies them: temperature,
/// then top-k, then top-p, then a random pick.
fn sampler(sampling: &Sampling) -> LlamaSampler {
    let mut samplers = vec![LlamaSampler::temp(sampling.temperature)];
    if let Some(k) = sampling.top_k {
        samplers.push(LlamaSampler::top_k(k));
    }
    if let Some(p) = sampling.top_p.filter(|&p| p < 1.0) {
        samplers.push(LlamaSampler::top_p(p, 1));
    }
    samplers.push(LlamaSampler::dist(rand_seed()));
    LlamaSampler::chain_simple(samplers)
}

fn render_jinja_template(
    template: &str,
    messages: &[(&str, &str)],
) -> std::result::Result<String, minijinja::Error> {
    let mut env = minijinja::Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    // Python methods such as `dict.get` and `str.split`, used by templates.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function("raise_exception", |message: String| -> std::result::Result<String, _> {
        Err(minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, message))
    });
    env.add_template("chat", template)?;
    let messages: Vec<_> = messages
        .iter()
        .map(|&(role, content)| minijinja::context! { role, content })
        .collect();
    // No BOS token here: tokenizing adds it.
    env.get_template("chat")?.render(minijinja::context! {
        messages,
        add_generation_prompt => true,
        bos_token => "",
    })
}

fn rand_seed() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_micro_batch_follows_the_image_cap() {
        assert_eq!(ubatch_size(None), 2048, "no cap: room for the biggest Gemma 4 image");
        assert_eq!(ubatch_size(Some(70)), 512, "never below llama.cpp's default");
        assert_eq!(ubatch_size(Some(280)), 512);
        assert_eq!(ubatch_size(Some(560)), 768, "rounded up to a multiple of 256");
        assert_eq!(ubatch_size(Some(1120)), 1280);
        assert_eq!(ubatch_size(Some(100_000)), 2048, "never above the batch size");
    }

    #[test]
    fn a_shrunk_image_ends_up_under_the_limit() {
        // Tokens follow the pixel count, so the sides shrink by the square root.
        let factor = shrink_factor(2250, 1024);
        assert!(factor < 1.0);
        assert!(2250.0 * factor * factor < 1024.0);
        assert!(shrink_factor(1030, 1024) < 0.96, "always shrinks, even for a near miss");
    }
}
