# Interactive Live Commentary Assistant

A configurable desktop assistant that watches a region of your screen during
slow-paced live streams — photo editing, drawing, software development — and
provides spoken commentary through an animated 3D avatar. It combines a
vision-language model (VLM), text-to-speech, and a VRM avatar with
phoneme-based lip sync into a single installable application.

Built with [Tauri 2](https://tauri.app) (Rust shell + web frontend) and a
Python backend. The character model, voice, VLM, capture region, and all
prompts are user-configurable through the settings panel.

**Paper:** *Interactive Photography Critic Assistant for Live Streaming*
(submitted to EACL 2027 System Demonstrations). Extends the system presented
in [Rikters & Topić, IJCNLP-AACL 2025 System Demonstrations](https://aclanthology.org/2025.ijcnlp-demo.3/).

## Demo

[![Live commentary demo with animated avatar](https://img.youtube.com/vi/ol3w4FaAuZo/0.jpg)](https://www.youtube.com/watch?v=ol3w4FaAuZo)

Initial version without the animated avatar:

[![Initial demo](https://img.youtube.com/vi/07sU403hMWE/0.jpg)](https://www.youtube.com/watch?v=07sU403hMWE)

## Installation

Pre-built installers are published with each release:

**[⬇ Download for Windows / macOS](https://github.com/M4t1ss/live-photo-commentary/releases)**

| Platform | Package |
|----------|---------|
| Windows  | NSIS installer (`.exe`) |
| macOS    | `.dmg` / zip |
| Linux    | deb / AppImage targets configured; not yet published |

On first start the app downloads and initialises the selected VLM (local
models) or asks for an API key (cloud models). Local models run on consumer
GPUs; see the benchmark table below for expected speeds.

## Features

- **Any VLM, local or cloud.** Pick from a catalogue of local models
  (Qwen3-VL, InternVL3.5, Gemma 3/4, Phi-4 multimodal, FastVLM, and more —
  see `backend/live_photo_commentary/vlm_models.yaml`) or cloud APIs
  (Gemini, OpenAI). The catalogue is plain YAML; add any Hugging Face
  model ID with optional processor/generation kwargs.
- **3D avatar with lip sync.** Any [VRM](https://vroid.com) character model
  can be drag-and-dropped onto the window. Speech is synthesised with
  Kokoro-82M (ONNX, timestamped), and phoneme timings drive viseme-level
  lip sync. Emotion tags generated inline by the VLM drive facial
  expressions and animation clips.
- **Interaction flow.** Welcome, idle-timeout (dance), and farewell
  sequences; the avatar walks in and out of the screen; a configurable
  difference threshold suppresses repeated commentary when the screen has
  not meaningfully changed.
- **Fully configurable.** Settings tabs cover model selection, screenshot
  capture region and delay, UI (avatar, voice, subtitle colour/position/
  size), and every prompt (description, history compaction, welcome,
  farewell, inactivity complaint).
- **Slow-paced task friendly.** Designed for streams where long silences
  are normal — the assistant fills the gap with domain-appropriate
  commentary instead of generic chat.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│ Tauri shell (Rust)                                  │
│  • window, screenshots, CUDA/flash-attn checks      │
│  • bundles & supervises the Python backend (uv)     │
├─────────────────────────────────────────────────────┤
│ Frontend (web)                                      │
│  • three.js + @pixiv/three-vrm avatar rendering     │
│  • phoneme→viseme lip sync, subtitles, settings UI  │
├─────────────────────────────────────────────────────┤
│ Python backend (FastAPI + websockets)               │
│  • VLM describers: local (transformers) & remote    │
│    (Gemini, OpenAI)                                 │
│  • Kokoro TTS with phoneme timestamps (misaki/ONNX) │
│  • screenshot capture, diff threshold, history      │
└─────────────────────────────────────────────────────┘
```

- `src-tauri/` — Rust application shell
- `frontend/` — avatar rendering, lip sync, subtitles, settings
- `backend/` — Python package `live_photo_commentary` (VLM describers,
  TTS synthesizers, screenshot pipeline, prompts)

### Development

Requires Rust, Node (for the frontend assets), and Python 3.12 with [uv](https://docs.astral.sh/uv/).

```bash
# backend
cd backend && uv sync

# run in development (from src-tauri/)
cargo tauri dev
```

## Evaluation: photography critique benchmark

As part of the accompanying paper we built **FroKnows Photo Critiques**, a
dataset of 141 expert photo-critique moments (image frame + transcribed
commentary) from 14 episodes of a YouTube photography-review series, and
evaluated six VLMs on generating critiques for the frames, under two prompt
variants: a neutral *professional photographer* prompt (**Pro**) and a
persona prompt imitating the channel's critic (**Fro**).

Results (141 records per cell; ROUGE-L F1 and BERTScore F1; Δ = Fro − Pro):

| Model | Summary ROUGE-L Pro→Fro | Commentary ROUGE-L Pro→Fro | Commentary BERTScore Pro→Fro |
|---|---|---|---|
| Gemini 3.5 Flash Lite | 20.7 → 17.1 (−3.6) | 13.3 → 14.2 (+0.9) | 47.8 → 50.1 (+2.3) |
| GPT-5.6 Luna | 21.5 → 19.3 (−2.2) | 12.8 → 14.3 (+1.5) | 46.9 → 49.0 (+2.1) |
| InternVL3.5-8B | 18.8 → 16.7 (−2.1) | 12.5 → 13.2 (+0.7) | 49.0 → 49.5 (+0.5) |
| Qwen3-VL-8B | 17.4 → 17.0 (−0.4) | 12.4 → 13.2 (+0.8) | 48.1 → 48.4 (+0.3) |
| Gemma-4 E4B | 17.8 → 15.7 (−2.1) | 11.8 → 13.0 (+1.1) | 48.1 → 50.1 (+2.0) |
| FastVLM-7B | 19.5 → 18.2 (−1.3) | 13.8 → 13.0 (−0.8) | 49.4 → 46.8 (−2.6) |

Takeaways:

- Open-weight models are competitive with frontier API models on this
  domain-specific task — relevant for a streaming assistant that should run
  on consumer hardware.
- The persona prompt improves commentary-style similarity (longer, more
  conversational output) at the cost of summary-style similarity; FastVLM-7B
  is the only model that degrades on both commentary metrics.
- Absolute ROUGE-L scores are low (~12–14): surface-form overlap with one
  critic's transcripts is a weak proxy for critique quality. See the paper
  for topic-coverage and sentiment-alignment results and their caveats.

Evaluation code and the dataset are being prepared for release alongside
the paper's camera-ready version; the dataset is currently available on
request (private Hugging Face repository).

## Speed on consumer hardware

Description-generation time in seconds per screenshot (from the paper's
system evaluation; `-` = unsuccessful run):

| Model | Size | RTX 3090 | GTX 1650 Laptop | RTX 3070 Laptop | RTX 4070 Laptop | RTX 4090 Laptop | M3 Pro 18GB |
|---|---|---:|---:|---:|---:|---:|---:|
| Phi-3.5-vision | 4.2B | 9.8 | 111.0 | 11.0 | 13.6 | 10.0 | 103.4 |
| Gemma-3 | 4B | 25.9 | 548.3 | 25.5 | 34.6 | 25.2 | 38.3 |
| Qwen2.5-VL | 3B | 9.9 | 247.2 | 12.4 | 19.3 | 11.1 | 20.7 |
| Qwen2.5-VL | 7B | 10.2 | – | 12.4 | 32.9 | 10.6 | – |
| FastVLM | 0.5B | 9.1 | 13.7 | 6.7 | 11.0 | 8.7 | 7.3 |
| FastVLM | 1.5B | 11.4 | – | 8.4 | 16.0 | 11.6 | 12.9 |
| FastVLM | 7B | 12.1 | – | 12.9 | 25.8 | 11.9 | – |

(Phi-4-multimodal and Gemma-3-12B rows omitted for space; see the paper for
the full table. 4-bit quantisation substantially changes these numbers.)

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you use this system, please cite the foundation demo paper:

```bibtex
@inproceedings{rikters2025commentator,
  title     = {Real-time Commentator Assistant for Photo Editing Live Streaming},
  author    = {Rikters, Mat{\=i}ss and Topi{\'c}, Goran},
  booktitle = {Proceedings of the 14th International Joint Conference on
               Natural Language Processing and the 4th Conference of the
               Asia-Pacific Chapter of the Association for Computational
               Linguistics: System Demonstrations},
  year      = {2025},
  url       = {https://aclanthology.org/2025.ijcnlp-demo.3/}
}
```

The photography-critique extension paper (EACL 2027 System Demonstrations
submission) builds on this work; its BibTeX entry will be added upon
publication.
