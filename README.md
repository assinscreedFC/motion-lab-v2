# motion-lab

[![tests](https://github.com/assinscreedFC/motion-lab-v2/actions/workflows/tests.yml/badge.svg)](https://github.com/assinscreedFC/motion-lab-v2/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Measured quality control for vertical talking-head videos (Reels, TikTok, Shorts).** It also automates the rough cut.

[Version française](README.fr.md)

You film yourself reading a script and do many retakes. Turning that footage into a short usually means scrubbing a timeline by hand and hoping nobody notices the blink after a cut. motion-lab does those steps in a reproducible way, with measurements rather than eyeballing:

- **Automatic rough cut from a script.** For each sentence of your teleprompter text, it keeps the last good take. It also removes pauses, fillers ("euh") and off-script talk, and cuts on word boundaries.
- **Blinks at cuts.** A cut followed by closed eyes within 0.2 s reads as a mistake. The tool detects it (MediaPipe) and shifts the take start into a silence where the eyes are open.
- **Face framing.** It measures eye height per shot and offsets the video, so the face stays clear of captions and of the app's UI.
- **Pre-publish checks** that fail with exit code 1:
  - content inside the zones Instagram and TikTok cover with their UI;
  - a frozen image just before a cut;
  - a scene shorter than its shot;
  - a closing card shown over black;
  - closed eyes at cuts;
  - loudness (LUFS).
- **Review sheets** (PNG) for what cannot be measured:
  - a timeline strip with frames, waveform, spoken words and sound effects;
  - per-shot composition contact sheets;
  - a "blind test" pack, so a reviewer with no context can say what each scene shows.
- **Remotion assembly helpers.** A render queue with a crash-safe file lock: one render at a time, a dead process's lock is reclaimed, and the whole process tree is killed on timeout (`taskkill /T` on Windows, process group elsewhere). Also voice processing and mastering.

> Code comments, CLI messages and defaults are in **French**. The speech pipeline is tuned for French: Whisper language, filler words, number spelling and the forced aligner. See [Language](#language).

## How it fits together

```mermaid
flowchart LR
    A[rush.mp4 + prompteur.txt] --> B[derush.py<br/>Whisper vs script]
    B --> C[clignements.py<br/>blinks at cuts]
    C --> D[align.py<br/>word timings]
    D --> E[montage.json<br/>your edit]
    E --> F[assemble.py<br/>Remotion render + mastering]
    F --> G[controle.py<br/>measured checks + sheets]
```

`tools/reel.py` chains the first steps for one video folder.

## Which tools work on their own

| Tool | Input | Output | Needs |
|---|---|---|---|
| `derush.py` | video + script (one sentence per line) | `cut.mp4`, `cuts.json`, `derush.txt` | ffmpeg, faster-whisper |
| `transcribe.py` | audio file | word-level JSON + timestamped text | faster-whisper |
| `clignements.py` | reel folder after `derush.py` | report; `--appliquer --rendre` fixes the cuts | ffmpeg, MediaPipe model |
| `align.py` | `cut.mp4` + `cuts.json` | word timings (`startMs`/`endMs`) | `requirements-torch.txt` |
| `phrases.py` | reel folder with `work/words.json` | `work/phrases.md`, one timestamped line per sentence | – |
| `respirations.py` | voice WAV + word timings | the same voice with breaths lowered, same duration | numpy |
| `sfx_index.py` | your sound library in `assets/sfx/` | `assets/sfx/index.json` (duration, peak, RMS, attack, tags) | ffmpeg |
| `verrou_rendu.py` | (library) | cross-process render lock + `lancer_rendu()` with tree kill | – |
| `matte.py` | video | alpha matte (RobustVideoMatting or BiRefNet) | `requirements-torch.txt`, GPU |
| `eye_contact.py` | video | gaze corrected with NVIDIA Maxine | NVIDIA API key + NIM client |

These need **your own Remotion project** (not included):

| Tool | What it expects |
|---|---|
| `assemble.py` | A `Reel` composition that takes the generated `work/props.json`, with the project path in `MOTION_LAB_STUDIO`. The `montage.json` format follows the props of that composition. |
| `scene_remotion.py` | `<code>-Scene-Tall` and `<code>-Scene-Wide` compositions. |
| `controle.py`, `marges.py`, `frise.py`, `composition.py`, `planche.py`, `aveugle.py` | A reel assembled by `assemble.py` (`final.mp4` + `work/props.json`). |

Treat these as a reference implementation of a measured QC pipeline. Adapting `assemble.py` to your composition is the expected path.

## Install

Requirements: Python 3.11+ and `ffmpeg`/`ffprobe` on the `PATH`. Node.js is needed only for the Remotion tools. On Linux, MediaPipe also needs `libegl1` and `libgles2` (`sudo apt install ffmpeg libegl1 libgles2`).

```bash
git clone https://github.com/assinscreedFC/motion-lab-v2.git motion-lab
cd motion-lab
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tools/telecharger_modeles.py  # MediaPipe Face Landmarker (Apache 2.0), sha256-checked
# optional:
pip install -r requirements-torch.txt  # align.py, matte.py
cp .env.example .env                    # only for eye_contact.py (NVIDIA key)
```

No NVIDIA GPU? Whisper defaults to CUDA. Run it on the CPU with:

```bash
export MOTION_LAB_WHISPER_DEVICE=cpu MOTION_LAB_WHISPER_COMPUTE=int8   # slower, but works anywhere
```

## Quick start: rough cut of one take

```bash
mkdir -p reels/demo/rush
cp my_take.mp4 reels/demo/rush/
printf "First sentence of the script.\nSecond sentence.\n" > reels/demo/prompteur.txt

python tools/derush.py reels/demo/rush/my_take.mp4 reels/demo/prompteur.txt reels/demo/work
# -> reels/demo/work/cut.mp4   the cut
# -> reels/demo/work/derush.txt which take was kept for each sentence, and why
```

The script may carry delivery tags such as `[pause]` or `[monte]`. They are stripped before matching. Use `--reuse` to skip re-transcription: the cache is invalidated when the video file changes.

Full chain for one folder (rough cut, blinks, gaze, word timings):

```bash
python tools/reel.py reels/demo
```

## Configuration

All settings are optional environment variables (see `.env.example`).

| Variable | Default | Purpose |
|---|---|---|
| `MOTION_LAB_WHISPER_MODEL` | `large-v3` | faster-whisper model |
| `MOTION_LAB_WHISPER_DEVICE` | `cuda` | `cuda`, `cpu` or `auto` |
| `MOTION_LAB_WHISPER_COMPUTE` | `float16` | e.g. `int8` on CPU |
| `MOTION_LAB_LANGUAGE` | `fr` | Whisper language |
| `MOTION_LAB_STUDIO` | `./studio` | path to your Remotion project |
| `MOTION_LAB_PYTHON`, `MOTION_LAB_PYTHON_TORCH` | `.venv`, `.venv-matting` if present, else the current Python | interpreters used by `reel.py` |
| `DEEP_FILTER` | `deep-filter` on `PATH` | [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) voice denoiser (optional) |
| `NVIDIA_API_KEY` | – | `eye_contact.py` only |

## Language

`MOTION_LAB_LANGUAGE` changes what Whisper listens for. Some parts stay French-specific:

- the filler-word list in `derush.py`;
- number spelling (`num2words`, French);
- the wav2vec2 VoxPopuli FR model in `align.py`.

Pull requests that make these configurable are welcome.

## Tests

```bash
pip install -r requirements-dev.txt
python tools/telecharger_modeles.py
python -m pytest tests -q --cov=tools     # ~470 tests, ~89% coverage, ~1-2 min
python -m ruff check tools tests
```

The suite generates its videos with ffmpeg (`testsrc`, `sine`): no media is checked in. Tests that need the Remotion project, torchaudio or DeepFilterNet are skipped when those are missing. CI runs on Ubuntu, and development happens on Windows.

## Security notes on optional dependencies

- `matte.py` loads BiRefNet with `trust_remote_code=True`. Python code from `BIREFNET_DIR` is executed, so use only an official model at a pinned revision.
- `matte.py` and `om.py` import code cloned into `vendor/` (RobustVideoMatting, OpenMontage), and it runs with your permissions. Clone those projects from their official repositories. OpenMontage is AGPL-3.0, a different license from this repository's, and it is not redistributed here.
- `eye_contact.py` passes the NVIDIA key to the NIM client as `--api-key`, so the key shows in the process list. Avoid running it on shared machines.

## License

- Code: [MIT](LICENSE).
- IBM Plex Mono font: SIL OFL 1.1 (`fonts/OFL.txt`).
- MediaPipe Face Landmarker model: Apache 2.0. It is downloaded, not bundled.
- No sound effects are distributed: bring your own library.
