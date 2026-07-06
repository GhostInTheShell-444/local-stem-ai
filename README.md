# MUSIC AI Local Studio

MUSIC AI Local Studio is a local-first audio separation dashboard for vocals, instrumental tracks, and multi-stem workflows.

The project runs on a local machine through a browser-based dashboard. The dashboard binds to `127.0.0.1` by default, writes runtime files under the local project folder, and does not upload audio to a cloud service by default. Uploaded audio files, generated stems, runtime logs, and temporary files are intended to remain local and are excluded from the release repository.

## Release status

Current release candidate: 1.0.0

This repository is prepared as a clean public/portfolio release.

Excluded from the public release:

- runtime input files
- generated output files
- logs
- trash/runtime deletion folders
- temporary files
- local diagnostic reports
- browser/headless audit profiles
- virtual environments
- large model files
- private audio files

## Main features

- Local web dashboard
- Local audio upload workflow
- Vocals / instrumental separation
- Roformer vocals workflow
- Four-stem workflow
- Job page
- Runtime job status
- Local GPU/CUDA-oriented setup
- Local runtime folders for input, output, logs, trash, and temporary files
- Multilingual interface work for French, English, and Hebrew

## Screenshots

The screenshots below show the dashboard and job tracking views without private audio, local paths, or generated outputs.

![Dashboard home](docs/screenshots/dashboard-home.png)

![Job page](docs/screenshots/job-page.png)

## Expected local layout

MUSIC_AI_LOCAL/
  dashboard/
    music_ai_dashboard.py
    start_music_ai_dashboard.sh
    assets/
  models/
    audio-separator/
  input/
    .gitkeep
  output/
    .gitkeep
  logs/
    .gitkeep
  trash/
    .gitkeep
  tmp/
    .gitkeep
  .venv/
  .gitignore
  LICENSE
  README.md
  requirements.txt
  VERSION

## Run locally

Requirements:

- Python 3.12 or newer
- a virtual environment with `requirements.txt` installed
- `ffmpeg` and `ffprobe` available on `PATH`
- local model weights under `models/audio-separator/`

From the project root:

    bash dashboard/start_music_ai_dashboard.sh

Then open:

    http://127.0.0.1:7865

The launcher resolves paths relative to the project folder and exports `MUSIC_AI_ROOT` for the dashboard process.

Optional runtime settings:

- `MUSIC_AI_PORT`: dashboard port, default `7865`
- `MUSIC_AI_ROOT`: runtime root, default project folder
- `MUSIC_AI_MAX_UPLOAD_MB`: maximum upload request size, default `2048`

## Runtime folders

These folders are runtime-only and should stay out of Git history:

- input/
- output/
- logs/
- trash/
- tmp/

Only .gitkeep placeholders are intended to remain in those folders for repository structure.

## Model files

Large model files are intentionally ignored by Git.

Expected local model location:

    models/audio-separator/

Model files such as .onnx, .ckpt, .pt, .pth, .th, and .safetensors must be obtained and stored locally according to their own licenses.

The repository includes lightweight audio-separator metadata used for local model discovery. It does not include model weights.

## Privacy note

This project is designed for local processing. Audio inputs, generated outputs, logs, diagnostics, local model files, and runtime files are excluded from the release repository. Third-party tooling may download missing model assets depending on its own configuration; store those assets locally and review their licenses before use.

## Security notes

- The dashboard is intended for trusted local use on `127.0.0.1`.
- Do not bind the dashboard to a public interface without adding authentication and network controls.
- Upload filenames are normalized before storage.
- Uploads are limited by `MUSIC_AI_MAX_UPLOAD_MB`.
- Output file actions are restricted to the local `output/` tree and moved to `trash/` instead of being permanently deleted.

## GitHub release policy

Before publishing, verify that the repository does not contain:

- private audio files
- generated stems
- logs
- browser profiles
- diagnostic reports
- backups
- virtual environments
- hardcoded personal paths
- secrets or tokens
- model weights unless explicitly intended and licensed

## License

All rights reserved unless explicitly stated otherwise. Third-party components remain subject to their own licenses.
