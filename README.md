# whisper-diarization-container

Ready-to-run container image for [MahmoudAshraf97/whisper-diarization](https://github.com/MahmoudAshraf97/whisper-diarization)
(faster-whisper transcription + NeMo speaker diarization).

## Image

Published to GHCR from every commit to `main`:

```text
ghcr.io/fabceolin/whisper-diarization-container:gpu
```

GPU only (NVIDIA CUDA 12.9 base, `linux/amd64`) — this pipeline (large-v3 Whisper + NeMo Sortformer/MSDD)
is compute-heavy enough that a CPU path isn't worth publishing.

## Requirements

- Docker with NVIDIA GPU support (NVIDIA Container Toolkit).
- A reasonably modern CUDA-capable GPU. torch 2.6.0+cu124 (this image's build) drops support for
  older architectures like Pascal (e.g. Tesla P40) -- Ampere/Turing+ cards work fine.

## Run

```bash
mkdir -p data cache
cp meeting.m4a data/

docker run --rm --gpus all \
  -v "$PWD/data:/data" \
  -v "$PWD/cache:/root/.cache" \
  -e HF_TOKEN="$HF_TOKEN" \
  ghcr.io/fabceolin/whisper-diarization-container:gpu \
  -a /data/meeting.m4a --no-stem --suppress_numerals \
  --whisper-model large-v3 --language pt --diarizer sortformer --device cuda
```

Output is written **next to the input** by the upstream script: `data/meeting.txt` (speaker-labelled
transcript) and `data/meeting.srt` (subtitles). `data` must be read-write. `cache` persists Hugging
Face + NeMo model downloads across runs (`faster-whisper`, `ctc-forced-aligner`, NeMo
MSDD/Sortformer, punctuation model) — first run downloads several GB, later runs reuse it.

Defaults above (`--no-stem --diarizer sortformer`) are what actually works for mono
meeting/Discord-style recordings: the upstream default (`msdd` diarizer + demucs source
separation) collapses multiple speakers into one on mixed mono audio and the demucs pass can OOM.
See [`diarize.py`'s own `--help`](https://github.com/MahmoudAshraf97/whisper-diarization#command-line-options)
for the full flag set.

## Run on Kubernetes (k3s)

See [`charts/whisper-diarization/README.md`](charts/whisper-diarization/README.md) for a Helm
chart that runs this as a Job per file (1 GPU per Job) — same pattern as
[unlimited-ocr-container](https://github.com/fabceolin/unlimited-ocr-container)'s chart, and
reuses whatever `nvidia-device-plugin` pool that chart's `ocr-gpu-infra` release already installs.

## Development

```bash
docker build -t whisper-diarization-container:gpu .
```

The image pins a specific `whisper-diarization` commit (`WHISPER_DIARIZATION_REF` build arg) for
reproducibility rather than tracking a branch.

## License

This repository (Dockerfile, Helm chart, wrapper scripts) is MIT licensed — see [LICENSE](LICENSE).
The vendored [whisper-diarization](https://github.com/MahmoudAshraf97/whisper-diarization) project
built into the image is BSD-2-Clause licensed by its own author.
