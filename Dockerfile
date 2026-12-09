ARG DEBIAN_FRONTEND=noninteractive
ARG WHISPER_DIARIZATION_REF=8d87f2e14753c279433b521e02932a6fccc8919d

FROM nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04 AS gpu

ARG DEBIAN_FRONTEND
ARG WHISPER_DIARIZATION_REF

# NeMo's own model cache (~/.cache/torch/NeMo) does NOT respect HF_HOME, so
# instead of chasing every cache path individually, the whole /root/.cache is
# mounted as one persistent volume in the Helm chart -- covers HF_HOME,
# ~/.cache/torch/NeMo, and anything else (sentence-transformers, etc).
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    cython3 \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
  && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv \
  && python -m pip install --upgrade pip setuptools wheel

WORKDIR /opt
RUN git clone https://github.com/MahmoudAshraf97/whisper-diarization.git /opt/whisper-diarization \
  && cd /opt/whisper-diarization \
  && git checkout "${WHISPER_DIARIZATION_REF}"

WORKDIR /opt/whisper-diarization
RUN python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124 \
  && python -m pip install -c constraints.txt -r requirements.txt

# Optional --hotwords: a second Whisper pass with the names, merged name-only into the plain pass.
COPY scripts/hotwords_merge.py /opt/whisper-diarization/hotwords_merge.py
COPY scripts/diarize-hotwords.patch /tmp/diarize-hotwords.patch
RUN git apply /tmp/diarize-hotwords.patch && rm /tmp/diarize-hotwords.patch

COPY scripts/entrypoint.sh /usr/local/bin/whisper-diarize
RUN chmod +x /usr/local/bin/whisper-diarize \
  && mkdir -p /workspace

WORKDIR /workspace
ENTRYPOINT ["whisper-diarize"]
CMD ["--help"]
