# whisper-diarization Helm chart

Runs [whisper-diarization-container](https://github.com/fabceolin/whisper-diarization-container)
(faster-whisper transcription + NeMo speaker diarization) as a Kubernetes `Job` on k3s — same
pattern as [unlimited-ocr-container](https://github.com/fabceolin/unlimited-ocr-container)'s chart:
one Job per file, 1 GPU per Job, `hostPath` storage.

Reuses whatever `nvidia-device-plugin` pool is already installed on the cluster (e.g.
unlimited-ocr-container's `ocr-gpu-infra` release) — no separate device plugin here.

## 1. One-time: host directories

```bash
sudo mkdir -p /srv/whisper-diarization/{data,cache}
sudo chmod -R 777 /srv/whisper-diarization
```

`data` is read-write: it holds the input audio/video AND the `.txt`/`.srt` output the upstream
script writes next to it. `cache` persists Hugging Face + NeMo model downloads across runs
(mounted at `/root/.cache` in the container).

## 2. Per file: run the Job

```bash
cp meeting.m4a /srv/whisper-diarization/data/
helm install diar-meeting1 ./charts/whisper-diarization --set diarize.input=meeting.m4a

kubectl logs -f job/diar-meeting1-diar
```

Result lands in `/srv/whisper-diarization/data/meeting.txt` (speaker-labelled transcript) and
`meeting.srt` (subtitles). Each file should use its own Helm release name; `helm uninstall`
removes the finished Job (files on disk are untouched).

## Defaults

Mirrors the flags found to actually work well for mono meeting recordings (see
`~/diarize_bullet.sh` on `dev`): `--no-stem` (the default `msdd` + demucs source-separation
collapses everyone into 1 speaker on mono Discord/screen-record audio, and demucs OOMs),
`--diarizer sortformer` (NVIDIA's end-to-end model, separated 4 speakers where `msdd` gave 1),
`--suppress_numerals`, `--whisper-model large-v3`. Override via `--set diarize.<field>=...` — see
`values.yaml` for all knobs (language, batch size, HF token, resource limits, etc).

## Optional: HTTP API

A thin FastAPI front-end that accepts an audio/video file over HTTP, submits a Job identical in
shape to the one above per request, waits for it, and returns the speaker-labelled transcript (or
SRT via `?format=srt`).

Build and import the image once (no registry needed, same trick used for the main GPU image):

```bash
docker build -f api/Dockerfile -t whisper-diarization-api:local .
docker save whisper-diarization-api:local | sudo k3s ctr images import -
```

Install as its own release, `job.enabled=false` since this release only runs the API:

```bash
helm install diar-api ./charts/whisper-diarization -n whisper-diarization --create-namespace \
  --set api.enabled=true \
  --set job.enabled=false
```

Call it:

```bash
kubectl port-forward -n whisper-diarization svc/diar-api-api 8080:80 &

# synchronous: blocks until the job finishes, returns the transcript directly
curl -F file=@meeting.m4a "http://localhost:8080/v1/transcribe" -o meeting.txt
curl -F file=@meeting.m4a "http://localhost:8080/v1/transcribe?format=srt" -o meeting.srt

# asynchronous: returns immediately with a request_id, poll for the result
request_id=$(curl -s -F file=@meeting.m4a http://localhost:8080/v1/transcribe/async | jq -r .request_id)
until curl -s -o meeting.txt -w '%{http_code}' "http://localhost:8080/v1/transcribe/async/$request_id" | grep -q 200; do sleep 5; done
# ?format=srt works the same way on the result GET, e.g.:
curl -s -o meeting.srt "http://localhost:8080/v1/transcribe/async/$request_id?format=srt"
```

Use `/v1/transcribe/async` for anything that might run past a minute or two, or behind a proxy
with a fixed connection timeout (e.g. Cloudflare's ~100s edge timeout on non-Enterprise plans) —
the upload connection returns instantly and the job keeps running server-side regardless of
whether anyone is polling. `GET /v1/transcribe/async/{request_id}` returns `202 {"status":
"queued"}` while waiting on a free GPU, `202 {"status": "running"}` once actually processing, the
transcript (`200`) once it's done, `502` if the job failed, `404` for an unknown/expired
`request_id`. The result is consumed on read: the Job and its scratch data (both `.txt` and `.srt`,
always produced regardless of which `format` you end up asking for) are cleaned up right after a
successful `GET` returns it.

`--set api.apiKey=<secret>` gates requests behind a required `X-API-Key` header. Query params
(`no_stem`, `suppress_numerals`, `whisper_model`, `batch_size`, `language`, `diarizer`) override
the chart's `diarize.*` defaults per request on submission; `format` is picked at result time on
either endpoint flavor.

Optional `hotwords` (comma-separated names, at most 1000 characters, for example
`?hotwords=Odalys,%20QuorvaTech,%20Tiberius`) runs a second Whisper pass with these names as hotwords.
The plain pass stays the transcript; only short spans where the second pass has a listed name and
the plain pass has none are taken from it (`scripts/hotwords_merge.py`). Reason: with a prompt,
batched Whisper can replace a 30-second window with a hallucination ("Thank you for watching"), and
the merge never lets that window replace plain text. Cost: one more Whisper pass (about 45 s of GPU
for 20 min of audio). The job log lists each fix (`hotwords: 'oddities' -> 'Odalys'`). Without the
parameter the Job is the same as before.

On a cluster running a local registry mirror (see
[unlimited-ocr-container's chart README](https://github.com/fabceolin/unlimited-ocr-container/blob/main/charts/unlimited-ocr/README.md#local-registry-mirror-this-cluster)
for how `dev` sets this up), push the API image there instead of `k3s ctr images import` and add
`--set api.image.repository=localhost:5000/whisper-diarization-api`.
