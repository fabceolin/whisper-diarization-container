"""Thin HTTP front-end for the whisper-diarization batch Job.

POST an audio/video file to /v1/transcribe; this creates a Kubernetes Job
identical in shape to the one templated by
charts/whisper-diarization/templates/job.yaml, waits for it to finish, and
returns the speaker-labelled transcript (and/or SRT) the upstream script
writes next to the input file.
"""
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi import Path as PathParam
from fastapi.responses import JSONResponse, PlainTextResponse
from kubernetes import client, config

NAMESPACE = os.environ.get("DIAR_NAMESPACE", "default")
IMAGE = os.environ["DIAR_IMAGE"]
RUNTIME_CLASS = os.environ.get("DIAR_RUNTIME_CLASS", "nvidia")
GPU_COUNT = os.environ.get("DIAR_GPU_COUNT", "1")
GPU_RESOURCE_NAME = os.environ.get("DIAR_GPU_RESOURCE_NAME", "nvidia.com/gpu")
# PriorityClass for Jobs that request GPUs; empty = cluster default.
PRIORITY_CLASS = os.environ.get("DIAR_PRIORITY_CLASS", "")
HOST_DATA_DIR = os.environ["DIAR_HOST_DATA_DIR"]
HOST_CACHE_DIR = os.environ["DIAR_HOST_CACHE_DIR"]
DEFAULT_NO_STEM = os.environ.get("DIAR_NO_STEM", "true").lower() == "true"
DEFAULT_SUPPRESS_NUMERALS = os.environ.get("DIAR_SUPPRESS_NUMERALS", "true").lower() == "true"
DEFAULT_WHISPER_MODEL = os.environ.get("DIAR_WHISPER_MODEL", "large-v3")
DEFAULT_BATCH_SIZE = os.environ.get("DIAR_BATCH_SIZE", "8")
DEFAULT_LANGUAGE = os.environ.get("DIAR_LANGUAGE", "pt")
DEFAULT_DIARIZER = os.environ.get("DIAR_DIARIZER", "sortformer")
JOB_TTL_SECONDS = int(os.environ.get("DIAR_JOB_TTL_SECONDS", "600"))
JOB_ACTIVE_DEADLINE = int(os.environ.get("DIAR_JOB_ACTIVE_DEADLINE", "7200"))
POLL_TIMEOUT_SECONDS = int(os.environ.get("DIAR_POLL_TIMEOUT_SECONDS", "7200"))
API_KEY = os.environ.get("DIAR_API_KEY", "")
# Whisper keeps at most ~223 prompt tokens; a longer list is cut by faster-whisper.
HOTWORDS_MAX_CHARS = 1000

DATA_DIR = Path("/data")

config.load_incluster_config()
batch_v1 = client.BatchV1Api()
core_v1 = client.CoreV1Api()

app = FastAPI(title="whisper-diarization-api")


class JobFailed(Exception):
    pass


class JobTimeout(Exception):
    pass


def check_api_key(x_api_key: Optional[str]):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def build_job(
    request_id: str,
    input_name: str,
    no_stem: bool,
    suppress_numerals: bool,
    whisper_model: str,
    batch_size: int,
    language: str,
    diarizer: str,
    hotwords: str = "",
):
    args = ["--audio", f"/data/api-{request_id}/{input_name}"]
    if no_stem:
        args.append("--no-stem")
    if suppress_numerals:
        args.append("--suppress_numerals")
    args += ["--whisper-model", whisper_model, "--batch-size", str(batch_size)]
    if language:
        args += ["--language", language]
    args += ["--device", "cuda", "--diarizer", diarizer]
    if hotwords.strip():
        # Opt-in second Whisper pass; without it the Job is the same as before.
        # "--hotwords=<value>" keeps argparse from reading a value that starts with "-" as an option.
        args.append(f"--hotwords={hotwords.strip()}")

    container = client.V1Container(
        name="whisper-diarization",
        image=IMAGE,
        image_pull_policy="IfNotPresent",
        args=args,
        resources=client.V1ResourceRequirements(limits={GPU_RESOURCE_NAME: GPU_COUNT}),
        volume_mounts=[
            client.V1VolumeMount(name="data", mount_path="/data"),
            client.V1VolumeMount(name="cache", mount_path="/root/.cache"),
        ],
    )

    pod_spec = client.V1PodSpec(
        restart_policy="Never",
        runtime_class_name=RUNTIME_CLASS,
        # Every Job here asks for a GPU (limit above), so every Job gets the class.
        priority_class_name=PRIORITY_CLASS or None,
        containers=[container],
        volumes=[
            client.V1Volume(
                name="data",
                host_path=client.V1HostPathVolumeSource(path=HOST_DATA_DIR, type="Directory"),
            ),
            client.V1Volume(
                name="cache",
                host_path=client.V1HostPathVolumeSource(path=HOST_CACHE_DIR, type="DirectoryOrCreate"),
            ),
        ],
    )
    job_name = f"diar-api-{request_id}"
    job = client.V1Job(
        metadata=client.V1ObjectMeta(
            name=job_name,
            labels={"app.kubernetes.io/name": "whisper-diarization-api-job"},
        ),
        spec=client.V1JobSpec(
            backoff_limit=0,
            ttl_seconds_after_finished=JOB_TTL_SECONDS,
            active_deadline_seconds=JOB_ACTIVE_DEADLINE,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    labels={"app.kubernetes.io/name": "whisper-diarization-api-job"}
                ),
                spec=pod_spec,
            ),
        ),
    )
    return job, job_name


def wait_for_job(job_name: str, timeout: int = POLL_TIMEOUT_SECONDS, interval: float = 3.0):
    start = time.time()
    while time.time() - start < timeout:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
        if status.succeeded:
            return
        if status.failed:
            raise JobFailed(f"job {job_name} failed")
        time.sleep(interval)
    raise JobTimeout(f"job {job_name} timed out after {timeout}s")


def cleanup_job(job_name: str):
    try:
        batch_v1.delete_namespaced_job(
            name=job_name,
            namespace=NAMESPACE,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except client.exceptions.ApiException:
        pass


def job_paths(request_id: str) -> Path:
    return DATA_DIR / f"api-{request_id}"


def job_phase(job_name: str) -> str:
    """"queued" until the Job's Pod is actually Running -- distinguishes
    waiting on a free GPU (Pending) from doing real work (Running), since
    Job status alone (.status.active) doesn't tell them apart."""
    pods = core_v1.list_namespaced_pod(namespace=NAMESPACE, label_selector=f"job-name={job_name}").items
    return "running" if any(p.status.phase == "Running" for p in pods) else "queued"


def safe_ext(filename: Optional[str], default: str = ".wav") -> str:
    """Extension of the uploaded filename, or `default` if missing/unsafe.
    The upload is stored as `input<ext>` rather than the raw filename: diarize.py
    derives its output names from the input's stem, so this also makes the
    output path (`input.txt` / `input.srt`) deterministic for the async result
    lookup, and avoids using client-controlled text as a path component."""
    ext = Path(filename or "").suffix
    if not ext or "/" in ext or "\\" in ext or len(ext) > 10:
        return default
    return ext


def submit_job(
    file: UploadFile,
    no_stem: bool,
    suppress_numerals: bool,
    whisper_model: str,
    batch_size: int,
    language: str,
    diarizer: str,
    hotwords: str = "",
):
    """Validate + persist the upload and create the K8s Job. Returns (request_id, job_name, work_dir)."""
    request_id = uuid.uuid4().hex[:12]
    work_dir = job_paths(request_id)
    work_dir.mkdir(parents=True, exist_ok=True)
    input_name = f"input{safe_ext(file.filename)}"

    try:
        with (work_dir / input_name).open("wb") as f:
            shutil.copyfileobj(file.file, f)

        job_manifest, job_name = build_job(
            request_id,
            input_name,
            no_stem,
            suppress_numerals,
            whisper_model,
            batch_size,
            language,
            diarizer,
            hotwords,
        )
        batch_v1.create_namespaced_job(namespace=NAMESPACE, body=job_manifest)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise

    return request_id, job_name, work_dir


def read_result(work_dir: Path, format: str) -> str:
    out_path = work_dir / f"input.{format}"
    if not out_path.exists():
        raise HTTPException(500, "job completed but produced no output")
    return out_path.read_text(encoding="utf-8-sig")


@app.get("/v1/health")
def health():
    return {"status": "ok"}


@app.post("/v1/transcribe")
def transcribe(
    file: UploadFile = File(...),
    no_stem: bool = Query(DEFAULT_NO_STEM),
    suppress_numerals: bool = Query(DEFAULT_SUPPRESS_NUMERALS),
    whisper_model: str = Query(DEFAULT_WHISPER_MODEL),
    batch_size: int = Query(int(DEFAULT_BATCH_SIZE), ge=0, le=64),
    language: str = Query(DEFAULT_LANGUAGE),
    diarizer: str = Query(DEFAULT_DIARIZER, pattern="^(msdd|sortformer)$"),
    hotwords: str = Query("", max_length=HOTWORDS_MAX_CHARS),
    format: str = Query("txt", pattern="^(txt|srt)$"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Synchronous: blocks until the diarization job finishes and returns the
    transcript. Simple, but a long file can outlast intermediary timeouts (e.g.
    Cloudflare's fixed ~100s edge timeout) even though the job keeps running
    server-side. Prefer /v1/transcribe/async for anything that might take more
    than a minute or two -- diarization jobs routinely do. On failure -- job
    failure, timeout, or success with no output -- the Job and its data are
    left in place (until DIAR_JOB_TTL_SECONDS) instead of being wiped, so
    `kubectl logs job/<name>` stays inspectable."""
    check_api_key(x_api_key)
    request_id, job_name, work_dir = submit_job(
        file, no_stem, suppress_numerals, whisper_model, batch_size, language, diarizer, hotwords
    )

    try:
        wait_for_job(job_name)
    except JobFailed as e:
        raise HTTPException(
            502, f"diarization job failed: {e} (inspect: kubectl logs -n {NAMESPACE} job/{job_name})"
        )
    except JobTimeout as e:
        raise HTTPException(504, str(e))

    text = read_result(work_dir, format)  # raises 500 without touching the Job/dir if empty
    cleanup_job(job_name)
    shutil.rmtree(work_dir, ignore_errors=True)
    media_type = "text/plain" if format == "txt" else "application/x-subrip"
    return PlainTextResponse(
        text, media_type=media_type, headers={"X-Request-Id": request_id}
    )


@app.post("/v1/transcribe/async", status_code=202)
def transcribe_async_submit(
    file: UploadFile = File(...),
    no_stem: bool = Query(DEFAULT_NO_STEM),
    suppress_numerals: bool = Query(DEFAULT_SUPPRESS_NUMERALS),
    whisper_model: str = Query(DEFAULT_WHISPER_MODEL),
    batch_size: int = Query(int(DEFAULT_BATCH_SIZE), ge=0, le=64),
    language: str = Query(DEFAULT_LANGUAGE),
    diarizer: str = Query(DEFAULT_DIARIZER, pattern="^(msdd|sortformer)$"),
    hotwords: str = Query("", max_length=HOTWORDS_MAX_CHARS),
    x_api_key: Optional[str] = Header(default=None),
):
    """Asynchronous: creates the Job and returns immediately with a request_id.
    Poll GET /v1/transcribe/async/{request_id} for the result -- avoids any
    client- or proxy-side timeout on the upload connection since it never
    waits on the job. `format` is picked at result time, not here: both .txt
    and .srt are always produced."""
    check_api_key(x_api_key)
    request_id, _job_name, _work_dir = submit_job(
        file, no_stem, suppress_numerals, whisper_model, batch_size, language, diarizer, hotwords
    )
    return JSONResponse(
        {"request_id": request_id, "status": "queued", "result_url": f"/v1/transcribe/async/{request_id}"},
        status_code=202,
        headers={"X-Request-Id": request_id},
    )


@app.get("/v1/transcribe/async/{request_id}")
def transcribe_async_result(
    request_id: str = PathParam(..., pattern="^[0-9a-f]{12}$"),
    format: str = Query("txt", pattern="^(txt|srt)$"),
    x_api_key: Optional[str] = Header(default=None),
):
    """Poll for the result of a job submitted via POST /v1/transcribe/async.
    202 {"status": "queued"} while waiting on a free GPU, 202 {"status": "running"}
    once actually processing, 200 with the transcript once it's done, 502 if
    the job failed, 404 for an unknown request_id. Only a successful read
    cleans up the Job and its data (consumed on read); a failure -- either the
    Job itself failing, or it succeeding but producing no output -- leaves
    both in place so `kubectl logs job/<name>` and the raw output dir stay
    inspectable until the Job's own TTL (DIAR_JOB_TTL_SECONDS) sweeps them."""
    check_api_key(x_api_key)
    job_name = f"diar-api-{request_id}"
    work_dir = job_paths(request_id)

    try:
        status = batch_v1.read_namespaced_job_status(name=job_name, namespace=NAMESPACE).status
    except client.exceptions.ApiException as e:
        if e.status == 404:
            raise HTTPException(404, f"unknown request_id: {request_id}")
        raise

    if status.succeeded:
        text = read_result(work_dir, format)  # raises 500 without touching the Job/dir if empty
        cleanup_job(job_name)
        shutil.rmtree(work_dir, ignore_errors=True)
        media_type = "text/plain" if format == "txt" else "application/x-subrip"
        return PlainTextResponse(
            text, media_type=media_type, headers={"X-Request-Id": request_id}
        )

    if status.failed:
        raise HTTPException(
            502, f"diarization job failed: {job_name} (inspect: kubectl logs -n {NAMESPACE} job/{job_name})"
        )

    return JSONResponse({"request_id": request_id, "status": job_phase(job_name)}, status_code=202)
