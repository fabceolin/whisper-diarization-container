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
from fastapi.responses import PlainTextResponse
from kubernetes import client, config

NAMESPACE = os.environ.get("DIAR_NAMESPACE", "default")
IMAGE = os.environ["DIAR_IMAGE"]
RUNTIME_CLASS = os.environ.get("DIAR_RUNTIME_CLASS", "nvidia")
GPU_COUNT = os.environ.get("DIAR_GPU_COUNT", "1")
GPU_RESOURCE_NAME = os.environ.get("DIAR_GPU_RESOURCE_NAME", "nvidia.com/gpu")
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

DATA_DIR = Path("/data")

config.load_incluster_config()
batch_v1 = client.BatchV1Api()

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
    format: str = Query("txt", pattern="^(txt|srt)$"),
    x_api_key: Optional[str] = Header(default=None),
):
    check_api_key(x_api_key)

    request_id = uuid.uuid4().hex[:12]
    input_name = file.filename or "input.wav"
    work_dir = DATA_DIR / f"api-{request_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    input_path = work_dir / input_name
    with input_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    job_manifest, job_name = build_job(
        request_id, input_name, no_stem, suppress_numerals, whisper_model, batch_size, language, diarizer
    )

    try:
        batch_v1.create_namespaced_job(namespace=NAMESPACE, body=job_manifest)
        wait_for_job(job_name)

        stem = os.path.splitext(input_name)[0]
        out_path = work_dir / f"{stem}.{format}"
        if not out_path.exists():
            raise HTTPException(500, "job completed but produced no output")

        text = out_path.read_text(encoding="utf-8-sig")
        media_type = "text/plain" if format == "txt" else "application/x-subrip"
        return PlainTextResponse(
            text, media_type=media_type, headers={"X-Request-Id": request_id}
        )
    except JobFailed as e:
        raise HTTPException(502, f"diarization job failed: {e}")
    except JobTimeout as e:
        raise HTTPException(504, str(e))
    finally:
        cleanup_job(job_name)
        shutil.rmtree(work_dir, ignore_errors=True)
