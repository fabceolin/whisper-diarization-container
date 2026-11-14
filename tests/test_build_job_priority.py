import importlib
import sys
from pathlib import Path

import pytest
from kubernetes import config

ROOT = Path(__file__).resolve().parent.parent
ENV = {
    "DIAR_IMAGE": "img:test",
    "DIAR_HOST_DATA_DIR": "/d",
    "DIAR_HOST_CACHE_DIR": "/c",
}


@pytest.fixture(autouse=True)
def _isola_app():
    """Keep api/app.py out of sys.modules before and after every test."""
    sys.modules.pop("app", None)
    yield
    sys.modules.pop("app", None)


def _carregar(monkeypatch, **env):
    """Set env, stub the in-cluster config and import a fresh api/app.py."""
    monkeypatch.delenv("DIAR_PRIORITY_CLASS", raising=False)
    for key, value in {**ENV, **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(config, "load_incluster_config", lambda: None)
    monkeypatch.syspath_prepend(str(ROOT / "api"))
    return importlib.import_module("app")


def _spec(app):
    job, _ = app.build_job("r1", "a.wav", True, True, "large-v3", 8, "pt", "msdd")
    return job.spec.template.spec


def test_job_carrega_a_classe_oportunista(monkeypatch):
    app = _carregar(monkeypatch, DIAR_PRIORITY_CLASS="gpu-opportunistic")
    spec = _spec(app)
    assert spec.priority_class_name == "gpu-opportunistic"
    assert spec.termination_grace_period_seconds is None


def test_sem_env_nao_pede_classe(monkeypatch):
    app = _carregar(monkeypatch, DIAR_PRIORITY_CLASS="")
    assert _spec(app).priority_class_name is None


def test_app_nao_vaza_entre_testes():
    # Runs after the tests above, which import app: the fixture must have dropped it.
    assert "app" not in sys.modules
