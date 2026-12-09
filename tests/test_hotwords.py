import importlib
import sys
from pathlib import Path

import pytest
from kubernetes import config

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from hotwords_merge import merge, term_tokens  # noqa: E402

HOTWORDS = "Odalys, QuorvaTech, Tiberius, T1 to T9, North Pier"


def test_term_tokens_keeps_only_name_like_words():
    assert term_tokens(HOTWORDS) == {"odalys", "quorvatech", "tiberius", "t1", "t9", "north", "pier"}


def test_name_fix_is_taken():
    plain = "the thing with oddities is that he comes through Carver."
    boosted = "the thing with Odalys is that he comes through QuorvaTech."
    text, fixes = merge(plain, boosted, HOTWORDS)
    assert text == "the thing with Odalys is that he comes through QuorvaTech."
    assert fixes == [("oddities", "Odalys"), ("Carver.", "QuorvaTech.")]


def test_lost_window_in_boosted_text_keeps_plain_words():
    plain = "I talked with tibbyrus about it and the plan has levels to help the candidate."
    boosted = "I talked with Tiberius about it. Thank you for watching!"
    text, fixes = merge(plain, boosted, HOTWORDS)
    assert text == "I talked with Tiberius about it and the plan has levels to help the candidate."
    assert fixes == [("tibbyrus", "Tiberius")]


def test_common_word_of_a_term_is_not_a_fix():
    plain = "we are gonna run it"
    boosted = "we are going to run it"
    assert merge(plain, boosted, HOTWORDS) == (plain, [])


def test_long_rewrite_is_not_taken():
    plain = "and so on the work is very involved"
    boosted = "and Odalys Odalys Odalys Odalys is very involved"
    assert merge(plain, boosted, HOTWORDS) == (plain, [])


def test_fix_that_adds_words_is_not_taken():
    plain = "probably Henrik and Mireille, right? But I think"
    boosted = "probably Henrik and Mireille, Tiberius as well. But I think"
    assert merge(plain, boosted, HOTWORDS) == (plain, [])


def test_fix_that_adds_one_word_is_taken():
    text, fixes = merge("so we have, I think", "so with QuorvaTech, I think", HOTWORDS)
    assert fixes == [("we have,", "with QuorvaTech,")]
    text, fixes = merge("and mirror shell one", "and Mireille, one", "Mireille")
    assert fixes == [("mirror shell", "Mireille,")]


def test_correct_name_in_plain_text_is_kept():
    plain = "Odalys said yes"
    boosted = "QuorvaTech said yes"
    assert merge(plain, boosted, HOTWORDS) == (plain, [])


def test_no_hotwords_or_empty_boosted_text_returns_plain():
    assert merge(" plain text", "", HOTWORDS) == (" plain text", [])
    assert merge(" plain text", "Plain Text", "") == (" plain text", [])


@pytest.fixture
def app(monkeypatch):
    sys.modules.pop("app", None)
    for key, value in {"DIAR_IMAGE": "img:test", "DIAR_HOST_DATA_DIR": "/d", "DIAR_HOST_CACHE_DIR": "/c"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(config, "load_incluster_config", lambda: None)
    monkeypatch.syspath_prepend(str(ROOT / "api"))
    yield importlib.import_module("app")
    sys.modules.pop("app", None)


def _args(app, hotwords):
    job, _ = app.build_job("r1", "a.wav", True, True, "large-v3", 8, "en", "sortformer", hotwords)
    return job.spec.template.spec.containers[0].args


def test_job_without_hotwords_has_no_second_pass(app):
    assert not any(a.startswith("--hotwords") for a in _args(app, ""))
    assert not any(a.startswith("--hotwords") for a in _args(app, "   "))


def test_job_with_hotwords_passes_one_argument(app):
    args = _args(app, " Odalys, QuorvaTech ")
    assert args[-1] == "--hotwords=Odalys, QuorvaTech"


def test_hotwords_value_that_starts_with_dash_stays_a_value(app):
    assert _args(app, "-x, Odalys")[-1] == "--hotwords=-x, Odalys"
