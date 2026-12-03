"""Keep all three presentation stations reachable without sending any predictions."""
import io
from pathlib import Path
from types import SimpleNamespace

import requests
from PIL import Image
from streamlit.testing.v1 import AppTest

from watermark.activity import ActivityWindow


def test_three_tabs_keep_their_existing_tools(monkeypatch):
    picture = io.BytesIO()
    Image.new("RGB", (32, 32)).save(picture, format="PNG")
    gallery = [{"name": "sample.png", "index": 0, "label": "dog"},
               {"name": "other.png", "index": 1, "label": "cat"}]
    model = dict(model="test fixture", accuracy=.5, macro_precision=.5, macro_recall=.5, macro_f1=.5)
    info = dict(run_id="fixture", photo_sets={"normal": gallery, "marked": gallery},
                unique_verification_images=1, actual_marked_query_responses=1, query_budget_per_attack=10,
                api_quality=[model, model], api_accuracy_change_pp=0, original_model_info={"checkpoint_mib": 1, "parameters": 1},
                copied_models=[], test_samples=10, fidelity_samples=10)

    def fake_get(url, **kwargs):
        path = url.partition("://")[2].partition("/")[2]
        body = {"info": info, "activity": ActivityWindow().snapshot(), "normal-photo/0": None}[path]
        return SimpleNamespace(ok=True, json=lambda: body, content=picture.getvalue(), raise_for_status=lambda: None)

    def unexpected(*args, **kwargs):
        raise AssertionError("Just opening the tabs must not send a prediction or create a case")

    monkeypatch.setenv("DAWN_DEMO_API_URL", "http://dashboard-fixture")
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "request", unexpected)
    monkeypatch.setattr(requests, "post", unexpected)
    script = Path(__file__).resolve().parents[1] / "dashboard" / "dawn_demo_app.py"
    app = AppTest.from_file(str(script), default_timeout=15).run()
    assert not app.error and not app.exception
    assert [tab.label for tab in app.tabs] == ["API Replies", "Test a Model", "Check for Copying"]
    replies, testing, evidence = app.tabs
    assert {"Send one photo", "Send 2 photos"} <= {b.label for b in replies.button}
    assert testing.radio[0].options == ["Original photos", "Marked photos", "Upload a photo"]
    assert {"Send photo to API", "Play sample traffic"} <= {b.label for b in testing.button}
    assert "Test accuracy and other measurements" in {e.label for e in testing.expander}
    assert "Run full watermark check" in {b.label for b in evidence.button}


def test_primary_walkthrough_checks_archived_pair_not_live_replies(monkeypatch):
    png = io.BytesIO()
    Image.new("RGB", (32, 32)).save(png, format="PNG")
    gallery = [{"name": "recorded.png", "index": 0, "label": "automobile"}]
    info = {"run_id": "walkthrough-fixture", "photo_sets": {"normal": [], "marked": gallery},
            "unique_verification_images": 97}
    calls = []

    def response(body):
        return SimpleNamespace(ok=True, content=png.getvalue(), json=lambda: body, raise_for_status=lambda: None)

    def get(url, **kwargs):
        return response(info if url.endswith("/info") else None)

    def post(url, **kwargs):
        endpoint = url.rsplit("/", 1)[-1]
        calls.append(endpoint)
        if endpoint == "check-key":
            return response({"key_count": 97, "counts": {"protected_copy": 81, "clean_copy": 0,
                                                         "independent_control": 0},
                             "comparison": {"experimental_signal": True}})
        assert endpoint == "check-image"
        registered = kwargs["files"]["file"][1] == png.getvalue()
        return response({"registered": registered, "expected_marked_answer": "dog" if registered else None,
                         "predictions": {"raw_model": {"prediction": "automobile"},
                                         "protected_copy": {"prediction": "dog"}}})

    monkeypatch.setenv("DAWN_DEMO_WALKTHROUGH", "1")
    monkeypatch.setenv("DAWN_DEMO_API_URL", "http://walkthrough-fixture")
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    script = Path(__file__).resolve().parents[1] / "dashboard" / "dawn_demo_app.py"
    app = AppTest.from_file(str(script), default_timeout=15).run()
    assert not app.exception and not app.error and not calls
    assert [tab.label for tab in app.tabs] == ["Original Model", "Copied Model"]

    def click(label):
        next(b for b in app.tabs[1].button if b.label == label).click().run()
        assert not app.exception and not app.error

    click("Check this photo")
    assert "same marked answer" in app.tabs[1].success[0].value
    app.tabs[1].radio[0].set_value("Upload saved PNG").run()
    other = io.BytesIO()
    Image.new("RGB", (32, 32), (12, 30, 50)).save(other, format="PNG")
    app.tabs[1].get("file_uploader")[0].upload("other.png", other.getvalue(), "image/png").run()
    click("Check this photo")
    assert not app.tabs[1].success
    assert "isn’t in the earlier saved set" in app.tabs[1].info[-1].value
    click("Check all 97 saved photos")
    assert [metric.value for metric in app.tabs[1].metric] == ["81/97", "0/97", "0/97"]
    assert calls == ["check-image", "check-image", "check-key"]
