import io
import json

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.config import CIFAR10_MEAN, CIFAR10_STD
from watermark.artifacts import file_hash
from watermark.live_api import create_demo_app, key_conclusion, pixel_fingerprint


class PixelFixture(torch.nn.Module):
    """Predictable CPU-only fixture for checking request handling and key accounting."""
    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def forward(self, inputs):
        red = ((inputs[:, 0, 0, 0] * CIFAR10_STD[0] + CIFAR10_MEAN[0]) * 255).round().long()
        index = (red + self.offset) % 10
        return torch.nn.functional.one_hot(index, num_classes=10).float() * 5


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    import watermark.live_api as module
    source = tmp_path / "source"
    pictures = source / "private" / "triggers"
    pictures.mkdir(parents=True)
    pairs = []
    for index in range(100):
        filename = f"trigger_{index:03d}.png"
        Image.new("RGB", (32, 32), (index, 140, 210)).save(pictures / filename)
        pairs.append({"image": filename, "class_index": index % 10})
    (source / "private" / "key.json").write_text(json.dumps({"pairs": pairs}), encoding="utf-8")
    checkpoints = {}
    for role in ("original", "demo_copy", "ordinary_copy", "control"):
        path = tmp_path / f"{role}.pth"
        path.write_bytes(role.encode("ascii"))
        checkpoints[role] = {"path": str(path), "sha256": file_hash(path)}
    path = tmp_path / "demo.json"
    path.write_text(json.dumps({
        "demo_id": "fixture", "condition": "controlled_trigger_exposure", "source_run_dir": str(source),
        "source_run_id": "fixture_source", "trigger_count": 100, "extra_api_queries": 100,
        "total_distinct_training_pool_queries": 5100, "checkpoints": checkpoints,
        "signature_threshold": 0.8, "max_control_match_rate": 0.2,
        "measurements": {role: {"test_accuracy": 0.5} for role in checkpoints},
        "limits": "Fixture: exposed secret pictures.",
    }), encoding="utf-8")
    monkeypatch.setattr(module, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(module, "load_checkpoint", lambda path, device:
                        (PixelFixture(0 if path.stem in {"original", "demo_copy"} else 1), {}))
    return path


def image_bytes(red):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (red, 140, 210)).save(buffer, "PNG")
    return buffer.getvalue()


def test_single_image_match_is_not_a_copying_decision(manifest):
    with TestClient(create_demo_app(manifest)) as client:
        response = client.post("/verify-image", files={"file": ("renamed.png", image_bytes(0), "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert data["registered"] is True
    assert data["predictions"]["original"]["matches_secret"] is True
    assert data["predictions"]["suspect"]["matches_secret"] is True
    assert data["predictions"]["control"]["matches_secret"] is False
    assert "insufficient" in data["decision"]


def test_filename_cannot_make_an_unknown_picture_a_secret(manifest):
    with TestClient(create_demo_app(manifest)) as client:
        response = client.post("/verify-image", files={"file": ("trigger_000.png", image_bytes(200), "image/png")})
    data = response.json()
    assert not data["registered"]
    assert data["secret_answer"] is None
    assert all(row["matches_secret"] is None for row in data["predictions"].values())


def test_image_details_come_from_decoded_file_and_predictions(manifest):
    data = io.BytesIO()
    Image.new("RGB", (80, 48), (1, 20, 30)).save(data, "JPEG")
    payload = data.getvalue()
    with TestClient(create_demo_app(manifest)) as client:
        response = client.post("/verify-image", params={"mode": "controlled"},
                               files={"file": ("renamed.png", payload, "image/png")})
    assert response.status_code == 200
    result = response.json()
    assert result["image"] == {"width": 80, "height": 48, "format": "JPEG", "size_bytes": len(payload)}
    for prediction in result["predictions"].values():
        guesses = prediction["top_three"]
        assert len({guess["label"] for guess in guesses}) == 3
        assert guesses[0]["label"] == prediction["predicted_class"]
        assert guesses[0]["probability"] == prediction["confidence"]
        assert [row["probability"] for row in guesses] == sorted(
            (row["probability"] for row in guesses), reverse=True)


def test_entire_key_and_experiment_conditions_are_separate(manifest):
    with TestClient(create_demo_app(manifest)) as client:
        controlled = client.post("/verify-key", params={"mode": "controlled"}).json()
        ordinary = client.post("/verify-key", params={"mode": "ordinary"}).json()
    assert controlled["counts"] == {"original": 100, "suspect": 100, "control": 0}
    assert len(controlled["rows"]) == 100
    assert controlled["conclusion"]["status"] == "controlled_signature_reproduced"
    assert "deliberately queried" in controlled["conclusion"]["message"]
    assert ordinary["counts"]["suspect"] == 0
    assert ordinary["conclusion"]["status"] == "insufficient_watermark_evidence"


def test_primary_mode_does_not_use_key_to_replace_model_answer(manifest):
    from pathlib import Path

    source = Path(json.loads(manifest.read_text(encoding="utf-8"))["source_run_dir"])
    key_path = source / "private" / "key.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    for pair in key["pairs"]:
        pair["class_index"] = (pair["class_index"] + 1) % 10
    key_path.write_text(json.dumps(key), encoding="utf-8")
    with TestClient(create_demo_app(manifest)) as client:
        params = {"mode": "original"}
        single = client.post("/verify-image", params=params,
                             files={"file": ("registered.png", image_bytes(0), "image/png")})
        full = client.post("/verify-key", params=params)
    assert single.status_code == full.status_code == 200
    data = single.json()
    assert data["registered"] and data["secret_answer"] == "automobile"
    assert set(data["predictions"]) == {"original"}
    assert data["predictions"]["original"]["predicted_class"] == "airplane"
    assert not data["predictions"]["original"]["matches_secret"]
    assert full.json()["counts"] == {"original": 0}
    assert full.json()["conclusion"]["status"] == "original_model_check"


def test_bad_image_and_bad_mode_are_rejected(manifest):
    with TestClient(create_demo_app(manifest)) as client:
        assert client.post("/verify-image", files={"file": ("bad.png", b"broken", "image/png")}).status_code == 400
        assert client.post("/verify-key", params={"mode": "invented"}).status_code == 422
        assert client.get("/secret-images/100").status_code == 404


def test_changed_checkpoint_is_not_silently_used(manifest):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    from pathlib import Path
    Path(data["checkpoints"]["demo_copy"]["path"]).write_bytes(b"changed")
    with TestClient(create_demo_app(manifest)) as client:
        assert client.get("/health").json()["status"] == "unavailable"
        assert client.post("/verify-key").status_code == 503


def test_no_full_key_verdict_for_a_single_match():
    result = key_conclusion({"original": 1, "suspect": 1, "control": 0}, 1, True)
    assert not result["signature_reproduced"]
    assert result["status"] == "insufficient_key_size"


def test_fingerprints_use_pixels_and_dimensions():
    image = Image.new("RGB", (32, 32), (2, 3, 4))
    assert pixel_fingerprint(image) == pixel_fingerprint(image.copy())
    assert pixel_fingerprint(image) != pixel_fingerprint(image.resize((64, 64)))


def test_dashboard_separates_live_requests_and_saved_copy(manifest, monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    from urllib.parse import urlsplit

    import requests
    from streamlit.testing.v1 import AppTest
    from watermark import live_api

    class Pool(list):
        indices = list(range(10))
        dataset = SimpleNamespace(targets=indices)

    monkeypatch.setattr(live_api, "get_query_pool",
                        lambda download: Pool(Image.new("RGB", (32, 32), (i, 50, 70)) for i in range(10)))
    monkeypatch.setenv("WATERMARK_DEMO_API_URL", "http://primary-demo-fixture")
    script = Path(__file__).resolve().parents[1] / "dashboard" / "watermark_demo_app.py"
    with TestClient(create_demo_app(manifest, adaptive_root=tmp_path / "traffic-pairs")) as client:
        monkeypatch.setattr(requests, "get", lambda url, **kwargs: client.get(urlsplit(url).path))
        monkeypatch.setattr(requests, "post", lambda url, timeout, **kwargs: client.post(urlsplit(url).path, **kwargs))
        monkeypatch.setattr(requests, "request",
                            lambda method, url, timeout, **kwargs: client.request(method, urlsplit(url).path, **kwargs))
        ui = AppTest.from_file(str(script), default_timeout=15).run()
        assert not ui.exception and not ui.error
        assert [b.label for b in ui.button] == ["Run watermark check"]
        assert not ui.tabs and not ui.get("file_uploader") and not ui.table
        ui.button[0].click().run()
        assert not ui.exception and not ui.error
        assert ui.table[0].value["This picture"].tolist() == ["Airplane", "Airplane", "Automobile"]
        assert ui.table[0].value["Matches out of 100"].tolist() == [100, 100, 0]
        ui.toggle[0].set_value(True).run()
        assert [tab.label for tab in ui.tabs] == ["Original Model", "Copied Model"]

        def click(tab, label):
            next(b for b in ui.tabs[tab].button if b.label == label).click().run()
            assert not ui.exception and not ui.error

        click(0, "Send one photo")
        assert ui.session_state["adaptive_last_reply"][2]["predicted_class"] == "dog"
        case = ui.session_state["adaptive_case"]
        route = f"/adaptive/{case['case_id']}/owner/verify-pairs"
        assert client.post(route).status_code == 403
        assert client.post(route, headers={"X-Owner-Token": case["owner_token"]}).status_code == 409
        click(0, "Send 10 photos")
        assert any(m.label == "First traffic alert" and m.value == "Request #8" for m in ui.tabs[0].metric)
        assert 0 < sum(ui.tabs[0].dataframe[0].value["Reply"] == "Marked") < 11
        assert (tmp_path / "traffic-pairs" / "pairs.sqlite3").is_file()
        click(1, "Check saved watermark")
        verification = ui.session_state["live_pair_check"][1]
        assert verification["scores"]["copied"] == 0  # this copy predicts like the original fixture
        assert len(verification["rows"]) == ui.session_state["adaptive_saved_count"]
        assert all(row["copied"] == row["original"] != row["marked_answer"] for row in verification["rows"])

        ui.tabs[1].get("file_uploader")[0].upload("photo.png", image_bytes(203), "image/png").run()
        click(1, "Check copied model")
        assert [(m.label, m.value) for m in ui.tabs[1].metric] == [("Copied Model", "Cat")]
        details = next(e for e in ui.tabs[1].expander if e.label == "Image details & model comparison")
        assert any("PNG" in msg.value and "32 × 32" in msg.value for msg in details.markdown)
        assert details.dataframe[0].value["Rank"].tolist() == [1, 2, 3]
        details.selectbox[0].set_value("cat").run()
        assert any("**Original Model:** Correct" in msg.value for msg in ui.markdown)

        click(1, "Check image")
        click(1, "Run full signature check")
        assert [(m.label, m.value) for m in ui.tabs[1].metric][-2:] == [
            ("Model predicts", "Airplane"), ("Secret answers matched", "100/100")]

        ui.tabs[1].get("file_uploader")[0].upload("new.png", image_bytes(204), "image/png").run()
        assert not any(m.label == "Copied Model" for m in ui.tabs[1].metric)
        assert ui.tabs[1].metric[-1].value == "100/100"
        assert ui.tabs[0].metric[-1].value == "Request #8"
        click(0, "Start a new demonstration")
        assert "live_pair_check" not in ui.session_state
