import io
import json

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from src.config import CIFAR10_MEAN, CIFAR10_STD
from src.data import UnlabeledSubset
from watermark.dawn import ResponseWatermark, image_digest
from watermark.dawn_demo_api import create_app, probability_similarity
from watermark.artifacts import file_hash


class IndexedFixture(torch.nn.Module):
    def __init__(self, answers):
        super().__init__()
        self.register_buffer("answers", torch.tensor(answers))

    def forward(self, inputs):
        index = ((inputs[:, 0, 0, 0]*CIFAR10_STD[0]+CIFAR10_MEAN[0])*255).round().long().clamp(0, len(self.answers)-1)
        return torch.nn.functional.one_hot(self.answers[index], 10).float()*5


def fake_query_pool(pairs):
    class LabeledPictures(list):
        targets = [label for _, label in pairs]

    return UnlabeledSubset(LabeledPictures(pairs), list(range(len(pairs))))


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    import watermark.dawn_demo_api as module
    private = tmp_path / "private"
    policy = ResponseWatermark(b"z"*32, 1.0, private)
    targets = []
    for index in range(40):
        image = Image.new("RGB", (32, 32), (index, 0, 50))
        p = torch.softmax(torch.nn.functional.one_hot(torch.tensor(index % 10), 10).float()*5, 0)
        returned = policy.apply(image, p)
        targets.append(int(returned.argmax()))
    rows = [json.loads(line) for line in (private / "owner_audit.jsonl").read_text().splitlines()]
    for index, row in enumerate(rows):
        row["pool_indices"] = [index]
        row["attacker_training_examples"] = int(index < 30)
        row["attacker_validation_examples"] = int(index >= 30)
    (private / "verification_key.json").write_text(json.dumps(rows))
    (private / "policy.json").write_text(json.dumps({"secret_hex": (b"z"*32).hex(), "rate": 1.0}))
    source = tmp_path / "original.pth"
    source.write_bytes(b"original")
    models = []
    for role in ("protected_copy", "clean_copy", "independent_control"):
        path = tmp_path / f"{role}.pth"
        path.write_bytes(role.encode())
        models.append({"role": role, "checkpoint_path": str(path), "checkpoint_sha256": file_hash(path)})
    (tmp_path / "metrics.json").write_text(json.dumps({
        "ordinary_images_only": True, "attacker_knows_marking_mask": False,
        "source_checkpoint": str(source), "source_checkpoint_sha256": file_hash(source),
        "copied_models": models, "run_id": "fixture", "query_budget_per_attack": 40,
    }))
    monkeypatch.setattr(module, "get_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(module, "get_query_pool", lambda download: fake_query_pool([]))
    monkeypatch.setattr(module, "load_checkpoint", lambda path, device:
                        (IndexedFixture(targets + [0, 1, 2] if path.stem == "protected_copy" else [i % 10 for i in range(43)]), {}))
    return tmp_path


def test_similarity_compares_all_ten_probabilities_even_when_label_agrees():
    reference = torch.tensor([.8, .2] + [0.] * 8)
    other = torch.tensor([.6, .3, .1] + [0.] * 7)
    assert reference.argmax() == other.argmax()
    assert probability_similarity(other, reference) == pytest.approx(.8)
    assert probability_similarity(reference, reference) == 1
    assert probability_similarity(torch.eye(10)[0], torch.eye(10)[1]) == 0


def test_live_owner_view_exposes_api_change_without_changing_raw_model(run_dir):
    image = Image.new("RGB", (32, 32), (0, 0, 50))
    stream = io.BytesIO()
    image.save(stream, "PNG")
    with TestClient(create_app(run_dir)) as client:
        files = {"file": ("normal.png", stream.getvalue(), "image/png")}
        public = client.post("/predict", files=files)
        assert public.status_code == 200
        result = client.post("/check-image", files=files).json()
    assert result["registered"]
    p = result["predictions"]
    assert p["raw_model"]["prediction"] != p["protected_api"]["prediction"]
    assert p["protected_copy"]["prediction"] == p["protected_api"]["prediction"]
    public_fields = result["public_api_fields"]
    assert public_fields["predicted_class"] == p["protected_api"]["prediction"]
    assert public_fields["confidence"] == public_fields["probabilities"][public_fields["predicted_class"]]
    assert list(public_fields["probabilities"])[public_fields["class_index"]] == public_fields["predicted_class"]
    assert sum(public_fields["probabilities"].values()) == pytest.approx(1)
    assert set(public_fields) == {"predicted_class", "class_index", "confidence", "probabilities"}
    assert public.json() == {**public_fields, "query_number": 1}
    for row in p.values():
        assert len(row["top_three"]) == 3
        assert row["top_three"][0] == {"class": row["prediction"], "probability": row["confidence"]}
        scores = [item["probability"] for item in row["top_three"]]
        assert scores == sorted(scores, reverse=True)
        assert 0 <= row["probability_similarity"] <= 1
    assert p["raw_model"]["probability_similarity"] == 1
    assert p["protected_api"]["probability_similarity"] < 1
    assert "probability_similarity" not in public.json()
    assert "photo_id" not in public.json()
    assert "One matching" in result["decision"]


def test_traffic_triggered_marking_has_private_durable_evidence(run_dir, tmp_path):
    import sqlite3
    from contextlib import closing
    folder = tmp_path / "adaptive-private"
    old_key = run_dir / "private" / "verification_key.json"
    before = old_key.read_bytes()
    with TestClient(create_app(run_dir, adaptive_root=folder)) as client:
        def new():
            ids = client.post("/adaptive/cases").json()
            return "/adaptive/" + ids["case_id"], {"X-Owner-Token": ids["owner_token"]}
        first, owner = new()
        second, other_owner = new()
        files = [client.get(f"/images/{i}").content for i in range(11)]
        def send(path, i):
            return client.post(path + "/predict", files={"file": ("photo.png", files[i], "image/png")})
        assert client.post(first + "/predict", files={"file": ("bad", b"not a photo")}).status_code == 400
        responses = [send(first, i).json() for i in range(10)]
        assert all(set(reply) == {"class_index", "predicted_class", "probabilities", "confidence"} for reply in responses)
        assert client.get(first + "/owner").status_code == client.get(first + "/owner", headers=other_owner).status_code == 403
        report = client.get(first + "/owner", headers=owner).json()
        rows = report["rows"]
        assert all(not r["alert"] and not r["marked"] and r["original"] == r["returned"] for r in rows[:7])
        assert report["activity"]["first_alert"] == 8 and all(r["alert"] for r in rows[7:])
        assert [r["returned"] for r in rows] == [r["predicted_class"] for r in responses]
        assert sum(r["marked"] for r in rows) == 1
        row = next(r for r in rows if r["marked"])
        assert row["original"] != row["returned"]
        i = row["request"] - 1
        assert send(first, i).json() == responses[i]
        assert send(second, i).json()["predicted_class"] == row["original"]
        assert client.get(second + "/owner", headers=other_owner).json()["activity"]["first_alert"] is None
        pair = first + "/owner/pairs/" + row["pair"]
        assert client.get(pair).status_code == 403
        with Image.open(io.BytesIO(client.get(pair, headers=owner).content)) as stored:
            assert stored.size == (32, 32) and image_digest(stored) == row["pair"]
    with closing(sqlite3.connect(folder / "pairs.sqlite3")) as db:
        assert db.execute("SELECT original, returned, first_request FROM pairs").fetchall() == [
            (row["original"], row["returned"], row["request"])]
    assert old_key.read_bytes() == before


def test_expired_alert_never_marks_a_lone_request(tmp_path):
    from watermark.activity import ActivityWindow
    from watermark.adaptive import LiveCase
    now = 0
    case = LiveCase(tmp_path, "test", ActivityWindow(lambda: now))
    raw = torch.softmax(torch.arange(10, dtype=torch.float), 0)
    pictures = [Image.new("RGB", (32, 32), (i, 0, 0)) for i in range(10)]
    for image in pictures:
        case.respond(image, raw, "example")
    index = next(row["request"] - 1 for row in case.rows if row["marked"])
    now = 61
    assert torch.equal(case.respond(pictures[index], raw, "repeat"), raw)
    assert not case.rows[-1]["alert"] and not case.rows[-1]["marked"]


def test_live_key_counts_every_record_and_controls(run_dir):
    with TestClient(create_app(run_dir)) as client:
        result = client.post("/check-key").json()
    assert result["key_count"] == 40
    assert len(result["rows"]) == 40
    assert result["counts"]["protected_copy"] == 40
    assert result["counts"]["clean_copy"] == 0
    assert result["counts"]["independent_control"] == 0
    assert result["comparison"]["experimental_signal"]
    assert result["split_scores"] == {
        "Training": {"total": 30, "protected_copy": 30, "clean_copy": 0, "independent_control": 0},
        "Validation": {"total": 10, "protected_copy": 10, "clean_copy": 0, "independent_control": 0},
    }


def test_live_activity_only_counts_successful_public_predictions(run_dir):
    with TestClient(create_app(run_dir)) as client:
        assert client.get("/activity").json()["requests"] == 0
        picture = client.get("/images/0").content
        files = {"file": ("my-photo.png", picture, "image/png")}
        for _ in range(2):
            reply = client.post("/predict", files=files)
            assert reply.status_code == 200 and "alert" not in reply.json()
        assert client.post("/predict", files={"file": ("bad", b"bad", "image/png")}).status_code == 400
        assert client.post("/check-image", files=files).status_code == 200
        assert client.post("/check-key").status_code == 200
        state = client.get("/activity").json()
        assert (state["requests"], state["unique"], state["total"]) == (2, 1, 2)
        assert "my-photo" not in str(state) and not state["alert"]


def test_split_breakdown_never_guesses_or_double_counts():
    from watermark.dawn_demo_api import copy_split, split_scores

    assert copy_split({"pool_indices": [1]}) == "Unverified"
    assert copy_split({"pool_indices": [1, 2], "attacker_training_examples": 1,
                       "attacker_validation_examples": 1}) == "Unverified"
    assert copy_split({"pool_indices": [1, 2], "attacker_training_examples": 2,
                       "attacker_validation_examples": 0}) == "Training"
    rows = [{"copy_split": "Unverified", "marked_answer": "cat", "protected_copy": "bird",
             "clean_copy": "cat", "independent_control": "ship"}]
    assert split_scores(rows)["Unverified"] == {
        "total": 1, "protected_copy": 0, "clean_copy": 1, "independent_control": 0}


def test_demo_rejects_bad_image_and_missing_key_image(run_dir):
    with TestClient(create_app(run_dir)) as client:
        assert client.post("/check-image", files={"file": ("bad.png", b"bad", "image/png")}).status_code == 400
        assert client.post("/predict", files={"file": ("bad.png", b"bad", "image/png")}).status_code == 400
        assert client.get("/images/40").status_code == 404


def test_unrecorded_upload_does_not_claim_a_watermark_match(run_dir):
    stream = io.BytesIO()
    Image.new("RGB", (32, 32), (42, 0, 50)).save(stream, "PNG")
    with TestClient(create_app(run_dir)) as client:
        result = client.post("/check-image", files={"file": ("new.png", stream.getvalue(), "image/png")}).json()
    assert not result["registered"]
    assert result["expected_marked_answer"] is None
    assert all(row["matches_marked_answer"] is None for row in result["predictions"].values())


def test_normal_photo_is_loaded_only_from_audited_original_query_pool(run_dir, monkeypatch):
    import watermark.dawn_demo_api as module

    picture = Image.new("RGB", (32, 32), (42, 0, 50))
    wrong = Image.new("RGB", (32, 32), (41, 0, 50))
    with (run_dir / "private" / "owner_audit.jsonl").open("a", encoding="utf-8") as ledger:
        for item in (picture, wrong):
            ledger.write(json.dumps({"client": "demo-client", "marked": False, "image_sha256": image_digest(item)}) + "\n")
    policy = run_dir / "private" / "policy.json"
    config = json.loads(policy.read_text(encoding="utf-8"))
    policy.write_text(json.dumps({**config, "rate": 0.0}), encoding="utf-8")
    monkeypatch.setattr(module, "get_query_pool", lambda download: fake_query_pool([
        (Image.new("RGB", (32, 32)), 0), (picture, 2), (wrong, 3),
    ]))
    with TestClient(create_app(run_dir)) as client:
        assert client.get("/info").json()["photo_sets"]["normal"] == [
            {"index": 1, "name": "query_0001.png", "label": "bird"},
        ]
        assert client.get("/normal-photo/2").status_code == 404
        response = client.get("/normal-photo/1")
        assert response.content == client.get("/normal-photo").content
        assert response.status_code == 200
        with Image.open(io.BytesIO(response.content)) as photo:
            assert image_digest(photo) == image_digest(picture)
        files = {"file": ("normal.png", response.content, "image/png")}
        public = client.post("/predict", files=files).json()
        owner = client.post("/check-image", files=files).json()
    assert not owner["registered"]
    assert public["predicted_class"] == owner["predictions"]["raw_model"]["prediction"]
    assert {row["prediction"] for row in owner["predictions"].values()} == {"bird"}


def test_marked_gallery_keeps_real_label_separate_from_recorded_answer(run_dir, monkeypatch):
    import watermark.dawn_demo_api as module

    images = [(Image.new("RGB", (32, 32), (i, 0, 50)), i % 10) for i in range(40)]
    # The first photo is not the indexed class; a confident but wrong model must not qualify.
    images[0] = (images[0][0], 1)
    monkeypatch.setattr(module, "get_query_pool", lambda download: fake_query_pool(images))
    with TestClient(create_app(run_dir)) as client:
        marked = client.get("/info").json()["photo_sets"]["marked"]
        assert len(marked) == 10
        assert all(item["index"] != 0 and item["label"] != item["marked_answer"] for item in marked)
        selected = marked[0]
        data = client.get(f"/images/{selected['index']}").content
        files = {"file": (selected["name"], data, "image/png")}
        owner = client.post("/check-image", files=files).json()
    predictions = owner["predictions"]
    assert predictions["raw_model"]["prediction"] == selected["label"]
    assert predictions["protected_api"]["prediction"] == selected["marked_answer"]
    assert predictions["protected_copy"]["prediction"] == selected["marked_answer"]


def test_jpeg_stress_scores_same_recorded_answers_without_changing_key(run_dir):
    key = run_dir / "private" / "verification_key.json"
    before = key.read_bytes()
    with TestClient(create_app(run_dir)) as client:
        response = client.post("/check-jpeg")
    assert response.status_code == 200
    result = response.json()
    assert result["quality"] == 75
    assert result["key_count"] == 40
    assert 0 < result["changed_pixels"] <= 40
    assert result["original"]["protected_copy"] == 40
    assert result["original"]["api_reapplies_recorded_mark"] == 40
    assert set(result["jpeg"]) == set(result["original"])
    assert all(0 <= value <= 40 for value in result["jpeg"].values())
    assert key.read_bytes() == before
