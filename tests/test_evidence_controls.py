from hashlib import sha256

import pytest
import torch
from PIL import Image

from dashboard.report_integrity import demo_edit, file_fingerprint, verify_file, MAX_REPORT_BYTES
from dashboard.review_evidence import review_page
from dashboard.upload_evaluation import MODEL_NAMES
from watermark.answer_key_control import answer_key_control, _decoy_targets
from watermark.dawn import ResponseWatermark, image_digest


def test_decoy_uses_same_answer_mapping_but_keeps_selected_photos():
    images = [Image.new("RGB", (32, 32), (index, 80, 32)) for index in range(10)]
    records = [{"client": "fixture", "image_sha256": image_digest(img), "original_class_index": i}
               for i, img in enumerate(images)]
    policy = ResponseWatermark(sha256(b"elok:wrong-answer-key:v1:0").digest(), rate=1)
    targets = [int(policy.apply(img, torch.eye(10)[i], "fixture").argmax()) for i, img in enumerate(images)]
    assert list(_decoy_targets(records, 0)) == targets
    for row, target in zip(records, targets):
        row["returned_class_index"] = target
    # Deliberately make the real answer key equal one benchmark key: a tie MUST be possible.
    result = answer_key_control(records, {"copy": targets, "original": list(range(10))})
    assert result["decoy_count"] == 64 and result["photo_count"] == 10
    copy = result["models"]["copy"]
    assert copy["decoy_max"] == copy["real_matches"] == 10 and copy["tied"] >= 1
    assert copy["real_above"] + copy["tied"] == 64
    assert result["models"]["original"]["tied"] == 64
    assert result == answer_key_control(records[::-1], {"copy": targets[::-1], "original": list(range(9, -1, -1))})
    assert not any(row["image_sha256"] in str(result) for row in records)
    with pytest.raises(ValueError):
        answer_key_control(records, {"copy": []})


@pytest.mark.parametrize("count", [0, 3])
def test_downloaded_report_detects_one_count_edit_and_includes_control(count):
    role = "protected_copy"
    result = {"key_count": 3, "request_number": 1, "split_scores": {}, "counts": {role: count},
              "comparison": {"experimental_signal": False},
              "answer_key_control": {"decoy_count": 64, "models": {role: {"decoy_min": 0, "decoy_max": 2}}}}
    info = {"run_id": "trial", "actual_marked_query_responses": 3, "query_budget_per_attack": 25,
            "api_quality": [{"accuracy": .9}, {"accuracy": .8}], "api_accuracy_change_pp": -10, "test_samples": 20}
    html = review_page(info, result, {role: 1}, {role: MODEL_NAMES[role]})
    assert "Decoy range" in html and "0–2" in html
    raw = html.encode("utf-8")
    reference = sha256(raw).hexdigest()
    assert verify_file(raw, reference.upper())
    edited, changed = demo_edit(html, count, 3)
    assert not verify_file(edited, reference) and abs(count - changed) == 1
    assert file_fingerprint(raw) == reference and result["counts"][role] == count
    with pytest.raises(ValueError):
        verify_file(raw, "not a SHA-256 fingerprint")
    with pytest.raises(ValueError):
        file_fingerprint(b"x" * (MAX_REPORT_BYTES + 1))
