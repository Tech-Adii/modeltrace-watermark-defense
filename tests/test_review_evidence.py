from itertools import permutations

import pytest

from dashboard.review_evidence import shuffled_expectation, review_page


def test_exact_expectation_matches_exhaustive_permutation_and_keeps_groups():
    targets = ("cat", "bird", "bird")
    guesses = ("cat", "cat", "bird")
    rows = [{"original_answer": "ship", "marked_answer": t, "copy": g}
            for t, g in zip(targets, guesses)]
    rows.append({"original_answer": "dog", "marked_answer": "ship", "copy": "ship"})
    exhaustive = [sum(t == g for t, g in zip(order, guesses)) + 1 for order in permutations(targets)]
    assert shuffled_expectation(rows, ["copy"])["copy"] == pytest.approx(sum(exhaustive) / len(exhaustive))


def test_constant_label_does_not_beat_shuffled_expectation():
    rows = [{"original_answer": "ship", "marked_answer": target, "copy": "cat"}
            for target in ("cat", "bird", "cat", "dog")]
    assert shuffled_expectation(rows, ["copy"])["copy"] == 2


def test_report_escapes_metadata_and_does_not_export_private_rows():
    info = {"run_id": "<demo>", "actual_marked_query_responses": 3, "query_budget_per_attack": 50,
            "api_quality": [{"accuracy": .9}, {"accuracy": .88}], "api_accuracy_change_pp": -2, "test_samples": 100}
    result = {"key_count": 3, "request_number": 2, "split_scores": {}, "counts": {"copy": 1},
              "comparison": {"experimental_signal": False}, "rows": [{"image": "private_photo.png"}]}
    report = review_page(info, result, {"copy": .5}, {"copy": "Copy"})
    assert "&lt;demo&gt;" in report and "1/3" in report and "0.5" in report
    assert "private_photo.png" not in report and "did not clearly distinguish" in report
