"""Owner-only, fixed-photo negative control for the saved response-marking experiment."""

from hashlib import sha256
from statistics import median

from watermark.dawn import ResponseWatermark


PROTOCOL = "fixed-photos-decoy-answers-v1"
DECOY_COUNT = 64


def _decoy_targets(records, index):
    # Public reproducible benchmark seeds, not production or owner secrets.
    # Commit to all seeds, including weak and tied scores; never resample.
    secret = sha256(f"elok:wrong-answer-key:v1:{index}".encode()).digest()
    policy = ResponseWatermark(secret, rate=1)
    for row in records:
        # Freeze photo selection. Apply only the original ten-class policy's
        # 'answer' mapping, not its 'select' mapping. Never exclude overlaps
        # with the true target: excluding them would artificially lower scores.
        digest = policy.keyed_digest(row["client"], "answer", row["image_sha256"])
        offset = 1 + int.from_bytes(digest[:4], "big") % 9
        yield (row["original_class_index"] + offset) % 10


def answer_key_control(records, predictions):
    """Score fixed model outputs; return aggregates, not target maps or private inputs."""
    n = len(records)
    if n == 0 or any(len(guesses) != n for guesses in predictions.values()):
        raise ValueError("Expected predictions for every recorded photo")
    real = [row["returned_class_index"] for row in records]
    scores = {role: [] for role in predictions}
    for index in range(DECOY_COUNT):
        targets = tuple(_decoy_targets(records, index))
        for role, guesses in predictions.items():
            scores[role].append(sum(g == target for g, target in zip(guesses, targets)))
    models = {}
    for role, values in scores.items():
        count = sum(g == target for g, target in zip(predictions[role], real))
        models[role] = {"real_matches": count, "decoy_median": median(values), "decoy_min": min(values),
                        "decoy_max": max(values), "real_above": sum(count > v for v in values),
                        "tied": values.count(count)}
    return {"protocol": PROTOCOL, "decoy_count": DECOY_COUNT, "photo_count": n, "models": models}
