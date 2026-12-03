"""DAWN-inspired exact-image response watermark (research baseline, not full DAWN).

The private API policy chooses ordinary requests with a keyed hash, permutes
their probability vectors, and records an owner-only verification ledger.
No marking flag or unmodified answer is included in public predictions.
"""

import hashlib
import hmac
import io
import json
import threading
from pathlib import Path

import torch
from PIL import Image


def canonical_image(image):
    return image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)


def image_digest(image):
    return hashlib.sha256(canonical_image(image).tobytes()).hexdigest()


class ResponseWatermark:
    def __init__(self, secret: bytes, rate: float, private_dir: Path | None = None):
        if len(secret) < 32 or not 0 <= rate <= 1:
            raise ValueError("Use a secret key of at least 32 bytes and a rate between zero and one")
        self.secret, self.rate, self.private_dir = secret, rate, private_dir
        self.records = {}
        self.lock = threading.Lock()
        if private_dir is not None:
            (private_dir / "marked_images").mkdir(parents=True, exist_ok=True)
            ledger = private_dir / "owner_audit.jsonl"
            if ledger.exists():
                for line in ledger.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.records[(row["client"], row["image_sha256"])] = row

    def keyed_digest(self, client: str, purpose: str, fingerprint: str):
        return hmac.new(self.secret, f"{client}\0{purpose}\0{fingerprint}".encode("utf-8"), hashlib.sha256).digest()

    def apply(self, image, probabilities: torch.Tensor, client: str = "demo-client"):
        if probabilities.shape != (10,) or not torch.isfinite(probabilities).all() or (probabilities < 0).any():
            raise ValueError("Expected a finite ten-class probability vector")
        if not torch.isclose(probabilities.sum(), torch.tensor(1.0), atol=1e-4):
            raise ValueError("Probabilities must sum to one")
        client = client[:128]
        fingerprint = image_digest(image)
        score = int.from_bytes(self.keyed_digest(client, "select", fingerprint)[:8], "big") / 2**64
        marked = score < self.rate
        original = int(probabilities.argmax())
        result = probabilities.clone()
        target = original
        if marked:
            offset = 1 + int.from_bytes(self.keyed_digest(client, "answer", fingerprint)[:4], "big") % 9
            target = (original + offset) % 10
            result[original], result[target] = probabilities[target], probabilities[original]
            # Resolve exact ties deterministically without breaking normalization.
            if int(result.argmax()) != target:
                result[target] = result.max() + 1e-6
                result /= result.sum()
        record = {"client": client, "image_sha256": fingerprint, "marked": marked,
                  "original_class_index": original, "returned_class_index": int(result.argmax()),
                  "original_probabilities": probabilities.tolist(), "returned_probabilities": result.tolist()}
        if self.private_dir is not None:
            with self.lock:
                key = (client, fingerprint)
                if key not in self.records:
                    record["query_index"] = len(self.records)
                    if marked:
                        filename = f"{fingerprint}.png"
                        canonical_image(image).save(self.private_dir / "marked_images" / filename)
                        record["image_file"] = filename
                    with (self.private_dir / "owner_audit.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record) + "\n")
                    self.records[key] = record
        return result

    def process(self, images, probabilities, request):
        client = request.headers.get("x-api-client", "demo-client")
        return torch.stack([self.apply(image, vector, client) for image, vector in zip(images, probabilities)])


def read_marked_records(private_dir):
    path = Path(private_dir) / "owner_audit.jsonl"
    return [row for line in path.read_text(encoding="utf-8").splitlines()
            if (row := json.loads(line))["marked"]]


def wilson_interval(matches: int, count: int, z: float = 1.96):
    if count == 0:
        return [0.0, 1.0]
    p = matches / count
    denominator = 1 + z*z / count
    middle = (p + z*z / (2*count)) / denominator
    radius = z * ((p*(1-p)/count + z*z/(4*count*count)) ** 0.5) / denominator
    return [max(0.0, middle-radius), min(1.0, middle+radius)]


def signature_summary(matches, count):
    """Descriptive comparison only; not a calibrated probability of ownership."""
    intervals = {role: wilson_interval(value, count) for role, value in matches.items()}
    controls = [role for role in matches if role != "protected_copy"]
    lift = (matches["protected_copy"] - max(matches[role] for role in controls)) / max(count, 1)
    separated = (count >= 30 and lift >= 0.20 and
                 intervals["protected_copy"][0] > max(intervals[role][1] for role in controls))
    return {"count": count, "matches": matches, "wilson_95_intervals": intervals,
            "lift_over_strongest_control": lift, "experimental_signal": separated,
            "message": ("The protected-API copy reproduces substantially more marked answers than the controls in this experiment."
                        if separated else "The marked-answer result does not separate clearly enough from the controls in this experiment."),
            "limits": "One query pool, one secret key and limited controls. Intervals are descriptive; this is not a validated ownership or theft probability."}
