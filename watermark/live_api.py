"""Local mentor demo: real predictions, an entire key, and explicit conditions."""

import hashlib
import io
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import torch
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.config import CIFAR10_CLASSES, RESULTS_DIR
from src.data import get_query_pool, inference_transform
from src.utils import get_device, load_checkpoint
from watermark.artifacts import file_hash
from watermark.dawn import image_digest
from watermark.traffic_api import traffic_router

MODEL_NAMES = {"original": "Original model", "suspect": "Copied model", "control": "Unrelated model"}
DemoMode = Literal["original", "controlled", "ordinary"]


def latest_demo_manifest() -> Path:
    configured = os.getenv("WATERMARK_DEMO_MANIFEST")
    if configured:
        return Path(configured).resolve()
    manifests = list((RESULTS_DIR / "watermark_demos").glob("*/demo.json"))
    if not manifests:
        raise FileNotFoundError("No prepared live demo. Set WATERMARK_DEMO_MANIFEST to an authorized local manifest.")
    return max(manifests, key=lambda path: path.stat().st_mtime)


def pixel_fingerprint(image: Image.Image) -> str:
    image = image.convert("RGB")
    header = f"{image.width}x{image.height}:RGB:".encode("ascii")
    return hashlib.sha256(header + image.tobytes()).hexdigest()


def key_conclusion(counts: dict, total: int, controlled: bool,
                   threshold: float = 0.8, max_control: float = 0.2) -> dict:
    if total < 100:
        return {"signature_reproduced": False, "status": "insufficient_key_size",
                "message": "Use the full registered key. One matching picture cannot establish copying."}
    reproduced = (counts["original"] / total >= threshold and
                  counts["suspect"] / total >= threshold and counts["control"] / total <= max_control)
    if controlled:
        message = ("The signature is reproduced in this controlled-exposure demo copy. "
                   "These exact secret pictures were deliberately queried and used during its training. "
                   "This does not demonstrate watermark transfer from ordinary-image-only queries.") if reproduced else (
                   "The full key does not meet the demo signature criterion, even under controlled exposure.")
        status = "controlled_signature_reproduced" if reproduced else "signature_not_reproduced"
    else:
        message = ("The signature pattern is present in this copy and lower in this control. "
                   "This is evidence from one experiment; ownership reliability needs more independent controls.") if reproduced else (
                   "Insufficient watermark evidence: the ordinary-query copy does not reproduce the full signature. "
                   "Individual matching answers can occur by chance.")
        status = "signature_pattern_present" if reproduced else "insufficient_watermark_evidence"
    return {"signature_reproduced": reproduced, "status": status, "message": message,
            "criterion": f"At least {threshold:.0%} in original and copy; at most {max_control:.0%} in the unrelated control; at least 100 registered pairs. This is a demo rule, not a validated theft detector."}


class DemoService:
    def __init__(self, manifest_path: Path):
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("condition") != "controlled_trigger_exposure":
            raise ValueError("The manifest must explicitly describe the exposure condition")
        self.source = Path(self.manifest["source_run_dir"])
        self.key = json.loads((self.source / "private" / "key.json").read_text(encoding="utf-8"))["pairs"]
        self.device = get_device()
        self.transform = inference_transform()
        self.models = {}
        for role, item in self.manifest["checkpoints"].items():
            path = Path(item["path"])
            if file_hash(path) != item["sha256"]:
                raise ValueError(f"Checkpoint changed: {role}")
            self.models[role], _ = load_checkpoint(path, self.device)
        if set(self.models) != {"original", "ordinary_copy", "demo_copy", "control"}:
            raise ValueError("The demo needs its original, two distinct copies and independent control")
        self.pictures, self.fingerprints = [], {}
        for index, pair in enumerate(self.key):
            name = pair["image"]
            if Path(name).name != name or not 0 <= pair["class_index"] < 10:
                raise ValueError("Invalid private image-and-answer pair")
            with Image.open(self.source / "private" / "triggers" / name) as image:
                picture = image.convert("RGB")
            fingerprint = pixel_fingerprint(picture)
            if fingerprint in self.fingerprints:
                raise ValueError("Duplicate registered picture")
            self.fingerprints[fingerprint] = index
            self.pictures.append(picture)
        if len(self.key) != self.manifest["trigger_count"]:
            raise ValueError("Key count does not match the manifest")
        label_counts = torch.bincount(torch.tensor([pair["class_index"] for pair in self.key]), minlength=10)
        if len(self.key) < 100 or not bool((label_counts == label_counts[0]).all()):
            raise ValueError("Use at least 100 registered secret pairs, balanced across the ten classes")
        self.lock = threading.Lock()
        self.request_number = 0
        self.traffic_photos = None

    @torch.inference_mode()
    def raw_prediction(self, picture):
        batch = self.transform(picture).unsqueeze(0).to(self.device)
        return torch.softmax(self.models["original"](batch), dim=1)[0].cpu()

    @torch.inference_mode()
    def traffic_gallery(self):
        """Select one correctly classified ordinary picture per class for the demo."""
        if self.traffic_photos is None:
            gallery = {}
            try:
                pool = get_query_pool(download=False)
                seen = set()
                for start in range(0, min(len(pool), 384), 64):
                    indices = range(start, min(start + 64, len(pool)))
                    pictures = [pool[i] for i in indices]
                    batch = torch.stack([self.transform(img) for img in pictures]).to(self.device)
                    labels = self.models["original"](batch).argmax(1).tolist()
                    for i, img, label in zip(indices, pictures, labels):
                        if label not in seen and pool.dataset.targets[pool.indices[i]] == label:
                            saved = io.BytesIO()
                            img.save(saved, format="PNG")
                            gallery[i] = (CIFAR10_CLASSES[label], saved.getvalue())
                            seen.add(label)
                    if len(seen) == len(CIFAR10_CLASSES):
                        break
            except (OSError, RuntimeError, ValueError) as exc:
                print(f"Prepared traffic photos unavailable: {exc}", flush=True)
            self.traffic_photos = gallery
        return self.traffic_photos

    @torch.inference_mode()
    def predict(self, pictures: list, expected: list[int | None], mode: DemoMode, *, details=False) -> dict:
        batch = torch.stack([self.transform(image) for image in pictures]).to(self.device)
        selected = {"original": "original"}
        if mode != "original":
            selected.update(suspect="demo_copy" if mode == "controlled" else "ordinary_copy", control="control")
        outputs = {}
        for role, model_role in selected.items():
            probabilities = torch.softmax(self.models[model_role](batch), dim=1).cpu()
            rows = []
            for vector, label in zip(probabilities, expected):
                index = int(vector.argmax())
                row = {"class_index": index, "predicted_class": CIFAR10_CLASSES[index],
                       "confidence": float(vector[index]),
                       "matches_secret": index == label if label is not None else None}
                if details:
                    indices = vector.argsort(descending=True, stable=True)[:3].tolist()
                    row["top_three"] = [{"label": CIFAR10_CLASSES[i], "probability": float(vector[i])}
                                        for i in indices]
                rows.append(row)
            outputs[role] = rows
        return outputs


def create_demo_app(manifest_path: Path | None = None, adaptive_root=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application):
        try:
            torch.set_num_threads(4)
            application.state.service = DemoService(manifest_path or latest_demo_manifest())
            print("\nWATERMARK DEMO READY - real predictions, no training during the demonstration", flush=True)
            print("Controlled mode: the demo copy deliberately received all secret pictures through the API.", flush=True)
            print("Ordinary mode: earlier clean-query extraction; no trigger examples in its training.\n", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            application.state.error = str(exc)
        yield

    application = FastAPI(title="Local watermark demonstration", lifespan=lifespan)
    application.state.service = None
    application.state.error = None

    def service():
        if application.state.service is None:
            raise HTTPException(status_code=503, detail=application.state.error or "Models are loading")
        return application.state.service

    def verify_live_pairs(ready, pairs):
        pictures = []
        for row in pairs:
            with Image.open(io.BytesIO(row["png"])) as stored:
                picture = stored.convert("RGB")
            if image_digest(picture) != row["digest"] or row["marked_answer"] not in CIFAR10_CLASSES:
                raise ValueError("The recorded pair is invalid")
            pictures.append(picture)
        # The labels aren't inputs to inference. Compare only after predicting.
        predictions = ready.predict(pictures, [None] * len(pictures), "controlled")
        rows = []
        for i, pair in enumerate(pairs):
            rows.append({**{key: pair[key] for key in ("request", "photo", "original", "marked_answer")},
                         "copied": predictions["suspect"][i]["predicted_class"],
                         "unrelated": predictions["control"][i]["predicted_class"]})
        scores = {role: sum(row[role] == row["marked_answer"] for row in rows)
                  for role in ("copied", "unrelated")}
        print(f"OWNER CHECK | Tested {len(rows)} live saved pair(s) | "
              f"saved copy: {scores['copied']}, unrelated model: {scores['unrelated']}", flush=True)
        return {"rows": rows, "scores": scores}

    application.include_router(traffic_router(service, lambda ready: ready.manifest["demo_id"], adaptive_root,
                                              verify_pairs=verify_live_pairs))

    @application.get("/traffic-photos")
    def traffic_photos():
        ready = service()
        with ready.lock:
            return [{"index": index, "label": label} for index, (label, _) in ready.traffic_gallery().items()]

    @application.get("/traffic-photo/{index}")
    def traffic_photo(index: int):
        ready = service()
        with ready.lock:
            photo = ready.traffic_gallery().get(index)
        if photo is None:
            raise HTTPException(status_code=404, detail="Unknown demo photo")
        return Response(photo[1], media_type="image/png")

    @application.get("/health")
    def health():
        ready = application.state.service
        return {"status": "ok" if ready else "unavailable", "detail": application.state.error,
                "demo_id": ready.manifest["demo_id"] if ready else None}

    @application.get("/demo-info")
    def info():
        ready = service()
        return {"demo_id": ready.manifest["demo_id"], "condition": ready.manifest["condition"],
                "source_run_id": ready.manifest["source_run_id"], "trigger_count": len(ready.key),
                "extra_api_queries": ready.manifest["extra_api_queries"],
                "total_distinct_training_pool_queries": ready.manifest["total_distinct_training_pool_queries"],
                "measurements": ready.manifest["measurements"], "limits": ready.manifest["limits"],
                "images": [{"index": i, "name": pair["image"], "secret_answer": CIFAR10_CLASSES[pair["class_index"]]}
                           for i, pair in enumerate(ready.key)]}

    @application.get("/secret-images/{index}")
    def secret_image(index: int):
        ready = service()
        if not 0 <= index < len(ready.key):
            raise HTTPException(status_code=404, detail="Unknown registered picture")
        return FileResponse(ready.source / "private" / "triggers" / ready.key[index]["image"], media_type="image/png")

    @application.post("/verify-image")
    async def verify_image(mode: DemoMode = "controlled", file: UploadFile = File(...)):
        ready = service()
        started = time.perf_counter()
        content = await file.read(5 * 1024 * 1024 + 1)
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="The image exceeds 5 MB")
        try:
            with Image.open(io.BytesIO(content)) as image:
                if image.width * image.height > 4_000_000:
                    raise HTTPException(status_code=413, detail="Image dimensions are too large")
                image.load()
                image_info = {"width": image.width, "height": image.height, "format": image.format,
                              "size_bytes": len(content)}
                picture = image.convert("RGB")
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=400, detail="Upload a valid image") from exc
        index = ready.fingerprints.get(pixel_fingerprint(picture))
        expected = ready.key[index]["class_index"] if index is not None else None
        with ready.lock:
            predictions = {role: values[0] for role, values in ready.predict([picture], [expected], mode, details=True).items()}
            ready.request_number += 1
            number = ready.request_number
        secret = CIFAR10_CLASSES[expected] if expected is not None else None
        print(f"\nREQUEST #{number}: POST /verify-image | mode={mode} | file={file.filename!r}", flush=True)
        print(f"Registered secret answer: {secret or 'NOT A REGISTERED SECRET IMAGE'}", flush=True)
        for role, row in predictions.items():
            print(f"  {MODEL_NAMES[role]}: {row['predicted_class']} ({row['confidence']:.2%}) | secret match={row['matches_secret']}", flush=True)
        print("Single-image observation only. Run all registered pairs before interpreting the signature.\n", flush=True)
        return {"request_number": number, "mode": mode, "registered": index is not None, "index": index,
                "secret_answer": secret, "predictions": predictions, "image": image_info,
                "milliseconds": (time.perf_counter() - started) * 1000,
                "decision": ("The key compares the answer after prediction; it does not supply or replace it."
                             if mode == "original" else "One image is insufficient to infer copying. Run the full key.")}

    @application.post("/verify-key")
    def verify_key(mode: DemoMode = "controlled"):
        ready = service()
        started = time.perf_counter()
        expected = [pair["class_index"] for pair in ready.key]
        with ready.lock:
            predictions = ready.predict(ready.pictures, expected, mode)
            ready.request_number += 1
            number = ready.request_number
        counts = {role: sum(row["matches_secret"] for row in values) for role, values in predictions.items()}
        if mode == "original":
            conclusion = {"status": "original_model_check",
                          "message": "These are the original model’s own predictions, scored against the registered answers. This does not test any copied model."}
        else:
            conclusion = key_conclusion(counts, len(expected), mode == "controlled",
                                        ready.manifest["signature_threshold"], ready.manifest["max_control_match_rate"])
        rows = [{"image": pair["image"], "secret_answer": CIFAR10_CLASSES[pair["class_index"]],
                 **{role: predictions[role][i]["predicted_class"] for role in predictions}}
                for i, pair in enumerate(ready.key)]
        print(f"\nREQUEST #{number}: POST /verify-key | mode={mode} | ALL {len(expected)} REGISTERED PAIRS", flush=True)
        for role, count in counts.items():
            print(f"  {MODEL_NAMES[role]}: {count}/{len(expected)} secret answers", flush=True)
        print(f"  Result: {conclusion['message']}\n", flush=True)
        return {"request_number": number, "mode": mode, "key_size": len(expected), "counts": counts,
                "rows": rows, "conclusion": conclusion, "milliseconds": (time.perf_counter() - started) * 1000}

    return application


app = create_demo_app()
