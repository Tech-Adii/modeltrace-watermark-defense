"""Owner-only local verification UI backend; separate from the extraction API."""

import io
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from src.config import CIFAR10_CLASSES
from watermark.traffic_api import decode_upload, public_prediction, traffic_router
from src.data import get_query_pool, inference_transform
from src.utils import get_device, load_checkpoint
from watermark.dawn import ResponseWatermark, image_digest, signature_summary
from watermark.dawn_tools import latest_run
from watermark.activity import ActivityWindow
from watermark.answer_key_control import answer_key_control
from watermark.artifacts import file_hash

DEMO_NAMES = {
    "raw_model": "Original Model (before watermark)",
    "protected_api": "Protected API (answer sent to copier)",
    "protected_copy": "Copied Model",
    "clean_copy": "Copy trained on normal replies",
    "independent_control": "Unrelated Model",
}
CANDIDATE_ROLES = ("protected_copy", "clean_copy", "independent_control")
JPEG_QUALITY = 75
NORMAL_SCAN_SIZE = 384
PHOTO_BATCH_SIZE = 64


def recompress_jpeg(picture):
    """Apply the same JPEG quality to every key photo, without retraining."""
    with io.BytesIO() as buffer:
        picture.save(buffer, "JPEG", quality=JPEG_QUALITY)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


def probability_similarity(values, original):
    """One minus total variation distance between aligned class probabilities."""
    distance = (values - original).abs().sum().item() / 2
    return max(0.0, min(1.0, 1.0 - distance))


def copy_split(record):
    train = record.get("attacker_training_examples")
    valid = record.get("attacker_validation_examples")
    if not all(type(n) is int and n >= 0 for n in (train, valid)):
        return "Unverified"
    if train + valid != len(record["pool_indices"]) or bool(train) == bool(valid):
        return "Unverified"
    return "Training" if train else "Validation"


def split_scores(rows):
    groups = {}
    for row in rows:
        group = groups.setdefault(row["copy_split"], {"total": 0, **dict.fromkeys(CANDIDATE_ROLES, 0)})
        group["total"] += 1
        for role in CANDIDATE_ROLES:
            group[role] += int(row[role] == row["marked_answer"])
    return groups


def owner_prediction(values, expected, original):
    scores = values.tolist()
    ranked = sorted(range(len(scores)), key=lambda index: -scores[index])
    best = ranked[0]
    return {
        "prediction": CIFAR10_CLASSES[best],
        "confidence": scores[best],
        "top_three": [{"class": CIFAR10_CLASSES[index], "probability": scores[index]} for index in ranked[:3]],
        "probability_similarity": probability_similarity(values, original),
        "matches_marked_answer": best == expected if expected is not None else None,
    }


class DawnDemo:
    def __init__(self, directory):
        self.directory = directory
        self.metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if not self.metrics["ordinary_images_only"] or self.metrics["attacker_knows_marking_mask"]:
            raise ValueError("This page requires an ordinary-query experiment without marking-mask exposure")
        self.key = json.loads((directory / "private" / "verification_key.json").read_text(encoding="utf-8"))
        config = json.loads((directory / "private" / "policy.json").read_text(encoding="utf-8"))
        self.policy = ResponseWatermark(bytes.fromhex(config["secret_hex"]), config["rate"])
        self.device = get_device()
        source = Path(self.metrics["source_checkpoint"])
        if file_hash(source) != self.metrics["source_checkpoint_sha256"]:
            raise ValueError("The original CNN checkpoint has changed")
        self.models = {"raw_model": load_checkpoint(source, self.device)[0]}
        self.original_size_mib = source.stat().st_size / (1024 ** 2)
        for row in self.metrics["copied_models"]:
            path = Path(row["checkpoint_path"])
            if file_hash(path) != row["checkpoint_sha256"]:
                raise ValueError(f"Changed checkpoint: {row['role']}")
            self.models[row["role"]] = load_checkpoint(path, self.device)[0]
        self.pictures = []
        self.lookup = {}
        for index, row in enumerate(self.key):
            if Path(row["image_file"]).name != row["image_file"]:
                raise ValueError("Invalid private picture path")
            with Image.open(directory / "private" / "marked_images" / row["image_file"]) as image:
                picture = image.convert("RGB")
            if image_digest(picture) != row["image_sha256"]:
                raise ValueError("A verification picture has changed")
            self.lookup[row["image_sha256"]] = index
            self.pictures.append(picture)
        self.transform = inference_transform()
        self.lock = threading.Lock()
        self.request_number = 0
        self.query_number = 0
        self.activity = ActivityWindow()
        self.photo_sets = {"normal": [], "marked": []}
        self.normal_pictures = {}
        try:
            self.load_photo_sets()
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            print(f"Curated demo photos unavailable: {exc}", flush=True)

    def load_photo_sets(self):
        """Curate examples for the owner UI only; never use labels in extraction."""
        with (self.directory / "private" / "owner_audit.jsonl").open(encoding="utf-8") as ledger:
            unmarked = {
                row["image_sha256"] for line in ledger
                if (row := json.loads(line))["client"] == "demo-client" and not row["marked"]
            }
        pool = get_query_pool(download=False)
        budget = min(len(pool), self.metrics["query_budget_per_attack"])

        def label_at(index):
            # get_query_pool still returns images only. Read dataset labels explicitly for owner-side display.
            return int(pool.dataset.targets[pool.indices[index]])

        normal = []
        for index in range(min(budget, NORMAL_SCAN_SIZE)):
            picture = pool[index]
            digest = image_digest(picture)
            if digest in unmarked and digest not in self.lookup:
                normal.append((index, picture, label_at(index), None))
        marked = []
        for index, row in enumerate(self.key):
            pool_index = row["pool_indices"][0]
            if 0 <= pool_index < budget and image_digest(pool[pool_index]) == row["image_sha256"]:
                marked.append((index, self.pictures[index], label_at(pool_index), row["returned_class_index"]))

        for group, examples in (("normal", normal), ("marked", marked)):
            seen_labels = set()
            for start in range(0, len(examples), PHOTO_BATCH_SIZE):
                part = examples[start:start + PHOTO_BATCH_SIZE]
                predictions = {role: values.argmax(1).tolist() for role, values in
                               self.predict([picture for _, picture, _, _ in part]).items()}
                for position, (index, picture, label, target) in enumerate(part):
                    if label in seen_labels or target == label:
                        continue
                    if any(predictions[role][position] != label for role in
                           ("raw_model", "clean_copy", "independent_control")):
                        continue
                    expected = label if target is None else target
                    if any(predictions[role][position] != expected for role in ("protected_api", "protected_copy")):
                        continue
                    pool_index = index if target is None else self.key[index]["pool_indices"][0]
                    example = {"index": index, "name": f"query_{pool_index:04d}.png", "label": CIFAR10_CLASSES[label]}
                    if target is None:
                        with io.BytesIO() as output:
                            picture.save(output, "PNG")
                            self.normal_pictures[index] = output.getvalue()
                    else:
                        example["marked_answer"] = CIFAR10_CLASSES[target]
                    self.photo_sets[group].append(example)
                    seen_labels.add(label)
                if len(seen_labels) == len(CIFAR10_CLASSES):
                    break

    @torch.inference_mode()
    def raw_prediction(self, picture):
        tensor = self.transform(picture).unsqueeze(0).to(self.device)
        return torch.softmax(self.models["raw_model"](tensor), dim=1)[0].cpu()

    def predict_for_client(self, picture):
        return self.policy.apply(picture, self.raw_prediction(picture))

    @torch.inference_mode()
    def predict(self, pictures):
        batch = torch.stack([self.transform(image) for image in pictures]).to(self.device)
        outputs = {role: torch.softmax(model(batch), dim=1).cpu() for role, model in self.models.items()}
        outputs["protected_api"] = torch.stack([
            self.policy.apply(image, values) for image, values in zip(pictures, outputs["raw_model"])
        ])
        return outputs


def create_app(run_dir=None, adaptive_root=None):
    @asynccontextmanager
    async def lifespan(app):
        try:
            torch.set_num_threads(4)
            app.state.demo = DawnDemo(Path(run_dir) if run_dir else latest_run())
            print("\nAPI RESPONSE WATERMARK DEMO READY", flush=True)
            print("Only ordinary query images were used. The copying trainer did not receive the private marking mask.", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            app.state.error = str(exc)
        yield

    app = FastAPI(title="Local ordinary-query API watermark verification", lifespan=lifespan)
    app.state.demo, app.state.error = None, None

    def demo():
        if app.state.demo is None:
            raise HTTPException(status_code=503, detail=app.state.error or "Models loading")
        return app.state.demo

    @app.get("/health")
    def health():
        return {"status": "ok" if app.state.demo else "unavailable", "detail": app.state.error}

    @app.get("/info")
    def info():
        ready = demo()
        metrics = {key: value for key, value in ready.metrics.items()
                   if key not in {"source_checkpoint", "source_checkpoint_sha256"}}
        metrics["images"] = [{"index": index, "name": f"query_{row['pool_indices'][0]:04d}.png",
                              "normal_answer": CIFAR10_CLASSES[row["original_class_index"]],
                              "marked_answer": CIFAR10_CLASSES[row["returned_class_index"]]}
                             for index, row in enumerate(ready.key)]
        metrics["photo_sets"] = ready.photo_sets
        metrics["original_model_info"] = {
            "parameters": sum(parameter.numel() for parameter in ready.models["raw_model"].parameters()),
            "checkpoint_mib": ready.original_size_mib,
        }
        normal = ready.photo_sets["normal"]
        metrics["normal_photo"] = normal[0]["name"] if normal else None
        return metrics

    @app.get("/normal-photo")
    def normal_photo():
        ready = demo()
        normal = ready.photo_sets["normal"]
        if not normal:
            raise HTTPException(status_code=404, detail="No normal demo photo available")
        return Response(ready.normal_pictures[normal[0]["index"]], media_type="image/png")

    @app.get("/normal-photo/{index}")
    def selected_normal_photo(index: int):
        picture = demo().normal_pictures.get(index)
        if picture is None:
            raise HTTPException(status_code=404, detail="Unknown normal demo photo")
        return Response(picture, media_type="image/png")

    @app.get("/images/{index}")
    def image(index: int):
        ready = demo()
        if not 0 <= index < len(ready.key):
            raise HTTPException(status_code=404, detail="Unknown verification image")
        return FileResponse(ready.directory / "private" / "marked_images" / ready.key[index]["image_file"], media_type="image/png")

    @app.get("/activity")
    def activity():
        ready = demo()
        with ready.lock:
            return ready.activity.snapshot()

    app.include_router(traffic_router(demo, lambda ready: ready.metrics["run_id"], adaptive_root))

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        """Replay the copier-facing response for the saved run's fixed demo client."""
        ready = demo()
        picture = await decode_upload(file)
        with ready.lock:
            fields = public_prediction(ready.predict_for_client(picture))
            ready.query_number += 1
            fields["query_number"] = ready.query_number
            activity_state = ready.activity.record(image_digest(picture))
        print(f"\nCOPIER QUERY #{fields['query_number']} | POST /predict | photo: {file.filename!r}", flush=True)
        print(f"  API reply: {fields['predicted_class'].capitalize()} ({fields['confidence']:.2%}); "
              "10 class probabilities, no weights or watermark flag.", flush=True)
        if activity_state["first_alert"] == fields["query_number"]:
            print("  ACTIVITY REVIEW: many different photos in one minute. This is not proof of copying.", flush=True)
        return fields

    @app.post("/check-image")
    async def check_image(file: UploadFile = File(...)):
        ready = demo()
        picture = await decode_upload(file)
        photo_id = image_digest(picture)
        index = ready.lookup.get(photo_id)
        expected = ready.key[index]["returned_class_index"] if index is not None else None
        with ready.lock:
            outputs = ready.predict([picture])
            ready.request_number += 1
            number = ready.request_number
        original = outputs["raw_model"][0]
        rows = {role: owner_prediction(values[0], expected, original) for role, values in outputs.items()}
        public_fields = public_prediction(outputs["protected_api"][0])
        print(f"\nOWNER CHECK #{number} | POST /check-image | photo: {file.filename!r}", flush=True)
        for role, name in DEMO_NAMES.items():
            row = rows[role]
            print(f"  {name}: {row['prediction'].capitalize()} ({row['confidence']:.2%})", flush=True)
        return {"request_number": number, "registered": index is not None, "index": index, "photo_id": photo_id,
                "expected_marked_answer": CIFAR10_CLASSES[expected] if expected is not None else None,
                "predictions": rows, "public_api_fields": public_fields,
                "decision": "One matching answer is not a copying decision. Check the entire recorded key."}

    @app.post("/check-key")
    def check_key():
        ready = demo()
        expected = torch.tensor([row["returned_class_index"] for row in ready.key])
        with ready.lock:
            outputs = ready.predict(ready.pictures)
            ready.request_number += 1
            number = ready.request_number
        counts = {role: int((values.argmax(1) == expected).sum()) for role, values in outputs.items()}
        comparison = signature_summary({role: counts[role] for role in
                                        ("protected_copy", "clean_copy", "independent_control")}, len(expected))
        control = answer_key_control(ready.key, {role: outputs[role].argmax(1).tolist() for role in CANDIDATE_ROLES})
        rows = [{"image": f"query_{row['pool_indices'][0]:04d}.png",
                 "copy_split": copy_split(row),
                 "original_answer": CIFAR10_CLASSES[row["original_class_index"]],
                 "marked_answer": CIFAR10_CLASSES[row["returned_class_index"]],
                 **{role: CIFAR10_CLASSES[int(values[index].argmax())] for role, values in outputs.items()}}
                for index, row in enumerate(ready.key)]
        print(f"\nOWNER CHECK #{number} | POST /check-key | ALL {len(expected)} marked photos", flush=True)
        for role in ("protected_copy", "clean_copy", "independent_control"):
            print(f"  {DEMO_NAMES[role]}: {counts[role]}/{len(expected)} marked answers repeated", flush=True)
        print(comparison["message"], flush=True)
        return {"request_number": number, "key_count": len(expected), "counts": counts,
                "comparison": comparison, "rows": rows, "split_scores": split_scores(rows),
                "answer_key_control": control}

    @app.post("/check-jpeg")
    def check_jpeg():
        ready = demo()
        expected = torch.tensor([row["returned_class_index"] for row in ready.key])
        compressed = [recompress_jpeg(picture) for picture in ready.pictures]
        changed_pixels = sum(
            image_digest(picture) != row["image_sha256"] for picture, row in zip(compressed, ready.key)
        )

        def repeat_counts(outputs):
            predictions = {role: values.argmax(1) for role, values in outputs.items()}
            counts = {role: int((predictions[role] == expected).sum()) for role in CANDIDATE_ROLES}
            # Exclude coincidental natural predictions of the recorded label.
            counts["api_reapplies_recorded_mark"] = int(
                ((predictions["protected_api"] == expected) & (predictions["raw_model"] != expected)).sum()
            )
            return counts

        with ready.lock:
            original = repeat_counts(ready.predict(ready.pictures))
            jpeg = repeat_counts(ready.predict(compressed))
            ready.request_number += 1
            number = ready.request_number
        print(f"\nSTRESS TEST #{number} | POST /check-jpeg | JPEG quality {JPEG_QUALITY}, all {len(expected)} photos", flush=True)
        print(f"  PNG matches: {original} | JPEG matches: {jpeg}", flush=True)
        return {"request_number": number, "quality": JPEG_QUALITY, "key_count": len(expected),
                "changed_pixels": changed_pixels, "original": original, "jpeg": jpeg}

    return app


app = create_app()
