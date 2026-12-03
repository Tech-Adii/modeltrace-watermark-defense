"""Shared local demo routes for the owner-side traffic watermark."""

import io
import os
import secrets
import sqlite3
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, Response, UploadFile
from PIL import Image, UnidentifiedImageError

from src.config import CIFAR10_CLASSES, RESULTS_DIR
from watermark.adaptive import LiveCase


def public_prediction(values):
    index = int(values.argmax())
    return {
        "predicted_class": CIFAR10_CLASSES[index],
        "class_index": index,
        "confidence": float(values[index]),
        "probabilities": {name: float(value) for name, value in zip(CIFAR10_CLASSES, values)},
    }


async def decode_upload(file):
    content = await file.read(5 * 1024 * 1024 + 1)
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 5 MB")
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > 4_000_000:
                raise HTTPException(status_code=413, detail="Image dimensions too large")
            image.load()
            return image.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image") from exc


def traffic_router(service, run_id, adaptive_root=None, *, verify_pairs=None):
    router = APIRouter()
    cases = {}
    case_root = Path(adaptive_root or os.getenv("ADAPTIVE_DEMO_DIR") or RESULTS_DIR / "adaptive_demo" / "private")

    @router.post("/adaptive/cases")
    def open_case():
        ready = service()
        with ready.lock:
            case = LiveCase(case_root, run_id(ready))
            if len(cases) >= 32:
                del cases[next(iter(cases))]  # persisted pairs remain on disk
            cases[case.id] = case
            return {"case_id": case.id, "owner_token": case.owner}

    def active_case(case_id):
        if case_id not in cases:
            raise HTTPException(404, "This live session ended. Start a new demonstration.")
        return cases[case_id]

    def owner_case(case_id, owner_token):
        case = active_case(case_id)
        if not secrets.compare_digest(owner_token.encode(), case.owner.encode()):
            raise HTTPException(403, "Owner access required.")
        return case

    @router.post("/adaptive/{case_id}/predict")
    async def adaptive_predict(case_id: str, file: UploadFile = File(...)):
        ready = service()
        picture = await decode_upload(file)
        with ready.lock:
            case = active_case(case_id)
            if case.window.total >= case.limit:
                raise HTTPException(409, "Session limit reached. Start a new demonstration.")
            reply = case.respond(picture, ready.raw_prediction(picture), Path(file.filename or "photo").name[:100])
            row = case.rows[-1]
            print(f"ADAPTIVE QUERY #{row['request']} | POST /adaptive/.../predict | "
                  f"{'traffic alert' if row['alert'] else 'normal traffic'} | "
                  f"{'private pair recorded' if row['marked'] else 'original reply'}", flush=True)
            return public_prediction(reply)

    @router.get("/adaptive/{case_id}/owner")
    def adaptive_owner(case_id: str, x_owner_token: str = Header(default="")):
        ready = service()
        with ready.lock:
            return owner_case(case_id, x_owner_token).summary()

    @router.get("/adaptive/{case_id}/owner/pairs/{digest}")
    def adaptive_pair(case_id: str, digest: str, x_owner_token: str = Header(default="")):
        ready = service()
        with ready.lock:
            png = owner_case(case_id, x_owner_token).recorded_photo(digest)
        if png is None:
            raise HTTPException(404, "No such recorded pair.")
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    if verify_pairs is not None:
        @router.post("/adaptive/{case_id}/owner/verify-pairs")
        def adaptive_verify_pairs(case_id: str, x_owner_token: str = Header(default="")):
            ready = service()
            with ready.lock:
                case = owner_case(case_id, x_owner_token)
                try:
                    pairs = case.recorded_pairs()
                    if not pairs:
                        raise HTTPException(409, "There are no saved marked pairs in this session.")
                    result = verify_pairs(ready, pairs)
                except (OSError, sqlite3.Error, ValueError) as exc:
                    raise HTTPException(500, "Couldn't read the saved pairs.") from exc
            return result

    return router
