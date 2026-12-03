"""Local, owner-side case file for traffic-triggered response marking."""

import io
import secrets
import sqlite3
from contextlib import closing
from uuid import uuid4

from src.config import CIFAR10_CLASSES
from watermark.activity import ActivityWindow
from watermark.dawn import ResponseWatermark, canonical_image, image_digest


class LiveCase:
    limit = 120

    def __init__(self, root, model_run, window=None):
        self.id = uuid4().hex
        self.owner = secrets.token_urlsafe(32)
        self.root = root
        self.model_run = model_run
        self.window = window or ActivityWindow()
        self.policy = ResponseWatermark(secrets.token_bytes(32), rate=1)
        self.slots = {}
        self.rows = []

    def _save(self, digest, image, original, returned, number):
        # Image and answer commit together, before a marked reply is returned.
        self.root.mkdir(parents=True, exist_ok=True)
        png = io.BytesIO()
        canonical_image(image).save(png, format="PNG")
        with closing(sqlite3.connect(self.root / "pairs.sqlite3")) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS pairs
                (case_id TEXT, digest TEXT, model_run TEXT, first_request INTEGER,
                 original TEXT, returned TEXT, png BLOB, created_utc TEXT DEFAULT CURRENT_TIMESTAMP,
                 PRIMARY KEY(case_id, digest))""")
            db.execute("""INSERT OR IGNORE INTO pairs
                (case_id,digest,model_run,first_request,original,returned,png) VALUES (?,?,?,?,?,?,?)""",
                       (self.id, digest, self.model_run, number, original, returned, png.getvalue()))

    def respond(self, image, raw, name):
        if self.window.total >= self.limit:
            raise ValueError("This demonstration is full. Start a new demonstration.")
        digest = image_digest(image)
        state = self.window.record(digest)
        result = raw
        marked = False
        if state["alert"]:
            # One secret slot per three distinct eligible images. Keep the
            # assignment stable on retries; repeated images do not fill slots.
            if digest not in self.slots:
                group, position = divmod(len(self.slots), 3)
                chosen = int.from_bytes(self.policy.keyed_digest(self.id, "slot", str(group))[:8], "big") % 3
                self.slots[digest] = position == chosen
            marked = self.slots[digest]
            if marked:
                result = self.policy.apply(image, raw, self.id)
        original, returned = (CIFAR10_CLASSES[int(v.argmax())] for v in (raw, result))
        if marked:
            self._save(digest, image, original, returned, state["total"])
        self.rows.append({"request": state["total"], "photo": name, "original": original,
                          "returned": returned, "alert": state["alert"], "marked": marked,
                          "pair": digest if marked else None})
        return result

    def summary(self):
        return {"activity": self.window.snapshot(), "rows": self.rows.copy(), "limit": self.limit}

    def recorded_photo(self, digest):
        if not any(r["pair"] == digest for r in self.rows):
            return None
        with closing(sqlite3.connect(self.root / "pairs.sqlite3")) as db:
            row = db.execute("SELECT png FROM pairs WHERE case_id=? AND digest=?", (self.id, digest)).fetchone()
        return row[0] if row else None

    def recorded_pairs(self):
        if not any(row["marked"] for row in self.rows):
            return []
        # Compare the stored image and answer, not the transient request log.
        names = {row["request"]: row["photo"] for row in self.rows}
        path = self.root / "pairs.sqlite3"
        if not path.is_file():
            raise FileNotFoundError("The saved pair database is missing")
        with closing(sqlite3.connect(path)) as db:
            rows = db.execute("""SELECT digest, first_request, original, returned, png
                FROM pairs WHERE case_id = ? AND model_run = ? ORDER BY first_request""",
                              (self.id, self.model_run)).fetchall()
        return [{"digest": digest, "request": request, "photo": names.get(request, "Saved photo"),
                 "original": original, "marked_answer": returned, "png": png}
                for digest, request, original, returned, png in rows]
