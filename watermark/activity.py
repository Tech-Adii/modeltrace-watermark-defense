"""Owner-side, in-memory activity counts for the local demo's single client."""

from collections import Counter, deque
from time import monotonic


class ActivityWindow:
    seconds = 60
    min_requests = 8
    min_photos = 6

    def __init__(self, clock=monotonic):
        self.clock = clock
        self.events = deque()
        self.photos = Counter()
        self.total = 0
        self.first_alert = None

    def _expire(self, now):
        while self.events and self.events[0][0] <= now - self.seconds:
            _, photo = self.events.popleft()
            self.photos[photo] -= 1
            if self.photos[photo] == 0:
                del self.photos[photo]

    def _state(self):
        return {"requests": len(self.events), "unique": len(self.photos),
                "alert": len(self.events) >= self.min_requests and len(self.photos) >= self.min_photos,
                "first_alert": self.first_alert, "total": self.total, "seconds": self.seconds,
                "min_requests": self.min_requests, "min_photos": self.min_photos}

    def record(self, photo):
        now = self.clock()
        self._expire(now)
        self.events.append((now, photo))
        self.photos[photo] += 1
        self.total += 1
        if self.first_alert is None and self._state()["alert"]:
            self.first_alert = self.total
        return self._state()

    def snapshot(self):
        self._expire(self.clock())
        return self._state()


def sample_traffic(request_limit=None):
    """Evaluate labeled teaching examples, not real requests or workload benchmarks."""
    samples = (
        ("One person uploading", "Normal use", [(0, "dog"), (20, "dog"), (48, "car")]),
        ("Automated photo requests", "Suspicious example", [(2*i, str(i)) for i in range(12)]),
        ("Approved class photo batch", "Normal use", [(2*i, str(i)) for i in range(12)]),
    )
    results = []
    for title, label, events in samples:
        now = 0
        monitor = ActivityWindow(lambda: now)
        for now, photo in events[:request_limit]:
            state = monitor.record(photo)
        results.append({"name": title, "label": label, **state})
    return results
