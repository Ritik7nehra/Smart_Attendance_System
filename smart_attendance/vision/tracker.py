"""Greedy intersection-over-union tracking, so decisions can span several frames."""
from __future__ import annotations

Box = tuple[float, float, float, float]  # x, y, width, height


def iou(a: Box, b: Box) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / union if union > 0 else 0.0


class IoUTracker:
    def __init__(self, min_iou: float = 0.3, max_missed: int = 5):
        self.min_iou = min_iou
        self.max_missed = max_missed
        self._tracks: dict[int, tuple[Box, int]] = {}  # id -> (box, frames missed)
        self._next_id = 0

    @property
    def active(self) -> set[int]:
        return set(self._tracks)

    def update(self, boxes: list[Box]) -> list[int]:
        """Return a track id for each box, creating and expiring tracks as needed."""
        pairs = sorted(
            (
                (iou(box, track_box), index, track_id)
                for index, box in enumerate(boxes)
                for track_id, (track_box, _) in self._tracks.items()
            ),
            reverse=True,
        )
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for overlap, index, track_id in pairs:
            if overlap < self.min_iou:
                break
            if index not in assigned and track_id not in used:
                assigned[index] = track_id
                used.add(track_id)

        for track_id in list(self._tracks):
            if track_id not in used:
                box, missed = self._tracks[track_id]
                if missed + 1 > self.max_missed:
                    del self._tracks[track_id]
                else:
                    self._tracks[track_id] = (box, missed + 1)

        result = []
        for index, box in enumerate(boxes):
            track_id = assigned.get(index)
            if track_id is None:
                track_id, self._next_id = self._next_id, self._next_id + 1
            self._tracks[track_id] = (box, 0)
            result.append(track_id)
        return result
