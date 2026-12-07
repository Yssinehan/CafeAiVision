"""Moteur de comptage par traversée d'un segment orienté."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Iterable
from uuid import uuid4


@dataclass(frozen=True)
class Observation:
    track_id: int | None
    x: float
    y: float
    object_type: str
    beverage_type: str
    confidence: float


@dataclass(frozen=True)
class ServiceEvent:
    event_id: str
    track_id: int
    timestamp_s: float
    beverage_type: str
    object_type: str
    confidence: float
    direction: str
    source: str
    model_name: str

    def to_dict(self) -> dict:
        return asdict(self)


class LineCounter:
    """Count a tracker ID once when it crosses the finite service segment."""

    def __init__(
        self,
        *,
        axis: str = 'x',
        position: float = .5,
        direction: str = 'positive',
        line_start: tuple[float, float] | None = None,
        line_end: tuple[float, float] | None = None,
        service_side: str | None = None,
        margin: float = .01,
        max_missing_frames: int = 30,
    ):
        if direction not in {'positive', 'negative'}:
            raise ValueError("direction doit être 'positive' ou 'negative'")
        if service_side is not None and service_side not in {'positive', 'negative'}:
            raise ValueError("service_side doit être 'positive' ou 'negative'")
        if not 0 <= margin < .25:
            raise ValueError('margin invalide')
        if max_missing_frames < 0:
            raise ValueError('max_missing_frames doit être positif ou nul')
        if (line_start is None) != (line_end is None):
            raise ValueError('line_start et line_end doivent être fournis ensemble')

        if line_start is None:
            if axis not in {'x', 'y'}:
                raise ValueError("axis doit être 'x' (verticale) ou 'y' (horizontale)")
            if not 0 < position < 1:
                raise ValueError('position invalide')
            # Preserve the original --axis/--direction interpretation.
            if axis == 'x':
                line_start, line_end = (position, 1.0), (position, 0.0)
            else:
                line_start, line_end = (0.0, position), (1.0, position)
        assert line_start is not None and line_end is not None
        if any(not 0 <= value <= 1 for value in (*line_start, *line_end)):
            raise ValueError('les coordonnées de ligne doivent être normalisées entre 0 et 1')
        if line_start == line_end:
            raise ValueError('line_start et line_end doivent être distincts')

        self.line_start = line_start
        self.line_end = line_end
        self.service_side = service_side or direction
        self.margin = margin
        self.max_missing_frames = max_missing_frames
        self._states: dict[int, dict] = {}
        self._retired_ids: set[int] = set()
        self.uncertain_observations = 0
        self.retired_id_observations = 0
        self.count = 0

    def _signed_distance(self, point: tuple[float, float]) -> float:
        x1, y1 = self.line_start
        x2, y2 = self.line_end
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** .5
        return (dx * (point[1] - y1) - dy * (point[0] - x1)) / length

    def _side(self, point: tuple[float, float]) -> int:
        distance = self._signed_distance(point)
        if distance < -self.margin:
            return -1
        if distance > self.margin:
            return 1
        return 0

    def _crosses_segment(
        self, start: tuple[float, float], end: tuple[float, float]
    ) -> bool:
        px, py = start
        rx, ry = end[0] - px, end[1] - py
        qx, qy = self.line_start
        sx = self.line_end[0] - qx
        sy = self.line_end[1] - qy
        denominator = rx * sy - ry * sx
        if abs(denominator) < 1e-12:
            return False
        qpx, qpy = qx - px, qy - py
        t = (qpx * sy - qpy * sx) / denominator
        u = (qpx * ry - qpy * rx) / denominator
        return 0 <= t <= 1 and 0 <= u <= 1

    def update(
        self,
        observations: Iterable[Observation],
        *,
        frame_index: int,
        timestamp_s: float,
        model_name: str = 'yolo',
    ) -> list[ServiceEvent]:
        for track_id, state in list(self._states.items()):
            if frame_index - state['last_frame'] > self.max_missing_frames:
                del self._states[track_id]
                self._retired_ids.add(track_id)

        events = []
        for obs in observations:
            point = (obs.x, obs.y)
            if not all(0 <= coordinate <= 1 for coordinate in point):
                continue
            if obs.track_id is None:
                self.uncertain_observations += 1
                continue
            if obs.track_id in self._retired_ids:
                self.retired_id_observations += 1
                continue

            side = self._side(point)
            previous = self._states.get(obs.track_id)
            if previous is None:
                self._states[obs.track_id] = {
                    'last_side': side,
                    'last_frame': frame_index,
                    'counted': False,
                    'point': point,
                    'last_stable_point': point if side else None,
                    'history': deque([point], maxlen=64),
                }
                continue

            gap = frame_index - previous['last_frame']
            if gap > self.max_missing_frames:
                # The ID returned after expiry; do not infer a path across the gap.
                self._states.pop(obs.track_id, None)
                self._retired_ids.add(obs.track_id)
                self.retired_id_observations += 1
                continue

            previous_point = previous['point']
            previous['point'] = point
            previous['last_frame'] = frame_index
            previous['history'].append(point)
            if side == 0:
                continue

            previous_side = previous['last_side']
            if previous_side == 0:
                previous['last_side'] = side
                previous['last_stable_point'] = point
                continue

            crossing = previous_side != side
            expected_side = self.service_side
            movement_side = 'positive' if side > previous_side else 'negative'
            stable_point = previous['last_stable_point'] or previous_point
            if (
                crossing
                and movement_side == expected_side
                and not previous['counted']
                and self._crosses_segment(stable_point, point)
            ):
                events.append(ServiceEvent(
                    event_id=str(uuid4()),
                    track_id=obs.track_id,
                    timestamp_s=round(timestamp_s, 3),
                    beverage_type=obs.beverage_type,
                    object_type=obs.object_type,
                    confidence=round(float(obs.confidence), 4),
                    direction=movement_side,
                    source='video',
                    model_name=model_name,
                ))
                previous['counted'] = True
                self.count += 1

            previous['last_side'] = side
            previous['last_stable_point'] = point
        return events
