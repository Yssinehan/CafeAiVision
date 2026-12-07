"""Short-lived histories for real ByteTrack IDs and their video annotations."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Iterable

from .detection import Detection


@dataclass(frozen=True)
class TrackedObject:
    track_id: int
    visual_category: str
    confidence: float
    center: tuple[int, int]
    history: tuple[tuple[int, int], ...]
    state: str


class TrackHistory:
    """Keep trails for tracker-issued IDs without inventing identities."""

    def __init__(self, *, max_missing_frames: int = 30, trail_length: int = 40):
        if max_missing_frames < 0 or trail_length < 2:
            raise ValueError('track history limits are invalid')
        self.max_missing_frames = max_missing_frames
        self.trail_length = trail_length
        self._tracks: dict[int, dict] = {}

    def update(
        self, detections: Iterable[Detection], *, frame_index: int
    ) -> tuple[TrackedObject, ...]:
        for track_id, track in list(self._tracks.items()):
            if frame_index - track['last_frame'] > self.max_missing_frames:
                del self._tracks[track_id]

        for detection in detections:
            if detection.track_id is None:
                continue
            center = (
                (detection.x1 + detection.x2) // 2,
                (detection.y1 + detection.y2) // 2,
            )
            track = self._tracks.get(detection.track_id)
            if track is None:
                track = {
                    'visual_category': detection.visual_category,
                    'confidence': detection.confidence,
                    'center': center,
                    'last_frame': frame_index,
                    'history': deque(maxlen=self.trail_length),
                }
                self._tracks[detection.track_id] = track
            track['visual_category'] = detection.visual_category
            track['confidence'] = detection.confidence
            track['center'] = center
            track['last_frame'] = frame_index
            track['history'].append(center)

        return tuple(
            TrackedObject(
                track_id=track_id,
                visual_category=track['visual_category'],
                confidence=track['confidence'],
                center=track['center'],
                history=tuple(track['history']),
                state='tracking' if track['last_frame'] == frame_index else 'lost',
            )
            for track_id, track in sorted(self._tracks.items())
        )


class TrackDiagnostics:
    """Aggregate observed track episodes and flag proximity-based ID changes."""

    def __init__(
        self,
        *,
        fps: float,
        width: int,
        height: int,
        max_missing_frames: int = 30,
        switch_distance_threshold: float = .04,
    ):
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
            raise ValueError('dimensions et FPS des trajectoires invalides')
        if max_missing_frames < 0 or switch_distance_threshold <= 0:
            raise ValueError('seuils des trajectoires invalides')
        self.fps = fps
        self.width = width
        self.height = height
        self.max_missing_frames = max_missing_frames
        self.switch_distance_threshold = switch_distance_threshold
        self._episodes: list[dict] = []
        self._active: dict[int, dict] = {}
        self._switches: list[dict] = []
        self._linked_episodes: set[int] = set()

    def _new_episode(self, detection, frame_index: int) -> dict:
        center = (
            ((detection.x1 + detection.x2) / 2) / self.width,
            ((detection.y1 + detection.y2) / 2) / self.height,
        )
        episode = {
            'track_id': detection.track_id,
            'episode': sum(
                item['track_id'] == detection.track_id for item in self._episodes
            ) + 1,
            'object_type': detection.visual_category,
            'start_frame': frame_index,
            'end_frame': frame_index,
            'tracked_frames': 0,
            'interruptions': 0,
            'missing_frames': 0,
            'confidence_total': 0.0,
            'confidence_count': 0,
            'centers': deque(maxlen=2),
            'crossings': 0,
        }

        candidates = []
        for predecessor in self._episodes:
            predecessor_key = id(predecessor)
            gap = frame_index - predecessor['end_frame']
            if (
                predecessor['track_id'] == detection.track_id
                or predecessor_key in self._linked_episodes
                or gap <= 0
                or gap > self.max_missing_frames
                or predecessor['object_type'] != detection.visual_category
            ):
                continue
            old_x, old_y = predecessor['centers'][-1][1:]
            distance = math.hypot(center[0] - old_x, center[1] - old_y)
            if distance <= self.switch_distance_threshold:
                candidates.append((distance, predecessor))
        if candidates:
            distance, predecessor = min(candidates, key=lambda item: item[0])
            self._linked_episodes.add(id(predecessor))
            self._linked_episodes.add(id(episode))
            self._switches.append({
                'previous_track_id': predecessor['track_id'],
                'new_track_id': detection.track_id,
                'previous_episode': predecessor['episode'],
                'new_episode': episode['episode'],
                'previous_last_frame': predecessor['end_frame'],
                'new_first_frame': frame_index,
                'gap_frames': frame_index - predecessor['end_frame'],
                'center_distance_normalized': round(distance, 6),
                'status': 'suspect_non_confirme',
            })
        self._episodes.append(episode)
        return episode

    def update(self, detections: Iterable[Detection], *, frame_index: int) -> None:
        current: dict[int, Detection] = {}
        for detection in detections:
            if detection.track_id is None:
                continue
            previous = current.get(detection.track_id)
            if previous is None or detection.confidence > previous.confidence:
                current[detection.track_id] = detection

        for track_id, detection in current.items():
            episode = self._active.get(track_id)
            gap = (
                frame_index - episode['end_frame']
                if episode is not None else self.max_missing_frames + 1
            )
            if episode is None or gap > self.max_missing_frames:
                episode = self._new_episode(detection, frame_index)
                self._active[track_id] = episode
            elif gap > 1:
                episode['interruptions'] += 1
                episode['missing_frames'] += gap - 1

            center = (
                ((detection.x1 + detection.x2) / 2) / self.width,
                ((detection.y1 + detection.y2) / 2) / self.height,
            )
            episode['end_frame'] = frame_index
            episode['tracked_frames'] += 1
            episode['confidence_total'] += detection.confidence
            episode['confidence_count'] += 1
            episode['centers'].append((frame_index, *center))

    def record_crossing(self, track_id: int) -> None:
        episode = self._active.get(track_id)
        if episode is not None:
            episode['crossings'] += 1

    def report(self, *, last_frame: int) -> dict:
        tracks = []
        for episode in self._episodes:
            tracks.append({
                'track_id': episode['track_id'],
                'episode': episode['episode'],
                'object_type': episode['object_type'],
                'start_frame': episode['start_frame'],
                'end_frame': episode['end_frame'],
                'duration_s': round(
                    (episode['end_frame'] - episode['start_frame']) / self.fps, 3
                ),
                'tracked_frames': episode['tracked_frames'],
                'interruptions': episode['interruptions'],
                'missing_frames': episode['missing_frames'],
                'mean_confidence': round(
                    episode['confidence_total'] / episode['confidence_count'], 4
                ),
                'crossings': episode['crossings'],
                'state': (
                    'tracking'
                    if episode['end_frame'] == last_frame
                    else 'lost'
                ),
            })
        return {
            'tracks': tracks,
            'track_episodes': len(tracks),
            'suspected_id_switches': self._switches,
            'suspected_id_switch_count': len(self._switches),
            'id_switch_method': (
                'Heuristique non confirmée: classe identique, intervalle <= '
                f'{self.max_missing_frames} frames et distance de centres <= '
                f'{self.switch_distance_threshold:.3f} de la diagonale normalisée.'
            ),
        }
