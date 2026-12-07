"""Evidence-based diagnostic categories for counting evaluation errors."""
from __future__ import annotations

from typing import Any


ERROR_CATEGORIES = (
    'detection_error',
    'classification_error',
    'tracking_loss',
    'tracking_fragmentation_suspected',
    'counting_error',
    'false_crossing',
    'calibration_problem',
    'occlusion',
    'scene_ambiguity',
)


def diagnose_error(
    *,
    error_type: str,
    event: dict[str, Any] | None = None,
    track_episode: dict[str, Any] | None = None,
    crossing_seen: bool = False,
    detection_seen: bool = False,
    category_changed: bool = False,
    calibration_consistent: bool | None = None,
) -> dict[str, Any]:
    """Classify an error only when supporting evidence is available."""
    evidence: list[str] = []
    hypotheses: list[str] = []

    if error_type == 'false_negative':
        if detection_seen is False:
            hypotheses.append('detection_error')
            evidence.append('aucune détection compatible observée près du passage')
        if detection_seen and not crossing_seen:
            hypotheses.append('counting_error')
            evidence.append('le contenant a été détecté mais aucun franchissement confirmé')
        if track_episode:
            interruptions = int(track_episode.get('interruptions', 0) or 0)
            missing_frames = int(track_episode.get('missing_frames', 0) or 0)
            if interruptions or missing_frames:
                hypotheses.append('tracking_loss')
                evidence.append('interruptions ou frames manquantes dans la trajectoire')
        if category_changed:
            hypotheses.append('classification_error')
            evidence.append('la classe visuelle change le long de la trajectoire')
        if calibration_consistent is False:
            hypotheses.append('calibration_problem')
            evidence.append('la calibration ne correspond pas à la frontière observée')

    elif error_type == 'false_positive':
        hypotheses.append('false_crossing')
        evidence.append('franchissement détecté sans passage comptable correspondant')
        if calibration_consistent is False:
            hypotheses.append('calibration_problem')
            evidence.append('la ligne ou son orientation ne correspond pas au service')

    if track_episode:
        crossing_count = int(track_episode.get('crossings', 0) or 0)
        if crossing_count > 1:
            hypotheses.append('tracking_fragmentation_suspected')
            evidence.append('plusieurs franchissements associés au même épisode')

    if event and bool(event.get('ambiguous', False)):
        hypotheses.append('scene_ambiguity')
        evidence.append('l’événement est marqué ambigu')

    return {
        'error_type': error_type,
        'hypotheses': list(dict.fromkeys(hypotheses)),
        'evidence': evidence,
        'certainties': [],
        'event': event,
    }
