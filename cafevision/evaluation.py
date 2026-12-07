"""Ground-truth loading and one-to-one evaluation of service-count events."""
from __future__ import annotations

import csv
import math
from pathlib import Path, PurePosixPath
from typing import IO, Any


GROUND_TRUTH_FIELDS = ('video', 'timestamp', 'object_type', 'direction', 'counted')
GROUND_TRUTH_OPTIONAL_FIELDS = (
    'annotation_id',
    'frame_number',
    'ambiguous',
    'status',
    'annotated_start_s',
    'annotated_end_s',
)


def _is_counted(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {'true', '1', 'yes', 'oui'}


def _parse_counted(value: str, *, row_number: int) -> bool:
    normalized = value.strip().casefold()
    if normalized in {'true', '1', 'yes', 'oui'}:
        return True
    if normalized in {'false', '0', 'no', 'non'}:
        return False
    raise ValueError(f'Valeur counted invalide à la ligne {row_number}: {value!r}')


def _video_basename(value: str) -> str:
    normalized = value.strip().replace('\\', '/')
    return PurePosixPath(normalized).name.casefold()


def load_ground_truth_csv(source: str | Path | IO[str]) -> list[dict[str, Any]]:
    """Read and validate manual annotations in the documented CSV format."""
    if hasattr(source, 'read'):
        reader = csv.DictReader(source)
        return _validated_rows(reader)
    with Path(source).open(encoding='utf-8-sig', newline='') as file:
        return _validated_rows(csv.DictReader(file))


def _validated_rows(reader: csv.DictReader) -> list[dict[str, Any]]:
    headers = set(reader.fieldnames or ())
    missing = set(GROUND_TRUTH_FIELDS) - headers
    if missing:
        raise ValueError(
            'Colonnes ground truth manquantes: ' + ', '.join(sorted(missing))
        )

    rows = []
    seen_annotations: set[tuple[str, float, str, str, bool]] = set()
    for row_number, row in enumerate(reader, start=2):
        try:
            video = (row.get('video') or '').strip()
            timestamp = float(row['timestamp'])
            object_type = (row.get('object_type') or '').strip().casefold()
            direction = (row.get('direction') or '').strip().casefold()
            counted = _parse_counted(row['counted'], row_number=row_number)
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ValueError) and str(exc).startswith('Valeur counted'):
                raise
            raise ValueError(f'Ground truth invalide à la ligne {row_number}') from exc
        if not video:
            raise ValueError(f'Nom de vidéo vide à la ligne {row_number}')
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f'Timestamp invalide à la ligne {row_number}')
        if direction not in {'', 'positive', 'negative'}:
            raise ValueError(
                f'Direction invalide à la ligne {row_number}: {direction!r}'
            )

        frame_number = (row.get('frame_number') or '').strip()
        frame_number_value = None
        if frame_number:
            try:
                frame_number_value = int(frame_number)
            except ValueError as exc:
                raise ValueError(
                    f'Numéro d’image invalide à la ligne {row_number}: {frame_number!r}'
                ) from exc
            if frame_number_value < 0:
                raise ValueError(
                    f'Numéro d’image invalide à la ligne {row_number}: {frame_number_value}'
                )

        ambiguous = (row.get('ambiguous') or '').strip().casefold()
        if ambiguous:
            if ambiguous not in {'true', 'false', '1', '0', 'yes', 'no', 'oui', 'non'}:
                raise ValueError(
                    f'Valeur ambiguous invalide à la ligne {row_number}: {ambiguous!r}'
                )
            ambiguous_value = ambiguous in {'true', '1', 'yes', 'oui'}
        else:
            ambiguous_value = False

        status = (row.get('status') or 'validated').strip().casefold()
        if status not in {'draft', 'validated'}:
            raise ValueError(
                f'Statut d’annotation invalide à la ligne {row_number}: {status!r}'
            )

        interval_start = _optional_timestamp(row.get('annotated_start_s'), row_number)
        interval_end = _optional_timestamp(row.get('annotated_end_s'), row_number)
        if (
            interval_start is not None
            and interval_end is not None
            and interval_end < interval_start
        ):
            raise ValueError(
                f'Intervalle annoté invalide à la ligne {row_number}: '
                f'{interval_start} > {interval_end}'
            )

        duplicate_key = (
            _video_basename(video),
            timestamp,
            object_type,
            direction,
            counted,
        )
        if duplicate_key in seen_annotations:
            raise ValueError(
                f'Doublon potentiel d’annotation à la ligne {row_number}: '
                f'{video}, timestamp {timestamp}'
            )
        seen_annotations.add(duplicate_key)

        rows.append({
            'video': video,
            'timestamp': timestamp,
            'object_type': object_type,
            'direction': direction,
            'counted': counted,
            'row_number': row_number,
            'annotation_id': (row.get('annotation_id') or '').strip(),
            'frame_number': frame_number_value,
            'ambiguous': ambiguous_value,
            'status': status,
            'annotated_start_s': interval_start,
            'annotated_end_s': interval_end,
        })
    return rows


def _optional_timestamp(value: Any, row_number: int) -> float | None:
    if value is None or str(value).strip() == '':
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'Timestamp d’intervalle invalide à la ligne {row_number}: {value!r}'
        ) from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(
            f'Timestamp d’intervalle invalide à la ligne {row_number}: {value!r}'
        )
    return parsed


def ground_truth_for_video(
    rows: list[dict[str, Any]], video_name: str
) -> list[dict[str, Any]]:
    """Select annotations by filename, allowing either slash convention."""
    basename = _video_basename(video_name)
    return [row for row in rows if _video_basename(row['video']) == basename]


def _event_value(event: dict[str, Any], key: str) -> str:
    return str(event.get(key, '') or '').strip().casefold()


def _compatible(
    detected: dict[str, Any], reference: dict[str, Any]
) -> bool:
    for field in ('object_type', 'direction'):
        expected = _event_value(reference, field)
        actual = _event_value(detected, field)
        if expected and actual and expected != actual:
            return False
    return True


def _minimum_cost_matches(
    detected: list[tuple[int, dict[str, Any]]],
    references: list[tuple[int, dict[str, Any]]],
    tolerance_s: float,
) -> tuple[tuple[int, int], ...]:
    """Find a maximum-cardinality matching with minimum total time error."""
    event_count, reference_count = len(detected), len(references)
    source = 0
    event_offset = 1
    reference_offset = event_offset + event_count
    sink = reference_offset + reference_count
    graph: list[list[list[float | int]]] = [[] for _ in range(sink + 1)]

    def add_edge(start: int, end: int, cost: float):
        forward = [end, len(graph[end]), 1, cost]
        reverse = [start, len(graph[start]), 0, -cost]
        graph[start].append(forward)
        graph[end].append(reverse)
        return forward

    for event_index in range(event_count):
        add_edge(source, event_offset + event_index, 0)
    for reference_index in range(reference_count):
        add_edge(reference_offset + reference_index, sink, 0)

    pair_edges = {}
    for event_index, (_, event) in enumerate(detected):
        event_time = float(event.get('timestamp_s', event.get('timestamp')))
        for reference_index, (_, reference) in enumerate(references):
            reference_time = float(
                reference.get('timestamp', reference.get('timestamp_s'))
            )
            error = abs(event_time - reference_time)
            if error <= tolerance_s and _compatible(event, reference):
                pair_edges[event_index, reference_index] = add_edge(
                    event_offset + event_index,
                    reference_offset + reference_index,
                    error,
                )

    node_count = len(graph)
    while True:
        distances = [math.inf] * node_count
        previous: list[tuple[int, int] | None] = [None] * node_count
        distances[source] = 0
        for _ in range(node_count - 1):
            changed = False
            for node, edges in enumerate(graph):
                if math.isinf(distances[node]):
                    continue
                for edge_index, edge in enumerate(edges):
                    target, _, capacity, cost = edge
                    candidate = distances[node] + cost
                    if capacity and candidate < distances[target] - 1e-12:
                        distances[target] = candidate
                        previous[target] = (node, edge_index)
                        changed = True
            if not changed:
                break
        if previous[sink] is None:
            break
        node = sink
        while node != source:
            parent, edge_index = previous[node]
            edge = graph[parent][edge_index]
            edge[2] = 0
            graph[node][edge[1]][2] = 1
            node = parent

    return tuple(
        (detected[event_index][0], references[reference_index][0])
        for (event_index, reference_index), edge in pair_edges.items()
        if edge[2] == 0
    )


def evaluate_events(
    detected_events: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]] | None,
    *,
    tolerance_s: float = 1.0,
    annotated_intervals: list[tuple[float, float]] | None = None,
    video_duration_s: float | None = None,
) -> dict[str, Any]:
    """Match events one-to-one, maximizing matches then minimizing time error."""
    if not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError('La tolérance temporelle doit être positive ou nulle')

    if ground_truth is None:
        return {
            'status': 'indisponible',
            'message': 'Aucune annotation ground truth fournie; les métriques ne sont pas calculées.',
            'tolerance_s': tolerance_s,
            'ground_truth_events': None,
            'ground_truth_non_counted_events': None,
            'detected_events': len(detected_events),
            'metrics': {
                'true_positives': None,
                'false_positives': None,
                'false_negatives': None,
                'precision': None,
                'recall': None,
                'f1_score': None,
                'absolute_count_error': None,
                'signed_count_error': None,
                'duplicates': None,
                'mean_absolute_time_error_s': None,
                'max_absolute_time_error_s': None,
                'unmatched_event_count': None,
                'unmatched_event_rate': None,
            },
            'matches': [],
            'false_positives': [],
            'false_negatives': [],
        }

    intervals = annotated_intervals
    if intervals is None:
        inferred_intervals = []
        for row in ground_truth:
            start = row.get('annotated_start_s')
            end = row.get('annotated_end_s')
            if start is not None and end is not None:
                inferred_intervals.append((float(start), float(end)))
        if inferred_intervals:
            intervals = inferred_intervals

    if intervals is not None:
        normalized_intervals = []
        for interval in intervals:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise ValueError('Chaque intervalle annoté doit contenir début et fin')
            start, end = float(interval[0]), float(interval[1])
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or end < start
            ):
                raise ValueError('Intervalle annoté invalide')
            normalized_intervals.append((start, end))
        intervals = normalized_intervals

    if not all(isinstance(event, dict) for event in detected_events + ground_truth):
        raise ValueError('Chaque événement doit être un objet dictionnaire')
    for event in detected_events:
        timestamp = float(event.get('timestamp_s', event.get('timestamp', 'nan')))
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('Timestamp détecté invalide')
    for event in ground_truth:
        timestamp = float(event.get('timestamp', event.get('timestamp_s', 'nan')))
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError('Timestamp ground truth invalide')

    def in_annotated_interval(timestamp: float) -> bool:
        if intervals is None:
            return True
        return any(start <= timestamp <= end for start, end in intervals)

    evaluated_detected_events = [
        event
        for event in detected_events
        if in_annotated_interval(
            float(event.get('timestamp_s', event.get('timestamp', 'nan')))
        )
    ]
    evaluated_ground_truth = [
        event
        for event in ground_truth
        if str(event.get('status', 'validated')).casefold() == 'validated'
        and not bool(event.get('ambiguous', False))
        and in_annotated_interval(
            float(event.get('timestamp', event.get('timestamp_s', 'nan')))
        )
    ]
    ambiguous_events = [
        event
        for event in ground_truth
        if bool(event.get('ambiguous', False))
    ]
    draft_events = [
        event
        for event in ground_truth
        if str(event.get('status', 'validated')).casefold() == 'draft'
    ]

    detected = sorted(
        enumerate(evaluated_detected_events),
        key=lambda item: (float(item[1].get('timestamp_s', item[1].get('timestamp'))), item[0]),
    )
    counted_reference = sorted(
        (
            (index, event) for index, event in enumerate(evaluated_ground_truth)
            if _is_counted(event.get('counted', False))
        ),
        key=lambda item: (
            float(item[1].get('timestamp', item[1].get('timestamp_s'))),
            item[0],
        ),
    )

    matched_indices = _minimum_cost_matches(
        detected, counted_reference, tolerance_s
    )
    used_detected = {detected_index for detected_index, _ in matched_indices}
    used_reference = {reference_index for _, reference_index in matched_indices}
    matches = []
    for detected_index, reference_index in matched_indices:
        actual = detected[detected_index][1]
        reference = evaluated_ground_truth[reference_index]
        delta = abs(
            float(actual.get('timestamp_s', actual.get('timestamp')))
            - float(reference.get('timestamp', reference.get('timestamp_s')))
        )
        matches.append({
            'detected_event': actual,
            'reference_event': reference,
            'absolute_time_error_s': round(delta, 6),
        })

    false_positives = [
        {'detected_index': index, 'event': event}
        for index, event in enumerate(evaluated_detected_events)
        if index not in used_detected
    ]
    false_negatives = [
        {'reference_index': index, 'event': event}
        for index, event in enumerate(evaluated_ground_truth)
        if _is_counted(event.get('counted', False)) and index not in used_reference
    ]
    duplicate_count = 0
    for item in false_positives:
        event = item['event']
        timestamp = float(event.get('timestamp_s', event.get('timestamp')))
        if any(
            abs(timestamp - float(match['reference_event'].get(
                'timestamp', match['reference_event'].get('timestamp_s')
            ))) <= tolerance_s
            and _compatible(event, match['reference_event'])
            for match in matches
        ):
            duplicate_count += 1

    true_positives = len(matches)
    false_positive_count = len(false_positives)
    false_negative_count = len(false_negatives)
    reference_count = len(counted_reference)
    detected_count = len(evaluated_detected_events)
    # For fully annotated periods, no predicted/real events is a perfect
    # zero-error case. The absence of a positive denominator is otherwise
    # reported explicitly instead of pretending the metric is 0%.
    precision = (
        true_positives / detected_count
        if detected_count
        else (1.0 if false_positive_count == 0 else 0.0)
    )
    recall = (
        true_positives / reference_count
        if reference_count
        else (1.0 if false_negative_count == 0 else 0.0)
    )
    f1_denominator = 2 * true_positives + false_positive_count + false_negative_count
    f1_score = (
        2 * true_positives / f1_denominator if f1_denominator else None
    )
    errors = [item['absolute_time_error_s'] for item in matches]
    signed_count_error = detected_count - reference_count
    unmatched_count = false_positive_count + false_negative_count
    unmatched_rate = (
        unmatched_count / (detected_count + reference_count)
        if detected_count + reference_count
        else 0.0
    )

    return {
        'status': 'calcule',
        'message': None,
        'tolerance_s': tolerance_s,
        'ground_truth_events': reference_count,
        'ground_truth_non_counted_events': sum(
            not _is_counted(event.get('counted', False))
            for event in evaluated_ground_truth
        ),
        'detected_events': len(detected_events),
        'evaluated_detected_events': detected_count,
        'evaluated_ground_truth_events': reference_count,
        'ambiguous_events': len(ambiguous_events),
        'draft_events': len(draft_events),
        'annotated_intervals': [
            {'start_s': start, 'end_s': end}
            for start, end in intervals
        ] if intervals is not None else None,
        'video_duration_s': video_duration_s,
        'metrics': {
            'true_positives': true_positives,
            'false_positives': false_positive_count,
            'false_negatives': false_negative_count,
            'precision': round(precision, 6) if precision is not None else None,
            'recall': round(recall, 6) if recall is not None else None,
            'f1_score': round(f1_score, 6) if f1_score is not None else None,
            'absolute_count_error': abs(signed_count_error),
            'signed_count_error': signed_count_error,
            'duplicates': duplicate_count,
            'mean_absolute_time_error_s': (
                round(sum(errors) / len(errors), 6) if errors else None
            ),
            'max_absolute_time_error_s': (
                round(max(errors), 6) if errors else None
            ),
            'unmatched_event_count': unmatched_count,
            'unmatched_event_rate': round(unmatched_rate, 6),
        },
        'matches': matches,
        'false_positives': false_positives,
        'false_negatives': false_negatives,
    }
