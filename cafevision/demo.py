"""Démonstration entièrement SIMULÉE du comptage + rapprochement."""
from pathlib import Path
from .counting import LineCounter, Observation
from .io_utils import EVENT_FIELDS, POS_FIELDS, MATCH_FIELDS, write_csv, write_json
from .reconcile import reconcile

def run_demo(output: str = 'outputs/demo'):
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    items = [
        (1, 'espresso', 8.0), (2, 'espresso', 12.0),
        (3, 'the', 18.0), (4, 'jus', 22.0),
        (5, 'eau', 26.0), (6, 'espresso', 36.0),
        (7, 'indetermine', 40.0),
    ]
    # On alimente le vrai compteur de lignes avec des trajectoires artificielles.
    counter = LineCounter(axis='x', position=.5, direction='positive', margin=.02)
    events = []
    frame = 0
    for track_id, category, t in items:
        for k, x in enumerate([.2, .4, .49, .51, .6, .8]):
            frame += 1
            obs = Observation(track_id, x, .6, 'cup', category, .95)
            events.extend(counter.update([obs], frame_index=frame,
                                         timestamp_s=t + .05 * k,
                                         model_name='simulation'))
    pos_rows = [
        {'timestamp_s': 10, 'product': 'espresso', 'quantity': 2, 'status': 'paid'},
        {'timestamp_s': 18, 'product': 'the', 'quantity': 1, 'status': 'paid'},
        {'timestamp_s': 22, 'product': 'jus', 'quantity': 1, 'status': 'paid'},
        {'timestamp_s': 26, 'product': 'eau', 'quantity': 1, 'status': 'paid'},
    ]
    event_rows = [e.to_dict() for e in events]
    matches, summary = reconcile(event_rows, pos_rows, window_s=30)
    summary['mode'] = 'SIMULATION UNIQUEMENT — aucune vidéo IA traitée'
    summary['fenetre_rapprochement_secondes'] = 30
    write_csv(folder/'events.csv', event_rows, EVENT_FIELDS)
    write_csv(folder/'pos.csv', pos_rows, POS_FIELDS)
    write_csv(folder/'rapprochement.csv', matches, MATCH_FIELDS)
    write_json(folder/'rapport.json', summary)
    return summary
