"""Interface en ligne de commande : python -m cafevision ..."""
import argparse
import csv
import json
import logging
from pathlib import Path
from .demo import run_demo
from .io_utils import read_csv, write_csv, write_json, MATCH_FIELDS
from .reconcile import reconcile

def main():
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    parser = argparse.ArgumentParser(prog='cafevision',
                                     description='PoC CaféVision : simulation, analyse vidéo, rapprochement POS')
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('demo', help='Simuler 7 services et 5 ventes (sans IA)')
    p.add_argument('--out', default='outputs/demo')
    p = sub.add_parser('live', help='Détecter les contenants en direct avec la webcam')
    p.add_argument('--camera', type=int, default=0, help='Numéro de la caméra')
    p.add_argument('--model', help='Chemin des poids YOLO')
    p.add_argument('--conf', type=float, default=.25, help='Seuil de confiance')
    p = sub.add_parser('analyze', help='Analyser une vidéo réelle avec YOLO/ByteTrack')
    p.add_argument('--video', required=True)
    p.add_argument('--out', default='outputs/reel')
    p.add_argument(
        '--model',
        default=None,
        help=(
            'Chemin des poids YOLO. Défaut : CAFEVISION_MODEL_PATH si défini, '
            'sinon yolo11n.pt.'
        ),
    )
    p.add_argument(
        '--detector',
        choices=['yolo', 'rtmdet_tiny'],
        help='Détecteur à utiliser (priorité sur la valeur du fichier --config)',
    )
    p.add_argument(
        '--rtmdet-weights',
        help='Chemin local du checkpoint officiel RTMDet-Tiny',
    )
    p.add_argument('--axis', choices=['x', 'y'], default='x',
                   help='x = ligne verticale, y = ligne horizontale')
    p.add_argument('--line', type=float, default=.5, help='Position normalisée (0..1)')
    p.add_argument('--direction', choices=['positive', 'negative'], default='positive')
    p.add_argument('--line-start', nargs=2, type=float, metavar=('X', 'Y'))
    p.add_argument('--line-end', nargs=2, type=float, metavar=('X', 'Y'))
    p.add_argument('--service-side', choices=['positive', 'negative'])
    p.add_argument('--hysteresis', type=float, default=.01)
    p.add_argument('--config', help='Fichier JSON de calibration de la ligne')
    p.add_argument('--conf', type=float, default=.25)
    p.add_argument('--max-frames', type=int, default=0)
    p.add_argument('--no-video', action='store_true', help='Ne pas exporter de MP4 annoté')
    p = sub.add_parser('reconcile', help='Comparer events.csv avec pos.csv')
    p.add_argument('--events', required=True)
    p.add_argument('--pos', required=True)
    p.add_argument('--out', default='outputs/comparaison')
    p.add_argument('--window', type=float, default=60,
                   help='Fenêtre de rapprochement en secondes (vidéo et POS synchronisés)')
    p = sub.add_parser('evaluate', help='Comparer les franchissements à la ground truth')
    p.add_argument('--events', required=True, help='CSV events.csv produit par analyze')
    p.add_argument('--ground-truth', required=True, help='CSV manuel video,timestamp,...')
    p.add_argument('--video', required=True, help='Nom du fichier vidéo à évaluer')
    p.add_argument('--tolerance', type=float, default=1.0,
                   help='Tolérance temporelle en secondes (défaut: 1.0)')
    p.add_argument('--out', default='outputs/evaluation')
    p = sub.add_parser('validate-ground-truth',
                       help='Valider un CSV de Ground Truth sans produire de métriques')
    p.add_argument('--ground-truth', required=True)
    p.add_argument('--video', help='Limiter la validation à une vidéo')
    p.add_argument('--duration', type=float, help='Durée de la vidéo en secondes')
    args = parser.parse_args()
    if args.action == 'demo':
        result = run_demo(args.out)
    elif args.action == 'live':
        from .live import run_live
        from .video import default_yolo_model_path
        try:
            run_live(
                args.camera,
                model_path=args.model or default_yolo_model_path(),
                confidence=args.conf,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            parser.error(str(exc))
        return
    elif args.action == 'analyze':
        from .video import analyze_video, default_yolo_model_path, resolve_detector
        line_start = args.line_start
        line_end = args.line_end
        service_side = args.service_side
        hysteresis = args.hysteresis
        project_config = None
        if args.config:
            try:
                with Path(args.config).open(encoding='utf-8') as config_file:
                    project_config = json.load(config_file)
                if not isinstance(project_config, dict):
                    parser.error('--config doit contenir un objet JSON')
            except (OSError, json.JSONDecodeError) as exc:
                parser.error(f'Configuration absente ou invalide: {exc}')
            from .calibration import load_calibration
            calibration = load_calibration(args.config)
            line_start = calibration['line_start']
            line_end = calibration['line_end']
            service_side = calibration['service_side']
            hysteresis = calibration['hysteresis']
        elif (line_start is None) != (line_end is None):
            parser.error('--line-start et --line-end doivent être utilisés ensemble')
        try:
            detector = resolve_detector(args.detector, project_config)
        except ValueError as exc:
            parser.error(str(exc))
        model_path = (
            args.model
            if args.model is not None
            else default_yolo_model_path()
        )
        result = analyze_video(args.video, output=args.out, model_path=model_path,
                               axis=args.axis, line_pos=args.line,
                               direction=args.direction, conf=args.conf,
                               max_frames=args.max_frames,
                               save_video=not args.no_video,
                               line_start=tuple(line_start) if line_start else None,
                               line_end=tuple(line_end) if line_end else None,
                               service_side=service_side, hysteresis=hysteresis,
                               detector=detector,
                               rtmdet_weights=args.rtmdet_weights)
    elif args.action == 'reconcile':
        events = read_csv(args.events)
        pos = read_csv(args.pos)
        rows, result = reconcile(events, pos, window_s=args.window)
        out = Path(args.out)
        write_csv(out/'rapprochement.csv', rows, MATCH_FIELDS)
        write_json(out/'rapport.json', result)
    elif args.action == 'validate-ground-truth':
        from .evaluation import (
            ground_truth_for_video,
            load_ground_truth_csv,
        )
        try:
            rows = load_ground_truth_csv(args.ground_truth)
        except (OSError, ValueError, csv.Error) as exc:
            parser.error(f'Ground Truth invalide ou absent: {exc}')
        if args.video:
            rows = ground_truth_for_video(rows, args.video)
            if args.duration is not None:
                outside = [
                    row for row in rows
                    if float(row['timestamp']) > args.duration
                ]
                if outside:
                    raise ValueError(
                        f"{len(outside)} annotation(s) hors de la durée vidéo "
                        f"{args.duration:.3f}s"
                    )
        result = {
            'status': 'valide',
            'annotations': len(rows),
            'comptables': sum(bool(row['counted']) for row in rows),
            'non_comptables': sum(not bool(row['counted']) for row in rows),
            'ambigues': sum(bool(row['ambiguous']) for row in rows),
            'brouillons': sum(row['status'] == 'draft' for row in rows),
        }
    else:
        from .evaluation import evaluate_events, ground_truth_for_video, load_ground_truth_csv
        events = read_csv(args.events)
        annotations = ground_truth_for_video(
            load_ground_truth_csv(args.ground_truth), args.video
        )
        result = evaluate_events(
            events, annotations or None, tolerance_s=args.tolerance
        )
        result['video'] = args.video
        out = Path(args.out)
        write_json(out/'rapport_evaluation.json', result)
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == '__main__':
    main()
