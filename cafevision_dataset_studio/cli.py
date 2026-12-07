"""Optional headless CLI for batch dataset preparation (no Streamlit required)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import DEFAULT_WORKSPACE, dataset_statistics, export_dataset, ingest_video, zip_export


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CaféVision Dataset Studio — extraction et export local")
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("ingest", help="Extraire des images d'une vidéo autorisée")
    imp.add_argument("--video", type=Path, required=True)
    imp.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    imp.add_argument("--every-seconds", type=float, default=1.)
    imp.add_argument("--max-frames", type=int, default=120)
    imp.add_argument("--authorized", action="store_true", help="Je dispose des droits de traitement")
    imp.add_argument("--suitable-scene", "--counter-view", dest="suitable_scene",
                     action="store_true", help="La scène contient les récipients ciblés")
    stats = sub.add_parser("stats", help="Résumé du dataset")
    stats.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    exp = sub.add_parser("export", help="Exporter un dataset humainement annoté")
    exp.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    exp.add_argument("--destination", type=Path, required=True)
    exp.add_argument("--seed", type=int, default=42)
    exp.add_argument("--include-unsuitable", action="store_true")
    exp.add_argument("--zip", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "ingest":
        result = ingest_video(args.video, args.workspace, every_seconds=args.every_seconds,
                              max_frames=args.max_frames, source_allowed=args.authorized,
                              suitable_scene=args.suitable_scene)
        print(json.dumps({"video_id": result["video_id"], "frames": len(result["frames"])}, indent=2))
    elif args.command == "stats":
        print(json.dumps(dataset_statistics(args.workspace), indent=2, ensure_ascii=False))
    else:
        result = export_dataset(args.workspace, args.destination, seed=args.seed,
                                include_unsuitable=args.include_unsuitable)
        if args.zip:
            zip_export(args.destination, args.destination.with_suffix(".zip"))
        print(json.dumps({"image_counts": result["image_counts"], "images": result["total_images"]},
                         indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
