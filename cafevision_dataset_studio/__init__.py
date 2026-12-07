"""CaféVision Dataset Studio: local manual annotation and leakage-safe dataset exports."""
from .core import (CLASSES, ingest_image, ingest_video, list_videos, read_annotations,
                   set_frame_review, dataset_statistics, export_dataset,
                   group_video_splits, zip_export)

__all__ = ["CLASSES", "ingest_image", "ingest_video", "list_videos", "read_annotations", "set_frame_review",
           "dataset_statistics", "export_dataset", "group_video_splits", "zip_export"]
