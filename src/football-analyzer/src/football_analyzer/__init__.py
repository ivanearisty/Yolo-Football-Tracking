"""
Football Analyzer Package

Deep-SORT tracking for football match analysis.
"""

from .tracking import (
    Detection,
    KalmanFilter,
    Track,
    TrackState,
    Tracker,
    SimpleFeatureExtractor,
    NearestNeighborDistanceMetric,
    draw_tracked_boxes,
)

from .video_processor import (
    setup_device,
    load_yolo_model,
    process_video_with_tracking,
)

__version__ = "1.0.0"
__all__ = [
    # Tracking components
    'Detection',
    'KalmanFilter',
    'Track',
    'TrackState',
    'Tracker',
    'SimpleFeatureExtractor',
    'NearestNeighborDistanceMetric',
    'draw_tracked_boxes',
    # Video processing
    'setup_device',
    'load_yolo_model',
    'process_video_with_tracking',
]
