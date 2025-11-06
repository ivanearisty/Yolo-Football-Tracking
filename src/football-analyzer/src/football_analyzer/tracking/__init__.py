"""
Deep-SORT Object Tracking Module

This module implements Deep-SORT tracking for football match analysis.
"""

from .detection import Detection
from .kalman_filter import KalmanFilter
from .track import Track, TrackState
from .tracker import Tracker
from .feature_extractor import SimpleFeatureExtractor
from .distance_metric import NearestNeighborDistanceMetric
from .visualization import draw_tracked_boxes

__all__ = [
    'Detection',
    'KalmanFilter',
    'Track',
    'TrackState',
    'Tracker',
    'SimpleFeatureExtractor',
    'NearestNeighborDistanceMetric',
    'draw_tracked_boxes',
]
