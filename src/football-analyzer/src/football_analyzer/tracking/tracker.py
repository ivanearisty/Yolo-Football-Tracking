"""
Main tracker class for multi-object tracking.
"""

import numpy as np
from typing import List

from .kalman_filter import KalmanFilter
from .track import Track, TrackState
from .detection import Detection
from .distance_metric import NearestNeighborDistanceMetric
from .matching import min_cost_matching, iou_cost


class Tracker:
    """
    Multi-target tracker.
    
    Parameters
    ----------
    metric : NearestNeighborDistanceMetric
        Distance metric for measurement-to-track association.
    max_iou_distance : float, optional
        Maximum IoU distance for associations. Associations with cost larger
        than this value are disregarded.
    max_age : int, optional
        Maximum number of missed misses before a track is deleted.
    n_init : int, optional
        Number of consecutive detections before the track is confirmed.
    
    Attributes
    ----------
    metric : NearestNeighborDistanceMetric
        The distance metric used for measurement to track association.
    max_iou_distance : float
        Maximum IoU distance for associations.
    max_age : int
        Maximum number of missed misses before a track is deleted.
    n_init : int
        Number of frames that a track remains in initialization phase.
    kf : KalmanFilter
        A Kalman filter for track state estimation.
    tracks : List[Track]
        The list of active tracks at the current time step.
    """

    def __init__(self, metric: NearestNeighborDistanceMetric, 
                 max_iou_distance: float = 0.7, max_age: int = 30, n_init: int = 3):
        self.metric = metric
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init

        self.kf = KalmanFilter()
        self.tracks = []
        self._next_id = 1

    def predict(self):
        """
        Propagate track state distributions one time step forward.
        
        This function should be called once every time step, before `update`.
        """
        for track in self.tracks:
            track.predict(self.kf)

    def update(self, detections: List[Detection]):
        """
        Perform measurement update and track management.
        
        Parameters
        ----------
        detections : List[Detection]
            A list of detections at the current time step.
        """
        # Run matching
        matches, unmatched_tracks, unmatched_detections = self._match(detections)

        # Update track set
        for track_idx, detection_idx in matches:
            self.tracks[track_idx].update(self.kf, detections[detection_idx])
        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()
        for detection_idx in unmatched_detections:
            self._initiate_track(detections[detection_idx])
        self.tracks = [t for t in self.tracks if not t.is_deleted()]

        # Update distance metric
        active_targets = [t.track_id for t in self.tracks if t.is_confirmed()]
        features, targets = [], []
        for track in self.tracks:
            if not track.is_confirmed():
                continue
            features += track.features
            targets += [track.track_id for _ in track.features]
            track.features = []
        self.metric.partial_fit(np.asarray(features), np.asarray(targets), active_targets)

    def _match(self, detections: List[Detection]):
        """
        Match detections to existing tracks using IoU.
        
        Parameters
        ----------
        detections : List[Detection]
            A list of detections at the current time step.
        
        Returns
        -------
        (List[(int, int)], List[int], List[int])
            Returns a tuple with the following three entries:
            * A list of matched track and detection indices.
            * A list of unmatched track indices.
            * A list of unmatched detection indices.
        """
        # For simplicity, we use only IoU matching here
        # Full Deep-SORT uses cascading matching with appearance features
        
        confirmed_tracks = [
            i for i, t in enumerate(self.tracks) if t.is_confirmed()]
        unconfirmed_tracks = [
            i for i, t in enumerate(self.tracks) if not t.is_confirmed()]

        # Associate confirmed tracks using IoU
        matches_a, unmatched_tracks_a, unmatched_detections = \
            min_cost_matching(
                iou_cost, self.max_iou_distance, self.tracks,
                detections, confirmed_tracks)

        # Associate remaining tracks with unconfirmed tracks
        iou_track_candidates = unconfirmed_tracks + [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update == 1]
        unmatched_tracks_a = [
            k for k in unmatched_tracks_a if
            self.tracks[k].time_since_update != 1]
        
        matches_b, unmatched_tracks_b, unmatched_detections = \
            min_cost_matching(
                iou_cost, self.max_iou_distance, self.tracks,
                detections, iou_track_candidates, unmatched_detections)

        matches = matches_a + matches_b
        unmatched_tracks = list(set(unmatched_tracks_a + unmatched_tracks_b))
        return matches, unmatched_tracks, unmatched_detections

    def _initiate_track(self, detection: Detection):
        """
        Create new track from unassociated detection.
        
        Parameters
        ----------
        detection : Detection
            The detection to initiate a track from.
        """
        mean, covariance = self.kf.initiate(detection.to_xyah())
        self.tracks.append(Track(
            mean, covariance, self._next_id, self.n_init, self.max_age,
            detection.feature, detection.class_name))
        self._next_id += 1
