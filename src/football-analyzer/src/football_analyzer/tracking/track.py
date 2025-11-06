"""
Track management for object tracking.
"""

import numpy as np
from typing import Optional

from .kalman_filter import KalmanFilter
from .detection import Detection


class TrackState:
    """
    Enumeration type for the single target track state.
    
    Attributes
    ----------
    Tentative : int
        New track that hasn't been confirmed yet.
    Confirmed : int
        Track that has been matched frequently enough.
    Deleted : int
        Track that has been lost and marked for deletion.
    """
    Tentative = 1
    Confirmed = 2
    Deleted = 3


class Track:
    """
    A single target track with state space `(x, y, a, h)` and associated velocities.
    
    Each track is parameterized by its mean and covariance in a Kalman filter.
    
    Parameters
    ----------
    mean : ndarray
        Mean vector of the initial state distribution.
    covariance : ndarray
        Covariance matrix of the initial state distribution.
    track_id : int
        A unique track identifier.
    n_init : int
        Number of consecutive detections before the track is confirmed.
    max_age : int
        Maximum number of consecutive misses before the track is deleted.
    feature : ndarray, optional
        Feature vector of the detection this track originates from.
    class_name : str, optional
        Class name of the tracked object.
    
    Attributes
    ----------
    mean : ndarray
        Mean vector of the state distribution.
    covariance : ndarray
        Covariance matrix of the state distribution.
    track_id : int
        The unique track identifier.
    hits : int
        Total number of measurement updates.
    age : int
        Total number of frames since first occurrence.
    time_since_update : int
        Total number of frames since last measurement update.
    state : TrackState
        The current track state.
    features : list
        A list of appearance features.
    """

    def __init__(self, mean: np.ndarray, covariance: np.ndarray, track_id: int, 
                 n_init: int, max_age: int, feature: Optional[np.ndarray] = None, 
                 class_name: Optional[str] = None):
        self.mean = mean
        self.covariance = covariance
        self.track_id = track_id
        self.hits = 1
        self.age = 1
        self.time_since_update = 0

        self.state = TrackState.Tentative
        self.features = []
        if feature is not None:
            self.features.append(feature)

        self._n_init = n_init
        self._max_age = max_age
        self.class_name = class_name

    def to_tlwh(self) -> np.ndarray:
        """
        Get current position in bounding box format `(top left x, top left y, width, height)`.
        
        Returns
        -------
        ndarray
            The bounding box.
        """
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret

    def to_tlbr(self) -> np.ndarray:
        """
        Get current position in bounding box format `(min x, min y, max x, max y)`.
        
        Returns
        -------
        ndarray
            The bounding box.
        """
        ret = self.to_tlwh()
        ret[2:] = ret[:2] + ret[2:]
        return ret
    
    def get_class(self) -> Optional[str]:
        """
        Get the class name of this track.
        
        Returns
        -------
        str or None
            The class name.
        """
        return self.class_name

    def predict(self, kf: KalmanFilter):
        """
        Propagate the state distribution to the current time step using a Kalman filter.
        
        Parameters
        ----------
        kf : KalmanFilter
            The Kalman filter.
        """
        self.mean, self.covariance = kf.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, kf: KalmanFilter, detection: Detection):
        """
        Perform Kalman filter measurement update step and update the feature cache.
        
        Parameters
        ----------
        kf : KalmanFilter
            The Kalman filter.
        detection : Detection
            The associated detection.
        """
        self.mean, self.covariance = kf.update(
            self.mean, self.covariance, detection.to_xyah())
        self.features.append(detection.feature)

        self.hits += 1
        self.time_since_update = 0
        if self.state == TrackState.Tentative and self.hits >= self._n_init:
            self.state = TrackState.Confirmed

    def mark_missed(self):
        """
        Mark this track as missed (no association at the current time step).
        """
        if self.state == TrackState.Tentative:
            self.state = TrackState.Deleted
        elif self.time_since_update > self._max_age:
            self.state = TrackState.Deleted

    def is_tentative(self) -> bool:
        """
        Returns True if this track is tentative (unconfirmed).
        """
        return self.state == TrackState.Tentative

    def is_confirmed(self) -> bool:
        """
        Returns True if this track is confirmed.
        """
        return self.state == TrackState.Confirmed

    def is_deleted(self) -> bool:
        """
        Returns True if this track is dead and should be deleted.
        """
        return self.state == TrackState.Deleted
