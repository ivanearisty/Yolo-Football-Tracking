"""
Matching algorithms for data association.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple

from .track import Track
from .detection import Detection


INFTY_COST = 1e+5


def iou(bbox: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """
    Compute intersection over union between a bounding box and candidates.
    
    Parameters
    ----------
    bbox : ndarray
        A bounding box in format `(top left x, top left y, width, height)`.
    candidates : ndarray
        A matrix of candidate bounding boxes (one per row) in the same format
        as `bbox`.
    
    Returns
    -------
    ndarray
        The intersection over union in [0, 1] between the `bbox` and each
        candidate. A higher score means a larger fraction of the `bbox` is
        occluded by the candidate.
    """
    bbox_tl, bbox_br = bbox[:2], bbox[:2] + bbox[2:]
    candidates_tl = candidates[:, :2]
    candidates_br = candidates[:, :2] + candidates[:, 2:]

    tl = np.c_[np.maximum(bbox_tl[0], candidates_tl[:, 0])[:, np.newaxis],
               np.maximum(bbox_tl[1], candidates_tl[:, 1])[:, np.newaxis]]
    br = np.c_[np.minimum(bbox_br[0], candidates_br[:, 0])[:, np.newaxis],
               np.minimum(bbox_br[1], candidates_br[:, 1])[:, np.newaxis]]
    wh = np.maximum(0., br - tl)

    area_intersection = wh.prod(axis=1)
    area_bbox = bbox[2:].prod()
    area_candidates = candidates[:, 2:].prod(axis=1)
    return area_intersection / (area_bbox + area_candidates - area_intersection)


def iou_cost(tracks: List[Track], detections: List[Detection], 
             track_indices: List[int] = None, 
             detection_indices: List[int] = None) -> np.ndarray:
    """
    Compute IoU distance cost matrix.
    
    Parameters
    ----------
    tracks : List[Track]
        A list of tracks.
    detections : List[Detection]
        A list of detections.
    track_indices : List[int], optional
        List of track indices that maps rows in the cost matrix to tracks.
        Defaults to all tracks.
    detection_indices : List[int], optional
        List of detection indices that maps columns in the cost matrix to
        detections. Defaults to all detections.
    
    Returns
    -------
    ndarray
        Returns a cost matrix of shape len(track_indices), len(detection_indices)
        where entry (i, j) is `1 - iou(tracks[track_indices[i]], detections[detection_indices[j]])`.
    """
    if track_indices is None:
        track_indices = np.arange(len(tracks))
    if detection_indices is None:
        detection_indices = np.arange(len(detections))

    cost_matrix = np.zeros((len(track_indices), len(detection_indices)))
    for row, track_idx in enumerate(track_indices):
        if tracks[track_idx].time_since_update > 1:
            cost_matrix[row, :] = INFTY_COST
            continue

        bbox = tracks[track_idx].to_tlwh()
        candidates = np.asarray([detections[i].tlwh for i in detection_indices])
        cost_matrix[row, :] = 1. - iou(bbox, candidates)
    return cost_matrix


def min_cost_matching(distance_metric, max_distance: float, tracks: List[Track], 
                     detections: List[Detection], track_indices: List[int] = None,
                     detection_indices: List[int] = None) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Solve linear assignment problem using the Hungarian algorithm.
    
    Parameters
    ----------
    distance_metric : Callable
        The distance metric used for association.
    max_distance : float
        Gating threshold. Associations with cost larger than this value are
        disregarded.
    tracks : List[Track]
        A list of predicted tracks at the current time step.
    detections : List[Detection]
        A list of detections at the current time step.
    track_indices : List[int], optional
        List of track indices that should be matched. Defaults to all tracks.
    detection_indices : List[int], optional
        List of detection indices that should be matched. Defaults to all
        detections.
    
    Returns
    -------
    (List[(int, int)], List[int], List[int])
        Returns a tuple with the following three entries:
        * A list of matched track and detection indices.
        * A list of unmatched track indices.
        * A list of unmatched detection indices.
    """
    if track_indices is None:
        track_indices = np.arange(len(tracks))
    if detection_indices is None:
        detection_indices = np.arange(len(detections))

    if len(detection_indices) == 0 or len(track_indices) == 0:
        return [], track_indices, detection_indices

    cost_matrix = distance_metric(
        tracks, detections, track_indices, detection_indices)
    cost_matrix[cost_matrix > max_distance] = max_distance + 1e-5
    
    indices = linear_sum_assignment(cost_matrix)
    indices = np.asarray(indices)
    indices = np.transpose(indices)
    
    matches, unmatched_tracks, unmatched_detections = [], [], []
    for col, detection_idx in enumerate(detection_indices):
        if col not in indices[:, 1]:
            unmatched_detections.append(detection_idx)
    for row, track_idx in enumerate(track_indices):
        if row not in indices[:, 0]:
            unmatched_tracks.append(track_idx)
    for row, col in indices:
        track_idx = track_indices[row]
        detection_idx = detection_indices[col]
        if cost_matrix[row, col] > max_distance:
            unmatched_tracks.append(track_idx)
            unmatched_detections.append(detection_idx)
        else:
            matches.append((track_idx, detection_idx))
    return matches, unmatched_tracks, unmatched_detections
