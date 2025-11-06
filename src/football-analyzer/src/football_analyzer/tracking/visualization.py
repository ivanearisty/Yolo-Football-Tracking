"""
Visualization utilities for tracking results.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple

from .track import Track


def draw_tracked_boxes(image: np.ndarray, tracks: List[Track], 
                      class_colors: Dict[str, Tuple[int, int, int]] = None) -> np.ndarray:
    """
    Draw tracked bounding boxes on image.
    
    Parameters
    ----------
    image : ndarray
        The image to draw on (BGR format).
    tracks : List[Track]
        List of tracks to visualize.
    class_colors : Dict[str, Tuple[int, int, int]], optional
        Color mapping for different classes (BGR format). If None, uses default colors:
        - 'person': blue (255, 0, 0)
        - 'sports ball': green (0, 255, 0)
    
    Returns
    -------
    ndarray
        Image with bounding boxes drawn.
    """
    if class_colors is None:
        class_colors = {
            'person': (255, 0, 0),      # Blue
            'sports ball': (0, 255, 0)  # Green
        }
    
    image_h, image_w = image.shape[:2]
    bbox_thick = int(0.6 * (image_h + image_w) / 1000)
    if bbox_thick < 1:
        bbox_thick = 1
    font_scale = 0.75 * bbox_thick
    
    for track in tracks:
        if not track.is_confirmed() or track.time_since_update > 1:
            continue
        
        bbox = track.to_tlbr()
        class_name = track.get_class()
        track_id = track.track_id
        
        # Get color for this class
        color = class_colors.get(class_name, (255, 255, 255))
        
        # Draw rectangle
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, bbox_thick * 2)
        
        # Draw label
        label = f"{class_name} ID:{track_id}"
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_COMPLEX_SMALL, font_scale, bbox_thick)
        
        # Draw filled rectangle for text background
        cv2.rectangle(image, (x1, y1), 
                     (x1 + text_width, y1 - text_height - baseline), 
                     color, thickness=cv2.FILLED)
        
        # Put text
        cv2.putText(image, label, (x1, y1 - 4), 
                   cv2.FONT_HERSHEY_COMPLEX_SMALL, font_scale, 
                   (255, 255, 0), bbox_thick, lineType=cv2.LINE_AA)
    
    return image
