"""
Detection class for object tracking.
"""

import numpy as np


class Detection:
    """
    This class represents a bounding box detection in a single image.
    
    Parameters
    ----------
    tlwh : array_like
        Bounding box in format `(top left x, top left y, width, height)`.
    confidence : float
        Detector confidence score.
    class_name : str
        Object class name (e.g., 'person', 'sports ball').
    feature : array_like
        A feature vector that describes the appearance of the object.
    """
    
    def __init__(self, tlwh: np.ndarray, confidence: float, class_name: str, feature: np.ndarray):
        self.tlwh = np.asarray(tlwh, dtype=np.float32)
        self.confidence = float(confidence)
        self.class_name = class_name
        self.feature = np.asarray(feature, dtype=np.float32)

    def get_class(self) -> str:
        """Get the class name of this detection."""
        return self.class_name

    def to_tlbr(self) -> np.ndarray:
        """
        Convert bounding box to format `(min x, min y, max x, max y)`.
        
        Returns
        -------
        ndarray
            Bounding box in `(min x, min y, max x, max y)` format.
        """
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    def to_xyah(self) -> np.ndarray:
        """
        Convert bounding box to format `(center x, center y, aspect ratio, height)`.
        
        Aspect ratio is `width / height`.
        
        Returns
        -------
        ndarray
            Bounding box in `(center x, center y, aspect ratio, height)` format.
        """
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret
