"""
Feature extraction for object appearance.
"""

import numpy as np
import cv2
from typing import Tuple, Optional


def extract_image_patch(image: np.ndarray, bbox: np.ndarray, 
                       patch_shape: Tuple[int, int]) -> Optional[np.ndarray]:
    """
    Extract image patch from bounding box.
    
    Parameters
    ----------
    image : ndarray
        The full image.
    bbox : array_like
        The bounding box in format (x, y, width, height).
    patch_shape : tuple
        Target patch size (height, width).
    
    Returns
    -------
    ndarray or None
        An image patch showing the object, resized to `patch_shape`, or None
        if the bounding box is invalid.
    """
    bbox = np.array(bbox)
    if patch_shape is not None:
        # Correct aspect ratio to patch shape
        target_aspect = float(patch_shape[1]) / patch_shape[0]
        new_width = target_aspect * bbox[3]
        bbox[0] -= (new_width - bbox[2]) / 2
        bbox[2] = new_width

    # Convert to top left, bottom right
    bbox[2:] += bbox[:2]
    bbox = bbox.astype(np.int32)

    # Clip at image boundaries
    bbox[:2] = np.maximum(0, bbox[:2])
    bbox[2:] = np.minimum(np.asarray(image.shape[:2][::-1]) - 1, bbox[2:])
    if np.any(bbox[:2] >= bbox[2:]):
        return None
    
    sx, sy, ex, ey = bbox
    image_patch = image[sy:ey, sx:ex]
    image_patch = cv2.resize(image_patch, tuple(patch_shape[::-1]))
    return image_patch


class SimpleFeatureExtractor:
    """
    Simple feature extractor using color histograms.
    
    This is a basic implementation that extracts RGB color histograms as features.
    For better performance, consider replacing this with a deep learning-based
    feature extractor (e.g., ResNet).
    
    Parameters
    ----------
    image_shape : tuple, optional
        Target image patch size (height, width).
    """
    
    def __init__(self, image_shape: Tuple[int, int] = (128, 64)):
        self.image_shape = image_shape
    
    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """
        Extract features for each bounding box.
        
        Parameters
        ----------
        image : ndarray
            The image.
        boxes : ndarray
            An array of bounding boxes in format (x, y, width, height).
        
        Returns
        -------
        ndarray
            A matrix of shape (len(boxes), 128) containing the feature vectors.
        """
        features = []
        for box in boxes:
            patch = extract_image_patch(image, box, self.image_shape)
            if patch is None:
                # Use random feature if patch extraction fails
                feature = np.random.randn(128).astype(np.float32)
            else:
                # Simple color histogram as feature
                hist_b = cv2.calcHist([patch], [0], None, [32], [0, 256])
                hist_g = cv2.calcHist([patch], [1], None, [32], [0, 256])
                hist_r = cv2.calcHist([patch], [2], None, [32], [0, 256])
                feature = np.concatenate([hist_b, hist_g, hist_r]).flatten()
                feature = feature / (np.linalg.norm(feature) + 1e-6)
                # Pad to 128 dimensions
                if len(feature) < 128:
                    feature = np.pad(feature, (0, 128 - len(feature)))
                else:
                    feature = feature[:128]
            features.append(feature)
        return np.array(features)
