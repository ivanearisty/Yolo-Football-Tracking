"""
Video processing utilities for football tracking.
"""

import os
import cv2
import numpy as np
import time
import torch
from pathlib import Path
from ultralytics import YOLO
from typing import Optional

from .tracking import (
    Detection,
    Tracker,
    NearestNeighborDistanceMetric,
    SimpleFeatureExtractor,
    draw_tracked_boxes
)


def setup_device():
    """
    Setup and return the best available compute device.
    
    Returns
    -------
    torch.device
        The device to use (MPS, CUDA, or CPU).
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✓ Using MPS (Apple Silicon GPU)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("✓ Using CUDA (NVIDIA GPU)")
    else:
        device = torch.device("cpu")
        print("✓ Using CPU")
    return device


def load_yolo_model(model_path: str, device: torch.device) -> YOLO:
    """
    Load YOLO model for object detection.
    
    Parameters
    ----------
    model_path : str
        Path to YOLO model weights file.
    device : torch.device
        Device to load the model on.
    
    Returns
    -------
    YOLO
        Loaded YOLO model.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"YOLO model not found at: {model_path}")
    
    print(f"Loading YOLO model from: {model_path}")
    model = YOLO(model_path)
    model.to(device)
    print(f"✓ YOLO model loaded successfully")
    return model


def process_video_with_tracking(
    video_path: str,
    output_path: str,
    model: YOLO,
    conf_threshold: float = 0.5,
    ball_conf_threshold: float = 0.2,
    max_age: int = 30,
    ball_max_age: int = 45,
    n_init: int = 3,
    ball_n_init: int = 1,
    max_iou_distance: float = 0.7,
    ball_max_iou_distance: float = 0.95
):
    """
    Process video with Deep-SORT tracking with class-specific parameters.
    
    Parameters
    ----------
    video_path : str
        Path to input video file.
    output_path : str
        Path to save output video.
    model : YOLO
        Pre-loaded YOLO model for detection.
    conf_threshold : float, optional
        Confidence threshold for person detections. Default: 0.5
    ball_conf_threshold : float, optional
        Confidence threshold for ball detections (lower to catch more). Default: 0.2
    max_age : int, optional
        Maximum frames to keep person track alive without detections. Default: 30
    ball_max_age : int, optional
        Maximum frames to keep ball track alive. Default: 45
    n_init : int, optional
        Number of consecutive detections to confirm person track. Default: 3
    ball_n_init : int, optional
        Number of consecutive detections to confirm ball track (1 = instant). Default: 1
    max_iou_distance : float, optional
        Maximum IoU distance for person matching. Default: 0.7
    ball_max_iou_distance : float, optional
        Maximum IoU distance for ball matching. Default: 0.95
    """
    
    # Initialize feature extractor
    encoder = SimpleFeatureExtractor()
    
    # Initialize separate trackers for ball and person
    ball_metric = NearestNeighborDistanceMetric("cosine", matching_threshold=0.4, budget=50)
    ball_tracker = Tracker(
        ball_metric,
        max_iou_distance=ball_max_iou_distance,
        max_age=ball_max_age,
        n_init=ball_n_init
    )
    
    person_metric = NearestNeighborDistanceMetric("cosine", matching_threshold=0.3, budget=100)
    person_tracker = Tracker(
        person_metric,
        max_iou_distance=max_iou_distance,
        max_age=max_age,
        n_init=n_init
    )
    
    # Open video
    vid = cv2.VideoCapture(video_path)
    if not vid.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    width = int(vid.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(vid.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(vid.get(cv2.CAP_PROP_FPS))
    total_frames = int(vid.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create output video writer
    fourcc = cv2.VideoWriter.fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\n{'='*60}")
    print(f"Processing video: {video_path}")
    print(f"Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    print(f"\nTracking parameters:")
    print(f"  Person: conf={conf_threshold}, max_age={max_age}, n_init={n_init}, max_iou={max_iou_distance}")
    print(f"  Ball:   conf={ball_conf_threshold}, max_age={ball_max_age}, n_init={ball_n_init}, max_iou={ball_max_iou_distance}")
    print(f"{'='*60}\n")
    
    frame_idx = 0
    process_times = []
    
    try:
        while True:
            ret, frame = vid.read()
            if not ret:
                break
            
            frame_idx += 1
            t1 = time.time()
            
            # Run YOLO detection for ball (class 32) and person (class 0)
            ball_results = model(frame, conf=ball_conf_threshold, classes=[32], verbose=False)
            person_results = model(frame, conf=conf_threshold, classes=[0], verbose=False)
            
            # Process ball detections
            ball_boxes_list = []
            ball_scores_list = []
            
            for result in ball_results:
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    
                    for box, score in zip(boxes, scores):
                        x1, y1, x2, y2 = box
                        w = x2 - x1
                        h = y2 - y1
                        ball_boxes_list.append([x1, y1, w, h])
                        ball_scores_list.append(score)
            
            # Process person detections
            person_boxes_list = []
            person_scores_list = []
            
            for result in person_results:
                if result.boxes is not None and len(result.boxes) > 0:
                    boxes = result.boxes.xyxy.cpu().numpy()
                    scores = result.boxes.conf.cpu().numpy()
                    
                    for box, score in zip(boxes, scores):
                        x1, y1, x2, y2 = box
                        w = x2 - x1
                        h = y2 - y1
                        person_boxes_list.append([x1, y1, w, h])
                        person_scores_list.append(score)
            
            # Create Detection objects for ball
            ball_detections = []
            if len(ball_boxes_list) > 0:
                ball_boxes_array = np.array(ball_boxes_list)
                ball_features = encoder(frame, ball_boxes_array)
                ball_detections = [
                    Detection(box, score, 'sports ball', feature)
                    for box, score, feature in 
                    zip(ball_boxes_list, ball_scores_list, ball_features)
                ]
            
            # Create Detection objects for person
            person_detections = []
            if len(person_boxes_list) > 0:
                person_boxes_array = np.array(person_boxes_list)
                person_features = encoder(frame, person_boxes_array)
                person_detections = [
                    Detection(box, score, 'person', feature)
                    for box, score, feature in 
                    zip(person_boxes_list, person_scores_list, person_features)
                ]
            
            # Update trackers
            ball_tracker.predict()
            ball_tracker.update(ball_detections)
            
            person_tracker.predict()
            person_tracker.update(person_detections)
            
            # Combine all tracks for visualization
            all_tracks = ball_tracker.tracks + person_tracker.tracks
            
            # Draw tracking results
            frame = draw_tracked_boxes(frame, all_tracks)
            
            # Calculate processing time
            t2 = time.time()
            process_time = (t2 - t1) * 1000
            process_times.append(process_time)
            
            if len(process_times) > 20:
                process_times = process_times[-20:]
            avg_time = np.mean(process_times)
            avg_fps = 1000 / avg_time if avg_time > 0 else 0
            
            # Count active tracks
            active_balls = len([t for t in ball_tracker.tracks if t.is_confirmed()])
            active_persons = len([t for t in person_tracker.tracks if t.is_confirmed()])
            
            # Add info overlay
            cv2.putText(frame, f"Frame: {frame_idx}/{total_frames} | FPS: {avg_fps:.1f}", 
                       (10, 30), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Tracks - Ball: {active_balls} | Person: {active_persons}", 
                       (10, 60), cv2.FONT_HERSHEY_COMPLEX_SMALL, 1, (0, 255, 0), 2)
            
            # Write frame
            out.write(frame)
            
            # Progress update
            if frame_idx % 30 == 0:
                print(f"Processed {frame_idx}/{total_frames} frames | "
                      f"Ball tracks: {active_balls} | Person tracks: {active_persons} | "
                      f"FPS: {avg_fps:.1f}")
    
    finally:
        vid.release()
        out.release()
    
    print(f"\n{'='*60}")
    print(f"✓ Processing complete!")
    print(f"✓ Output saved to: {output_path}")
    print(f"{'='*60}\n")
