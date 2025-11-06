#!/usr/bin/env python3
"""
Football Analyzer - Deep-SORT Tracking Main Script

This script processes football match videos to track players and the ball.
"""

import sys
import argparse
from pathlib import Path

from football_analyzer import (
    setup_device, # type: ignore
    load_yolo_model,
    process_video_with_tracking # type: ignore
)


def main():
    """Main function to run football tracking."""
    parser = argparse.ArgumentParser(
        description='Football match tracking using Deep-SORT',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Input video file path'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        required=True,
        help='Output video file path'
    )
    
    # Model arguments
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Path to YOLO model weights file'
    )
    
    # Tracking parameters for persons
    parser.add_argument(
        '--conf-threshold',
        type=float,
        default=0.5,
        help='Detection confidence threshold for persons'
    )
    
    parser.add_argument(
        '--max-age',
        type=int,
        default=30,
        help='Maximum frames to keep person track alive without detections'
    )
    
    parser.add_argument(
        '--n-init',
        type=int,
        default=3,
        help='Number of consecutive detections to confirm person track'
    )
    
    parser.add_argument(
        '--max-iou-distance',
        type=float,
        default=0.7,
        help='Maximum IoU distance for person matching'
    )
    
    # Tracking parameters for ball
    parser.add_argument(
        '--ball-conf-threshold',
        type=float,
        default=0.2,
        help='Detection confidence threshold for ball (lower to catch more)'
    )
    
    parser.add_argument(
        '--ball-max-age',
        type=int,
        default=45,
        help='Maximum frames to keep ball track alive'
    )
    
    parser.add_argument(
        '--ball-n-init',
        type=int,
        default=1,
        help='Number of consecutive detections to confirm ball track (1 = instant)'
    )
    
    parser.add_argument(
        '--ball-max-iou-distance',
        type=float,
        default=0.95,
        help='Maximum IoU distance for ball matching'
    )
    
    args = parser.parse_args()
    
    # Use provided paths directly
    input_path = Path(args.input)
    output_path = Path(args.output)
    model_path = Path(args.model)
    
    # Validate input video exists
    if not input_path.exists():
        print(f"Error: Input video not found at {input_path}")
        return 1
    
    # Validate model exists
    if not model_path.exists():
        print(f"Error: YOLO model not found at {model_path}")
        return 1
    
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Print configuration
    print("\n" + "="*60)
    print("Football Analyzer - Deep-SORT Tracking")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Input video:  {input_path}")
    print(f"  Output video: {output_path}")
    print(f"  YOLO model:   {model_path}")
    print("\nTracking Parameters:")
    print(f"  Person: conf={args.conf_threshold}, max_age={args.max_age}, "
          f"n_init={args.n_init}, max_iou={args.max_iou_distance}")
    print(f"  Ball:   conf={args.ball_conf_threshold}, max_age={args.ball_max_age}, "
          f"n_init={args.ball_n_init}, max_iou={args.ball_max_iou_distance}")
    
    try:
        # Setup device
        print("\n" + "="*60)
        print("Setting up compute device...")
        print("="*60)
        device = setup_device()
        
        # Load YOLO model
        print("\n" + "="*60)
        print("Loading YOLO model...")
        print("="*60)
        model = load_yolo_model(str(model_path), device)
        
        # Process video
        print("\n" + "="*60)
        print("Starting video processing...")
        print("="*60)
        process_video_with_tracking(
            video_path=str(input_path),
            output_path=str(output_path),
            model=model,
            conf_threshold=args.conf_threshold,
            ball_conf_threshold=args.ball_conf_threshold,
            max_age=args.max_age,
            ball_max_age=args.ball_max_age,
            n_init=args.n_init,
            ball_n_init=args.ball_n_init,
            max_iou_distance=args.max_iou_distance,
            ball_max_iou_distance=args.ball_max_iou_distance
        )
        
        print("\n✓ All done! Your tracked video is ready.")
        return 0
        
    except KeyboardInterrupt:
        return 1
    except Exception as e:
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
