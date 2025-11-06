#!/usr/bin/env python3
"""
Quick example script to run football tracking with default settings.

This is a simplified version of main.py for quick testing.
"""

import os
import sys
from pathlib import Path

# Add the package to the path
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir / 'src' / 'football-analyzer'))

from video_processor import (
    setup_device,
    load_yolo_model,
    process_video_with_tracking
)


def main():
    """Run tracking on default video with default parameters."""
    
    # Define paths
    project_root = Path(__file__).parent
    video_path = project_root / "media" / "footballmatch.mp4"
    output_path = project_root / "output" / "footballmatch_tracked.mp4"
    model_path = project_root / "src" / "football-analyzer" / "yolo11x.pt"
    
    # Check if video exists
    if not video_path.exists():
        print(f"❌ Error: Video not found at {video_path}")
        print(f"   Please place your video file at: {video_path}")
        return 1
    
    # Check if model exists
    if not model_path.exists():
        print(f"❌ Error: YOLO model not found at {model_path}")
        return 1
    
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*60)
    print("Football Analyzer - Quick Example")
    print("="*60)
    print(f"\nInput:  {video_path}")
    print(f"Output: {output_path}")
    print(f"Model:  {model_path}")
    
    try:
        # Setup device
        device = setup_device()
        
        # Load model
        model = load_yolo_model(str(model_path), device)
        
        # Process video with default parameters
        process_video_with_tracking(
            video_path=str(video_path),
            output_path=str(output_path),
            model=model
        )
        
        print("\n✓ Done! Check your output at:", output_path)
        return 0
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
