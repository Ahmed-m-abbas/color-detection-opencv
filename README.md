# Color Detection & Tracking using Python & OpenCV

Detect and track a specific color in a video file using HSV color space.

## How it works
1. Converts each frame from BGR to HSV color space
2. Creates a binary mask for the target color range
3. Cleans the mask using morphological operations
4. Finds contours and draws tracking circles with coordinates

## Run
```bash
python3 color_detect.py
```

Place your video as `input.mp4` in the same folder.

## Tech
- Python
- OpenCV
- NumPy
