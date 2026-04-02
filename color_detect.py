import cv2
import numpy as np

# Open video file
video = cv2.VideoCapture("input.mp4")

# Get video properties
fps = int(video.get(cv2.CAP_PROP_FPS))
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Create output video writer
output = cv2.VideoWriter(
    "output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
)

# Define color range to detect (Red in HSV)
lower_red1 = np.array([0, 80, 80])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 80, 80])
upper_red2 = np.array([180, 255, 255])

frame_count = 0

while True:
    ret, frame = video.read()
    if not ret:
        break

    frame_count += 1

    # Convert to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Create mask for red color (two ranges because red wraps around)
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 | mask2

    # Remove noise with morphological operations
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)

    # Find contours
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:
            # Get bounding circle
            (x, y), radius = cv2.minEnclosingCircle(contour)
            center = (int(x), int(y))
            radius = int(radius)

            # Draw circle and center point
            cv2.circle(frame, center, radius, (0, 255, 0), 2)
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

            # Display coordinates
            coord_text = f"X: {int(x)}  Y: {int(y)}"
            cv2.putText(
                frame, coord_text, (int(x) + radius + 10, int(y)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )

    # Show tracking status
    status = "Tracking" if contours else "Searching..."
    color = (0, 255, 0) if contours else (0, 0, 255)
    cv2.putText(
        frame, status, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
    )

    # Write frame to output
    output.write(frame)
    print(f"Frame {frame_count} - Objects: {len(contours)}")

video.release()
output.release()
print(f"\nDone! Processed {frame_count} frames")
print("Output saved to: output.mp4")
