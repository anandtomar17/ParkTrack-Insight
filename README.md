# 🚗 ParkTrack Insight

## Overview
ParkTrack Insight is a **real-time parking lot vehicle detection and counting system** built using Python, OpenCV, and the YOLO (You Only Look Once) object detection model. It helps monitor parking occupancy, making it useful for smart city applications.

## Tech Stack
- **Python**
- **OpenCV**
- **YOLO v8**
- **NumPy**
- **Matplotlib** (for visualizations)

## Features
- Detects and counts vehicles from live CCTV feeds or video files.
- Displays bounding boxes with labels.
- Calculates occupancy rate.

## How It Works
1. **Capture Input**: Reads video from file or camera.
2. **Load YOLO Model**: Pre-trained on the COCO dataset.
3. **Frame Processing**: Each frame is analyzed for vehicles.
4. **Vehicle Counting**: Unique IDs are assigned to detected vehicles to avoid double counting.
5. **Display Results**: Live video output with bounding boxes and total count.

## Code Snippet
```python
from ultralytics import YOLO
import cv2

# Load model
model = YOLO('yolov8n.pt')

# Load video
cap = cv2.VideoCapture('parking_lot.mp4')

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    results = model(frame)
    annotated_frame = results[0].plot()
    cv2.imshow('ParkTrack Insight', annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
