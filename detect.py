import cv2
import numpy as np
import time
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO('yolov8n.pt')

COCO_VEHICLE_CLASSES = {
    2: 'Car',
    3: 'Motorcycle',
    5: 'Bus',
    7: 'Truck'
}
# Define parking slots: (slot_id: (top_left, bottom_right))
parking_slots = {
    1: [(230, 15), (302, 158)],
    2: [(322, 68), (453, 165)],
    3: [(439, 97), (592, 189)],
}

def is_overlap(boxA, boxB):
    """Check IOU overlap between two rectangles (x1, y1, x2, y2)"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    if interArea == 0:
        return False
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    iou = interArea / float(boxAArea)
    return iou > 0.25

# Start video capture
cap = cv2.VideoCapture("rtmp://")  # or 0 for webcam

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Start FPS timer
    start_time = time.time()

    results = model(frame)[0]

    # Collect car bounding boxes with class names
    car_boxes = []
    for r in results.boxes.data.tolist():
        x1, y1, x2, y2, score, cls_id = r
        cls_id = int(cls_id)
        if cls_id in COCO_VEHICLE_CLASSES:
            car_boxes.append({
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "type": COCO_VEHICLE_CLASSES[cls_id]
            })

    vacant_count = 0

    # Process each parking slot
    for slot_id, (pt1, pt2) in parking_slots.items():
        slot_box = [pt1[0], pt1[1], pt2[0], pt2[1]]
        status = "Vacant"
        color = (0, 255, 0)

        for car in car_boxes:
            if is_overlap(car["box"], slot_box):
                status = car["type"]  # Set to vehicle type instead of "Occupied"
                color = (0, 0, 255)
                break
        else:
            vacant_count += 1  # no car matched

        # Draw slot box and status (vehicle type or vacant)
        cv2.rectangle(frame, pt1, pt2, color, 2)
        cv2.putText(frame, f"{slot_id}: {status}", (pt1[0], pt1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # FPS calculation
    fps = 1 / (time.time() - start_time)

    # Draw FPS and Vacant Count (bottom right, green)
    text = f"FPS: {fps:.2f} | Vacant: {vacant_count}/{len(parking_slots)}"
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    frame_h, frame_w = frame.shape[:2]
    cv2.putText(frame, text, (frame_w - text_w - 10, frame_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display output
    cv2.imshow("Parking Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break