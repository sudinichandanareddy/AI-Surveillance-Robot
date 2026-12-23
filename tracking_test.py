import cv2
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam using Windows DirectShow
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    exit()

print("AI Surveillance Robot started.")
print("YOLOv8 + ByteTrack tracking active.")
print("Press Q to stop.")

while True:

    # Capture frame
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read frame.")
        break

    # YOLO object tracking
    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.5,
        verbose=False
    )

    # Draw bounding boxes and tracking IDs
    annotated_frame = results[0].plot()

    # Display detection
    cv2.imshow(
        "AI Surveillance Robot - Object Tracking",
        annotated_frame
    )

    # Press Q to stop
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("Surveillance stopped.")