import cv2
from detection.person_detector import SafetyDetector
from detection.safety_rules import evaluate_person_wise_ppe
from evidence.evidence_saver import save_evidence  # ✅ CORRECT IMPORT

# Initialize detector
detector = SafetyDetector()

# Open live webcam (0 = default camera)
cap = cv2.VideoCapture(0)

# Optional: set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("❌ ERROR: Webcam not accessible")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read frame from webcam")
        break

    # Detect persons and PPE
    person_results, ppe_results = detector.detect(frame)

    # Evaluate safety (FULL PPE KIT logic)
    safety_info = evaluate_person_wise_ppe(person_results, ppe_results)

    output = frame.copy()
    h, w = output.shape[:2]

    # ================= PERSON BOXES =================
    for person in person_results[0].boxes:
        cls_name = person_results[0].names[int(person.cls[0])].lower()
        if cls_name != "person":
            continue

        x1, y1, x2, y2 = map(int, person.xyxy[0])

        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            output,
            "Person",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    # ================= PPE BOXES =================
    for box in ppe_results[0].boxes:
        cls_id = int(box.cls[0])
        label = ppe_results[0].names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2
        )

    # ================= SAFETY % + EVIDENCE =================
    for p in safety_info:
        x1, y1, x2, y2 = p["box"]
        safety = p["safety"]

        # 🔴 Save evidence ONLY if violation
        save_evidence(output, safety)

        # Color coding
        if safety == 100:
            color = (0, 200, 0)      # Green
        elif safety >= 60:
            color = (0, 165, 255)    # Orange
        else:
            color = (0, 0, 255)      # Red

        label_y = max(25, y1 - 10)
        cv2.rectangle(
            output,
            (x1, label_y - 18),
            (x1 + 120, label_y),
            color,
            -1
        )

        cv2.putText(
            output,
            f"Safety: {safety}%",
            (x1 + 5, label_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

    # Display output
    cv2.imshow("Industrial PPE Safety Monitoring - LIVE", output)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
