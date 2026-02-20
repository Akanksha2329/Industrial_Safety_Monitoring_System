import cv2
from detection.person_detector import SafetyDetector
from detection.safety_rules import evaluate_person_wise_ppe

# 🔴 Change image path here
IMAGE_PATH = "test_images/img1.jpg"

detector = SafetyDetector()

image = cv2.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

person_results, ppe_results = detector.detect(image)
safety_info = evaluate_person_wise_ppe(person_results, ppe_results)

output = image.copy()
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

# ================= SAFETY % ONLY =================
for p in safety_info:
    x1, y1, x2, y2 = p["box"]
    safety = p["safety"]

    if safety == 100:
        color = (0, 200, 0)
    elif safety >= 60:
        color = (0, 165, 255)
    else:
        color = (0, 0, 255)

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

cv2.imshow("PPE Safety Test - Image", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
