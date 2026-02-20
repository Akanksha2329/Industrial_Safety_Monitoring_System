def iou(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    areaA = (ax2 - ax1) * (ay2 - ay1)
    areaB = (bx2 - bx1) * (by2 - by1)

    return inter / (areaA + areaB - inter)


def evaluate_person_wise_ppe(person_results, ppe_results):
    # 🔴 ALL PPE CLASSES
    PPE_CLASSES = {
        # Helmet
        "helmet": "Helmet",
        "hard_hat": "Helmet",

        # Vest
        "vest": "Vest",
        "safety vest": "Vest",
        "safety_vest": "Vest",
        "reflective vest": "Vest",

        # Gloves
        "gloves": "Gloves",
        "glove": "Gloves",

        # Mask
        "mask": "Mask",

        # Boots
        "boots": "Safety Boots",
        "safety_boots": "Safety Boots",
        "shoe": "Safety Boots"
    }

    # 🔴 FULL PPE KIT
    REQUIRED = {
        "Helmet",
        "Vest",
        "Gloves",
        "Mask",
        "Safety Boots"
    }

    # Collect valid persons
    persons = []
    for person in person_results[0].boxes:
        cls_name = person_results[0].names[int(person.cls[0])].lower()
        if cls_name != "person":
            continue

        persons.append({
            "box": tuple(map(int, person.xyxy[0])),
            "detected": set()
        })

    # Assign each PPE to ONLY ONE best-matching person
    for ppe in ppe_results[0].boxes:
        cls_name = ppe_results[0].names[int(ppe.cls[0])].lower()
        if cls_name not in PPE_CLASSES:
            continue

        ppe_box = tuple(map(int, ppe.xyxy[0]))

        best_iou = 0
        best_person = None

        for person in persons:
            overlap = iou(person["box"], ppe_box)
            if overlap > best_iou:
                best_iou = overlap
                best_person = person

        # Only assign if overlap is meaningful
        if best_person and best_iou > 0.05:
            best_person["detected"].add(PPE_CLASSES[cls_name])

    # Build final output (ONLY SAFETY %)
    output = []
    for person in persons:
        detected = person["detected"]
        safety = int((len(detected & REQUIRED) / len(REQUIRED)) * 100)

        output.append({
            "box": person["box"],
            "safety": safety
        })

    return output
