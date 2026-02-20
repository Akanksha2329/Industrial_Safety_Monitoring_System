from ultralytics import YOLO


class SafetyDetector:
    def __init__(self):
        # Person detection model
        self.person_model = YOLO("models/person_model.pt")

        # PPE detection model
        self.ppe_model = YOLO("models/helmet_model.pt")

    def detect(self, frame):
        person_results = self.person_model(
            frame, conf=0.4, verbose=False
        )

        # Higher confidence to avoid false gloves
        ppe_results = self.ppe_model(
            frame, conf=0.55, verbose=False
        )

        return person_results, ppe_results
