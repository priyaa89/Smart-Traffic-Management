
from pathlib import Path
from ultralytics import YOLO
import cv2


class TrafficLightManager:
    def __init__(self):
        project_dir = Path(__file__).resolve().parent

        self.paths = {
            "Traffic": project_dir / "yolo11n.pt",
            "Violation": project_dir / "model2" / "best2.pt",
            "Number Plate": project_dir / "model3" / "best3.pt",
        }

        self.models = {}
        self.errors = {}

        for name, path in self.paths.items():
            try:
                if path.exists() and path.stat().st_size > 0:
                    self.models[name] = YOLO(str(path))
                else:
                    self.errors[name] = f"Model file missing or empty: {path}"
            except Exception as exc:
                self.errors[name] = str(exc)

    def available_models(self):
        return list(self.models.keys())

    def detect(self, image, model_name, confidence=0.25):
        if model_name not in self.models:
            raise RuntimeError(
                self.errors.get(model_name, "Model is not available.")
            )

        results = self.models[model_name].predict(
            source=image,
            conf=confidence,
            classes=[1, 2, 3, 5, 7],
            verbose=False
        )

        annotated = results[0].plot()
        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        detections = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])

            detections.append({
                "class": results[0].names[class_id],
                "confidence": round(float(box.conf[0]), 3)
            })

        return annotated, detections
