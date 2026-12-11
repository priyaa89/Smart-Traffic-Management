
import cv2
import numpy as np
import easyocr


class ViolationEngine:
    def __init__(self, traffic_manager):
        self.traffic_manager = traffic_manager
        self.ocr = easyocr.Reader(['en'], gpu=False)

    # Helmet and no-helmet detection
    def detect(self, image, confidence=0.25):
        model = self.traffic_manager.models.get("Violation")

        if model is None:
            raise RuntimeError("Helmet model is not loaded.")

        image_array = np.array(image.convert("RGB"))

        results = model.predict(
            source=image_array,
            conf=confidence,
            verbose=False
        )

        annotated = cv2.cvtColor(
            results[0].plot(),
            cv2.COLOR_BGR2RGB
        )

        detections = []

        for box in results[0].boxes:
            class_id = int(box.cls[0])

            detections.append({
                "class": results[0].names[class_id],
                "confidence": round(float(box.conf[0]), 3)
            })

        return annotated, detections

    # Number plate detection and OCR
    def detect_number_plates(self, image, confidence=0.25):
        model = self.traffic_manager.models.get("Number Plate")

        if model is None:
            raise RuntimeError("Number Plate model is not loaded.")

        image_array = np.array(image.convert("RGB"))

        results = model.predict(
            source=image_array,
            conf=confidence,
            verbose=False
        )

        annotated = cv2.cvtColor(
            results[0].plot(),
            cv2.COLOR_BGR2RGB
        )

        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            height, width = image_array.shape[:2]

            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                continue

            plate_crop = image_array[y1:y2, x1:x2]

            plate_text = self.ocr.readtext(
                plate_crop,
                detail=0,
                paragraph=False
            )

            recognized_text = " ".join(plate_text).strip()

            detections.append({
                "class": "Number Plate",
                "text": recognized_text or "Text not recognized",
                "confidence": round(float(box.conf[0]), 3)
            })

        return annotated, detections
