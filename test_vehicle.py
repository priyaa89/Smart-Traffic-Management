
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model.predict(
    source=".venv/Lib/site-packages/ultralytics/assets/bus.jpg",
    conf=0.35,
    classes=[1, 2, 3, 5, 7],
    save=True
)

print("Vehicle detection completed successfully!")
