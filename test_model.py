
from ultralytics import YOLO

# Load lightweight YOLO model
model = YOLO("yolo11n.pt")

# Display available detection classes
print("YOLO Model Loaded Successfully!")

print("\nAvailable Classes:")
for class_id, class_name in model.names.items():
    print(class_id, class_name)
