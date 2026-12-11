
import streamlit as st
import pandas as pd
from PIL import Image
from traffic_engine import TrafficLightManager
from violation_engine import ViolationEngine

st.set_page_config(
    page_title="Smart Traffic Management",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 Smart Traffic Management System")
st.write("Vehicle detection, traffic analysis and number plate detection.")

@st.cache_resource
def load_manager():
    return TrafficLightManager()

manager = load_manager()
violation_engine = ViolationEngine(manager)

st.sidebar.header("Project Settings")
st.sidebar.write("Model status")

for model_name in ["Traffic", "Violation", "Number Plate"]:
    if model_name in manager.available_models():
        st.sidebar.success(f"{model_name}: Loaded")
    else:
        st.sidebar.warning(f"{model_name}: Not available")

mode = st.sidebar.selectbox(
    "Choose detection type",
    ["Traffic Detection", "Violation Detection", "Number Plate Detection"]
)

confidence = st.sidebar.slider(
    "Confidence threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05
)

uploaded_file = st.file_uploader(
    "Upload a traffic image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded Image")
        st.image(image, use_container_width=True)

    model_selection = {
        "Traffic Detection": "Traffic",
        "Violation Detection": "Violation",
        "Number Plate Detection": "Number Plate"
    }

    selected_model = model_selection[mode]

    if st.button("Run Detection", type="primary"):
        if selected_model not in manager.available_models():
            st.error(
                f"{selected_model} model is not installed. "
                "Add the required .pt file to its model folder."
            )
        else:
            try:
                if mode == "Violation Detection":
                    output, detections = violation_engine.detect(
                        image, confidence
                    )
                elif mode == "Number Plate Detection":
                    output, detections = (
                        violation_engine.detect_number_plates(
                            image, confidence
                        )
                    )
                else:
                    output, detections = manager.detect(
                        image, selected_model, confidence
                    )

                with right:
                    st.subheader("Detection Result")
                    st.image(output, use_container_width=True)

                st.subheader("Detection Details")
                if detections:
                    st.dataframe(
                        pd.DataFrame(detections),
                        use_container_width=True
                    )
                    st.metric("Objects detected", len(detections))
                else:
                    st.info("No objects detected.")

            except Exception as error:
                st.error(f"Detection failed: {error}")
else:
    st.info("Upload an image to begin.")

st.divider()
