from pathlib import Path

import streamlit as st
from PIL import Image
from ultralytics import YOLO


st.set_page_config(page_title="Ship Detection", page_icon="🚢", layout="wide")
st.title("🚢 YOLO26 Ship Detection System")
st.write("Upload a satellite or aerial image to detect ships.")

model_path = Path(__file__).parent / "best.pt"


@st.cache_resource
def load_model():
    return YOLO(str(model_path))


if not model_path.exists():
    st.warning("Add your trained best.pt file beside app.py to enable detection.")
    st.stop()

upload = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "jfif", "png"]
)
confidence = st.slider("Confidence threshold", 0.01, 1.0, 0.40, 0.01)

if upload is not None:
    image = Image.open(upload).convert("RGB")
    original, result_column = st.columns(2)
    original.image(image, caption="Original image", use_container_width=True)

result = load_model().predict(
    source=image,
    conf=confidence,
    iou=0.15,
    nms=True,
    max_det=100,
    agnostic_nms=True,
    verbose=False
)[0]
st.write("Total predictions:", len(result.boxes))

for i, box in enumerate(result.boxes):
    coordinates = box.xyxy[0].cpu().tolist()
    score = float(box.conf[0])

    st.write(
        f"Box {i+1}: Confidence: {score:.3f}, "
        f"Coordinates: {coordinates}"
    )
        annotated = Image.fromarray(result.plot()[:, :, ::-1])
        result_column.image(annotated, caption="Detection result", use_container_width=True)
        result_column.metric("Objects detected", len(result.boxes))

        from io import BytesIO

        buffer = BytesIO()
        annotated.save(buffer, format="PNG")
        result_column.download_button("Download result", buffer.getvalue(), "ship-detection.png", "image/png")
