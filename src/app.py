import streamlit as st
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from config import RUNS_DIR

st.set_page_config(page_title="Autonomous Vehicle Detection", layout="wide")
st.title("Autonomous Vehicle Detection")
st.caption("YOLO-based detection of 11 road-user and vehicle categories.")
weights = Path(st.sidebar.text_input("Model weights", str(RUNS_DIR / "vehicle_detector" / "weights" / "best.pt")))
conf = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
uploaded = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Input image", use_container_width=True)
    if st.button("Detect vehicles"):
        if not weights.exists():
            st.error(f"Model weights not found: {weights}. Train the model first.")
        else:
            model = YOLO(str(weights))
            result = model.predict(image, conf=conf, verbose=False)[0]
            rendered = result.plot()[:, :, ::-1]
            st.image(rendered, caption="Detection result", use_container_width=True)
            if result.boxes is not None and len(result.boxes):
                rows = []
                for box in result.boxes:
                    cls_id = int(box.cls.item())
                    rows.append({"class": model.names[cls_id], "confidence": round(float(box.conf.item()), 4)})
                st.dataframe(rows, use_container_width=True)
            else:
                st.info("No objects detected above the selected confidence threshold.")
else:
    st.info("Upload an image to run inference. The application requires trained weights.")
