import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.inference import PatchCoreInference


st.set_page_config(
    page_title="Industrial Defect Detection",
    page_icon="D",
    layout="wide"
)


@st.cache_resource
def load_model():
    model_path = PROJECT_ROOT / "models" / "memory_bank.npy"
    return PatchCoreInference(
        str(model_path),
        index_batch_size=25_000,
        max_index_vectors=None
    )


detector = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

st.title("Industrial Defect Detection System")
st.markdown(
    "PatchCore-based manufacturing defect detection. "
    "Upload a component image and inspect it for defects."
)

st.sidebar.header("Model Information")
st.sidebar.write("Algorithm: PatchCore")
st.sidebar.write("Backbone: ResNet18 / ResNet50 compatible")
st.sidebar.write(f"Feature Dimension: {detector.index.d}")
st.sidebar.write(f"Memory Bank Vectors: {detector.index.ntotal}")
st.sidebar.markdown("---")
st.sidebar.write("Dataset: MVTec AD")

uploaded_file = st.file_uploader(
    "Upload Component Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)

    result = detector.predict(image_tensor)
    heatmap = result["heatmap"]
    display_label = result["label"]
    label_variant = {
        "NORMAL": "success",
        "DEFECTIVE": "error",
        "UNKNOWN OBJECT": "warning"
    }.get(display_label, "info")

    original = np.array(image.resize((224, 224)))
    original_bgr = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)

    heatmap_uint8 = np.uint8(heatmap * 255)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(
        original_bgr,
        0.85,
        cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET),
        0.15,
        0
    )
    overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        if label_variant == "error":
            st.error(f"Prediction: {display_label}")
        elif label_variant == "warning":
            st.warning(f"Prediction: {display_label}")
        else:
            st.success(f"Prediction: {display_label}")

    with col2:
        st.metric("Anomaly Score", f"{result['score']:.2f}")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(original, caption="Original Image", use_container_width=True)
    with col2:
        st.image(colored_heatmap, caption="Heatmap", use_container_width=True)
    with col3:
        st.image(overlay, caption="Overlay", use_container_width=True)

    st.markdown("---")
    st.subheader("Inspection Report")
    st.write(f"Anomaly Score: {result['score']:.2f}")

    if display_label == "DEFECTIVE":
        st.warning("Potential defect detected. Inspect highlighted regions.")
    elif display_label == "UNKNOWN OBJECT":
        st.warning("Unknown object detected. Check the part type or setup.")
    else:
        st.success("Component appears normal.")
