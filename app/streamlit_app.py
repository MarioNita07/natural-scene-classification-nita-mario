"""Streamlit app: classify an uploaded photo of a scene
Run from the repository root:
streamlit run app/streamlit_app.py
The weights of each final model must be in checkpoints/<model name>.pt"""

import os
import sys
import time

import streamlit as  st
import torch
from PIL import Image

# Streamlit runs this file from the app/ folder, so python would not find src/.
# The repository root needs to be added to the search path to fix it.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(REPO_ROOT)

from src.audit import CLASSES
from src.data import get_transforms
from src.experiment import build_model, load_experiment_config

# The text shown in the selector -> name of config file and of checkpoint
MODELS = {
    "CNN from scratch (cnn_medium)": "cnn_medium",
    "Transfer Learning (EfficientNet-B0)": "efficientnet_b0_finetune",
    "Vision Transformer from scratch (vit_scratch)": "vit_scratch",
    "Vision Transformer pre-trained (ViT-Tiny)": "vit_tiny_pretrained",
}
LOW_CONFIDENCE = 0.5 # below this probability, warn the user

# Streamlit re-runs the whole script at every click; the cache loads each model only once
@st.cache_resource
def load_model(name):
    """Build the model from its config and load its trained weights, on the CPU."""
    config_path = os.path.join(REPO_ROOT, "configs", f"{name}.yaml")
    config = load_experiment_config(config_path)
    model = build_model(config)

    checkpoint_path = os.path.join(REPO_ROOT, "checkpoints", f"{name}.pt")
    weights = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(weights)
    model.eval()
    return model, config["image_size"]

def predict(model, image, image_size):
    """Probabilities of the 6 classes for one image, with the same preprocessing as validation"""
    transform = get_transforms(image_size, augment=False)
    x = transform(image)    # (3, H, W)
    x = x.unsqueeze(0)      # (1, 3, H, W): the model expects a batch, here of one image
    with torch.no_grad():
        scores = model(x)   # (1, 6) class scores
        probabilites = torch.softmax(scores, dim=1) # (1, 6), each row sums to 1
    return probabilites[0]   # (6,)

st.title("Natural Scene Classification")
st.write(
    "Upload a photo of a natural or urban scene."
    "The model assigns it to one of 6 classes: " + ", ".join(CLASSES) + "."
)

model_label = st.selectbox("Model", list(MODELS.keys()))
uploaded_file = st.file_uploader("Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # convert("RGB"): PNG files can have a 4th channel for transparency
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", width=300)

    model_name = MODELS[model_label]
    model, image_size = load_model(model_name)

    start = time.perf_counter()
    probabilities = predict(model, image, image_size)
    latency_ms = (time.perf_counter() - start) * 1000

    top_probabilities, top_indices = torch.topk(probabilities, k=3) # 3 most likely classes
    best_class = CLASSES[top_indices[0]]
    best_probability = top_probabilities[0].item()

    st.subheader(f"Prediction: {best_class} ({best_probability:.1%})")
    if best_probability < LOW_CONFIDENCE:
        st.warning(
            "Low confidence: the image may be ambiguous or may not show any of the 6 classes."
        )

    st.write("Top 3 classes:")
    for probability, index in zip(top_probabilities, top_indices):
        class_name = CLASSES[index]
        st.progress(probability.item(), text=f"{class_name}: {probability.item():.1%}")

    st.caption(f"Prediction time on this computer's CPU: {latency_ms:.0f} ms")