"""Streamlit demo: recognize a handwritten Arabic-Indic number.  Run: streamlit run app.py"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from pipeline import CustomCNN, segment_complete_number

MODELS = Path(__file__).parent / "models"
CNN_PATH = MODELS / "custom_cnn_pytorch_best.pth"
TL_PATH = MODELS / "transfer_mobilenet_v2_best.pth"
ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
MAX_SIDE = 1200


@st.cache_resource
def load_model(name):
    if name == "Custom CNN":
        net, path = CustomCNN(), CNN_PATH
    else:
        net = models.mobilenet_v2(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 10)
        path = TL_PATH
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def predict(name, digits):
    x = torch.from_numpy(np.stack(digits).astype(np.float32) / 255.0).unsqueeze(1)
    if name != "Custom CNN":  # same preparation as tl_prepare() in the notebook
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (x.repeat(1, 3, 1, 1) - mean) / std
    with torch.no_grad():
        conf, pred = torch.softmax(load_model(name)(x), dim=1).max(dim=1)
    return pred.tolist(), conf.tolist()


st.title("Arabic-Indic Handwritten Number Recognition")
st.write("Write a number on white paper with a dark pen, then upload or capture a close, well-lit photo.")

name = st.radio("Model", ["Custom CNN", "Transfer Learning (MobileNetV2)"], horizontal=True)
# On a phone this button offers the back camera or the gallery; on a computer it opens files.
file = st.file_uploader("Take a photo or upload an image", type=["png", "jpg", "jpeg"])

if file:
    image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        st.error("Could not read this image.")
        st.stop()
    scale = MAX_SIDE / max(image.shape)
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    _, boxes, digits = segment_complete_number(image, reading_direction="ltr")
    found = [(b, d) for b, d in zip(boxes, digits) if d.any()]  # drop empty crops
    if not found:
        st.warning("No digits found. Move closer and use a plain white background.")
        st.stop()
    boxes, digits = zip(*found)

    preds, confs = predict(name, digits)
    number = "".join(map(str, preds))
    st.subheader(f"Result: {number.translate(ARABIC)}  ({number})")

    marked = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for x, y, w, h in boxes:
        cv2.rectangle(marked, (x, y), (x + w, y + h), (255, 0, 0), 2)
    st.image(marked, caption=f"{len(boxes)} digit(s) detected")

    for start in range(0, len(digits), 6):
        for col, i in zip(st.columns(6), range(start, min(start + 6, len(digits)))):
            col.image(digits[i], width=80)
            col.caption(f"{str(preds[i]).translate(ARABIC)} — {confs[i]:.0%}")
