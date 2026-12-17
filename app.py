
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from pipeline import CustomCNN, segment_complete_number


# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="ArabiDigits",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================
# PATHS
# =========================

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

CNN_PATH = MODELS_DIR / "custom_cnn_pytorch_best.pth"
TL_PATH = MODELS_DIR / "transfer_mobilenet_v2_best.pth"


# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #07111f, #0d1b2a);
    color: #f1f5f9;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

.logo {
    color: #38bdf8;
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 5px;
    text-align: center;
    margin-bottom: 12px;
}

.hero-caption {
    color: #a8bad1;
    text-align: center;
    font-size: 15px;
}

.section-title {
    color: #38bdf8;
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
}

.result-card {
    background: linear-gradient(135deg, #102b42, #163b56);
    border: 1px solid #25658a;
    border-radius: 18px;
    padding: 25px;
    text-align: center;
    margin: 15px 0;
}

.result-number {
    color: #38bdf8;
    font-size: 48px;
    font-weight: 800;
    letter-spacing: 5px;
}

.result-label {
    color: #cbd5e1;
    font-size: 14px;
    margin-bottom: 8px;
}

div[data-testid="stFileUploader"] {
    background: #142438;
    border: 1px dashed #38bdf8;
    border-radius: 14px;
    padding: 15px;
}

.stButton > button {
    background: #0284c7;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 25px;
    font-weight: 700;
    width: 100%;
}

.stButton > button:hover {
    background: #0369a1;
    color: white;
}

div[data-testid="stMetric"] {
    background: #142438;
    border: 1px solid #263e57;
    border-radius: 12px;
    padding: 15px;
}

.footer-text {
    text-align: center;
    color: #94a3b8;
    font-size: 13px;
    line-height: 1.8;
    padding: 30px 0 10px 0;
}

.dashboard-card {
    background: linear-gradient(135deg, #102b42, #163b56);
    border: 1px solid #25658a;
    border-radius: 14px;
    padding: 18px;
    text-align: center;
}

.dashboard-card h3 {
    color: #94a3b8;
    font-size: 14px;
    margin-bottom: 8px;
}

.dashboard-card h2 {
    color: #38bdf8;
    font-size: 30px;
    margin: 0;
}

footer, #MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================
# DIGIT CONVERSION
# =========================

ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"


def to_arabic_digits(number):

    return "".join(
        ARABIC_DIGITS[int(digit)]
        for digit in str(number)
    )


# =========================
# MODEL LOADING
# =========================

@st.cache_resource
def load_model(model_name):

    if model_name == "Custom CNN":

        model = CustomCNN()

        model.load_state_dict(
            torch.load(CNN_PATH, map_location="cpu")
        )

    else:

        model = models.mobilenet_v2(weights=None)

        model.classifier[1] = nn.Linear(
            model.last_channel,
            10
        )

        model.load_state_dict(
            torch.load(TL_PATH, map_location="cpu")
        )

    model.eval()

    return model


# =========================
# DIGIT PREPARATION
# =========================

def prepare_digits(digit_images):

    digits = []

    for digit in digit_images:

        digit = np.asarray(digit, dtype=np.uint8)

        if digit.size == 0:
            continue

        if digit.shape != (28, 28):

            digit = cv2.resize(
                digit,
                (28, 28),
                interpolation=cv2.INTER_AREA
            )

        digits.append(digit)

    return digits


# =========================
# PREDICTION
# =========================

def predict(model_name, digits):

    model = load_model(model_name)

    batch = np.stack(digits).astype(np.float32)

    batch = batch / 255.0

    batch = torch.from_numpy(batch).unsqueeze(1)

    if model_name == "Transfer Learning (MobileNetV2)":

        batch = F.interpolate(
            batch,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        batch = batch.repeat(1, 3, 1, 1)

        mean = torch.tensor(
            [0.485, 0.456, 0.406]
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)

        batch = (batch - mean) / std

    with torch.no_grad():

        outputs = model(batch)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidences, predictions = torch.max(
            probabilities,
            dim=1
        )

    return (
        predictions.numpy().tolist(),
        confidences.numpy().tolist()
    )


# =========================
# DISPLAY RESULTS
# =========================

def show_results(predictions, confidences):

    recognized_number = "".join(
        str(digit) for digit in predictions
    )

    arabic_number = to_arabic_digits(
        recognized_number
    )

    st.markdown(
        """
        <div class="result-card">
            <div class="result-label">
                RECOGNIZED NUMBER
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div style="
            text-align:center;
            background:#102b42;
            padding:10px;
            margin-top:-35px;
            border-radius:0 0 18px 18px;
        ">
            <div class="result-number">
                {arabic_number}
            </div>
            <div style="color:#cbd5e1;font-size:18px;">
                {recognized_number}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Detected Digits",
            len(predictions)
        )

    with col2:

        st.metric(
            "Recognized Number",
            arabic_number
        )

    st.markdown("### Individual Digit Predictions")

    columns = st.columns(len(predictions))

    for index, (digit, confidence) in enumerate(
        zip(predictions, confidences)
    ):

        with columns[index]:

            st.metric(
                f"Digit {index + 1}",
                to_arabic_digits(digit),
                f"{confidence * 100:.2f}%"
            )


# =========================
# DASHBOARD
# =========================

def show_dashboard(digits, model_results):

    st.markdown(
        '<div class="section-title">Recognition Dashboard</div>',
        unsafe_allow_html=True
    )

    model_count = len(model_results)
    digit_count = len(digits)

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Total Detected Digits",
            digit_count
        )

    with col2:

        st.metric(
            "Models Used",
            model_count
        )

    st.divider()

    # Model Results

    st.markdown("### Model Results")

    for model_name, result in model_results.items():

        predictions = result["predictions"]

        recognized_number = "".join(
            str(digit) for digit in predictions
        )

        st.markdown(f"#### {model_name}")

        st.markdown(
            f"""
            <div class="dashboard-card">
                <h3>Recognized Number</h3>
                <h2>{to_arabic_digits(recognized_number)}</h2>
                <p style="color:#cbd5e1;">
                    {recognized_number}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Comparison Between Models

    if model_count == 2:

        st.divider()

        st.markdown("### Model Prediction Comparison")

        model_names = list(model_results.keys())

        first_predictions = model_results[
            model_names[0]
        ]["predictions"]

        second_predictions = model_results[
            model_names[1]
        ]["predictions"]

        comparison_data = []

        for index in range(digit_count):

            first_digit = first_predictions[index]
            second_digit = second_predictions[index]

            comparison_data.append({
                "Digit Position": index + 1,
                model_names[0]: to_arabic_digits(first_digit),
                model_names[1]: to_arabic_digits(second_digit),
                "Same Prediction": (
                    "Yes" if first_digit == second_digit else "No"
                )
            })

        comparison_df = pd.DataFrame(comparison_data)

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        matching_digits = sum(
            first_predictions[index] == second_predictions[index]
            for index in range(digit_count)
        )

        st.metric(
            "Matching Predictions",
            f"{matching_digits} / {digit_count}"
        )

    # Detailed Results Table

    st.divider()

    st.markdown("### Detailed Recognition Results")

    table_data = []

    for index in range(digit_count):

        row = {
            "Digit Position": index + 1
        }

        for model_name, result in model_results.items():

            digit = result["predictions"][index]
            confidence = result["confidences"][index]

            row[f"{model_name} Prediction"] = to_arabic_digits(digit)

            row[f"{model_name} Confidence"] = (
                f"{confidence * 100:.2f}%"
            )

        table_data.append(row)

    results_df = pd.DataFrame(table_data)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )


# =========================
# MAIN HEADER
# =========================

st.markdown(
    '<div class="logo">ARABIDIGITS</div>',
    unsafe_allow_html=True
)

st.title(
    "Arabic-Indic Handwritten Number Recognition"
)

st.markdown(
    '<p class="hero-caption">Intelligent Handwritten Digit Recognition</p>',
    unsafe_allow_html=True
)


# =========================
# MODEL SELECTION
# =========================

st.markdown(
    '<div class="section-title">Choose Your Model</div>',
    unsafe_allow_html=True
)

model_name = st.radio(
    "Select recognition model",
    [
        "Custom CNN",
        "Transfer Learning (MobileNetV2)"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

compare = st.checkbox("Compare Both Models")


# =========================
# IMAGE UPLOAD
# =========================

st.markdown(
    '<div class="section-title">Upload Your Image</div>',
    unsafe_allow_html=True
)

st.info(
    "Upload an image containing handwritten Arabic-Indic digits. "
    "For best results, use dark digits on a clean white background."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"],
    label_visibility="collapsed"
)


# =========================
# IMAGE PROCESSING
# =========================

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:

        st.error("Unable to read the uploaded image.")

    else:

        height, width = image.shape

        max_dimension = 1200

        if max(height, width) > max_dimension:

            scale = max_dimension / max(height, width)

            image = cv2.resize(
                image,
                (
                    int(width * scale),
                    int(height * scale)
                )
            )

            height, width = image.shape

        st.markdown(
            '<div class="section-title">Image Preview</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns([1.5, 1])

        with col1:

            st.image(
                image,
                caption="Uploaded Image",
                use_container_width=True
            )

        with col2:

            st.markdown("### Image Information")

            st.write(f"**Width:** {width} px")
            st.write(f"**Height:** {height} px")
            st.write(f"**Total Pixels:** {width * height:,}")
            st.write(f"**File Name:** {uploaded_file.name}")

        # =========================
        # RECOGNITION
        # =========================

        st.markdown(
            '<div class="section-title">Recognition</div>',
            unsafe_allow_html=True
        )

        if st.button("Recognize Digits"):

            with st.spinner("Processing image..."):

                try:

                    mask, boxes, digit_images = segment_complete_number(
                        image,
                        reading_direction="ltr"
                    )

                    digits = prepare_digits(digit_images)

                    if len(digits) == 0:

                        st.warning(
                            "No digits were detected. "
                            "Try another image."
                        )

                    else:

                        st.success(
                            f"Successfully detected {len(digits)} digits."
                        )

                        # =========================
                        # SEGMENTATION DISPLAY
                        # =========================

                        st.markdown(
                            '<div class="section-title">Digit Segmentation</div>',
                            unsafe_allow_html=True
                        )

                        boxed_image = cv2.cvtColor(
                            image,
                            cv2.COLOR_GRAY2RGB
                        )

                        for x, y, w, h in boxes:

                            cv2.rectangle(
                                boxed_image,
                                (x, y),
                                (x + w, y + h),
                                (56, 189, 248),
                                2
                            )

                        st.image(
                            boxed_image,
                            caption="Detected Digit Regions",
                            use_container_width=True
                        )

                        digit_columns = st.columns(len(digits))

                        for index, digit in enumerate(digits):

                            with digit_columns[index]:

                                st.image(
                                    digit,
                                    caption=f"Digit {index + 1}",
                                    use_container_width=True
                                )

                        # =========================
                        # MODEL PREDICTIONS
                        # =========================

                        st.markdown(
                            '<div class="section-title">Recognition Results</div>',
                            unsafe_allow_html=True
                        )

                        if compare:

                            model_names = [
                                "Custom CNN",
                                "Transfer Learning (MobileNetV2)"
                            ]

                        else:

                            model_names = [model_name]

                        model_results = {}

                        for current_model in model_names:

                            st.markdown(
                                f"### {current_model}"
                            )

                            predictions, confidences = predict(
                                current_model,
                                digits
                            )

                            model_results[current_model] = {
                                "predictions": predictions,
                                "confidences": confidences
                            }

                            show_results(
                                predictions,
                                confidences
                            )

                            if current_model != model_names[-1]:

                                st.divider()

                        # =========================
                        # DASHBOARD DISPLAY
                        # =========================

                        show_dashboard(
                            digits,
                            model_results
                        )

                except Exception as error:

                    st.error(
                        f"An error occurred during recognition: {error}"
                    )


# =========================
# EMPTY STATE
# =========================

else:

    st.markdown(
        "## 🔢 Ready to Recognize?"
    )

    st.info(
        "Upload your handwritten number image to get started."
    )


# =========================
# FOOTER
# =========================

st.markdown(
    """
    <div class="footer-text">
        <strong>ArabiDigits</strong>
        <br>
        Arabic-Indic Handwritten Number Recognition
        <br>
        Accurate. Simple. Intelligent.
    </div>
    """,
    unsafe_allow_html=True
)
