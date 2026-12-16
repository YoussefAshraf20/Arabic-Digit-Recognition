# Arabic-Indic Handwritten Number Recognition

Reads a photo of a handwritten number (٠–٩): segments it into digits, classifies each digit, and joins them left to right. Two models are compared: a custom CNN and MobileNetV2 (transfer learning).

## Project files

| Path | Content |
|---|---|
| `Vision_project.ipynb` | Preprocessing, dataset building, training, evaluation |
| `pipeline.py` | Preprocessing, segmentation and CNN definition used by the app |
| `app.py` | Streamlit application |
| `models/` | `custom_cnn_pytorch_best.pth`, `transfer_mobilenet_v2_best.pth` |
| `requirements.txt` | Required libraries |

## Dataset

- **MADBase** (`MagedSaeed/MADBase` on Hugging Face), downloaded automatically by the notebook.
- **Our samples:** `my_samples.zip` (cropped digits) and `person1_final.zip` (sheet photos and `crop_sheets.py`).
- **Split by writer:** train w01–w04 and w06–w09; validation w05 and w10; test w11–w15. MADBase: 10% of its training set is used for validation, and its test set for testing.

## Installation

Python 3.10 or newer.

    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # Linux / macOS
    pip install -r requirements.txt

## Run the application

Put both model files in `models/`, then:

    streamlit run app.py

Open http://localhost:8501, choose a model, and upload a photo of one number on white paper.

## Use it on a phone and on the web

1. Push this project, including `models/`, to a GitHub repository.
2. On share.streamlit.io, create an app from the repository with `app.py` as the main file.
3. Open the app link on any phone or computer. On a phone, tap **Browse files** and choose the camera. Use **Add to Home screen** in the browser menu for an app icon.

## Reproduce the experiments

1. Open `Vision_project.ipynb` in Google Colab and select a GPU runtime.
2. Upload `my_samples.zip` and `person1_final.zip`.
3. Run all cells in order. This builds `data/dataset.npz`, trains both models, saves them to `models/`, and prints the evaluation results.

The random seed is 42. Small differences between GPU runs are expected.

## Limitations

- One number on a single line per image.
- Digits must not touch each other.
- Shadows, lined paper or background clutter can produce wrong segments.
- ٠ is a small dot and can be confused with noise.
