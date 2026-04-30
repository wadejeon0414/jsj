"""
Web server for handwritten digit recognition using Flask.
"""

from flask import Flask, request, jsonify
from PIL import Image
import io
import numpy as np
import torch
from pathlib import Path
from torchvision import transforms

from handwriting_recognition import CNN, predict_digit

app = Flask(__name__)

MODEL_PATH = "digit_model.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None


def load_model():
    global model
    model = CNN().to(device)
    if Path(MODEL_PATH).exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"Model loaded from {MODEL_PATH}")
    else:
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run training first.")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": str(device)})


@app.route("/model/info", methods=["GET"])
def model_info():
    return jsonify(
        {
            "model": "CNN",
            "input_size": "28x28",
            "output": "10 classes (0-9)",
            "device": str(device),
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400

    try:
        image_file = request.files["image"]
        img = Image.open(image_file).convert("L")
        img = img.resize((28, 28))
        img_array = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.tensor(img_array).unsqueeze(0).unsqueeze(0)
        img_tensor = transforms.Normalize((0.1307,), (0.3081,))(img_tensor)

        digit = predict_digit(model, img_tensor, device)
        return jsonify({"digit": digit})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=True)
