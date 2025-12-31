from flask import Flask, request
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np
import cv2
import os

# -------------------- Flask App --------------------
app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# -------------------- Load Pretrained Model --------------------
model = MobileNetV2(weights="imagenet")

# -------------------- Home Page --------------------
@app.route("/")
def home():
    return """
    <h2>Image Recognition System</h2>
    <form action="/predict" method="post" enctype="multipart/form-data">
        <input type="file" name="image" required><br><br>
        <input type="submit" value="Upload & Predict">
    </form>
    """

# -------------------- Prediction Route --------------------
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Load and preprocess image
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    predictions = model.predict(img_array)
    decoded = decode_predictions(predictions, top=3)[0]

    result = ""
    for label in decoded:
        result += f"<li>{label[1]} - {round(label[2]*100, 2)}%</li>"

    return f"""
    <h3>Prediction Results</h3>
    <img src='/{filepath}' width='300'><br><br>
    <ul>{result}</ul>
    <a href="/">Try Another Image</a>
    """

# -------------------- Run App --------------------
if __name__ == "__main__":
    app.run(debug=True)
