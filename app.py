import base64
import numpy as np
import cv2
from flask import Flask, request, jsonify
from flask_cors import CORS
from deepface import DeepFace
from deepface.commons import distance as dst

app = Flask(__name__)
CORS(app) # Enable CORS for all routes

# Load the DeepFace model once at startup
# Using Facenet model as specified
try:
    face_recognition_model = DeepFace.build_model("Facenet")
    print("DeepFace Facenet model loaded successfully.")
except Exception as e:
    print(f"Error loading DeepFace model: {e}")
    face_recognition_model = None

# Helper function to decode Base64 string to image
def decode_base64_image(b64_string):
    try:
        img_bytes = base64.b64decode(b64_string)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image from base64 string.")
        return img
    except Exception as e:
        print(f"Error decoding base64 image: {e}")
        return None

@app.route("/get_embedding", methods=["POST"])
def get_embedding():
    if not face_recognition_model:
        return jsonify({"error": "Face recognition model not loaded."}), 500

    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"error": "Missing 'image' in request body."}), 400

    base64_image = data["image"]
    decoded_image = decode_base64_image(base64_image)

    if decoded_image is None:
        return jsonify({"error": "Invalid base64 image string."}), 400

    try:
        # DeepFace.represent expects a path or numpy array
        # enforce_detection=False because we assume the image already contains a face or we want to process the whole image
        embeddings = DeepFace.represent(
            img_path=decoded_image,
            model_name="Facenet",
            model=face_recognition_model,
            enforce_detection=False
        )
        # DeepFace.represent returns a list of dictionaries, each with 'embedding' key
        # We assume one face per image for simplicity, or take the first embedding
        if embeddings:
            return jsonify({"embedding": embeddings[0]["embedding"]}), 200
        else:
            return jsonify({"error": "No face detected or embedding could not be extracted."}), 400
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/compare", methods=["POST"])
def compare():
    if not face_recognition_model:
        return jsonify({"error": "Face recognition model not loaded."}), 500

    data = request.get_json()
    if not data or "known_embedding" not in data or "unknown_image" not in data:
        return jsonify({"error": "Missing 'known_embedding' or 'unknown_image' in request body."}), 400

    known_embedding = np.array(data["known_embedding"])
    base64_unknown_image = data["unknown_image"]
    decoded_unknown_image = decode_base64_image(base64_unknown_image)

    if decoded_unknown_image is None:
        return jsonify({"error": "Invalid base64 unknown image string."}), 400

    try:
        # Get embedding for the unknown image
        unknown_embeddings = DeepFace.represent(
            img_path=decoded_unknown_image,
            model_name="Facenet",
            model=face_recognition_model,
            enforce_detection=False
        )

        if not unknown_embeddings:
            return jsonify({"error": "No face detected in unknown image or embedding could not be extracted."}), 400

        unknown_embedding = np.array(unknown_embeddings[0]["embedding"])

        # Compare embeddings using cosine distance
        # DeepFace's verify function uses a threshold, we can replicate that or use direct distance
        # Facenet uses cosine distance
        distance = dst.findCosineDistance(known_embedding, unknown_embedding)

        # DeepFace's default threshold for Facenet (VGG-Face, Facenet, OpenFace, DeepFace, DeepID, ArcFace, Dlib)
        # Thresholds can be found in deepface.commons.distance.findThreshold
        # For Facenet, the threshold is typically around 0.40 for cosine distance
        # Let's use the default threshold from DeepFace for Facenet
        threshold = dst.findThreshold(face_recognition_model.model_name, "cosine")

        match = distance <= threshold

        return jsonify({"match": match, "distance": float(distance)}), 200
    except Exception as e:
        print(f"Error comparing faces: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
