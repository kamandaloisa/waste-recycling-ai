from flask import Flask, jsonify, request

from waste_ai import classify_image, load_classifier, prepare_image, recommendation_for


app = Flask(__name__)
model, labels = load_classifier()


@app.get("/")
def index():
    return jsonify(
        {
            "name": "AI Waste-to-Recycling Recommendation System",
            "status": "ready" if model is not None else "model_not_found",
        }
    )


@app.post("/predict")
def predict():
    if model is None:
        return jsonify({"error": "Model AI belum dilatih. Jalankan python train_model.py."}), 400
    if "image" not in request.files:
        return jsonify({"error": "Field file harus bernama image."}), 400

    condition = request.form.get("condition", "Sedang")
    weight = float(request.form.get("weight", 1.0))
    image = prepare_image(request.files["image"])
    predicted_label, confidence = classify_image(model, labels, image)
    result = recommendation_for(predicted_label, condition, weight)
    result["confidence"] = confidence
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
