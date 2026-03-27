from flask import Flask, request, jsonify
import joblib
import os

# ---------------------------
# CONFIG
# ---------------------------
MODEL_PATH = os.path.join("models", "model.pkl")

# ---------------------------
# APP
# ---------------------------
app = Flask(__name__)

# ---------------------------
# CARGAR MODELO
# ---------------------------
model = joblib.load(MODEL_PATH)

# ---------------------------
# RUTA PRINCIPAL
# ---------------------------
@app.route("/")
def home():
    return jsonify({"message": "API de predicción activa 🚀"})

# ---------------------------
# PREDICCIÓN
# ---------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # validar datos
        required_fields = ["precio", "cantidad", "dia", "mes", "anio"]
        for field in required_fields:
            if field not in data:
                return jsonify({
                    "error": f"Falta el campo: {field}"
                }), 400

        # preparar datos
        features = [[
            data["precio"],
            data["cantidad"],
            data["dia"],
            data["mes"],
            data["anio"]
        ]]

        # predicción
        prediction = model.predict(features)

        return jsonify({
            "prediction": float(prediction[0]),
            "status": "success"
        })

    except Exception as e:
        return jsonify({
            "error": str(e),
            "status": "error"
        }), 500


# ---------------------------
# RUN
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)