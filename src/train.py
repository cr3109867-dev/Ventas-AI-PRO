from .data_loader import load_data
from .preprocessing import clean_data
from .feature_engineering import create_features
from .pipeline import build_pipeline
from .config import Config

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import joblib
import logging

# ---------------------------
# CONFIGURAR LOGGING
# ---------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------------------
# ENTRENAMIENTO
# ---------------------------
def run_training():
    try:
        logger.info("📥 Cargando datos...")
        df = load_data(Config.DATA_PATH)

        logger.info("🧹 Limpiando datos...")
        df = clean_data(df)

        logger.info("⚙️ Creando features...")
        df = create_features(df)

        # ---------------------------
        # VARIABLES
        # ---------------------------
        X = df[["precio", "cantidad", "dia", "mes", "anio"]]
        y = df["ventas_totales"]

        # ---------------------------
        # DIVISIÓN TRAIN / TEST
        # ---------------------------
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        logger.info("🤖 Entrenando modelo...")
        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        # ---------------------------
        # EVALUACIÓN
        # ---------------------------
        logger.info("📊 Evaluando modelo...")
        preds = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        logger.info(f"📉 RMSE: {rmse:.2f}")

        # ---------------------------
        # GUARDAR MODELO
        # ---------------------------
        joblib.dump(pipeline, Config.MODEL_PATH)

        logger.info(f"✅ Modelo guardado en {Config.MODEL_PATH}")

    except Exception as e:
        logger.error(f"❌ Error en entrenamiento: {e}")


# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    run_training()