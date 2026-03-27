import streamlit as st
import joblib
import pandas as pd

# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(page_title="Ventas AI Pro", layout="centered")

# ---------------------------
# CARGAR MODELO Y DATA
# ---------------------------
model = joblib.load("models/model.pkl")
df = pd.read_csv("data/raw/ventas.csv")

# ---------------------------
# TITULO
# ---------------------------
st.title("📊 Ventas AI Pro")
st.markdown("Sistema inteligente de predicción de ventas 🚀")

# ---------------------------
# MÉTRICAS
# ---------------------------
st.subheader("📌 Métricas generales")

col1, col2, col3 = st.columns(3)

col1.metric("Total ventas", f"${df['precio'].mul(df['cantidad']).sum():,.0f}")
col2.metric("Productos vendidos", df["cantidad"].sum())
col3.metric("Precio promedio", f"${df['precio'].mean():.2f}")

# ---------------------------
# INPUTS
# ---------------------------
st.subheader("📥 Nueva predicción")

precio = st.number_input("Precio", min_value=0.0)
cantidad = st.number_input("Cantidad", min_value=1)
dia = st.slider("Día", 1, 31)
mes = st.slider("Mes", 1, 12)
anio = st.number_input("Año", value=2024)

# ---------------------------
# HISTORIAL
# ---------------------------
if "historial" not in st.session_state:
    st.session_state.historial = []

# ---------------------------
# BOTÓN
# ---------------------------
if st.button("Predecir ventas"):
    features = [[precio, cantidad, dia, mes, anio]]
    pred = model.predict(features)[0]

    st.success(f"💰 Ventas estimadas: {pred:.2f}")

    # guardar historial
    st.session_state.historial.append({
        "precio": precio,
        "cantidad": cantidad,
        "prediccion": pred
    })

# ---------------------------
# HISTORIAL TABLA
# ---------------------------
if st.session_state.historial:
    st.subheader("📜 Historial de predicciones")
    hist_df = pd.DataFrame(st.session_state.historial)
    st.dataframe(hist_df)

# ---------------------------
# GRÁFICA REAL
# ---------------------------
st.subheader("📈 Ventas reales")

df["ventas"] = df["precio"] * df["cantidad"]

ventas_por_dia = df.groupby("fecha")["ventas"].sum()

st.line_chart(ventas_por_dia)