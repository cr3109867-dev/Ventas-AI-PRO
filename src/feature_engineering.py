def create_features(df):
    df["dia"] = df["fecha"].dt.day
    df["mes"] = df["fecha"].dt.month
    df["anio"] = df["fecha"].dt.year

    df["ventas_totales"] = df["precio"] * df["cantidad"]

    return df