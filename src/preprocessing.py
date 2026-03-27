import pandas as pd

def clean_data(df):
    df = df.dropna()
    df["fecha"] = pd.to_datetime(df["fecha"])

    # limpiar texto
    df["ciudad"] = df["ciudad"].str.lower()
    df["categoria"] = df["categoria"].str.lower()

    return df