import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    DATA_PATH = "data/raw/ventas.csv"
    MODEL_PATH = "models/model.pkl"
    DEBUG = True