import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, Response

import warnings
warnings.filterwarnings(
    "ignore",
    message=".*sklearn.utils.parallel.delayed.*",
    category=UserWarning,
)

from azure.monitor.opentelemetry import configure_azure_monitor
configure_azure_monitor()

app = FastAPI(title="Classificador de Objetos Astronômicos")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FEATURE_RF =["u", "g", "r", "i", "zband", "u-g", "g-r", "r-i", "i-z", "petroR50_r", "extinction_r", "pmRa", "pmDec", "pmRaErr", "pmDecErr"]
FEATURE_XGB =["u", "g", "r", "i", "zband", "u-g", "g-r", "r-i", "i-z", "petroR50_r", "extinction_r", "pmRa", "pmDec", "pmRaErr", "pmDecErr"]
FEATURE_KNN = ["u-g", "g-r", "r-i", "i-z", "raio_log", "r"]

CAMPOS_ENTRADA = ["u", "g", "r", "i", "zband", "petroR50_r", "extinction_r", "pmRa", "pmDec", "pmRaErr", "pmDecErr"]

class Amostra(BaseModel):
    u: float
    g: float
    r: float
    i: float
    zband: float
    petroR50_r: float = Field(gt=0, description="Precisa ser > 0 (usado em log10)")
    extinction_r: float
    pmRa: float
    pmDec: float
    pmRaErr: float
    pmDecErr: float


# ---------- Modelos (carregados uma vez ao iniciar) ----------
modelo_rf = joblib.load("/home/modelos/modelo_rf_final.pkl")

pacote_xgb = joblib.load("modelo_xgb_final.pkl")
modelo_xgb = pacote_xgb["modelo"]
le = pacote_xgb["label_encoder"]

pacote_knn = joblib.load("modelo_knn_final.pkl")
modelo_knn = pacote_knn["modelo"]
scaler = pacote_knn["scaler"]

# ---------- Dataset de referência ----------
CAMINHO_DATASET = "dataset_cor.csv"
TOLERANCIA = 1e-6
NOMES_COLUNA_CLASSE = ["class", "classe", "label", "target"]

df_dataset = pd.read_csv(CAMINHO_DATASET)
COLUNAS_COMPARAR = [c for c in CAMPOS_ENTRADA if c in df_dataset.columns]
COL_CLASSE = next(
    (c for c in df_dataset.columns if c.lower() in NOMES_COLUNA_CLASSE), None
)
ARRAYS_DATASET = {
    c: pd.to_numeric(df_dataset[c], errors="coerce").to_numpy(dtype=float)
    for c in COLUNAS_COMPARAR
}


# Faixa (min/max) de cada coluna de entrada presente no dataset
FAIXAS = {}
for _c, _arr in ARRAYS_DATASET.items():
    _v = _arr[np.isfinite(_arr)]
    if _c == "petroR50_r":
        _v = _v[_v > 0]  # o modelo exige petroR50_r > 0
    if _v.size:
        FAIXAS[_c] = {"min": float(_v.min()), "max": float(_v.max())}


def checar_dataset(dados: dict) -> dict:
    if not COLUNAS_COMPARAR:
        return {"verificado": False,
                "motivo": "Nenhuma coluna de entrada encontrada no dataset."}

    mascara = np.ones(len(df_dataset), dtype=bool)
    for c in COLUNAS_COMPARAR:
        mascara &= np.isclose(ARRAYS_DATASET[c], dados[c], rtol=0, atol=TOLERANCIA)

    n = int(mascara.sum())
    resp = {
        "verificado": True,
        "encontrado": n > 0,
        "ocorrencias": n,
        "colunas_comparadas": COLUNAS_COMPARAR,
        "colunas_ignoradas": [c for c in CAMPOS_ENTRADA if c not in COLUNAS_COMPARAR],
    }
    if n > 0 and COL_CLASSE:
        resp["classe_dataset"] = sorted({str(v) for v in df_dataset.loc[mascara, COL_CLASSE]})
    return resp


def formatar(classes, probas, predicao):
    resp = {"predict": str(predicao)}
    for cls, p in zip(classes, probas):
        resp[str(cls)] = f"{p * 100:.2f}%"
    return resp


def rodar_modelos(dados: dict) -> dict:
    df = pd.DataFrame([dados])

    df["u-g"] = df["u"] - df["g"]
    df["g-r"] = df["g"] - df["r"]
    df["r-i"] = df["r"] - df["i"]
    df["i-z"] = df["i"] - df["zband"]
    df["raio_log"] = np.log10(df["petroR50_r"])

    X_rf = df[FEATURE_RF]
    X_xgb = df[FEATURE_XGB]
    X_knn_scaled = scaler.transform(df[FEATURE_KNN])

    pred_rf = modelo_rf.predict(X_rf)[0]
    proba_rf = modelo_rf.predict_proba(X_rf)[0]

    pred_xgb = le.inverse_transform(modelo_xgb.predict(X_xgb).astype(int))[0]
    proba_xgb = modelo_xgb.predict_proba(X_xgb)[0]

    pred_knn = modelo_knn.predict(X_knn_scaled)[0]
    proba_knn = modelo_knn.predict_proba(X_knn_scaled)[0]

    return {
        "rf": formatar(modelo_rf.classes_, proba_rf, pred_rf),
        "xgb": formatar(le.classes_, proba_xgb, pred_xgb),
        "knn": formatar(modelo_knn.classes_, proba_knn, pred_knn),
    }

@app.get("/")
def home():
    return FileResponse("classificacao.html")

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ranges")
def ranges():
    """Mínimo e máximo de cada campo de entrada, calculados a partir do dataset."""
    return FAIXAS

@app.post("/predict")
def predict(amostra: Amostra):
    dados = amostra.model_dump()
    try:
        info_dataset = checar_dataset(dados)
        resultado = rodar_modelos(dados)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Falha ao rodar os modelos: {e}")

    resultado["dataset"] = info_dataset
    return resultado

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)
