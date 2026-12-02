"""Compara las tres calibraciones (A hibrida, B solo NIR, C forma espectral) con metricas comunes.

Datos: cubos de 10 ms, pixeles del centro (zona de aplicacion) y esquinas de cada bandeja.
Etiquetas aproximadas: el centro de una bandeja contaminada se toma como 'contaminado'
(el contaminante se aplico en el centro); falta la mascara manual de la mancha.

Metricas
  M1 contraste/estabilidad : distancia media (en unidades z) entre cada bandeja contaminada y el
                             control del mismo dia, dividida por la variacion del control entre dias.
  M2 bandejas limpias dia 0: exactitud al distinguir las 4 bandejas antes de contaminar (azar = 25 %).
                             Mas baja = menos diferencias espurias de iluminacion o bandeja.
  M3 agente (4 clases)     : limpio / gasolina / thinner / aceite, validacion dejando un dia fuera.
  M4 deteccion (2 clases)  : contaminado vs limpio, validacion dejando un dia fuera.
"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]   # carpeta del proyecto HSHD_Cesped
PROC = ROOT / "data/processed"; RES = ROOT / "results/tables"; RES.mkdir(exist_ok=True)
NOMBRE = {"A": "A híbrida", "B": "B solo NIR", "C": "C forma (SNV)"}
CLASES = ["m", "g", "d", "a"]
rng = np.random.default_rng(0)

def modelos():
    return {"LDA": make_pipeline(StandardScaler(), LDA()),
            "RF": RF(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=0)}

def lodo(X, y, dias, modelo, labels):
    """Validacion dejando un dia fuera; devuelve exactitud balanceada por dia y predicciones."""
    pred = np.empty_like(y); accs = {}
    for d in np.unique(dias):
        te = dias == d
        m = modelo.fit(X[~te], y[~te]); pred[te] = m.predict(X[te])
        accs[int(d)] = balanced_accuracy_score(y[te], pred[te])
    return accs, pred

filas, detalle = [], {}
for met in "ABC":
    d = pd.read_csv(PROC / f"pixeles_metodo_{met}_10ms.csv.gz")
    d = d[~d.saturado]
    B = [c for c in d if c.startswith("R_")]
    Z = (d[B] - d[B].mean()) / d[B].std()          # unidades z comunes por metodo
    d = d.assign(**{f"z{i}": Z[c].values for i, c in enumerate(B)}); ZB = [f"z{i}" for i in range(len(B))]

    # M1
    ctrl = d[(d.agente == "m")].groupby("dia")[ZB].mean()
    var_ctrl = np.linalg.norm(ctrl - ctrl.mean(), axis=1).mean()
    cont = d[(d.estado == "contaminado") & (d.region == "centro")].groupby(["agente", "dia"])[ZB].mean()
    dist = [np.linalg.norm(cont.loc[(a, k)].values - ctrl.loc[k].values) for a, k in cont.index]
    M1 = float(np.mean(dist) / var_ctrl)

    # M2
    d0 = d[(d.dia == 0) & (d.estado.isin(["control", "pre_contaminacion"]))]
    X2, y2 = d0[ZB].values, d0.agente.values
    M2 = float(cross_val_score(make_pipeline(StandardScaler(), LDA()), X2, y2,
                               cv=StratifiedKFold(5, shuffle=True, random_state=0),
                               scoring="balanced_accuracy").mean())

    # M3 y M4: centro de bandejas; limpio = control + antes de contaminar
    c = d[(d.region == "centro")].copy()
    c["clase"] = np.where(c.estado == "contaminado", c.agente, "m")
    c = c.groupby(["id"]).sample(n=1500, random_state=0)          # equilibra pixeles por cubo
    X, y, dias = c[ZB].values, c.clase.values, c.dia.values
    res = {"metodo": NOMBRE[met], "n_bandas": len(B), "M1_contraste": round(M1, 2),
           "M2_bandejas_limpias_dia0": round(M2, 3)}
    for nm, mod in modelos().items():
        accs, pred = lodo(X, y, dias, mod, CLASES)
        res[f"M3_agente_{nm}"] = round(float(np.mean(list(accs.values()))), 3)
        res[f"M3_agente_{nm}_sd"] = round(float(np.std(list(accs.values()))), 3)
        f1 = f1_score(y, pred, labels=CLASES, average=None)
        for k, v in zip(CLASES, f1): res[f"M3_F1_{k}_{nm}"] = round(float(v), 3)
        detalle[(met, nm)] = dict(por_dia=accs, matriz=confusion_matrix(y, pred, labels=CLASES).tolist())
        yb = (y != "m").astype(int)
        accs_b, _ = lodo(X, yb, dias, modelos()[nm], [0, 1])
        res[f"M4_deteccion_{nm}"] = round(float(np.mean(list(accs_b.values()))), 3)
    filas.append(res); print(res, flush=True)

T = pd.DataFrame(filas)
T.to_csv(RES / "comparacion_calibraciones.csv", index=False)
json.dump({f"{k[0]}_{k[1]}": v for k, v in detalle.items()}, open(RES / "comparacion_detalle.json", "w"), indent=1)
print(T.T.to_string())
