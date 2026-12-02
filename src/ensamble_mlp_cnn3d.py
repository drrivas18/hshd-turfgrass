"""Ensamble MLP + CNN 3D a partir de sus mapas de prediccion (cada cubo predicho por el modelo que no vio su dia).
Regla: en cada pixel gana la prediccion con mayor confianza (probabilidad de la clase elegida).
Evaluacion sobre TODOS los pixeles con etiqueta debil del interior de la bandeja (mismo criterio de etiquetas).
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score
ROOT = Path(__file__).resolve().parents[1]
RED = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim/reducidos_4x4.npz"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
MLP = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/tables/mapas_prediccion_MLP.npz"
CNN = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "results/tables/mapas_prediccion_CNN.npz"
OUT = Path(sys.argv[5]) if len(sys.argv) > 5 else ROOT / "results/tables"
Z, A, B = np.load(RED), np.load(MLP), np.load(CNN)
cat = pd.read_csv(CAT); cat = cat[cat.exp_ms == 10]
CL = {"m": 0, "g": 1, "d": 2, "a": 3}
Y, P, D, T = {k: [] for k in ("MLP", "CNN3D", "Ensamble")}, None, [], []
ys_all, dias, temp = [], [], []
pred = {k: [] for k in ("MLP", "CNN3D", "Ensamble")}
for r in cat.itertuples():
    tray = Z[f"tray_{r.id}"].astype(bool); mask = Z[f"mask_{r.id}"].astype(bool); disco = Z[f"disco_{r.id}"].astype(bool)
    lab = np.full(tray.shape, -1)
    if r.estado in ("control", "pre_contaminacion"): lab[tray] = 0
    else:
        lab[tray & mask] = CL[r.agente]
        if r.dia in (0, 1) and r.agente in ("g", "d"): lab[tray & disco & ~mask] = CL[r.agente]
    sel = lab >= 0
    cm, fm = A[f"clase_{r.id}"], A[f"conf_{r.id}"].astype(float)
    cc, fc = B[f"CNN3D_clase_{r.id}"], B[f"CNN3D_conf_{r.id}"].astype(float)
    ce = np.where(fm >= fc, cm, cc)
    ys_all.append(lab[sel]); dias += [r.dia] * sel.sum(); temp += [r.estado == "contaminado" and r.dia in (0, 1)] * sel.sum()
    pred["MLP"].append(cm[sel]); pred["CNN3D"].append(cc[sel]); pred["Ensamble"].append(ce[sel])
y = np.concatenate(ys_all); dias = np.array(dias); temp = np.array(temp)
filas = []
for k, v in pred.items():
    p = np.concatenate(v)
    fila = dict(modelo=k, exactitud_bal=round(balanced_accuracy_score(y, p), 3),
                deteccion=round(float(((p > 0) == (y > 0)).mean()), 3),
                agente_temprano_dias01=round(float((p[temp] == y[temp]).mean()), 3),
                falsas_alarmas=round(float((p[y == 0] > 0).mean()), 3))
    for d in sorted(set(dias)):
        s = dias == d; fila[f"dia_{d}"] = round(balanced_accuracy_score(y[s], p[s]), 3)
    filas.append(fila)
R = pd.DataFrame(filas); R.to_csv(OUT / "ensamble_mlp_cnn3d.csv", index=False); print(R.to_string(index=False)); print("pixeles evaluados:", len(y))
