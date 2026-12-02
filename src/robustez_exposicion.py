"""Robustez a la exposicion: modelos por pixel con cubos de 10, 15 y 20 ms (dejando un dia fuera).

Escenario 1 'entrena 10 ms': se entrena con 10 ms (6 dias) y se prueba el dia dejado fuera a 10, 15 y 20 ms.
Escenario 2 'entrena todas': se entrena con 10+15+20 ms (6 dias) y se prueba el dia dejado fuera en cada exposicion.
Mismas etiquetas (semiautomaticas verificadas), caracteristicas (12 reflectancias + 11 diferencias) y 2500 pixeles por cubo.
15 y 20 ms se calibran con el metodo A' (src/calibrar_exposiciones.py); 10 ms con el metodo A.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
ROOT = Path(__file__).resolve().parents[1]
INT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
TAB = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/tables"; TAB.mkdir(parents=True, exist_ok=True)
ARCH = {10: INT / "reducidos_4x4.npz", 15: INT / "reducidos_4x4_15ms.npz", 20: INT / "reducidos_4x4_20ms.npz"}
CL = {"m": 0, "g": 1, "d": 2, "a": 3}
cat = pd.read_csv(CAT)
filas = []
for exp, f in ARCH.items():
    Z = np.load(f); rng = np.random.default_rng(0)
    for r in cat[cat.exp_ms == exp].itertuples():
        R = Z[f"R_{r.id}"].astype(np.float32); tray = Z[f"tray_{r.id}"].astype(bool)
        mask = Z[f"mask_{r.id}"].astype(bool); disco = Z[f"disco_{r.id}"].astype(bool)
        lab = np.full(tray.shape, -1, int)
        if r.estado in ("control", "pre_contaminacion"): lab[tray] = 0
        else:
            lab[tray & mask] = CL[r.agente]
            if r.dia in (0, 1) and r.agente in ("g", "d"): lab[tray & disco & ~mask] = CL[r.agente]
        ys, xs = np.nonzero(lab >= 0); k = rng.choice(len(ys), size=min(2500, len(ys)), replace=False)
        X = R[:, ys[k], xs[k]].T
        filas.append(pd.DataFrame(np.hstack([X, np.diff(X, axis=1)])).assign(
            y=lab[ys[k], xs[k]], dia=r.dia, exp=exp, temp=(r.estado == "contaminado") and r.dia in (0, 1)))
D = pd.concat(filas, ignore_index=True); FC = list(range(23))
D = D[np.isfinite(D[FC]).all(1)]
print("pixeles:", D.groupby("exp").size().to_dict(), flush=True)

def modelos():
    return {"LDA": make_pipeline(StandardScaler(), LDA()),
            "RF": RF(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0),
            "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300,
                                                                 early_stopping=True, random_state=0))}
pred = {}
for esc, expos_tr in [("entrena_10ms", [10]), ("entrena_todas", [10, 15, 20])]:
    for nm in modelos():
        p = pd.Series(-1, index=D.index)
        for d in sorted(D.dia.unique()):
            tr = (D.dia != d) & D.exp.isin(expos_tr); te = D.dia == d
            m = modelos()[nm].fit(D.loc[tr, FC].values, D.loc[tr, "y"].values)
            p[te] = m.predict(D.loc[te, FC].values)
        pred[(esc, nm)] = p
        print(esc, nm, "listo", flush=True)
res = []
for (esc, nm), p in pred.items():
    for exp in (10, 15, 20):
        s = D.exp == exp; y = D.loc[s, "y"].values; q = p[s].values; t = D.loc[s, "temp"].values
        res.append(dict(escenario=esc, modelo=nm, exp_prueba_ms=exp,
                        exactitud_bal=round(balanced_accuracy_score(y, q), 3),
                        deteccion=round(float(((q > 0) == (y > 0)).mean()), 3),
                        agente_temprano_dias01=round(float((q[t] == y[t]).mean()), 3),
                        falsas_alarmas=round(float((q[y == 0] > 0).mean()), 3)))
R = pd.DataFrame(res); R.to_csv(TAB / "robustez_exposicion.csv", index=False); print(R.to_string(index=False))
