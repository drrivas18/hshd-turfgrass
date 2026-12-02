"""Optimizacion del uso de las exposiciones (10, 15, 20 ms) para la clasificacion por pixel.

Para cada sesion se toman los MISMOS pixeles en los tres cubos (encuadre fijo durante la sesion; mascaras del cubo de 10 ms).
Configuraciones (MLP, dejando un dia fuera, 2500 pixeles por sesion, mismas etiquetas):
  solo_10 / solo_15 / solo_20 : una exposicion
  promedio                    : media de las tres reflectancias (reduce ruido)
  fusion_por_banda            : en cada banda, la exposicion mas larga que no satura el cesped (> 0,1 % de pixeles en algun cubo)
  concatenado                 : las tres exposiciones como caracteristicas (la red elige)
Caracteristicas: reflectancias + diferencias entre bandas vecinas (concatenado: las de cada exposicion).
Tambien guarda la mediana de la firma por agente, sesion y exposicion para las figuras.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
ROOT = Path(__file__).resolve().parents[1]
INT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
QC = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/tables/qc_saturacion.csv"
TAB = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "results/tables"; TAB.mkdir(parents=True, exist_ok=True)
WL = np.array([557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4, 778.9, 810.5, 842.1, 873.7, 905.3])
Z = {10: np.load(INT / "reducidos_4x4.npz"), 15: np.load(INT / "reducidos_4x4_15ms.npz"), 20: np.load(INT / "reducidos_4x4_20ms.npz")}
CL = {"m": 0, "g": 1, "d": 2, "a": 3}
cat = pd.read_csv(CAT); c10 = cat[cat.exp_ms == 10].reset_index(drop=True)

# exposicion elegida por banda: la mas larga cuya saturacion maxima del cesped sea <= 0,1 %
q = pd.read_csv(QC); q = q[q.wl_nm > 550]
satmax = q.pivot_table(index="wl_nm", columns="exp_ms", values="cesped_frac_sat", aggfunc="max")
ELEC = {}
for w in WL:
    fila = satmax.loc[satmax.index[np.argmin(abs(satmax.index - w))]]
    ELEC[w] = max([e for e in (10, 15, 20) if fila[float(e)] <= 0.001], default=10)
pd.Series(ELEC, name="exposicion_ms").rename_axis("banda_nm").to_csv(TAB / "exposicion_optima_por_banda.csv")
print("exposicion por banda:", ELEC, flush=True)

rng = np.random.default_rng(0)
X3, ys, dias, temp, firmas = {10: [], 15: [], 20: []}, [], [], [], []
for r in c10.itertuples():
    n = int(r.id[1:]); ids = {10: r.id, 15: f"{r.id[0]}{n + 1:04d}", 20: f"{r.id[0]}{n + 2:04d}"}
    tray = Z[10][f"tray_{r.id}"].astype(bool); mask = Z[10][f"mask_{r.id}"].astype(bool); disco = Z[10][f"disco_{r.id}"].astype(bool)
    lab = np.full(tray.shape, -1, int)
    if r.estado in ("control", "pre_contaminacion"): lab[tray] = 0
    else:
        lab[tray & mask] = CL[r.agente]
        if r.dia in (0, 1) and r.agente in ("g", "d"): lab[tray & disco & ~mask] = CL[r.agente]
    yy, xx = np.nonzero(lab >= 0); k = rng.choice(len(yy), size=min(2500, len(yy)), replace=False)
    for e in (10, 15, 20):
        R = Z[e][f"R_{ids[e]}"].astype(np.float32)
        X3[e].append(R[:, yy[k], xx[k]].T)
        sel = tray & (mask if r.estado == "contaminado" else tray)          # firma: zona afectada o bandeja limpia
        if r.estado == "contaminado" and r.dia in (0, 1) and r.agente in ("g", "d"): sel = tray & (mask | disco)
        firmas.append(dict(agente=r.agente, estado=r.estado, dia=r.dia, exp=e, **{f"{w:.1f}": v for w, v in zip(WL, np.median(R[:, sel], 1))}))
    ys.append(lab[yy[k], xx[k]]); dias += [r.dia] * len(k); temp += [r.estado == "contaminado" and r.dia in (0, 1)] * len(k)
X3 = {e: np.vstack(v) for e, v in X3.items()}; y = np.concatenate(ys); dias = np.array(dias); temp = np.array(temp)
pd.DataFrame(firmas).round(4).to_csv(TAB / "firmas_por_exposicion.csv", index=False)
ok = np.isfinite(X3[10]).all(1) & np.isfinite(X3[15]).all(1) & np.isfinite(X3[20]).all(1)
X3 = {e: v[ok] for e, v in X3.items()}; y, dias, temp = y[ok], dias[ok], temp[ok]

f = lambda X: np.hstack([X, np.diff(X, axis=1)])
fus = np.column_stack([X3[ELEC[w]][:, i] for i, w in enumerate(WL)])
CONF = {"solo_10": f(X3[10]), "solo_15": f(X3[15]), "solo_20": f(X3[20]),
        "promedio": f((X3[10] + X3[15] + X3[20]) / 3), "fusion_por_banda": f(fus),
        "concatenado": np.hstack([f(X3[10]), f(X3[15]), f(X3[20])])}
modelo = {"MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300,
                                                                      early_stopping=True, random_state=0)),
          "RF": lambda: RF(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0)}
res = []
for nm, mk in modelo.items():
    for c, F in CONF.items():
        p = np.empty(len(y), int); pd_ = {}
        for d in np.unique(dias):
            te = dias == d; m = mk().fit(F[~te], y[~te]); p[te] = m.predict(F[te]); pd_[int(d)] = round(balanced_accuracy_score(y[te], p[te]), 3)
        res.append(dict(modelo=nm, configuracion=c, exactitud_bal=round(balanced_accuracy_score(y, p), 3),
                        deteccion=round(float(((p > 0) == (y > 0)).mean()), 3),
                        agente_temprano_dias01=round(float((p[temp] == y[temp]).mean()), 3),
                        falsas_alarmas=round(float((p[y == 0] > 0).mean()), 3), **{f"dia_{k}": v for k, v in pd_.items()}))
        print(res[-1], flush=True)
        pd.DataFrame(res).to_csv(TAB / "optimizacion_exposicion.csv", index=False)
