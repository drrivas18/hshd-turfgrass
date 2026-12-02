"""Que bandas distinguen a los contaminantes y cuantas hacen falta.

Mismos datos, etiquetas debiles y validacion (dejar un dia fuera) que src/modelo_pixel.py.
Caracteristicas por subconjunto de bandas: reflectancias + diferencias entre bandas consecutivas
del subconjunto (para 12 bandas equivale al modelo MLP original).
Pasos (por argumento):
  importancia : importancia por permutacion de cada banda en la MLP de 12 bandas
  seleccion   : seleccion hacia adelante con LDA (rapida) -> orden de bandas
  validar k.. : exactitud de la MLP con las k primeras bandas del orden
"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[1]
RED = ROOT / "data/interim/reducidos_4x4.npz"; CAT = ROOT / "docs/catalogo_dataset.csv"; TAB = ROOT / "results/tables"
for a in [a for a in sys.argv[2:] if "=" in a]:
    k, v = a.split("=", 1)
    if k == "red": RED = Path(v)
    if k == "cat": CAT = Path(v)
    if k == "tab": TAB = Path(v)
TAB.mkdir(parents=True, exist_ok=True)
WL = np.array([557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4, 778.9, 810.5, 842.1, 873.7, 905.3])
CL = {"m": 0, "g": 1, "d": 2, "a": 3}
rng = np.random.default_rng(0)
Z = np.load(RED); cat = pd.read_csv(CAT); cat = cat[cat.exp_ms == 10].reset_index(drop=True)
Xl, yl, dl, el = [], [], [], []
for r in cat.itertuples():                                    # igual que modelo_pixel.py
    R = Z[f"R_{r.id}"].astype(np.float32); tray = Z[f"tray_{r.id}"].astype(bool)
    mask = Z[f"mask_{r.id}"].astype(bool); disco = Z[f"disco_{r.id}"].astype(bool)
    lab = np.full(tray.shape, -1, int)
    if r.estado in ("control", "pre_contaminacion"): lab[tray] = 0
    else:
        lab[tray & mask] = CL[r.agente]
        if r.dia in (0, 1) and r.agente in ("g", "d"): lab[tray & disco & ~mask] = CL[r.agente]
    ys, xs = np.nonzero(lab >= 0); k = rng.choice(len(ys), size=min(2500, len(ys)), replace=False)
    Xl.append(R[:, ys[k], xs[k]].T); yl.append(lab[ys[k], xs[k]]); dl += [r.dia] * len(k); el += [r.estado] * len(k)
X = np.vstack(Xl); y = np.concatenate(yl); dias = np.array(dl); estado = np.array(el)
temp = np.isin(dias, [0, 1]) & (estado == "contaminado")

def feats(idx):
    idx = sorted(idx); F = X[:, idx]
    return np.hstack([F, np.diff(F, axis=1)]) if len(idx) > 1 else F

def mlp():
    return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=300,
                                                         early_stopping=True, random_state=0))

def lodo(F, modelo, devolver_modelos=False):
    p = np.empty(len(y), int); mods = {}
    for d in np.unique(dias):
        te = dias == d; m = modelo().fit(F[~te], y[~te]); p[te] = m.predict(F[te]); mods[d] = m
    return (p, mods) if devolver_modelos else p

def metricas(p):
    return dict(exactitud_bal=round(balanced_accuracy_score(y, p), 4),
                deteccion=round(float(((p > 0) == (y > 0)).mean()), 4),
                agente_temprano=round(float((p[temp] == y[temp]).mean()), 4),
                falsas_alarmas=round(float((p[y == 0] > 0).mean()), 4))

paso = sys.argv[1]
if paso == "importancia":
    todas = list(range(12)); F = feats(todas)
    p, mods = lodo(F, mlp, devolver_modelos=True); base = balanced_accuracy_score(y, p)
    filas = []
    for b in range(12):
        caidas = []
        for rep in range(3):
            Xp = X.copy(); perm = np.random.default_rng(rep).permutation(len(y)); Xp[:, b] = X[perm, b]
            Fp = np.hstack([Xp, np.diff(Xp, axis=1)]); pp = np.empty(len(y), int)
            for d, m in mods.items():
                te = dias == d; pp[te] = m.predict(Fp[te])
            caidas.append(base - balanced_accuracy_score(y, pp))
        filas.append(dict(banda_nm=WL[b], caida_exactitud=round(float(np.mean(caidas)), 4), sd=round(float(np.std(caidas)), 4)))
        print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(TAB / "bandas_importancia_permutacion.csv", index=False)
    print("exactitud base", round(base, 4))
elif paso == "seleccion":
    elegidas, resto, filas = [], list(range(12)), []
    lda = lambda: make_pipeline(StandardScaler(), LDA())
    while resto:
        mejor = max(resto, key=lambda b: balanced_accuracy_score(y, lodo(feats(elegidas + [b]), lda)))
        elegidas.append(mejor); resto.remove(mejor)
        filas.append(dict(k=len(elegidas), banda_agregada_nm=WL[mejor], bandas=" ".join(f"{WL[i]:.0f}" for i in sorted(elegidas)),
                          **{f"LDA_{k}": v for k, v in metricas(lodo(feats(elegidas), lda)).items()}))
        print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(TAB / "bandas_seleccion_LDA.csv", index=False)
elif paso == "validar":
    orden = pd.read_csv(TAB / "bandas_seleccion_LDA.csv")
    salida = TAB / "bandas_seleccion_MLP.csv"
    prev = pd.read_csv(salida) if salida.exists() else pd.DataFrame()
    for k in [int(v) for v in sys.argv[2].split(",")]:
        idx = [int(np.argmin(np.abs(WL - w))) for w in orden.banda_agregada_nm[:k]]
        fila = dict(k=k, bandas=" ".join(f"{WL[i]:.0f}" for i in sorted(idx)), **{f"MLP_{a}": b for a, b in metricas(lodo(feats(idx), mlp)).items()})
        prev = pd.concat([prev[prev.k != k] if len(prev) else prev, pd.DataFrame([fila])], ignore_index=True).sort_values("k")
        prev.to_csv(salida, index=False); print(fila, flush=True)
