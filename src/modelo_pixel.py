"""Clasificacion por pixel (4 clases: limpio, gasolina, thinner, aceite) sobre cubos reducidos 4x4 (metodo A, 10 ms).

Etiquetas (debiles):
  limpio   : interior de bandejas del control y de las sesiones previas a la contaminacion
  agente   : pixeles de la mascara automatica (dano en vegetacion) de bandejas contaminadas;
             en los dias 0-1 de gasolina y thinner (sin dano visible en NDVI) se usa el disco central
             de radio 110 px, zona donde se aplico el liquido
  sin etiqueta: resto de pixeles de bandejas contaminadas (se predicen, no se usan para entrenar)
Validacion: dejar un dia fuera (0, 1, 2, 4, 5, 6, 7). Las bandejas del dia de prueba nunca se ven al entrenar.
Caracteristicas: 12 reflectancias + 11 diferencias entre bandas vecinas.
"""
import sys, json, numpy as np, pandas as pd
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score

ROOT = Path(__file__).resolve().parents[1]
RED = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim/reducidos_4x4.npz"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
RES = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results"
(RES / "tables").mkdir(parents=True, exist_ok=True)
CL = {"m": 0, "g": 1, "d": 2, "a": 3}; NOMBRES = ["limpio", "gasolina", "thinner", "aceite"]
N_POR_CUBO = 2500
rng = np.random.default_rng(0)

Z = np.load(RED)
cat = pd.read_csv(CAT); cat = cat[cat.exp_ms == 10].reset_index(drop=True)

def feats(R):                                   # R: (12, n) -> (n, 23)
    R = R.astype(np.float32)
    return np.vstack([R, np.diff(R, axis=0)]).T

filas = []
for r in cat.itertuples():
    R = Z[f"R_{r.id}"].astype(np.float32); tray = Z[f"tray_{r.id}"].astype(bool)
    mask = Z[f"mask_{r.id}"].astype(bool); disco = Z[f"disco_{r.id}"].astype(bool)
    lab = np.full(tray.shape, -1, int); fuente = np.full(tray.shape, "", object)
    if r.estado in ("control", "pre_contaminacion"):
        lab[tray] = 0; fuente[tray] = "bandeja_limpia"
    else:
        sel = tray & mask; lab[sel] = CL[r.agente]; fuente[sel] = "mascara"
        if r.dia in (0, 1) and r.agente in ("g", "d"):
            sel = tray & disco & ~mask; lab[sel] = CL[r.agente]; fuente[sel] = "disco_central"
    ys, xs = np.nonzero(lab >= 0)
    k = rng.choice(len(ys), size=min(N_POR_CUBO, len(ys)), replace=False)
    ys, xs = ys[k], xs[k]
    F = feats(R[:, ys, xs])
    df = pd.DataFrame(F, columns=[f"x{i:02d}" for i in range(F.shape[1])])
    df["y"] = lab[ys, xs]; df["fuente"] = fuente[ys, xs]; df["id"] = r.id; df["dia"] = r.dia
    df["agente"] = r.agente; df["estado"] = r.estado; df["py"] = ys; df["px"] = xs
    filas.append(df)
D = pd.concat(filas, ignore_index=True)
FC = [c for c in D if c.startswith("x") and c[1:].isdigit()]
print("pixeles etiquetados:", len(D), D.groupby(["y", "fuente"]).size().to_dict(), flush=True)

def modelos():
    return {"LDA": make_pipeline(StandardScaler(), LDA()),
            "RF": RF(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=0),
            "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                  max_iter=300, early_stopping=True, random_state=0))}

dias = sorted(D.dia.unique())
res, modelos_dia = [], {}
pred_all = {nm: np.empty(len(D), int) for nm in modelos()}
for d in dias:
    te = (D.dia == d).values
    for nm, m in modelos().items():
        m.fit(D.loc[~te, FC].values, D.loc[~te, "y"].values)
        p = m.predict(D.loc[te, FC].values); pred_all[nm][te] = p
        yt = D.loc[te, "y"].values
        rec = recall_score(yt, p, labels=[0, 1, 2, 3], average=None, zero_division=np.nan)
        cont = yt > 0
        res.append(dict(modelo=nm, dia_prueba=int(d), exactitud_bal=round(balanced_accuracy_score(yt, p), 3),
                        deteccion_contaminado=round(float(((p > 0) == cont).mean()), 3),
                        **{f"recall_{n}": (None if np.isnan(v) else round(float(v), 3)) for n, v in zip(NOMBRES, rec)}))
        if nm == "MLP": modelos_dia[int(d)] = m      # el mejor modelo se usa para los mapas
    print("dia", d, [x for x in res if x["dia_prueba"] == d], flush=True)

T = pd.DataFrame(res); T.to_csv(RES / "tables/modelo_pixel_por_dia.csv", index=False)
resumen = []
for nm in modelos():
    y, p = D.y.values, pred_all[nm]
    temp = D.dia.isin([0, 1]).values & (D.estado == "contaminado").values
    resumen.append(dict(modelo=nm, exactitud_bal_global=round(balanced_accuracy_score(y, p), 3),
                        exactitud_bal_media_dias=round(T[T.modelo == nm].exactitud_bal.mean(), 3),
                        deteccion_contaminado=round(float(((p > 0) == (y > 0)).mean()), 3),
                        recall_temprano_dias01=round(float((p[temp] == y[temp]).mean()), 3),
                        deteccion_temprana_dias01=round(float((p[temp] > 0).mean()), 3),
                        falsos_positivos_limpio=round(float((p[y == 0] > 0).mean()), 3),
                        matriz=json.dumps(confusion_matrix(y, p, labels=[0, 1, 2, 3]).tolist())))
S = pd.DataFrame(resumen); S.to_csv(RES / "tables/modelo_pixel_resumen.csv", index=False)
print(S.drop(columns="matriz").to_string())

# mapas de prediccion con la MLP entrenada sin el dia del cubo
mapas = {}
for r in cat.itertuples():
    R = Z[f"R_{r.id}"].astype(np.float32); tray = Z[f"tray_{r.id}"].astype(bool)
    m = modelos_dia[int(r.dia)]
    pr = m.predict_proba(feats(R.reshape(12, -1)))
    clase = pr.argmax(1).reshape(tray.shape).astype(np.int8); clase[~tray] = -1
    mapas[f"clase_{r.id}"] = clase
    mapas[f"conf_{r.id}"] = pr.max(1).reshape(tray.shape).astype(np.float16)
np.savez_compressed(RES / "tables/mapas_prediccion_MLP.npz", **mapas)
print("mapas ok")
