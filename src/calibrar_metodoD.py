"""Calibracion D (sin bordes de bandeja) de los cubos de 10 ms.

El visible y el borde rojo (557.9-747.4 nm) se escalan con el nivel del panel en el NIR de cada cubo
(iluminacion, S_c, bandas 810-905 nm) y con una constante por banda comun a todos los cubos (E_b), fijada
para que los bordes negros tengan en promedio su reflectancia NIR de referencia:

    R_D(b) = DN(b) / (S_c * E_b)

En la practica se obtiene a partir de la reflectancia del metodo A (producto publicado) con un factor por cubo
y banda, aplicado solo al visible. El NIR (778.9-905.3 nm) es identico en A y D.

Entradas (generadas por los pasos 2-4 y 7 del pipeline):
    data/interim/muestras/<id>.npz, data/interim/forma_borde_control.csv,
    data/interim/reducidos_4x4.npz, data/processed/pixeles_metodo_A_10ms.csv.gz
Salidas:
    data/interim/reducidos_4x4_metodoD.npz, data/processed/pixeles_metodo_D_10ms.csv.gz,
    results/tables/factor_D_sobre_A.csv
Uso (desde la raiz del repositorio):  python3 src/calibrar_metodoD.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from calibracion import WL, panel_ref, forma_borde

MU = ROOT / "data/interim/muestras"
VIS = slice(1, 8)    # en el arreglo de 13 bandas: 557.9-747.4 nm
ESC = slice(9, 13)   # 810.5-905.3 nm: bandas donde el panel no satura a 10 ms

cat = pd.read_csv(ROOT / "docs/catalogo_dataset.csv"); c10 = cat[cat.exp_ms == 10]
P, K, RHO, F = {}, {}, {}, {}
for cid in c10.id:
    z = np.load(MU / f"{cid}.npz")
    P[cid] = panel_ref(z["panel"])                     # panel por banda (DN)
    K[cid] = np.median(z["borde"].astype(float), 0)    # borde de la bandeja por banda (DN)
    RHO[cid] = np.nanmedian(K[cid][8:11] / P[cid][8:11])  # reflectancia NIR del borde (779-842 nm)
    F[cid] = forma_borde(cid)                          # forma espectral del borde usada por el metodo A

Pref = np.nanmedian(np.array([P[c][ESC] for c in P]), 0)
S = {c: np.median(P[c][ESC] / Pref) for c in P}        # nivel de iluminacion de cada cubo
negros = [c for c in P if not c.startswith("m")]       # la bandeja de control tiene borde terracota
E = np.median(np.array([K[c] / (S[c] * RHO[c]) for c in negros]), 0)   # constante por banda (13,)
fac = {c: (K[c] / (RHO[c] * F[c] * S[c] * E))[VIS] for c in P}       # R_D / R_A en el visible

(ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
T = pd.DataFrame(fac, index=[f"{w:.1f}" for w in WL[VIS]]).T
T.to_csv(ROOT / "results/tables/factor_D_sobre_A.csv")
print(T.groupby(T.index.str[0]).agg(["mean", "std"]).round(3).T.to_string())

Z = np.load(ROOT / "data/interim/reducidos_4x4.npz"); out = {k: Z[k] for k in Z.files}
for k in Z.files:
    if k.startswith("R_") and k[2:] in fac:
        R = Z[k].astype(np.float32); R[:7] *= fac[k[2:]][:, None, None]; out[k] = R.astype(np.float16)
np.savez_compressed(ROOT / "data/interim/reducidos_4x4_metodoD.npz", **out)

d = pd.read_csv(ROOT / "data/processed/pixeles_metodo_A_10ms.csv.gz")
VB = [f"R_{w:.1f}" for w in WL[VIS]]
d[VB] = d[VB].values * np.array([fac[i] for i in d.id])
d.to_csv(ROOT / "data/processed/pixeles_metodo_D_10ms.csv.gz", index=False)
print("calibracion D lista")
