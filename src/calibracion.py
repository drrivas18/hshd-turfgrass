"""Tres estrategias de calibracion radiometrica para los cubos Senop HSC-2 del dataset HSHD.

Contexto: el panel blanco esta saturado entre 526 y 716 nm en todos los cubos, asi que no
se puede calcular reflectancia con el panel en el visible. No hay referencia oscura.

Entradas comunes
  X      : (n_pixeles, 13) numeros digitales (DN) de las 13 bandas validas, 526-905 nm
  panel  : (n, 13) DN de la ROI del panel blanco del mismo cubo
  borde  : (n, 13) DN del borde plastico oscuro de la bandeja del mismo cubo
  gain   : (13,) ganancias radiometricas del .hdr (proporcionales a 1/exposicion)

Metodo A - hibrido
  NIR (779-905 nm, panel sin saturar): R = DN / panel
  Visible (526-747 nm): R = DN / borde * rho_borde * f(b), donde rho_borde = mediana de borde/panel
  en 779-842 nm del mismo cubo. Las bandejas g, d y a tienen borde negro (gris, f = 1). La del control (m)
  es terracota: f(b) se estima con src/forma_borde_control.py (data/interim/forma_borde_control.csv).
Metodo B - solo NIR
  R = DN / panel, solo 779-905 nm (5 bandas). Reflectancia relativa al panel, rigurosa.
Banda de 526 nm: se excluye. En 21 de 31 cubos de 10 ms aparece ~3 veces mas brillante de lo
normal (tambien en el borde gris), un artefacto de captura. Los metodos A y C usan 12 bandas
(558-905 nm) y el B 5 bandas (779-905 nm).
Metodo C - forma espectral
  L = DN * ganancia (radiancia relativa, independiente de la exposicion) y SNV por pixel
  sobre las 13 bandas: conserva la forma de la curva y elimina la escala de iluminacion.
"""
import numpy as np
from pathlib import Path

WL = np.array([526.3, 557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4,
               778.9, 810.5, 842.1, 873.7, 905.3])
NIR = slice(8, 13)          # 778.9-905.3 nm: panel sin saturar a 10 ms
VIS = slice(0, 8)           # 526.3-747.4 nm
USO = slice(1, 13)          # 557.9-905.3 nm: bandas usadas (se excluye 526.3 nm)
REF_BORDE = slice(8, 11)    # 778.9-842.1 nm, para estimar la reflectancia del borde
SAT = 65535


def panel_ref(panel):
    """Media del panel por banda; NaN en bandas con algun pixel saturado."""
    p = panel.astype(np.float64)
    m = p.mean(0)
    m[(p >= SAT).any(0)] = np.nan
    return m


_FORMA = Path(__file__).resolve().parents[1] / "data/interim/forma_borde_control.csv"


def forma_borde(cid):
    """Forma espectral relativa del borde, f(b) (13,). 1 para bordes negros; estimada para el control (m)."""
    f = np.ones(13)
    if str(cid).startswith("m"):
        import pandas as pd
        d = pd.read_csv(_FORMA)
        fila = d[d.dia.astype(str) == "mediana"].iloc[0]
        f = np.array([fila[f"f_{w:.1f}"] for w in WL], dtype=np.float64)
    return f


def metodo_A(X, panel, borde, forma=None):
    p = panel_ref(panel)
    b = np.median(borde.astype(np.float64), 0)
    rho_b = np.nanmedian(b[REF_BORDE] / p[REF_BORDE])
    f = np.ones(13) if forma is None else forma
    R = np.empty(X.shape, dtype=np.float64)
    R[:, VIS] = X[:, VIS] / b[VIS] * rho_b * f[VIS]
    R[:, NIR] = X[:, NIR] / p[NIR]
    return R[:, USO]


def metodo_B(X, panel):
    p = panel_ref(panel)
    return X[:, NIR].astype(np.float64) / p[NIR]


def metodo_C(X, gain):
    L = (X.astype(np.float64) * gain)[:, USO]
    mu = L.mean(1, keepdims=True); sd = L.std(1, keepdims=True)
    return (L - mu) / sd


def bandas(metodo):
    return WL[NIR] if metodo == "B" else WL[USO]
