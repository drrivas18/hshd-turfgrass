"""Figuras de comparacion entre exposiciones (10, 15, 20 ms).

fig_firmas_por_exposicion : firma por agente y etapa en cada exposicion
fig_senal_por_exposicion  : uso del rango del sensor por banda y diferencia de reflectancia frente a 10 ms
fig_optimizacion_exposicion : rendimiento de cada forma de usar las exposiciones (MLP y RF, dia dejado fuera)
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
INT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
QC = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results/tables/qc_saturacion.csv"
TAB = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "results/tables"
FIG = Path(sys.argv[5]) if len(sys.argv) > 5 else ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
solo = sys.argv[6] if len(sys.argv) > 6 else "todas"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
WL = np.array([557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4, 778.9, 810.5, 842.1, 873.7, 905.3]); B = [f"{w:.1f}" for w in WL]
EXP = {10: dict(ls="-", c="#257de0"), 15: dict(ls="--", c="#00b894"), 20: dict(ls=":", c="#f47230")}
NOM = {"g": "Gasolina", "d": "Thinner", "a": "Aceite de motor", "m": "Limpio (control)"}
REG = [(545, 575), (640, 695), (700, 755), (760, 915)]

if solo in ("todas", "firmas"):
    F = pd.read_csv(TAB / "firmas_por_exposicion.csv")
    ETAPAS = [("Antes de contaminar", None), ("Temprana (días 0–1)", [0, 1]), ("Media (días 2–4)", [2, 4]), ("Tardía (días 5–7)", [5, 6, 7])]
    fig, axs = plt.subplots(4, 3, figsize=(13, 11), sharex=True, sharey=True)
    for j, ag in enumerate("gda"):
        for i, (et, dd) in enumerate(ETAPAS):
            a = axs[i, j]
            for x0, x1 in REG: a.axvspan(x0, x1, color="#f6f6f6", zorder=0)
            s = F[(F.agente == ag) & ((F.estado == "pre_contaminacion") if dd is None else ((F.estado == "contaminado") & F.dia.isin(dd)))]
            for e, st in EXP.items():
                v = s[s.exp == e][B].median()
                a.plot(WL, v, color=st["c"], ls=st["ls"], lw=2, marker="o", ms=3)
            if i == 0: a.set_title(NOM[ag], fontsize=11)
            if j == 0: a.set_ylabel(f"{et}\nreflectancia relativa", fontsize=9)
            a.grid(color="#eee"); a.set_ylim(0, 0.5)
    for a in axs[-1]: a.set_xlabel("longitud de onda (nm)")
    fig.legend([Line2D([0], [0], color=s["c"], ls=s["ls"], lw=2) for s in EXP.values()], [f"{e} ms" for e in EXP],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Firma espectral mediana por agente y etapa en cada exposición (zona afectada; métodos A y A')", y=1.02, fontsize=12)
    fig.tight_layout(); fig.savefig(FIG / "fig_firmas_por_exposicion.png", dpi=170, bbox_inches="tight")
    fig.savefig(FIG / "fig_firmas_por_exposicion.pdf", bbox_inches="tight"); plt.close(fig)

    # senal y diferencia relativa
    q = pd.read_csv(QC); q = q[(q.wl_nm > 550) & (q.exp_ms < 25)]
    Z = {e: np.load(INT / (f"reducidos_4x4.npz" if e == 10 else f"reducidos_4x4_{e}ms.npz")) for e in EXP}
    cat = pd.read_csv(CAT); rat = {15: [], 20: []}
    for r in cat[cat.exp_ms == 10].itertuples():
        n = int(r.id[1:]); t = Z[10][f"tray_{r.id}"].astype(bool); m10 = np.median(Z[10][f"R_{r.id}"].astype(float)[:, t], 1)
        for e, off in ((15, 1), (20, 2)):
            rat[e].append(np.median(Z[e][f"R_{r.id[0]}{n + off:04d}"].astype(float)[:, t], 1) / m10 - 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    a = ax[0]
    for e, st in EXP.items():
        s = q[q.exp_ms == e].groupby("wl_nm").cesped_mediana.median() / 65535 * 100
        a.plot(s.index, s.values, color=st["c"], ls=st["ls"], lw=2, marker="o", ms=4, label=f"{e} ms")
    a.set_xlabel("longitud de onda (nm)"); a.set_ylabel("señal del césped (% del rango del sensor)"); a.set_ylim(0, 55)
    a.set_title("Cuánto del rango del sensor usa el césped (mediana)", fontsize=10.5); a.grid(color="#eee"); a.legend(frameon=False)
    a = ax[1]; a.axhline(0, color="#999", lw=1)
    for e in (15, 20):
        R_ = np.array(rat[e]) * 100; st = EXP[e]
        a.fill_between(WL, np.percentile(R_, 10, 0), np.percentile(R_, 90, 0), color=st["c"], alpha=0.15, lw=0)
        a.plot(WL, np.median(R_, 0), color=st["c"], ls=st["ls"], lw=2, marker="o", ms=4, label=f"{e} ms frente a 10 ms")
    a.set_ylim(-10, 15); a.set_xlabel("longitud de onda (nm)"); a.set_ylabel("diferencia de reflectancia (%)")
    a.set_title("Consistencia de la calibración: mediana y percentiles 10–90 entre los 31 cubos", fontsize=10.5)
    a.grid(color="#eee"); a.legend(frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_senal_por_exposicion.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "fig_senal_por_exposicion.pdf", bbox_inches="tight"); plt.close(fig)

if solo in ("todas", "optimizacion"):
    O = pd.read_csv(TAB / "optimizacion_exposicion.csv")
    orden = ["solo_10", "solo_15", "solo_20", "promedio", "fusion_por_banda", "concatenado"]
    etq = {"solo_10": "10\nms", "solo_15": "15\nms", "solo_20": "20\nms", "promedio": "prome-\ndio",
           "fusion_por_banda": "fusión\nbanda", "concatenado": "conca-\ntenado"}
    met = [("exactitud_bal", "Agente (4 clases)"), ("deteccion", "Contaminado vs limpio"),
           ("agente_temprano_dias01", "Agente correcto días 0–1"), ("falsas_alarmas", "Falsas alarmas en limpio")]
    MC = {"MLP": "#257de0", "RF": "#9dc8f7"}
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.3))
    for a, (c, t) in zip(axs, met):
        for k, nm in enumerate(["MLP", "RF"]):
            s = O[O.modelo == nm].set_index("configuracion").reindex(orden)
            xs = np.arange(len(orden)) + (k - 0.5) * 0.38
            a.bar(xs, s[c], width=0.38, color=MC[nm], edgecolor="white", linewidth=1.2, label=nm)
            for x, v in zip(xs, s[c]): a.text(x, v + 0.005, f"{v:.2f}", ha="center", fontsize=6.5, rotation=90, color="#333")
        a.set_xticks(range(len(orden)), [etq[o] for o in orden], fontsize=7.5, rotation=0)
        a.set_title(t, fontsize=10); a.grid(axis="y", color="#eee"); a.set_axisbelow(True)
        a.set_ylim(0, 0.25) if c == "falsas_alarmas" else a.set_ylim(0.4, 1.05)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=MC[n]) for n in MC], list(MC), loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.99))
    fig.text(0.5, -0.04, "10/15/20 ms = una sola exposición · promedio = media de las tres · fusión banda = en cada banda la exposición "
             "más larga sin saturar el césped · concatenado = las tres como entradas", ha="center", fontsize=8.5, color="#555")
    fig.suptitle("¿Cómo usar mejor las exposiciones? Mismos píxeles en las tres exposiciones, cada día evaluado con un modelo que no lo vio",
                 fontsize=11.5, y=1.07)
    fig.tight_layout(); fig.savefig(FIG / "fig_optimizacion_exposicion.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / "fig_optimizacion_exposicion.pdf", bbox_inches="tight"); plt.close(fig)
print("ok")
