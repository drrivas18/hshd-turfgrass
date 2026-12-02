"""Figuras (en ingles) del Data Descriptor para Scientific Data.

Uso (desde la raiz del proyecto HSHD_Cesped):
    python3 papers/01_scientific_data/scripts/figuras_sd.py
Salida: papers/01_scientific_data/figures/fig{1..6}_*.pdf/.png
Lee solo productos ya generados por src/ (no recalcula la calibracion).
"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hsi_io import memmap, WL_FILE  # noqa: E402

FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
CAT = pd.read_csv(ROOT / "docs/catalogo_dataset.csv")
QC = pd.read_csv(ROOT / "results/tables/qc_saturacion.csv")
META = pd.read_csv(ROOT / "data/interim/muestras_meta.csv").set_index("id")
IND = ROOT / "data/interim/indices_A"; MSK = ROOT / "data/interim/mascaras_auto"

W2 = 7.08  # ancho doble columna (180 mm)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#777", "axes.labelcolor": "#222",
                     "xtick.color": "#444", "ytick.color": "#444", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
AG = [("m", "Control"), ("g", "Gasoline"), ("d", "Thinner"), ("a", "Motor oil")]
COL = {"m": "#257de0", "g": "#f47230", "d": "#00a383", "a": "#a8720a"}
DAYS = [0, 1, 2, 4, 5, 6, 7]


def letra(ax, s, x=-0.12, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def guardar(fig, nombre, dpi=300):
    fig.savefig(FIG / f"{nombre}.pdf", bbox_inches="tight", dpi=dpi)
    fig.savefig(FIG / f"{nombre}.png", bbox_inches="tight", dpi=dpi)
    plt.close(fig); print("ok", nombre)


def celda(ag, col):
    s = CAT[(CAT.exp_ms == 10) & (CAT.agente == ag)]
    s = s[s.estado == "pre_contaminacion"] if col == "pre" else s[(s.estado != "pre_contaminacion") & (s.dia == col)]
    return None if s.empty else s.id.iloc[0]


# ---------------------------------------------------------------- Fig. 1: escena y diseno
def fig1():
    import matplotlib.image as mpimg
    FOT = FIG / "fotos"
    cid = "g0005"
    mm = memmap(cid)
    idx = {w: i for i, w in enumerate(WL_FILE)}
    rgb = np.stack([np.asarray(mm[idx[w]][::2, ::2], np.float32) for w in (652.6, 557.9, 589.5)], -1)
    for k in range(3):
        lo, hi = np.percentile(rgb[..., k], [1, 99.5]); rgb[..., k] = np.clip((rgb[..., k] - lo) / (hi - lo), 0, 1)
    fA = mpimg.imread(FOT / "foto_terraza.jpg"); fB = mpimg.imread(FOT / "foto_camara_cenital.jpg")
    H = 2.15; ra, rb = fA.shape[1] / fA.shape[0], fB.shape[1] / fB.shape[0]
    tot = (ra + rb + 1.0) * H + 0.2
    fig = plt.figure(figsize=(tot, 4.75))
    fh = 4.75; y0 = (fh - H - 0.15) / fh; hh = H / fh
    box = dict(fc="black", alpha=0.55, lw=0, pad=1.2)
    def foto(ax):
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    a = fig.add_axes([0, y0, ra * H / tot, hh]); a.imshow(fA); foto(a)
    for txt, xy, xyt in [("hyperspectral camera", (1400, 300), (1000, 120)), ("grass trays", (690, 640), (420, 830)),
                         ("Spectralon panel", (1335, 760), (1050, 990))]:
        a.annotate(txt, xy=xy, xytext=xyt, color="white", fontsize=6, bbox=box,
                   arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    letra(a, "a", x=0.0, y=1.01)
    b = fig.add_axes([(ra * H + 0.1) / tot, y0, rb * H / tot, hh]); b.imshow(fB); foto(b)
    b.annotate("camera", xy=(520, 650), xytext=(560, 1250), color="white", fontsize=6, bbox=box,
               arrowprops=dict(arrowstyle="-", color="white", lw=0.8), ha="center")
    b.annotate("panel", xy=(390, 470), xytext=(90, 150), color="white", fontsize=6, bbox=box,
               arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    letra(b, "b", x=0.0, y=1.01)
    c = fig.add_axes([((ra + rb) * H + 0.2) / tot, y0, H / tot, hh])
    c.imshow(rgb ** 0.8, extent=(0, 1024, 1024, 0)); foto(c)
    m = META.loc[cid]; p = QC[(QC.id == cid)].iloc[0]
    c.add_patch(Rectangle((m.bandeja_x0, m.bandeja_y0), m.bandeja_x1 - m.bandeja_x0, m.bandeja_y1 - m.bandeja_y0,
                          fill=False, ec="#ffd400", lw=1))
    c.add_patch(Rectangle((p.pan_x0, p.pan_y0), p.pan_x1 - p.pan_x0, p.pan_y1 - p.pan_y0, fill=False, ec="#ff3b30", lw=1))
    c.add_patch(Circle((m.bandeja_cx, m.bandeja_cy), 110, fill=False, ec="white", lw=0.9, ls="--"))
    c.annotate("panel", xy=(p.pan_x1 - 10, p.pan_y0 + 5), xytext=(170, 40), color="#ff3b30", fontsize=6, va="center",
               arrowprops=dict(arrowstyle="-", color="#ff3b30", lw=0.8), bbox=box)
    c.text(m.bandeja_x0 + 8, m.bandeja_y1 - 12, "tray (30 × 30 cm)", color="#ffd400", fontsize=6, va="bottom", bbox=box)
    c.text(m.bandeja_cx, m.bandeja_cy + 128, "application zone", color="white", fontsize=6, ha="center", va="top", bbox=box)
    px_mm = 300 / (m.bandeja_x1 - m.bandeja_x0); L = 50 / px_mm
    c.plot([1000 - L, 1000], [1000, 1000], color="white", lw=2)
    c.text(1000 - L / 2, 985, "5 cm", color="white", ha="center", fontsize=6)
    letra(c, "c", x=0.0, y=1.01)

    d = fig.add_axes([0.11, 0.09, 0.87, (fh - H - 1.15) / fh])
    for j, (ag, nom) in enumerate(AG[::-1]):
        y = j
        s = CAT[(CAT.exp_ms == 10) & (CAT.agente == ag)]
        for r in s.itertuples():
            pre_ = r.estado == "pre_contaminacion"
            x = r.dia - 0.32 if pre_ else r.dia
            d.plot(x, y, marker="D" if pre_ else "o", ms=5 if pre_ else 6.5, mfc="white" if pre_ else COL[ag], mec=COL[ag], mew=1.3)
            d.text(x, y + (-0.36 if pre_ else 0.26), r.hora_utc[:5], ha="center", fontsize=4.8, color="#555")
    d.axvline(-0.16, color="#c0392b", lw=0.8, ls="--")
    d.text(-0.12, -0.72, "hydrocarbon applied (day 0)", color="#c0392b", fontsize=5.8, va="top", ha="left")
    d.axvspan(2.5, 3.5, color="#f2f2f2", zorder=0); d.text(3, 1.5, "no\ncapture", ha="center", va="center", fontsize=6, color="#888")
    d.set_yticks(range(4), [n for _, n in AG[::-1]]); d.set_ylim(-1.0, 3.55)
    d.set_xticks(range(8)); d.set_xlim(-0.7, 7.5)
    d.set_xlabel("days after contamination (10–17 April 2024)")
    d.spines["left"].set_visible(False); d.tick_params(axis="y", length=0)
    h = [Line2D([], [], marker="D", ls="", mfc="white", mec="#444", ms=5, label="pre-contamination session"),
         Line2D([], [], marker="o", ls="", mfc="#444", mec="#444", ms=6, label="session (4 cubes: 10, 15, 20, 25 ms; time UTC)")]
    d.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, frameon=False)
    letra(d, "d", x=-0.1, y=1.08)
    guardar(fig, "fig1_scene_design", dpi=250)


# ---------------------------------------------------------------- Fig. 2: control de calidad del sensor
def fig2():
    mm = memmap("m0001")
    X = np.stack([np.asarray(mm[b][::8, ::8], np.float32).ravel() for b in range(20)])
    C = np.corrcoef(X)
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw=dict(width_ratios=[1.05, 1.25, 1.0], wspace=0.55))
    a = ax[0]
    im = a.imshow(C, cmap="Blues", vmin=0.5, vmax=1)
    lab = [f"{int(round(w))}" for w in WL_FILE]
    a.set_xticks(range(20), lab, rotation=90, fontsize=4.6); a.set_yticks(range(20), lab, fontsize=4.6)
    a.add_patch(Rectangle((4.5, 4.5), 13, 13, fill=False, ec="#f47230", lw=1.1))
    a.set_xlabel("header wavelength (nm), file order"); a.tick_params(length=0)
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=5.5); cb.set_label("Pearson r", fontsize=6)
    a.set_title("inter-band correlation (m0001)")
    letra(a, "a", x=-0.3)

    b = ax[1]
    q = QC.copy(); q["wl"] = q.wl_nm.round(0).astype(int)
    P = q.groupby(["exp_ms", "wl"]).pan_frac_sat.mean().unstack(1)
    im2 = b.imshow(P.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P.values[i, j] * 100
            if 0.5 < v < 99.5:
                b.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5.5, color="white" if v > 55 else "#222")
    b.set_xticks(range(P.shape[1]), P.columns, rotation=90, fontsize=5.5)
    b.set_yticks(range(P.shape[0]), [f"{e:.0f} ms" for e in P.index])
    b.set_xlabel("wavelength (nm)"); b.tick_params(length=0)
    b.set_title("saturated white-panel pixels (%)")
    cb2 = fig.colorbar(im2, ax=b, fraction=0.046, pad=0.03); cb2.ax.tick_params(labelsize=5.5)
    for s in b.spines.values(): s.set_visible(False)
    letra(b, "b", x=-0.22)

    c = ax[2]
    p = QC.pivot_table(index=["id", "exp_ms"], columns="wl_nm", values="cesped_mediana")
    r = (p[526.3] / p[557.9]).reset_index().rename(columns={0: "r"})
    r.columns = ["id", "exp_ms", "r"]
    rng = np.random.default_rng(0)
    for k, e in enumerate([10, 15, 20, 25]):
        s = r[r.exp_ms == e]
        xs = k + rng.uniform(-0.18, 0.18, len(s))
        cols = ["#c0392b" if v > 1.5 else "#8a8a8a" for v in s.r]
        c.scatter(xs, s.r, s=7, c=cols, lw=0)
    c.axhline(1.5, color="#c0392b", lw=0.6, ls=":")
    n_art = int((r[(r.exp_ms == 10)].r > 1.5).sum())
    c.text(0.25, 2.3, f"{n_art}/31 cubes", color="#c0392b", fontsize=6)
    c.set_xticks(range(4), ["10", "15", "20", "25"]); c.set_xlabel("exposure (ms)")
    c.set_ylabel("grass median DN, 526 / 558 nm"); c.set_ylim(0.3, 2.5); c.grid(axis="y", color="#eee")
    c.set_title("526 nm band anomaly")
    letra(c, "c", x=-0.3)
    guardar(fig, "fig2_sensor_qc")


# ---------------------------------------------------------------- Fig. 3: mosaico con mascaras
def fig3():
    COLS = [("pre", "Before"), *[(d, f"Day {d}") for d in DAYS]]
    fig, ax = plt.subplots(4, 8, figsize=(W2, 3.75), gridspec_kw=dict(wspace=0.03, hspace=0.05))
    for i, (ag, an) in enumerate(AG):
        for j, (col, cn) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            if i == 0: a.set_title(cn, fontsize=7)
            if j == 0: a.set_ylabel(an, fontsize=7)
            cid = celda(ag, col)
            if cid is None:
                a.text(0.5, 0.5, "no pre-\ncontamination\nsession\n(control tray)", ha="center", va="center",
                       fontsize=5, color="#888", transform=a.transAxes)
                continue
            rgb = np.load(IND / f"{cid}.npz")["rgb"].astype(np.float32)[::2, ::2]
            m = np.load(MSK / f"{cid}.npz")["mask"][::2, ::2]
            a.imshow(np.clip(rgb / 0.35, 0, 1) ** 0.8, interpolation="antialiased")
            a.contour(m, levels=[0.5], colors="#ffd400", linewidths=0.55)
    guardar(fig, "fig3_mosaic_masks", dpi=300)


# ---------------------------------------------------------------- Fig. 4: espectros por dia
def fig4():
    d = pd.read_csv(ROOT / "data/processed/pixeles_metodo_A_10ms.csv.gz")
    d = d[(~d.saturado) & (d.region == "centro")]
    B = [c for c in d if c.startswith("R_")]; wl = [float(c[2:]) for c in B]
    ramp = plt.get_cmap("Blues")(np.linspace(0.35, 0.98, 7))
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    for k, (a, (ag, t)) in enumerate(zip(ax, AG)):
        s = d[d.agente == ag]
        pre = s[s.estado == "pre_contaminacion"]
        if len(pre):
            a.plot(wl, pre[B].median(), color="#8a8a8a", lw=1.3, ls="--", label="before")
        post = s[s.estado != "pre_contaminacion"]
        for i, (dia, g) in enumerate(post.groupby("dia")):
            a.plot(wl, g[B].median(), color=ramp[i], lw=1.2, marker="o", ms=1.8, label=f"day {dia}")
            q1, q3 = g[B].quantile(0.25), g[B].quantile(0.75)
            if dia in (0, 7): a.fill_between(wl, q1, q3, color=ramp[i], alpha=0.12, lw=0)
        a.set_title(t); a.set_xlabel("wavelength (nm)"); a.grid(color="#eee", lw=0.5)
        a.set_xticks([600, 700, 800, 900])
        letra(a, "abcd"[k], x=-0.08 if k else -0.25)
    ax[0].set_ylabel("relative reflectance")
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.13))
    guardar(fig, "fig4_spectra_by_day")


# ---------------------------------------------------------------- Fig. 5: area afectada y NDVI
def fig5():
    A = pd.read_csv(ROOT / "results/tables/area_afectada.csv")
    fig, ax = plt.subplots(1, 2, figsize=(W2 * 0.78, 2.2), gridspec_kw=dict(wspace=0.35))
    for k, (campo, yl) in enumerate([("area_afectada_pct", "masked area (% of tray)"),
                                      ("ndvi_mediana_bandeja", "median tray NDVI")]):
        a = ax[k]
        for ag, an in AG:
            s = A[(A.agente == ag) & (A.estado != "pre_contaminacion")].sort_values("dia")
            a.plot(s.dia, s[campo], color=COL[ag], lw=1.4, marker="o", ms=3, label=an)
            pre = A[(A.agente == ag) & (A.estado == "pre_contaminacion")]
            if len(pre):
                a.plot(-0.45, pre[campo].iloc[0], marker="D", ms=3.5, mfc="white", mec=COL[ag], mew=1)
        a.set_xticks(range(8)); a.set_xlim(-0.8, 7.4)
        a.set_xlabel("days after contamination"); a.set_ylabel(yl); a.grid(color="#eee", lw=0.5)
        letra(a, "ab"[k], x=-0.22)
    ax[0].legend(frameon=False, loc="upper left")
    guardar(fig, "fig5_area_ndvi")


# ---------------------------------------------------------------- Fig. 6: consistencia entre exposiciones
def fig6():
    F = pd.read_csv(ROOT / "results/tables/firmas_por_exposicion.csv")
    WL = [557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4, 778.9, 810.5, 842.1, 873.7, 905.3]; B = [f"{w:.1f}" for w in WL]
    EXP = {10: dict(ls="-", c="#257de0"), 15: dict(ls="--", c="#00a383"), 20: dict(ls=":", c="#f47230")}
    ET = [("before contamination", None), ("days 5–7", [5, 6, 7])]
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.08, hspace=0.18))
    for j, ag in enumerate("gda"):
        for i, (et, dd) in enumerate(ET):
            a = axs[i, j]
            s = F[(F.agente == ag) & ((F.estado == "pre_contaminacion") if dd is None else
                                      ((F.estado == "contaminado") & F.dia.isin(dd)))]
            for e, st in EXP.items():
                a.plot(WL, s[s.exp == e][B].median(), color=st["c"], ls=st["ls"], lw=1.3, marker="o", ms=1.8)
            if i == 0: a.set_title(dict(AG)[ag])
            if j == 0: a.set_ylabel(f"{et}\nrelative reflectance")
            a.grid(color="#eee", lw=0.5); a.set_ylim(0, 0.45)
            letra(a, "abcdef"[i * 3 + j], x=-0.1 if j else -0.3)
    for a in axs[-1]: a.set_xlabel("wavelength (nm)")
    fig.legend([Line2D([0], [0], color=s["c"], ls=s["ls"], lw=1.5) for s in EXP.values()],
               ["10 ms (panel + rim)", "15 ms (rim, A′)", "20 ms (rim, A′)"], loc="upper center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 1.03))
    guardar(fig, "fig6_exposure_consistency")


if __name__ == "__main__":
    quien = sys.argv[1:] or ["1", "2", "3", "4", "5", "6"]
    for q in quien:
        globals()[f"fig{q}"]()
