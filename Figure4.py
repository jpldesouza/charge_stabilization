# plot_full_from_csv.py
from __future__ import annotations
from pathlib import Path
import re
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import ScalarFormatter

plt.rcParams.update({
    "font.size": 12,
    "axes.grid": False,
    "lines.linewidth": 2.0,
    "figure.dpi": 140,
})

# ---------- Helpers ----------
def load_Rt_csv(path: Path):
    """Load Rt_curves.csv -> t (N,), dict {sigma: R(t)} sorted by sigma."""
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}.")
    with open(path, "r", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [row for row in reader]
    data = np.array(rows, dtype=float)
    t = data[:, 0]
    # Columns after t are named like "R_sigma0.00"
    sigma_vals = []
    for name in header[1:]:
        m = re.search(r"R_sigma([0-9]+(?:\.[0-9]+)?)", name)
        if not m:
            raise ValueError(f"Unrecognized Rt column name: {name}")
        sigma_vals.append(float(m.group(1)))
    R_all = data[:, 1:]
    # Sort by sigma just to be safe
    order = np.argsort(sigma_vals)
    sigmas = [sigma_vals[i] for i in order]
    R_sorted = R_all[:, order]  # shape (len(t), n_sigma)
    return t, sigmas, R_sorted

def sigma_from_name(p: Path):
    m = re.search(r"sigma([0-9]+(?:\.[0-9]+)?)", p.stem)
    return float(m.group(1)) if m else None

def load_snapshot_csv(path: Path):
    """Return x_vals, y_vals, Z_imshow (shape: ny, nx) from long CSV with columns x,y,phi."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    if data.size == 0:
        raise ValueError(f"No data in {path}")
    x = data["x"]; y = data["y"]; phi = data["phi"]
    x_vals = np.unique(x)
    y_vals = np.unique(y)
    # sort by (y, x) so rows group by increasing y then x
    idx = np.lexsort((x, y))
    Z = phi[idx].reshape(len(y_vals), len(x_vals))
    return x_vals, y_vals, Z

# ---------- Main ----------
def main():
    # ---- Load Panel A data ----
    t, sigmas_rt, R_mat = load_Rt_csv(Path("Rt_curves.csv"))  # R_mat: (Nt, Ns)

    # ---- Load snapshot CSVs (B–G) ----
    snap_dir = Path("snapshots_csv")
    snap_files = sorted(
        [p for p in snap_dir.glob("snapshot_sigma*.csv")],
        key=lambda p: (sigma_from_name(p) is None, sigma_from_name(p) or 0.0),
    )
    if len(snap_files) < 6:
        raise FileNotFoundError(
            f"Expected at least 6 snapshot CSVs in {snap_dir}, found {len(snap_files)}."
        )
    snap_files = snap_files[:6]
    loaded_snaps = [load_snapshot_csv(p) for p in snap_files]
    sigmas_snaps = [sigma_from_name(p) for p in snap_files]

    # ---- Build the figure / mosaic ----
    layout = [
        ["A", "A", "B", "C", "D"],
        ["A", "A", "E", "F", "G"]
    ]
    fig = plt.figure(figsize=(11, 4), constrained_layout=False)
    axs = fig.subplot_mosaic(layout)
    fig.subplots_adjust(wspace=0.35, hspace=0.35, right=0.88)

    # ---- Panel A: R(t) curves ----
    axA = axs["A"]
    color_cycle = ["#ccebc5", "#a8ddb5", "#7bccc4", "#43a2ca", "#0868ac", "#084081",
                   "#252525", "#636363", "#969696"]  # extra colors just in case
    # Labels like r"$\sigma=0.05$"
    for i in range(R_mat.shape[1]-1):
        label = rf"$\sigma={sigmas_rt[i]:.2f}$"
        axA.plot(t, R_mat[:, i], label=label, color=color_cycle[i % len(color_cycle)])

    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.yaxis.set_major_formatter(ScalarFormatter())
    axA.yaxis.get_major_formatter().set_scientific(False)
    axA.set_xlabel(r"$\tilde{t}\,\,D_p/D$")
    axA.set_ylabel(r"$\tilde{R}$")
    axA.set_xlim(1e3, 1e7)
    axA.set_ylim(10, 20)
    axA.set_yticks([10, 12, 14, 16, 18, 20])
    axA.set_yticklabels(["10", "12", "14", "16", "18", "20"])
    axA.legend(loc="upper left", frameon=False)

    # 1/3 slope guide
    x1, x2 = 2e4, 3e4
    y0 = 12.5
    axA.plot([x1, x2], [y0, y0 * (x2 / x1) ** (1.0 / 3.0)], "k--")
    axA.text(x2 * 1.05, y0 * (x2 / x1) ** (1.0 / 3.0), r"$1/3$", color="k", va="center")

    # ---- Panels B–G: snapshots ----
    # Shared colorbar
    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    sm = mpl.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar_ax = fig.add_axes([0.9, 0.4, 0.01, 0.3])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label(r"$\phi_p$")

    keys = ["B", "C", "D", "E", "F", "G"]
    for (xv, yv, Z), sig, key in zip(loaded_snaps, sigmas_snaps, keys):
        ax = axs[key]
        x0, x1, y0, y1 = float(xv[0]), float(xv[-1]), float(yv[0]), float(yv[-1])
        ax.imshow(
            Z, origin="lower",
            extent=[x0, x1, y0, y1],
            vmin=0.0, vmax=1.0,
            cmap="viridis", aspect="equal", interpolation="nearest"
        )
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf"$\sigma={sig:.2f}$")

    # ---- Labels (a)–(g) ----
    for i, key in enumerate(["A", "B", "C", "D", "E", "F", "G"]):
        axs[key].text(0.02, 1.15 if key == "A" else 1.25,
                      f"({chr(ord('a') + i)})",
                      transform=axs[key].transAxes, ha="right", va="top")

    # ---- Save ----
    out = Path("2D_Results_from_csv.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out.resolve()}")

if __name__ == "__main__":
    main()
