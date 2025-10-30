# protein_charge_hist.py
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ────────────────────────────────────────────────────────────────────────────────
# Configuration & constants
# ────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PhysParams:
    eps: float = 80 * 8.85e-12          # Permittivity of water (C^2/(J·m))
    kB: float = 1.38e-23                # Boltzmann constant (J/K)
    T: float = 37.0 + 273.15            # Temperature (K)
    elec: float = 1.6e-19               # Elementary charge (C)
    v: float = 0.3e-9**3                # Length scale (m)
    ell1: float = 0.1e-9                # Screening length (m)

    def lambda_Bjerrum(self) -> float:
        """Convenience; not used directly but kept for clarity."""
        return self.elec**2 / (4 * math.pi * self.eps * self.kB * self.T)

    def lam(self) -> float:
        """λ used in chi_s."""
        return math.sqrt(self.eps * self.kB * self.T * self.v / self.elec**2) / self.ell1


# EMBOSS pKa values (module-level constant)
_PKA = {
    "C_term": 3.6, "N_term": 8.6,
    "D": 3.9, "E": 4.1, "H": 6.5,
    "C": 8.5, "Y": 10.1, "K": 10.8, "R": 12.5,
}

# ────────────────────────────────────────────────────────────────────────────────
# I/O
# ────────────────────────────────────────────────────────────────────────────────

def read_keys_and_sequences_xlsx(file_path: str, sheet_name: int | str = 0):
    # usecols selects column B and H by Excel position
    df = pd.read_excel(file_path, sheet_name=sheet_name, usecols="B,H", header=None, dtype=str)
    df = df.dropna()

    keys = df.iloc[:, 0].astype(str).str.strip().tolist()
    sequences = df.iloc[:, 1].astype(str).str.strip().tolist()
    return keys, sequences


# ────────────────────────────────────────────────────────────────────────────────
# Chemistry / charge
# ────────────────────────────────────────────────────────────────────────────────

def calculate_charge(sequence: str, pH: float = 7.0) -> Tuple[float, float, float]:
    """
    Net charge at a given pH using EMBOSS pKa values.
    Returns (total_charge, total_positive, total_negative).
    """
    seq = sequence.upper()
    aa_counts = {aa: seq.count(aa) for aa in "DEHCKYR"}

    # Henderson–Hasselbalch forms
    neg = sum(aa_counts[aa] / (1 + 10 ** (_PKA[aa] - pH)) for aa in "DECY")
    pos = sum(aa_counts[aa] / (1 + 10 ** (pH - _PKA[aa])) for aa in "HKR")

    n_term = 1 / (1 + 10 ** (pH - _PKA["N_term"]))
    c_term = 1 / (1 + 10 ** (_PKA["C_term"] - pH))

    total = pos + n_term - (neg + c_term)
    return total, pos + n_term, -(neg + c_term)


# ────────────────────────────────────────────────────────────────────────────────
# Analysis
# ────────────────────────────────────────────────────────────────────────────────

def compute_for_sequences(
    pH: float,
    keys: Iterable[str],
    sequences: Iterable[str],
    phis0: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute sigma, chi_u, chi_s for each (key, sequence).
    Returns arrays (sigma_col_all, chi_u_filtered, chi_s_filtered, key_col_filtered)
    where the chi arrays include only items with chi_u > chi_s (matching your original filter).
    """
    sigma_all: List[float] = []
    chi_u_f: List[float] = []
    chi_s_f: List[float] = []
    key_f: List[str] = []

    for key, seq in zip(keys, sequences):
        charge, _, _ = calculate_charge(seq, pH=pH)
        L = len(seq)
        if L == 0:
            continue
        sigma = abs(charge / L)
        sigma_all.append(sigma)

        chi_u = 0.5 + (sigma ** 2) / (4 * phis0)
        # Your chosen branch for chi_s:
        chi_s = 0.5 + max(-phis0 / lam**2 + sigma / lam, phis0 / lam**2)
        key_f.append(str(key))
        if chi_u > chi_s:
            chi_u_f.append(chi_u)
            chi_s_f.append(chi_s)

    return (
        np.asarray(sigma_all, dtype=float),
        np.asarray(chi_u_f, dtype=float),
        np.asarray(chi_s_f, dtype=float),
        np.asarray(key_f, dtype=object),
    )


def iqr_clean(values: np.ndarray, whisker: float = 1.5) -> Tuple[np.ndarray, float, float, float, float]:
    """
    IQR-based outlier removal. Returns (clean, q1, q3, lo, hi).
    """
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return x, np.nan, np.nan, np.nan, np.nan

    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - whisker * iqr, q3 + whisker * iqr
    clean = x[(x >= lo) & (x <= hi)]
    return clean, q1, q3, lo, hi


# ────────────────────────────────────────────────────────────────────────────────
# Plotting
# ────────────────────────────────────────────────────────────────────────────────

def plot_sigma_hist(
    sigmas: np.ndarray,
    sigma_c: float = 0.009,
    title: str = "Phase separating proteins",
    fontsize: int = 14,
    outpath: str | None = "protein_charge.pdf",
) -> None:
    clean, *_ = iqr_clean(sigmas)
    med = float(np.median(clean)) if clean.size else np.nan

    fig = plt.figure(figsize=(4, 3))
    ax = plt.gca()
    ax.hist(clean, bins=40, color="#2b8cbe", alpha=0.5, edgecolor="none", label=f"n={clean.size}")

    if np.isfinite(med):
        ax.axvline(med, linestyle="--", linewidth=2, color="gray", label=f"median = {med:.3g}")
        ax.text(
            med - 0.0025, ax.get_ylim()[1] * 0.95, "median",
            ha="center", va="top", fontsize=10, rotation=90, color="gray"
        )

    ax.axvline(sigma_c, linestyle=":", linewidth=2, color="k")
    ax.text(
        sigma_c - 0.0025, ax.get_ylim()[1] * 0.30, r"$\sigma_c$",
        ha="center", va="top", fontsize=12, color="black", rotation=90
    )

    ax.set_xlabel(r"Net charge fraction, $|\sigma_\text{pred}|$", fontsize=fontsize)
    ax.set_ylabel("Count", fontsize=fontsize)
    ax.set_title(title, fontsize=fontsize)
    ax.set_xlim(left=0)
    # ax.patch.set_alpha(0.0)

    fig.tight_layout()
    fig.patch.set_alpha(0.0)
    if outpath:
        fig.savefig(outpath, format="pdf", bbox_inches="tight")
    plt.show()


# ────────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # Inputs
    file_path = "LLPS_Drivers.xlsx"
    sheet_name = "ExclusiveDrivers"
    pH = 7.0

    # Read data
    keys, sequences = read_keys_and_sequences_xlsx(file_path, sheet_name)

    # Physical parameters
    phys = PhysParams()
    lam = phys.lam()
    phis0 = 150 * 6.022e23 * phys.v  # 150 mM ~ 150 * N_A * volume scale

    # Compute
    sigma_col, chi_u_col, chi_s_col, key_col = compute_for_sequences(pH, keys, sequences, phis0, lam)

    print("selected charge fraction TPX2:", sigma_col[key_col == "Q6NUF4"])  # TPX2
    print("selected charge fraction FUS:", sigma_col[key_col == "K7DPS7"])
    print("selected charge fraction hnRNPA1:", sigma_col[key_col == "P09651"])
    print("selected charge fraction PGL3:", sigma_col[key_col == "G5EBV6"])
    print("selected charge fraction NPM1:", sigma_col[key_col == "Q61937"])
    print("selected charge fraction Synapsin-1:", sigma_col[key_col == "P17600"])
    print("selected charge fraction BUGZ", sigma_col[key_col == "O43670"])


    # Plot
    plot_sigma_hist(sigma_col, sigma_c=0.009, outpath="protein_charge.pdf")


if __name__ == "__main__":
    main()
