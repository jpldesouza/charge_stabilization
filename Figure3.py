# =============================
# Imports
# =============================
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sharedFunctions import compute_s_tilde, compute_kroot
from scipy.optimize import fsolve
from scipy.optimize import root_scalar


# =============================
# Root-finding helpers for f
# =============================
def f(x, p):
    [res, phiA, chi] = f_eval(x, p)
    return res


def f_eval(x, p):
    phiAp = x
    N = p[0]
    sigma = p[1]
    phiB = p[2]
    phiBp = p[3]

    phiA = 1 / sigma * (phiBp / phiAp * (phiBp + sigma * phiB) - phiAp)
    chi = (
        -np.log((1 - phiA) / (1 - phiB))
        + (1 / N - 1 + sigma) * (phiA - phiB)
        + 2 * (phiAp - phiBp)
    ) / (phiA**2 - phiB**2)

    res = (
        1 / N * np.log(phiA / phiB)
        - np.log((1 - phiA) / (1 - phiB))
        - 2 * chi * (phiA - phiB)
        - sigma * np.log((phiAp / phiBp))
    ) / phiB**2

    return res, phiA, chi


# =============================
# Root-finding helpers for g
# =============================
def g(x, p):
    [res, phiAp, sigma] = g_eval(x, p)
    return res


def g_eval(x, p):
    phiA = np.minimum(np.abs(x), 0.9999)
    N = p[0]
    chi = p[1]
    phiB = p[2]
    phiBp = p[3]

    alpha = phiBp - 0.5 * (
        -np.log((1 - phiA) / (1 - phiB))
        - chi * (phiA**2 - phiB**2)
        + (1 / N - 1) * (phiA - phiB)
    )
    beta = 0.5 * phiB

    A = phiA**2 - 4 * beta**2
    B = 4 * phiB * phiBp - 8 * alpha * beta
    C = 4 * phiBp**2 - 4 * alpha**2

    sigma = (-B - np.sqrt(B**2 - 4 * A * C)) / (2 * A)
    if sigma < 0:
        sigma = (-B + np.sqrt(B**2 - 4 * A * C)) / (2 * A)
    sigma = np.abs(sigma)

    phiAp = np.abs(np.abs(alpha + beta * sigma) - sigma * 0.5 * phiA)

    # print(alpha)
    # print(beta)
    # print(alpha+beta*sigma)
    # print(phiAp)

    res = (
        1 / N * np.log(phiA / phiB)
        - np.log((1 - phiA) / (1 - phiB))
        - 2 * chi * (phiA - phiB)
        - sigma * np.log((phiAp / phiBp))
    ) / phiB**2

    # print("res", res)
    # print(phiA)
    # print("phiA",1/sigma*(phiBp/phiAp*(phiBp+sigma*phiB)-phiAp))
    # print("sigma",sigma)

    return res, phiAp, sigma


# =============================
# Batch root finders
# =============================
def find_roots_f(f, p_array, x0_array):
    """
    Find the root of f(x, p) = 0 for each parameter p using fsolve.

    Parameters:
        f         : function of the form f(x, p)
        p_array   : array-like of parameter values
        x0_array  : array-like of initial guesses (same length as p_array)

    Returns:
        roots     : NumPy array of root values
    """
    roots = []
    phiAvals = []
    chivals = []

    x0iter = 0
    print(p_array[0])
    print(p_array[1])
    print(p_array.shape)
    count = 0

    for p, x0 in zip(p_array, x0_array):
        wrapped_f = lambda x: f(x, p)
        count += 1
        try:
            if x0iter != 0:
                sol = fsolve(wrapped_f, x0iter, full_output=True)
                root, info, ier, _ = sol
            else:
                sol = fsolve(wrapped_f, x0, full_output=True)
                root, info, ier, _ = sol

            if ier == 1:  # Convergence success
                roots.append(root[0])
                [res, phiA, chi] = f_eval(root[0], p)
                phiAvals.append(phiA)
                chivals.append(chi)
                x0iter = root[0]
            else:
                roots.append(np.nan)
                phiAvals.append(np.nan)
                chivals.append(np.nan)
                x0iter = 0
        except Exception:
            roots.append(np.nan)
            phiAvals.append(np.nan)
            chivals.append(np.nan)

    print(np.array(roots).shape)
    print(count)
    return np.array(roots), np.array(phiAvals), np.array(chivals)


def find_roots_g(g, p_array, x0_array):
    """
    Find the root of f(x, p) = 0 for each parameter p using fsolve.

    Parameters:
        f         : function of the form f(x, p)
        p_array   : array-like of parameter values
        x0_array  : array-like of initial guesses (same length as p_array)

    Returns:
        roots     : NumPy array of root values
    """
    roots = []
    phiApvals = []
    sigmavals = []

    x0iter = 0
    for p, x0 in zip(p_array, x0_array):
        wrapped_g = lambda x: g(x, p)
        # try:
        if x0iter != 0:
            sol = fsolve(wrapped_g, x0iter, full_output=True)
            root, info, ier, _ = sol
        else:
            sol = fsolve(wrapped_g, x0, full_output=True)
            root, info, ier, _ = sol

        if ier == 1:  # Convergence success
            roots.append(root[0])
            [res, phiAp, sigma] = g_eval(root[0], p)
            phiApvals.append(phiAp)
            sigmavals.append(sigma)
            x0iter = root[0]
        else:
            roots.append(np.nan)
            phiApvals.append(np.nan)
            sigmavals.append(np.nan)
            x0iter = 0
        # except Exception:
        #     roots.append(np.nan)
        #     phiApvals.append(np.nan)
        #     sigmavals.append(np.nan)
        #     x0iter = 0

    return np.array(roots), np.array(phiApvals), np.array(sigmavals)


# =============================
# Utility
# =============================
def construct_p_array(Nval, sigma, phi0, phis0):
    # Identify which input is an array (assumes only one input is an array)
    inputs = [Nval, sigma, phi0, phis0]
    array_likes = [inp for inp in inputs if isinstance(inp, np.ndarray)]

    if not array_likes:
        # All are scalars
        return np.array([[Nval, sigma, phi0, phis0]])
    # elif len(array_likes) > 1:
    #     raise ValueError("Only one input can be an array; the others must be scalars.")

    array_ref = array_likes[0]
    p_array = np.column_stack(
        [
            np.full_like(array_ref, Nval),
            np.full_like(array_ref, sigma),
            np.full_like(array_ref, phi0),
            np.full_like(array_ref, phis0),
        ]
    )
    return p_array


# =============================
# Globals & baseline params
# =============================
colorsA = ['#bae4bc', '#7bccc4', '#2b8cbe']
fontsize = 16

# Set parameters
ell1 = 0.1e-9
v = 0.3e-9**3
eps = 80 * 8.85e-12  # Permittivity of water, C^2/(Jm)
kB = 1.38e-23  # Boltzmann constant, J/K
T = 37.0 + 273.15  # body temperature, K
elec = 1.6e-19  # elementary charge, C
NA = 6.022e23

Nval = 50
phis0 = 150 * 6.022e23 * v
print(phis0)

lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nval)
sigma = 0.15
phi0 = 1 / (1 + np.sqrt(Nval))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

chival = 1.0
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chival
sig_u = (-h0 * phi0 + np.sqrt(h0**2 * phi0**2 - 8 * h0 * phis0)) / 2
sig_s = np.min(
    [(2 * phis0 - h0 * lam**2) / (2 * lam - phi0), (-h0 * lam**2 - 2 * phis0) / phi0]
)


# =============================
# Figure & grid
# =============================
fig = plt.figure(figsize=(5, 8))
gs = gridspec.GridSpec(5, 2, figure=fig, height_ratios=[1, 1, 1, 1, 1])

# Large top panel (2 rows x 2 cols)
ax_large = fig.add_subplot(gs[:2, :2])

# Six small panels
ax11 = fig.add_subplot(gs[2, 0])
ax12 = fig.add_subplot(gs[2, 1])
ax21 = fig.add_subplot(gs[3, 0])
ax22 = fig.add_subplot(gs[3, 1])
ax31 = fig.add_subplot(gs[4, 0])
ax32 = fig.add_subplot(gs[4, 1])

# Collect all axes & labels
axes = [ax_large, ax11, ax21, ax31, ax12, ax22, ax32]
labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]

# Add panel labels
for ax, label in zip(axes, labels):
    if ax == ax_large:
        txt = ax.text(
            -0.07, 1.12, label, transform=ax.transAxes, fontsize=12, va="top", ha="left", clip_on=False
        )
    else:
        txt = ax.text(
            -0.05, 1.3, label, transform=ax.transAxes, fontsize=10, va="top", ha="left", clip_on=False
        )
    txt.set_in_layout(False)


# =============================
# (a) Chi vs sigma (main panel)
# =============================
# Set parameters
Nval = 50
phis0 = 150 * 6.022e23 * v
sigma = 0.15
phi0 = 0.5 / (1 + np.sqrt(Nval))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)
chic = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0)

# Grid
sigma_vals = np.linspace(0, 0.3, 800)
chi_vals = np.linspace(0.5, 2, 800)
SIG, CHI = np.meshgrid(sigma_vals, chi_vals)

kappa0 = 2 * phis0 + SIG * phi0
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * CHI
kplus, kminus = compute_kroot(lam, SIG, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 200
kminus[kminus < kmin] = kmin

ax_large.contourf(SIG, CHI, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax_large.contourf(
    SIG, CHI, 2 * np.pi / kminus, levels=200, cmap='viridis', vmin=0, vmax=200
)
contour.set_edgecolor("face")
cbar = fig.colorbar(contour, ax=ax_large, ticks=[40, 120, 200])

kappa0 = 2 * phis0 + sigma_vals * phi0
chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma_vals**2 / (2 * kappa0)
chi_s = (
    0.5 / (Nval * phi0)
    + 0.5 / (1 - phi0)
    + np.maximum(-kappa0 / (2 * lam**2) + sigma_vals / lam, kappa0 / (2 * lam**2))
)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) - kappa0 / (2 * lam**2) + sigma_vals / lam

sigma_int = 2 * phis0 / (lam - phi0)

# chi_int = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma_int ** 2 / (2 * (2*phis0+sigma_int*phi0))
chi_int = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + phis0 / (lam**2 - phi0 * lam)

print(sigma_int)
print(phis0)
print(lam)
# print(adfad)

h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chi_vals
sig_u = (-h0 * phi0 + np.sqrt(h0**2 * phi0**2 - 8 * h0 * phis0)) / 2
sig_s = np.min(
    [(2 * phis0 - h0 * lam**2) / (2 * lam - phi0), (-h0 * lam**2 - 2 * phis0) / phi0], axis=0
)

check_us = chi_u < chi_s
# chi_u[check_us]=np.nan
chi_s[check_us] = np.nan

ax_large.plot(sigma_vals, chi_u, linewidth=3, color='#a50f15', linestyle='--')
ax_large.plot(sigma_vals, chi_s, linewidth=3, color='#a50f15')
ax_large.scatter(sigma_int, chi_int, color='#a50f15', s=100)
# ax_large.plot(sig_u, chi_vals, linewidth=3, color='k', linestyle='--')
# ax_large.plot(sig_s, chi_vals, linewidth=3,  color='k')

# Binodal
sigma_array = np.concatenate([np.logspace(-8, -2, 1000), np.linspace(0.01, 1, 2000)])
p_array = construct_p_array(Nval, sigma_array, phi0, phis0)
phic = 1 / (1 + np.sqrt(Nval))
phiAguess = phic - phi0 + phic
phiBp = phis0
phiB = phi0
phiAp = (
    -sigma_array * phiAguess
    + np.sqrt((sigma_array * phiAguess) ** 2 + 4 * phiBp * (phiBp + sigma_array * phiB))
) / 2
x0_array = phiAp
roots, phiAvals_bin, chivals_bin = find_roots_f(f, p_array, x0_array)

phiAp_guess_baseline = np.interp(0.15, sigma_array, roots)
phiA_guess_baseline = np.interp(0.15, sigma_array, phiAvals_bin)

ax_large.plot(sigma_array, chivals_bin, linewidth=2, color='#ef6548', linestyle='-.')

ax_large.set_xlim([0, max(sigma_vals)])
ax_large.set_ylim([0.5, max(chi_vals)])
ax_large.set_xlabel(r'$\sigma$', fontsize=fontsize)
ax_large.set_ylabel(r'$\chi$', fontsize=fontsize)
ax_large.text(0.01, 1.2, 'Unstable', color='black', fontsize=fontsize)
ax_large.text(0.15, 0.6, 'Stable', color='black', fontsize=fontsize)
ax_large.text(
    0.18, 1.4, 'Finite-\nwavelength\ninstability', color='white', fontsize=fontsize - 6, rotation=20
)

fontsize = 12


# =============================
# (b) Chi vs N (ax11)
# =============================
# Grid
Nvals = np.linspace(1, 500, 500)
chi_vals = np.linspace(0.5, 2, 200)
NVALS, CHI = np.meshgrid(Nvals, chi_vals)

Nval = 50
phis0 = 150 * 6.022e23 * v
lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nvals)
sigma = 0.15
phi0 = 0.5 / (1 + np.sqrt(Nvals))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

kappa0 = 2 * phis0 + sigma * phi0
h0 = 1.0 / (NVALS * phi0) + 1 / (1 - phi0) - 2 * CHI
kplus, kminus = compute_kroot(lam, sigma, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 100
kminus[kminus < kmin] = kmin

ax11.contourf(NVALS, CHI, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax11.contourf(
    NVALS, CHI, 2 * np.pi / kminus, levels=100, cmap='viridis', vmin=0, vmax=100
)
contour.set_edgecolor("face")

kappa0 = 2 * phis0 + sigma * phi0
chi_u = 0.5 / (Nvals * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = (
    0.5 / (Nvals * phi0)
    + 0.5 / (1 - phi0)
    + np.maximum(-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2))
)

check_us = chi_u < chi_s
# chi_u[check_us]=np.nan
chi_s[check_us] = np.nan
chi_no_charge = 0.5 / (Nvals * phi0) + 0.5 / (1 - phi0)

ax11.plot(Nvals, chi_u, linewidth=1, color='#a50f15', linestyle='--')
ax11.plot(Nvals, chi_s, linewidth=1, color='#a50f15')
ax11.plot(Nvals, chi_no_charge, linewidth=1, color='black', linestyle='-')

# Binodal
N_array = Nvals
p_array = construct_p_array(N_array, sigma, phi0, phis0)
phic = 1 / (1 + np.sqrt(N_array))
phiAguess = phic - phi0 + phic
phiBp = phis0
phiB = phi0
phiAp = (
    -sigma * phiAguess + np.sqrt((sigma * phiAguess) ** 2 + 4 * phiBp * (phiBp + sigma * phiB))
) / 2
x0_array = phiAp
roots, phiAvals_bin, chivals_bin = find_roots_f(f, p_array, x0_array)
ax11.plot(N_array, chivals_bin, linewidth=1, color='#ef6548', linestyle='-.')

ax11.set_xlim([0, np.max(Nvals)])
ax11.set_ylim([0.5, np.max(chi_vals)])
ax11.set_xlabel(r'$N$', fontsize=fontsize)
ax11.set_ylabel(r'$\chi$', fontsize=fontsize)


# =============================
# (c) sigma vs N (ax12)
# =============================
Nvals = np.flip(np.linspace(7, 500, 500))

Nval = 50
phis0 = 150 * 6.022e23 * v
lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nval)
sigma = 0.15
chi = 1.0
phi0 = 0.5 / (1 + np.sqrt(Nvals))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

NVALS, SIG = np.meshgrid(Nvals, sigma_vals)

kappa0 = 2 * phis0 + SIG * phi0
h0 = 1.0 / (NVALS * phi0) + 1 / (1 - phi0) - 2 * chi
kplus, kminus = compute_kroot(lam, SIG, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 100
kminus[kminus < kmin] = kmin

ax12.contourf(NVALS, SIG, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax12.contourf(
    NVALS, SIG, 2 * np.pi / kminus, levels=100, cmap='viridis', vmin=0, vmax=100
)
contour.set_edgecolor("face")

h0 = 1.0 / (Nvals * phi0) + 1 / (1 - phi0) - 2 * chi
sig_u = (-h0 * phi0 + np.sqrt(h0**2 * phi0**2 - 8 * h0 * phis0)) / 2
sig_s = np.minimum(
    (2 * phis0 - h0 * lam**2) / (2 * lam - phi0), (-h0 * lam**2 - 2 * phis0) / phi0
)

check_us = sig_u > sig_s
# chi_u[check_us]=np.nan
sig_s[check_us] = np.nan

ax12.plot(Nvals, sig_u, linewidth=1, color='#a50f15', linestyle='--')
ax12.plot(Nvals, sig_s, linewidth=1, color='#a50f15')

# Binodal
N_array = Nvals
p_array = construct_p_array(N_array, chi, phi0, phis0)
phic = 1 / (1 + np.sqrt(N_array))
phiAguess = 2 * phic - phi0
phiBp = phis0
phiB = phi0
x0_array = Nvals**0 * phiA_guess_baseline * 0 + phiA_guess_baseline
roots, phiApvals_bin, sigmavals_bin = find_roots_g(g, p_array, x0_array)
ax12.plot(N_array, sigmavals_bin, linewidth=1, color='#ef6548', linestyle='-.')

ax12.set_xlim([0, np.max(N_array)])
ax12.set_ylim([0, 0.3])
ax12.set_xlabel(r'$N$', fontsize=fontsize)
ax12.set_ylabel(r'$\sigma$', fontsize=fontsize)


# =============================
# (d) Chi vs phi0 (ax21)
# =============================
Nval = 50
phis0 = 150 * 6.022e23 * v
lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nval)
sigma = 0.15
phi0 = 0.5 / (1 + np.sqrt(Nval))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

phi0vals = np.flip(
    np.concatenate([np.logspace(-10, -1, 1000), np.linspace(0, 0.11, 1600)])
)
chi_vals = np.linspace(0.5, 2, 400)
PHI0VALS, CHI = np.meshgrid(phi0vals, chi_vals)

kappa0 = 2 * phis0 + sigma * PHI0VALS
h0 = 1.0 / (Nval * PHI0VALS) + 1 / (1 - PHI0VALS) - 2 * CHI
kplus, kminus = compute_kroot(lam, sigma, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 100
kminus[kminus < kmin] = kmin

ax21.contourf(PHI0VALS, CHI, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax21.contourf(
    PHI0VALS, CHI, 2 * np.pi / kminus, levels=100, cmap='viridis', vmin=0, vmax=100
)
contour.set_edgecolor("face")

kappa0 = 2 * phis0 + sigma * phi0vals
chi_u = 0.5 / (Nval * phi0vals) + 0.5 / (1 - phi0vals) + sigma**2 / (2 * kappa0)
chi_s = (
    0.5 / (Nval * phi0vals)
    + 0.5 / (1 - phi0vals)
    + np.maximum(-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2))
)
chi_no_charge = 0.5 / (Nval * phi0vals) + 0.5 / (1 - phi0vals)

check_us = chi_u < chi_s
# chi_u[check_us]=np.nan
chi_s[check_us] = np.nan

ax21.plot(phi0vals, chi_u, linewidth=1, color='#a50f15', linestyle='--')
ax21.plot(phi0vals, chi_s, linewidth=1, color='#a50f15')
ax21.plot(phi0vals, chi_no_charge, linewidth=1, color='black', linestyle='-')

# Binodal
p_array = construct_p_array(Nval, sigma, phi0vals, phis0)
phic = 1 / (1 + np.sqrt(Nval))
phiAguess = phi0vals * 0
phiAguess[phi0vals < phic] = phic - phi0vals[phi0vals < phic] + phic
phiAguess[phi0vals > phic] = -phi0vals[phi0vals > phic] + phic + phic
phiBp = phis0
phiB = phi0vals
phiAp = (-sigma * phiAguess + np.sqrt((sigma * phiAguess) ** 2 + 4 * phiBp * (phiBp + sigma * phiB))) / 2
x0_array = phi0vals * 0 + phiAp_guess_baseline
roots, phiAvals_bin, chivals_bin = find_roots_f(f, p_array, x0_array)
ax21.plot(phi0vals, chivals_bin, linewidth=1, color='#ef6548', linestyle='-.')

ax21.set_xlim([0, 0.1])
ax21.set_ylim([0.5, 2])
ax21.set_xlabel(r'$\phi_{p0}$', fontsize=fontsize)
ax21.set_ylabel(r'$\chi$', fontsize=fontsize)


# =============================
# (e) sigma vs phi0 (ax22)
# =============================
Nval = 100
phis0 = 150 * 6.022e23 * v
lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nval)
sigma = 0.15
chi = 1.0
phi0 = 0.5 / (1 + np.sqrt(Nval))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

PHI0VALS, SIG = np.meshgrid(phi0vals, sigma_vals)

kappa0 = 2 * phis0 + SIG * PHI0VALS
h0 = 1.0 / (Nval * PHI0VALS) + 1 / (1 - PHI0VALS) - 2 * chi
kplus, kminus = compute_kroot(lam, SIG, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 100
kminus[kminus < kmin] = kmin

ax22.contourf(PHI0VALS, SIG, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax22.contourf(
    PHI0VALS, SIG, 2 * np.pi / kminus, levels=100, cmap='viridis', vmin=0, vmax=100
)
contour.set_edgecolor("face")

h0 = 1.0 / (Nval * phi0vals) + 1 / (1 - phi0vals) - 2 * chi
sig_u = (-h0 * phi0vals + np.sqrt(h0**2 * phi0vals**2 - 8 * h0 * phis0)) / 2
sig_s = np.minimum(
    (2 * phis0 - h0 * lam**2) / (2 * lam - phi0vals), (-h0 * lam**2 - 2 * phis0) / phi0vals
)

check_us = sig_u > sig_s
# chi_u[check_us]=np.nan
sig_s[check_us] = np.nan

ax22.plot(phi0vals, sig_u, linewidth=1, color='#a50f15', linestyle='--')
ax22.plot(phi0vals, sig_s, linewidth=1, color='#a50f15')

# Binodal
p_array = construct_p_array(Nval, chi, phi0vals, phis0)
phic = 1 / (1 + np.sqrt(Nval))
phiAguess = 2 * phic - phi0vals
phiBp = phis0
phiB = phi0
x0_array = phi0vals * 0 + phiA_guess_baseline
roots, phiApvals_bin, sigmavals_bin = find_roots_g(g, p_array, x0_array)
ax22.plot(phi0vals, sigmavals_bin, linewidth=1, color='#ef6548', linestyle='-.')

ax22.set_xlim([0, 0.1])
ax22.set_ylim([0, 0.3])
ax22.set_xlabel(r'$\phi_{p0}$', fontsize=fontsize)
ax22.set_ylabel(r'$\sigma$', fontsize=fontsize)


# =============================
# (f) Chi vs phis0 (ax31)
# =============================
Nval = 50
phis0 = 150 * 6.022e23 * v
lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nval)
sigma = 0.15
phi0 = 0.5 / (1 + np.sqrt(Nval))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

phisvals = np.flip(np.linspace(0, 0.01, 3200))
chi_vals = np.linspace(0.5, 1.5, 400)
PHISVALS, CHI = np.meshgrid(phisvals, chi_vals)

kappa0 = 2 * PHISVALS + sigma * phi0
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * CHI
kplus, kminus = compute_kroot(lam, sigma, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 100
kminus[kminus < kmin] = kmin

ax31.contourf(PHISVALS, CHI, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax31.contourf(
    PHISVALS, CHI, 2 * np.pi / kminus, levels=100, cmap='viridis', vmin=0, vmax=100
)
contour.set_edgecolor("face")

kappa0 = 2 * phisvals + sigma * phi0
chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = (
    0.5 / (Nval * phi0)
    + 0.5 / (1 - phi0)
    + np.maximum(-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2))
)

check_us = chi_u < chi_s
# chi_u[check_us]=np.nan
chi_s[check_us] = np.nan

chi_no_charge = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + 0.0 * phisvals

ax31.plot(phisvals, chi_u, linewidth=1, color='#a50f15', linestyle='--')
ax31.plot(phisvals, chi_s, linewidth=1, color='#a50f15')
ax31.plot(phisvals, chi_no_charge, linewidth=1, color='black', linestyle='-')

# Binodal
phisvals_replacement = np.concatenate(
    ((np.arange(0.002, 0.0100, 0.00001)), np.flip(np.arange(0.00, 0.02, 0.00001)))
)
# phisvals_replacement = (np.arange(0.00,0.010001, 0.00001))
p_array = construct_p_array(Nval, sigma, phi0, phisvals_replacement)
phic = 1 / (1 + np.sqrt(Nval))
x0_array = phisvals_replacement * 0 + phiAp_guess_baseline
roots, phiAvals_bin, chivals_bin = find_roots_f(f, p_array, x0_array)
ax31.plot(
    phisvals_replacement[~np.isnan(chivals_bin)],
    chivals_bin[~np.isnan(chivals_bin)],
    linewidth=1,
    color='#ef6548',
    linestyle='-.',
)
print(phisvals)
print(chivals_bin)

ax31.set_xlim([0, 0.01])
ax31.set_ylim([0.5, 1.5])
ax31.set_xticks([0, 0.005, 0.01])
ax31.set_xlabel(r'$\phi_{s0}$', fontsize=fontsize)
ax31.set_ylabel(r'$\chi$', fontsize=fontsize)


# =============================
# (g) sigma vs phis0 (ax32)
# =============================
Nval = 50
phis0 = 150 * 6.022e23 * v
lam = np.sqrt(eps * kB * T * v / elec**2) / ell1
Dp = 1.0 / np.sqrt(Nval)
sigma = 0.15
chi = 1.0
phi0 = 0.5 / (1 + np.sqrt(Nval))
kappa0 = 2 * phis0 + sigma * phi0

chi_u = 0.5 + sigma**2 / (4 * phis0)
chi_s = 0.5 + (sigma / lam) - (phis0 / lam**2)

chi_u = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + sigma**2 / (2 * kappa0)
chi_s = 0.5 / (Nval * phi0) + 0.5 / (1 - phi0) + np.max(
    [-kappa0 / (2 * lam**2) + sigma / lam, kappa0 / (2 * lam**2)]
)

PHISVALS, SIG = np.meshgrid(phisvals, sigma_vals)

kappa0 = 2 * PHISVALS + SIG * phi0
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chi
kplus, kminus = compute_kroot(lam, SIG, kappa0, h0)
unstable_modes = np.logical_and(~np.isnan(kplus), np.isnan(kminus))
kmin = (2 * np.pi) / 100
kminus[kminus < kmin] = kmin

ax32.contourf(PHISVALS, SIG, unstable_modes, levels=1, colors=['white', 'gray'], alpha=0.5)
contour = ax32.contourf(
    PHISVALS, SIG, 2 * np.pi / kminus, levels=100, cmap='viridis', vmin=0, vmax=100
)
contour.set_edgecolor("face")

h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chi
sig_u = (-h0 * phi0 + np.sqrt(h0**2 * phi0**2 - 8 * h0 * phisvals)) / 2
sig_s = np.minimum(
    (2 * phisvals - h0 * lam**2) / (2 * lam - phi0), (-h0 * lam**2 - 2 * phisvals) / phi0
)

check_us = sig_u > sig_s
# chi_u[check_us]=np.nan
sig_s[check_us] = np.nan

ax32.plot(phisvals, sig_u, linewidth=1, color='#a50f15', linestyle='--')
ax32.plot(phisvals, sig_s, linewidth=1, color='#a50f15')

# Binodal
p_array = construct_p_array(Nval, chi, phi0, phisvals)
phic = 1 / (1 + np.sqrt(Nval))
phiAguess = 2 * phic - phi0vals
phiBp = phisvals
phiB = phi0
x0_array = phisvals * 0 + phiA_guess_baseline
roots, phiApvals_bin, sigmavals_bin = find_roots_g(g, p_array, x0_array)
ax32.plot(phisvals, sigmavals_bin, linewidth=1, color='#ef6548', linestyle='-.')

ax32.set_xlim([0, 0.01])
ax32.set_ylim([0, 0.3])
ax32.set_xticks([0, 0.005, 0.01])
ax32.set_xlabel(r'$\phi_{s0}$', fontsize=fontsize)
ax32.set_ylabel(r'$\sigma$', fontsize=fontsize)


# =============================
# Title & render
# =============================
# ax_large.plot(x, y, linestyle='--', linewidth=5, color='#2171b5')  # Dashed line
ax_large.set_title(r"Stabilized wavelength, $2\pi/\tilde{k}_\mathrm{FW}$", fontsize=fontsize)

plt.tight_layout()
plt.show()
