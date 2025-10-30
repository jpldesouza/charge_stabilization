import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from sharedFunctions import compute_s_tilde, compute_kroot
import matplotlib.cm as cm
import matplotlib.colorbar as mcolorbar

# =========================
# Colors & constants
# =========================
colorsA = ['#bae4bc', '#7bccc4', '#2b8cbe']
colorsA = ['#737373', '#525252', '#252525']  # (intentionally overwriting)

ell1 = 0.1e-9
v = 0.3e-9**3

eps = 80 * 8.85e-12  # Permittivity of water, C^2/(Jm)
kB = 1.38e-23        # Boltzmann constant, J/K
T = 37.0 + 273.15    # body temperature, K
elec = 1.6e-19       # elementary charge, C
NA = 6.022e23

Nval = 50
phis0 = 150 * 6.022e23 * v

# =========================
# Derived parameters
# =========================
k_values = np.linspace(0, 2, 200)  # Example k values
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

# =========================
# Figure & axes
# =========================
fig = plt.figure(figsize=(7, 8))

x = np.linspace(-50, 50, 1000)
y = np.linspace(-50, 50, 1000)
X, Y = np.meshgrid(x, y)
fontsize = 16

gs = gridspec.GridSpec(10, 9)

# Main panel (left) and three small panels (right) + colorbar strip
ax_large = plt.subplot(gs[0:10, 0:6])
ax1 = plt.subplot(gs[0:3, 6:9])
ax2 = plt.subplot(gs[3:6, 6:9])
ax3 = plt.subplot(gs[6:9, 6:9])
ax4 = plt.subplot(gs[9, 6:9])

# Dummy ScalarMappable for colorbar
norm = plt.Normalize(vmin=-1, vmax=1)
sm = cm.ScalarMappable(cmap="viridis", norm=norm)
sm.set_array([])

# Colorbar below the three right-hand panels
cbar_ax = ax4
fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")

# Panel labels
for ax, label in zip([ax_large, ax1, ax2, ax3], ["(a)", "(b)", "(c)", "(d)"]):
    if ax == ax_large:
        ax.text(-0.06, 1.06, label, transform=ax.transAxes, fontsize=16, va="top", ha="left")
    else:
        ax.text(-0.06, 1.15, label, transform=ax.transAxes, fontsize=16, va="top", ha="left")

# Axes titles & labels
ax_large.set_title("Dispersion relation", fontsize=fontsize)
ax_large.set_xlabel(r"$\tilde{k}$", fontsize=fontsize)
ax_large.set_ylabel(r"$\tilde{s}$", fontsize=fontsize)

# Hide ticks/labels on small panels
for a in (ax1, ax2, ax3):
    a.set_xticks([])
    a.set_yticks([])
    a.set_xticklabels([])
    a.set_yticklabels([])

ax1.set_title(r"$\chi=1.5$", fontsize=fontsize)
ax2.set_title(r"$\chi=1.0$", fontsize=fontsize)
ax3.set_title(r"$\chi=0.5$", fontsize=fontsize)
ax4.set_title("$\phi_p-\phi_{p0}$ (scaled to amplitude)", fontsize=fontsize - 6)

# Reference line in main panel
ax_large.plot([0, 2], [0, 0], color='#D3D3D3', linestyle='-')

# =========================
# (b) chi = 1.5
# =========================
chi = 1.5
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chi
s_plus, s_minus = compute_s_tilde(k_values, lam, Dp, sigma, kappa0, phi0, h0)
kplus, kminus = compute_kroot(lam, sigma, kappa0, h0)

line, = ax_large.plot(k_values, s_plus, color=colorsA[2], linewidth=3, linestyle='--')
line.set_linestyle((0, (6, 1)))  # dash pattern

ax_large.scatter(kplus, 0, color=colorsA[2], s=60)
ax_large.set_xlim([0, 1.5])
ax_large.set_ylim([-0.03, 0.04])
ax_large.text(0.2, 0.03, r'(b) $\chi=1.5$', color=colorsA[2], fontsize=fontsize)

plt.tight_layout()
fig.savefig("dispersion_plot_pane1.pdf", format="pdf", bbox_inches="tight")

# Right panel (top): pattern for chi=1.5
A = (2 * np.pi) / (4 * np.max(x))  # Frequency factor
Z = 0.5 * np.cos(A * X) * np.cos(A * Y) + 0.5
contour = ax1.contourf(X, Y, Z, levels=50, cmap='viridis', vmin=0, vmax=1)
contour.set_edgecolor("face")

# =========================
# (d) chi = 0.5
# =========================
chi = 0.5
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chi
s_plus, s_minus = compute_s_tilde(k_values, lam, Dp, sigma, kappa0, phi0, h0)
line, = ax_large.plot(k_values, s_plus, color=colorsA[0], linewidth=3)
line.set_linestyle((0, (6, 1, 2, 1)))  # dash-dot pattern

ax_large.text(0.15, -0.028, r'(d) $\chi=0.5$', color=colorsA[0], fontsize=fontsize)

# Right panel (bottom): uniform field for chi=0.5
A = 2  # Frequency factor
Z = 0 * X + 0.5
contour = ax3.contourf(X, Y, Z, levels=50, cmap='viridis', vmin=0, vmax=1)
contour.set_edgecolor("face")

plt.tight_layout()

# =========================
# (c) chi = 1.0
# =========================
chi = 1.0
h0 = 1.0 / (Nval * phi0) + 1 / (1 - phi0) - 2 * chi
s_plus, s_minus = compute_s_tilde(k_values, lam, Dp, sigma, kappa0, phi0, h0)
kplus, kminus = compute_kroot(lam, sigma, kappa0, h0)

ax_large.plot(k_values, s_plus, color=colorsA[1], linewidth=3, linestyle='-')
ax_large.scatter([kminus, kplus], [0, 0], color=colorsA[1], s=60)
ax_large.text(0.5, 0.005, r'(c) $\chi=1.0$', color=colorsA[1], fontsize=fontsize)

plt.tight_layout()

# Annotation pointing to finite-wavelength instability
ax_large.annotate(
    'Finite-\nwavelength\ninstability,\n' r'$\tilde{k}_{FW}$',
    xy=(kminus, 0),
    xytext=(0.04, -0.025),
    arrowprops=dict(facecolor='black', arrowstyle='->', linewidth=2),
    fontsize=fontsize,
    color='black'
)

plt.tight_layout()

# Right panel (middle): pattern at kminus for chi=1.0
A = kminus  # Frequency factor
Z = 0.5 * np.cos(A * X) * np.cos(A * Y) + 0.5
contour = ax2.contourf(X, Y, Z, levels=50, cmap='viridis', vmin=0, vmax=1)
contour.set_edgecolor("face")

plt.tight_layout()
plt.show()
