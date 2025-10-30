import matplotlib.pyplot as plt
import numpy as np


# =========================
# Functions
# =========================
def create_limited_angle_random_walk_polymers(
    num_polymers,
    num_steps,
    step_size,
    box_size,
    max_angle_degrees,
    centered,
    patterned,
):
    """Create random-walk polymers with a limited turning angle."""
    polymers = []
    max_angle = np.radians(max_angle_degrees)
    Lbox = np.sqrt(box_size**2 / num_polymers)
    pol_row = round(np.sqrt(num_polymers))

    for i in range(num_polymers):
        if not patterned and not centered:
            x, y = [np.random.uniform(-box_size / 2, box_size / 2)], [
                np.random.uniform(-box_size / 2, box_size / 2)
            ]
            angle = np.random.uniform(0, np.pi)
            xbox = np.mod(i, pol_row) * Lbox - box_size / 2
            ybox = np.floor(i / pol_row) * Lbox - box_size / 2
            x, y = [np.random.uniform(-box_size / 2, box_size / 2)], [
                np.random.uniform(-box_size / 2, box_size / 2)
            ]
            x, y = [xbox], [ybox]

        elif patterned and not centered:
            num_nuclei = 9
            nuc_idx = round(i / num_polymers * num_nuclei)
            Lnucbox = np.sqrt(box_size**2 / num_nuclei * 1)
            nuclrow = round(np.sqrt(num_nuclei))
            angle = np.random.uniform(0, np.pi)
            xbox = (
                np.mod(nuc_idx, nuclrow) * Lnucbox
                - box_size / 2 * 1.1
                + Lnucbox / 2 * np.random.uniform(1, 1.5)
            )
            ybox = (
                np.floor(nuc_idx / nuclrow) * Lnucbox
                - box_size / 2 * 1.1
                + Lnucbox / 2 * np.random.uniform(1, 1.5)
            )
            theta = np.pi / 100
            rot_matrix = np.array(
                [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
            )
            [xbox, ybox] = rot_matrix @ [xbox, ybox]
            x, y = [xbox], [ybox]

        else:
            x, y = 0.0, 0.0
            angle = 0.0

        delta_angle_old = 0
        t = np.linspace(0, num_steps - 1, num_steps)
        xt = t
        yt = 5.0 * np.cos(1.5 * 2 * np.pi * t / num_steps)
        xt = x + t * np.cos(angle) - yt * np.sin(angle)
        yt = y + t * np.sin(angle) + yt * np.cos(angle)

        if not centered:
            for i in range(num_steps - 1):
                delta_angle = np.random.uniform(-max_angle, max_angle)
                angle = angle + delta_angle
                x.append(x[-1] + step_size * np.cos(angle))
                y.append(y[-1] + step_size * np.sin(angle))
            x = np.asarray(x)
            y = np.asarray(y)
            polymers.append(((0.6 * xt + 0.4 * x), (0.6 * yt + 0.4 * y)))
        else:
            polymers.append((xt, yt))

    return polymers


def add_polymers(polymers, color, ax):
    """Add polymers to a plot with a black outline."""
    for x, y in polymers:
        ax.plot(x, y, color="black", solid_capstyle="round", lw=line_width + 0.5)
        ax.plot(x, y, color=color, solid_capstyle="round", lw=line_width)


# =========================
# Parameters
# =========================
num_large_polymers = 50
num_small_polymers = 50
large_length = 40
small_length = 10
box_size = 200
line_width = 5
step_size = 1  # Step size for the random walk
max_angle_degrees = 45  # Maximum change in angle per step in degrees

centered = 0
patterned = 0

# =========================
# Polymer generation
# =========================
large_polymers = create_limited_angle_random_walk_polymers(
    num_large_polymers,
    large_length,
    step_size,
    box_size,
    max_angle_degrees,
    centered,
    patterned,
)

centered = 1
patterned = 0
test_polymer = create_limited_angle_random_walk_polymers(
    num_large_polymers,
    large_length,
    step_size,
    box_size,
    max_angle_degrees,
    centered,
    patterned,
)

centered = 0
patterned = 1
patterned_polymers = create_limited_angle_random_walk_polymers(
    num_large_polymers,
    large_length,
    step_size,
    box_size,
    max_angle_degrees,
    centered,
    patterned,
)

centered = 0
patterned = 0
coarsened_polymers = create_limited_angle_random_walk_polymers(
    num_large_polymers,
    large_length,
    step_size,
    box_size / 3,
    max_angle_degrees,
    centered,
    patterned,
)

colors = ["#ccebc5", "#a8ddb5", "#7bccc4", "#43a2ca", "#0868ac"]

# =========================
# Figure & axes
# =========================
fig = plt.figure(figsize=(10, 9), layout="constrained")
spec = fig.add_gridspec(12, 12)

ax1 = fig.add_subplot(spec[0:6, 0:6])
ax2 = fig.add_subplot(spec[0:6, 6:12])
ax3 = fig.add_subplot(spec[6:12, 0:6])
ax4 = fig.add_subplot(spec[6:12, 6:12])

# Panel labels
for ax, label in zip([ax1, ax2, ax3, ax4], ["(a)", "(b)", "(c)", "(d)"]):
    ax.text(-0.06, 1.06, label, transform=ax.transAxes, fontsize=16, va="top", ha="left")

# =========================
# Components panel (ax1)
# =========================
n_cat = num_large_polymers
n_an = num_large_polymers

x_cat, y_cat = (
    np.random.uniform(-box_size / 2, box_size / 2, n_cat),
    np.random.uniform(-box_size / 2, box_size / 2, n_cat),
)
x_an, y_an = (
    np.random.uniform(-box_size / 2, box_size / 2, n_cat),
    np.random.uniform(-box_size / 2, box_size / 2, n_cat),
)

background_color = "#e0f3f8"
polymer_color = "#f46d43"
cat_color = "#d53e4f"
an_color = "#3288bd"

fraction_plus = 0.15
fraction_minus = 0.05

num_plus_indices = int(len(test_polymer[0][0][:]) * fraction_plus)
plus_indices = np.random.choice(len(test_polymer[0][0][:]), num_plus_indices, replace=False)

num_minus_indices = int(len(test_polymer[0][0][:]) * fraction_minus)
minus_indices = np.random.choice(len(test_polymer[0][0][:]), num_minus_indices, replace=False)

line_width = 15
add_polymers(test_polymer, polymer_color, ax1)

ax1.scatter(
    test_polymer[0][0][plus_indices],
    test_polymer[0][1][plus_indices],
    marker="+",
    color="black",
    s=100,
    linewidths=3,
    zorder=2,
)
ax1.scatter(
    test_polymer[0][0][minus_indices],
    test_polymer[0][1][minus_indices],
    marker="_",
    color="black",
    s=100,
    linewidths=3,
    zorder=2,
)

ax1.scatter(
    np.mean(test_polymer[0][0]) * 1,
    -20,
    s=2500,
    edgecolors="black",
    facecolors=cat_color,
    linewidths=1,
)
ax1.scatter(
    np.mean(test_polymer[0][0]) * 1,
    -20,
    marker="+",
    color="black",
    s=1250,
    linewidths=5,
)
ax1.scatter(
    np.mean(test_polymer[0][0]) * 1.5,
    -20,
    s=2500,
    edgecolors="black",
    facecolors=an_color,
    linewidths=1,
)
ax1.scatter(
    np.mean(test_polymer[0][0]) * 1.5,
    -20,
    marker="_",
    color="black",
    s=1250,
    linewidths=5,
)

ax1.set_xlim(-np.mean(test_polymer[0][0]) * 0.1, np.mean(test_polymer[0][0]) * 2.1)
ax1.set_ylim(-25, 10)

fontsize = 20
ax1.set_title("Components", fontsize=fontsize)

# Annotations
ax1.annotate(
    "Amphoteric polyelectrolyte\n" r"$\quad\quad\quad\quad\sigma$, $N$, $\chi$, $\phi_p$, $\ell$ ",
    xy=(5, -20),
    xytext=(5, -11),
    fontsize=fontsize,
    color="black",
)
ax1.annotate(
    "Salt ions\n" r"$\quad\phi_s$, $\lambda_D$",
    xy=(5, -20),
    xytext=(2, -21),
    fontsize=fontsize,
    color="black",
)

ax1.set_xticks([])
ax1.set_yticks([])
ax1.set_xlabel("")
ax1.set_ylabel("")
ax1.spines[:].set_visible(False)

# =========================
# Complete mixing (ax2)
# =========================
ax2.set_facecolor(background_color)

for i in range(num_large_polymers):
    line_width = 5
    add_polymers(large_polymers[i : i + 1], polymer_color, ax2)
    ax2.scatter(x_cat[i], y_cat[i], s=100, edgecolors="black", facecolors=cat_color, linewidths=1, zorder=i)
    ax2.scatter(x_cat[i], y_cat[i], marker="+", color="black", s=50, linewidths=1, zorder=i)
    ax2.scatter(x_an[i], y_an[i], s=100, edgecolors="black", facecolors=an_color, linewidths=1, zorder=i)
    ax2.scatter(x_an[i], y_an[i], marker="_", color="black", s=50, linewidths=1, zorder=i)

ax2.set_xlim(-box_size / 2, box_size / 2)
ax2.set_ylim(-box_size / 2, box_size / 2)
ax2.set_xticks([])
ax2.set_yticks([])
ax2.set_xlabel("")
ax2.set_ylabel("")
ax2.set_title("Complete mixing", fontsize=20)

# =========================
# Charge stabilization (ax3)
# =========================
ax3.set_facecolor(background_color)

for i in range(num_large_polymers):
    line_width = 5
    add_polymers(patterned_polymers[i : i + 1], polymer_color, ax3)
    ax3.scatter(x_cat[i], y_cat[i], s=100, edgecolors="black", facecolors=cat_color, linewidths=1, zorder=i)
    ax3.scatter(x_cat[i], y_cat[i], marker="+", color="black", s=50, linewidths=1, zorder=i)
    ax3.scatter(x_an[i], y_an[i], s=100, edgecolors="black", facecolors=an_color, linewidths=1, zorder=i)
    ax3.scatter(x_an[i], y_an[i], marker="_", color="black", s=50, linewidths=1, zorder=i)

ax3.set_xlim(-box_size / 2, box_size / 2)
ax3.set_ylim(-box_size / 2, box_size / 2)
ax3.set_xticks([])
ax3.set_yticks([])
ax3.set_xlabel("")
ax3.set_ylabel("")
ax3.set_title("Charge stabilization", fontsize=20)

# =========================
# Complete coarsening (ax4)
# =========================
ax4.set_facecolor(background_color)

for i in range(num_large_polymers):
    line_width = 5
    add_polymers(coarsened_polymers[i : i + 1], polymer_color, ax4)
    ax4.scatter(x_cat[i], y_cat[i], s=100, edgecolors="black", facecolors=cat_color, linewidths=1, zorder=i)
    ax4.scatter(x_cat[i], y_cat[i], marker="+", color="black", s=50, linewidths=1, zorder=i)
    ax4.scatter(x_an[i], y_an[i], s=100, edgecolors="black", facecolors=an_color, linewidths=1, zorder=i)
    ax4.scatter(x_an[i], y_an[i], marker="_", color="black", s=50, linewidths=1, zorder=i)

ax4.set_xlim(-box_size / 2, box_size / 2)
ax4.set_ylim(-box_size / 2, box_size / 2)
ax4.set_xticks([])
ax4.set_yticks([])
ax4.set_xlabel("")
ax4.set_ylabel("")
ax4.set_title("Complete coarsening", fontsize=20)

# =========================
# Render
# =========================
plt.show()
