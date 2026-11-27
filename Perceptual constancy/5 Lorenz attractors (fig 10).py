
import numpy as np
import matplotlib.pyplot as plt

# Lorenz parameters
sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
N, dt = 2906, 0.01

initial_conditions = [
    (0, -10, 10),
    (0, 1, 20),
    (-10, -10, 10),
    (10, 0, 10),
    (-10, 1, 30),
]


def euler_lorenz(ic, N=2906, dt=0.01):
    x = np.zeros(N)
    y = np.zeros(N)
    z = np.zeros(N)

    x[0], y[0], z[0] = ic

    for i in range(N - 1):
        x[i+1] = x[i] + sigma * (y[i] - x[i]) * dt
        y[i+1] = y[i] + (rho*x[i] - y[i] - x[i]*z[i]) * dt
        z[i+1] = z[i] + (x[i]*y[i] - beta*z[i]) * dt

    return x, y, z


# Generate trajectories
trajectories = [
    euler_lorenz(ic, N=N, dt=dt)
    for ic in initial_conditions
]

# Common axis limits
all_x = np.concatenate([tr[0] for tr in trajectories])
all_z = np.concatenate([tr[2] for tr in trajectories])

dx = 0.05 * (all_x.max() - all_x.min())
dz = 0.05 * (all_z.max() - all_z.min())

xlim = (all_x.min() - dx, all_x.max() + dx)
zlim = (all_z.min() - dz, all_z.max() + dz)

# Figure
fig, axes = plt.subplots(
    1, 5,
    figsize=(30, 7),
    facecolor="white"
)

for ax, (x, y, z) in zip(axes, trajectories):

    # Lorenz trajectory
    ax.plot(
        x, z,
        color="black",
        linewidth=1.8
    )

    # Axis limits
    ax.set_xlim(xlim)
    ax.set_ylim(zlim)

    # Axis labels
    ax.set_xlabel(
        "x",
        fontsize=18,
        fontweight="bold",
        labelpad=8
    )

    ax.set_ylabel(
        "z",
        fontsize=18,
        fontweight="bold",
        labelpad=8
    )

    # Remove ticks, tick labels, and grid
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)

    # Remove all four box boundaries
    for spine in ax.spines.values():
        # Keep only the left (z) and bottom (x) axes
        ax.spines["left"].set_visible(True)
        ax.spines["bottom"].set_visible(True)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)

        # Make the axes more prominent
        ax.spines["left"].set_linewidth(1.3)
        ax.spines["bottom"].set_linewidth(1.3)
        ax.spines["left"].set_color("black")
        ax.spines["bottom"].set_color("black")

        # White background
        ax.set_facecolor("white")

# Spacing
plt.subplots_adjust(
    left=0.025,
    right=0.99,
    bottom=0.15,
    top=0.98,
    wspace=0.12
)

# Save as high-quality PDF
plt.savefig(
    "Lorenz_Attractors_1x5.pdf",
    format="pdf",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()
