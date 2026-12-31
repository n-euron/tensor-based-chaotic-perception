
import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from scipy.signal import find_peaks


# ============================================================
# PARAMETERS
# ============================================================

N = 500

T_START = 0.0
T_END = 120.0

t_eval = np.linspace(T_START, T_END, N)
dt = t_eval[1] - t_eval[0]

IC_G = [0.1, 0.1, 0.1]
IC_M = [0.1, 0.1, 0.1]


# ============================================================
# PLOT SETTINGS
# ============================================================

LINE_WIDTH = 2.5

AXIS_TITLE_SIZE = 19
TICK_LABEL_SIZE = 14
TITLE_SIZE = 20

LINE_COLOR = "black"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": TICK_LABEL_SIZE,
    "axes.labelsize": AXIS_TITLE_SIZE,
    "axes.labelweight": "bold",
    "axes.titlesize": TITLE_SIZE,
    "axes.titleweight": "bold",
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white"
})


# ============================================================
# SPROTT G SYSTEM
# ============================================================

def system_G(t, state):

    x, y, z = state

    dx = 0.4*x + z
    dy = x*z - y
    dz = -x + y

    return [dx, dy, dz]


# ============================================================
# SPROTT M SYSTEM
# ============================================================

def system_M(t, state):

    x, y, z = state

    dx = -z
    dy = -x**2 - y
    dz = 1.7 + 1.7*x + y

    return [dx, dy, dz]


# ============================================================
# NUMERICAL INTEGRATION
# ============================================================

def generate_attractor(system, initial_condition):

    solution = solve_ivp(
        system,
        (T_START, T_END),
        initial_condition,
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-10,
        atol=1e-12
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    if solution.y.shape[1] != N:
        raise RuntimeError(
            f"Expected {N} samples, "
            f"obtained {solution.y.shape[1]}"
        )

    trajectory = solution.y.T

    if not np.all(np.isfinite(trajectory)):
        raise RuntimeError("Non-finite values detected.")

    if np.any(np.abs(trajectory) > 1e6):
        raise RuntimeError("Trajectory diverged.")

    return trajectory


G = generate_attractor(system_G, IC_G)
M = generate_attractor(system_M, IC_M)


# ============================================================
# EXTRACT X TIME SERIES
# ============================================================

x_G = G[:, 0].copy()
x_M = M[:, 0].copy()


# ============================================================
# AVERAGE MUTUAL INFORMATION
# ============================================================

def calculate_ami(x, max_lag, bins=32):

    x = np.asarray(x, dtype=float)

    ami = np.zeros(max_lag)

    for lag in range(1, max_lag + 1):

        x1 = x[:-lag]
        x2 = x[lag:]

        hist, _, _ = np.histogram2d(
            x1,
            x2,
            bins=bins
        )

        pxy = hist / np.sum(hist)

        px = np.sum(pxy, axis=1)
        py = np.sum(pxy, axis=0)

        px_py = np.outer(px, py)

        mask = pxy > 0

        ami[lag - 1] = np.sum(
            pxy[mask] *
            np.log(pxy[mask] / px_py[mask])
        )

    return ami


# ============================================================
# DETERMINE OPTIMAL TIME LAG
# ============================================================

def find_optimal_lag(x, dt):

    if np.std(x) < 1e-12:
        raise ValueError(
            "The time series is approximately constant."
        )

    max_lag = len(x) // 5

    ami = calculate_ami(
        x,
        max_lag=max_lag,
        bins=32
    )

    minima, _ = find_peaks(-ami)

    if len(minima) == 0:
        raise ValueError(
            "No first local minimum found in AMI."
        )

    lag = minima[0] + 1

    delay_time = lag * dt

    return lag, delay_time


lag_G, delay_G = find_optimal_lag(x_G, dt)
lag_M, delay_M = find_optimal_lag(x_M, dt)


# ============================================================
# PHASE-SPACE RECONSTRUCTION
# ============================================================

def reconstruct_attractor(x, lag):

    if lag < 1 or 2 * lag >= len(x):
        raise ValueError("Invalid embedding lag.")

    return np.column_stack((
        x[:-2*lag],
        x[lag:-lag],
        x[2*lag:]
    ))


G_reconstructed = reconstruct_attractor(x_G, lag_G)
M_reconstructed = reconstruct_attractor(x_M, lag_M)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n================ RESULTS ================")

print("\nSampling information")

print("Number of samples:", N)
print("Time interval:", (T_START, T_END))
print("Sampling interval:", dt)

print("\nSprott G")

print("Time lag:", lag_G, "samples")
print("Delay time:", delay_G)
print("Original shape:", G.shape)
print("Reconstructed shape:", G_reconstructed.shape)

print("\nSprott M")

print("Time lag:", lag_M, "samples")
print("Delay time:", delay_M)
print("Original shape:", M.shape)
print("Reconstructed shape:", M_reconstructed.shape)


# ============================================================
# COMMON AXES FORMATTING
# ============================================================

def format_2d_axes(ax):

    ax.set_facecolor("white")

    ax.grid(False)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_LABEL_SIZE,
        width=1.5,
        length=6,
        colors="black"
    )

    ax.xaxis.label.set_size(AXIS_TITLE_SIZE)
    ax.yaxis.label.set_size(AXIS_TITLE_SIZE)

    ax.xaxis.label.set_weight("bold")
    ax.yaxis.label.set_weight("bold")

    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_color("black")

    for spine in ax.spines.values():

        spine.set_color("black")
        spine.set_linewidth(1.5)

    ax.set_title(
        ax.get_title(),
        fontsize=TITLE_SIZE,
        fontweight="bold",
        color="black"
    )


def format_3d_axes(ax):

    ax.set_facecolor("white")

    ax.grid(False)

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_LABEL_SIZE,
        width=1.5,
        length=5,
        colors="black"
    )

    ax.xaxis.label.set_size(AXIS_TITLE_SIZE)
    ax.yaxis.label.set_size(AXIS_TITLE_SIZE)
    ax.zaxis.label.set_size(AXIS_TITLE_SIZE)

    ax.xaxis.label.set_weight("bold")
    ax.yaxis.label.set_weight("bold")
    ax.zaxis.label.set_weight("bold")

    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_color("black")
    ax.zaxis.label.set_color("black")

    ax.set_title(
        ax.get_title(),
        fontsize=TITLE_SIZE,
        fontweight="bold",
        color="black"
    )

    # Remove gray panes
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False

    ax.xaxis.pane.set_edgecolor("white")
    ax.yaxis.pane.set_edgecolor("white")
    ax.zaxis.pane.set_edgecolor("white")


# ============================================================
# FIGURE 1: ORIGINAL SPROTT G
# ============================================================

fig = plt.figure(figsize=(9, 7))

ax = fig.add_subplot(111, projection="3d")

ax.plot(
    G[:, 0],
    G[:, 1],
    G[:, 2],
    color=LINE_COLOR,
    linewidth=LINE_WIDTH
)


ax.set_xlabel("x", labelpad=12)
ax.set_ylabel("y", labelpad=12)
ax.set_zlabel("z", labelpad=12)
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_zticklabels([])
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
format_3d_axes(ax)

plt.tight_layout()
plt.show()
plt.close(fig)


# ============================================================
# FIGURE 2: RECONSTRUCTED SPROTT G
# ============================================================

fig = plt.figure(figsize=(9, 7))

ax = fig.add_subplot(111, projection="3d")

ax.plot(
    G_reconstructed[:, 0],
    G_reconstructed[:, 1],
    G_reconstructed[:, 2],
    color=LINE_COLOR,
    linewidth=LINE_WIDTH
)


ax.set_xlabel("x(t)", labelpad=12)
ax.set_ylabel("x(t+τ)", labelpad=12)
ax.set_zlabel("x(t+2τ)", labelpad=12)
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_zticklabels([])
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
format_3d_axes(ax)

plt.tight_layout()
plt.show()
plt.close(fig)


# ============================================================
# FIGURE 3: ORIGINAL SPROTT M
# ============================================================

fig = plt.figure(figsize=(9, 7))

ax = fig.add_subplot(111, projection="3d")

ax.plot(
    M[:, 0],
    M[:, 1],
    M[:, 2],
    color=LINE_COLOR,
    linewidth=LINE_WIDTH
)


ax.set_xlabel("x", labelpad=12)
ax.set_ylabel("y", labelpad=12)
ax.set_zlabel("z", labelpad=12)
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_zticklabels([])
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
format_3d_axes(ax)

plt.tight_layout()
plt.show()
plt.close(fig)


# ============================================================
# FIGURE 4: RECONSTRUCTED SPROTT M
# ============================================================

fig = plt.figure(figsize=(9, 7))

ax = fig.add_subplot(111, projection="3d")

ax.plot(
    M_reconstructed[:, 0],
    M_reconstructed[:, 1],
    M_reconstructed[:, 2],
    color=LINE_COLOR,
    linewidth=LINE_WIDTH
)


ax.set_xlabel("x(t)", labelpad=12)
ax.set_ylabel("x(t+τ)", labelpad=12)
ax.set_zlabel("x(t+2τ)", labelpad=12)
ax.set_xticklabels([])
ax.set_yticklabels([])
ax.set_zticklabels([])
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
format_3d_axes(ax)

plt.tight_layout()
plt.show()
plt.close(fig)


# ============================================================
# SAVE NUMERICAL DATA
# ============================================================

np.savez(
    "Sprott_G_M_reconstruction.npz",

    t=t_eval,

    G=G,
    M=M,

    x_G=x_G,
    x_M=x_M,

    lag_G=lag_G,
    lag_M=lag_M,

    delay_G=delay_G,
    delay_M=delay_M,

    G_reconstructed=G_reconstructed,
    M_reconstructed=M_reconstructed
)

print("\nData saved successfully.")
