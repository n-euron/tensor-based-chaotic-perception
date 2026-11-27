
# -*- coding: utf-8 -*-
"""
Sonar classification using dual tensor learning.

1. Load the Sonar dataset.
2. Construct 500-dimensional System G and System M target sequences.
3. Integrate both systems over (0, 120).
4. Train two independent tensors of shape (500, 60, 60).
5. Evaluate classification accuracy.
6. Plot the two closest cross-class samples.
7. Plot TYY and the corresponding attractor
   for Mine and Rock (500 entries each).
8. Save the trained tensors and attractors.
9. Save the plots as individual PDF files.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from google.colab import files


# =========================
# SETTINGS
# =========================

uploaded = files.upload()

DATA_FILE = "/content/sonar.all-data"

OUT_DIM = 500
N = OUT_DIM
ACTIVE_DIM = 60

T_SPAN = (0, 120)
INITIAL_CONDITION = [0.1, 0.1, 0.1]

SEEDS = [42]
EPOCHS = 120

LR_MINE = 1e-3
LR_ROCK = 1e-3

PDF_DIR = "/content/plots"
os.makedirs(PDF_DIR, exist_ok=True)


# =========================
# PLOT SETTINGS
# =========================

FIG_SIZE = (14, 5)

AXIS_TITLE_SIZE = 23
TICK_LABEL_SIZE = 15
LEGEND_SIZE = 17

LINE_WIDTH = 3.5


# =========================
# SYSTEM G
# =========================

def system_G(t, s):

    x, y, z = s

    dx = 0.4*x + z
    dy = x*z - y
    dz = -x + y

    return [dx, dy, dz]


# =========================
# SYSTEM M
# =========================

def system_M(t, s):

    x, y, z = s

    dx = -z
    dy = -x**2 - y
    dz = 1.7 + 1.7*x + y

    return [dx, dy, dz]


# =========================
# GENERATE ATTRACTOR SERIES
# =========================

def generate_attractor(func, n=N):

    t_eval = np.linspace(
        T_SPAN[0],
        T_SPAN[1],
        n
    )

    sol = solve_ivp(
        func,
        T_SPAN,
        INITIAL_CONDITION,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-9,
        atol=1e-11
    )

    if not sol.success:
        raise RuntimeError(
            f"Integration failed: {sol.message}"
        )

    if sol.y.shape[1] != n:
        raise RuntimeError(
            f"Expected {n} samples, got {sol.y.shape[1]}"
        )

    x = sol.y[0]

    x_min = np.min(x)
    x_max = np.max(x)

    if x_max > x_min:

        x = (x - x_min) / (x_max - x_min)

    else:

        x = np.zeros_like(x)

    return x.astype(np.float32)


# =========================
# ATTRACTOR TARGETS
# =========================

def build_targets():

    A_mine = generate_attractor(system_G)
    A_rock = generate_attractor(system_M)

    return A_mine, A_rock


# =========================
# LOAD SONAR DATA
# =========================

def load_sonar_data(filename):

    X, y = [], []

    with open(filename, "r") as f:

        for line in f:

            parts = line.strip().split(",")

            if len(parts) != 61:
                continue

            x = np.array(
                [float(v) for v in parts[:60]],
                dtype=np.float32
            )

            lab = parts[60].strip()

            if lab == "M":
                y.append(1)

            elif lab == "R":
                y.append(0)

            else:
                continue

            X.append(x)

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.int64)
    )


# =========================
# PAD INPUTS TO N = 500
# =========================

def extend_sample(x60, label, out_dim=OUT_DIM):

    x500 = np.zeros(out_dim, dtype=np.float32)

    if label == 1:

        x500[0:60] = x60

    else:

        x500[60:120] = x60

    return x500


def extend_dataset(X60, y):

    return np.array(
        [
            extend_sample(x, lab)
            for x, lab in zip(X60, y)
        ],
        dtype=np.float32
    )


# =========================
# PLOT HELPERS
# =========================

def format_axes(ax):

    ax.xaxis.label.set_size(AXIS_TITLE_SIZE)
    ax.yaxis.label.set_size(AXIS_TITLE_SIZE)

    ax.xaxis.label.set_weight("bold")
    ax.yaxis.label.set_weight("bold")

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=TICK_LABEL_SIZE
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(False)


def create_figure():

    fig, ax = plt.subplots(figsize=FIG_SIZE)

    return fig, ax


def pick_one_sample(X500, y, label):

    idx = np.where(y == label)[0][0]

    return X500[idx]


def find_closest_cross_class_pair(X60, y):

    mine_idx = np.where(y == 1)[0]
    rock_idx = np.where(y == 0)[0]

    best_dist = np.inf

    best_m = None
    best_r = None

    for mi in mine_idx:

        d = np.linalg.norm(
            X60[rock_idx] - X60[mi],
            axis=1
        )

        j = np.argmin(d)

        if d[j] < best_dist:

            best_dist = d[j]

            best_m = mi
            best_r = rock_idx[j]

    return best_m, best_r, best_dist


# =========================
# SAVE FIGURE AS PDF
# =========================

def save_pdf(fig, filename):

    fig.tight_layout()

    fig.canvas.draw()

    filepath = os.path.join(PDF_DIR, filename)

    fig.savefig(
        filepath,
        format="pdf",
        bbox_inches="tight",
        dpi=300
    )

    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:

        raise RuntimeError(
            f"PDF saving failed: {filepath}"
        )

    print(
        f"Saved: {filepath} "
        f"({os.path.getsize(filepath)} bytes)"
    )


# =========================
# FIGURE 1: CLOSE SAMPLES
# =========================

"""
def plot_two_close_samples(X60, y):

    mi, ri, dist = find_closest_cross_class_pair(X60, y)

    mine = X60[mi]
    rock = X60[ri]

    idx = np.arange(1, 61)

    fig, ax = create_figure()

    ax.plot(
        idx,
        mine,
        label="Mine",
        color="#1f77b4",
        linewidth=LINE_WIDTH
    )

    ax.plot(
        idx,
        rock,
        label="Rock",
        color="#f28e2b",
        linewidth=LINE_WIDTH
    )

    ax.set_xlabel("Feature index", weight="bold")
    ax.set_ylabel("Feature value", weight="bold")

    ax.legend(
        prop={"size": 24, "weight": "bold"},
        frameon=False,
        labelspacing=0.5,
        handlelength=1.5
    )

    format_axes(ax)

    save_pdf(
        fig,
        "Figure_1_Closest_Samples.pdf"
    )

    plt.show()
    plt.close(fig)

    print(f"\nClosest cross-class distance: {dist:.6f}")
"""


# =========================
# MODEL
# =========================

def init_tensor(
    out_dim=OUT_DIM,
    in_dim=ACTIVE_DIM,
    scale=0.0001
):

    return (
        np.random.randn(
            out_dim,
            in_dim,
            in_dim
        ).astype(np.float32)
        * scale
    )


def forward_tensor(T, x60):

    return np.einsum(
        "ijk,j,k->i",
        T,
        x60,
        x60
    )


def update_tensor(T, x60, target, lr):

    O = forward_tensor(T, x60)

    err = O - target

    grad = (
        (2.0 / len(target))
        * np.einsum(
            "i,j,k->ijk",
            err,
            x60,
            x60
        )
    )

    T -= lr * grad

    return T, float(np.mean(err * err))


def normalized_distance(a, b, eps=1e-12):

    return (
        np.linalg.norm(a - b)
        / (np.linalg.norm(b) + eps)
    )


# =========================
# TRAIN
# =========================

def train_dual_tensors(
    X_train500,
    y_train,
    A_mine,
    A_rock,
    epochs=EPOCHS
):

    T_mine = init_tensor()
    T_rock = init_tensor()

    mine_idx = np.where(y_train == 1)[0]
    rock_idx = np.where(y_train == 0)[0]

    for _ in range(epochs):

        np.random.shuffle(mine_idx)
        np.random.shuffle(rock_idx)

        for idx in mine_idx:

            x60 = X_train500[idx][0:60]

            T_mine, _ = update_tensor(
                T_mine,
                x60,
                A_mine,
                LR_MINE
            )

        for idx in rock_idx:

            x60 = X_train500[idx][60:120]

            T_rock, _ = update_tensor(
                T_rock,
                x60,
                A_rock,
                LR_ROCK
            )

    return T_mine, T_rock


# =========================
# PREDICT / EVAL
# =========================

def predict_sample(
    x500,
    T_mine,
    T_rock,
    A_mine,
    A_rock
):

    x_m = x500[0:60]
    x_r = x500[60:120]

    O_m = forward_tensor(T_mine, x_m)
    O_r = forward_tensor(T_rock, x_r)

    d_m = normalized_distance(O_m, A_mine)
    d_r = normalized_distance(O_r, A_rock)

    return (1 if d_m < d_r else 0), d_m, d_r


def evaluate_model(
    X_test500,
    y_test,
    T_mine,
    T_rock,
    A_mine,
    A_rock,
    show_report=True
):

    preds, dms, drs = [], [], []

    for x500 in X_test500:

        p, dm, dr = predict_sample(
            x500,
            T_mine,
            T_rock,
            A_mine,
            A_rock
        )

        preds.append(p)
        dms.append(dm)
        drs.append(dr)

    preds = np.array(preds, dtype=np.int64)

    dms = np.array(dms, dtype=np.float32)
    drs = np.array(drs, dtype=np.float32)

    acc = accuracy_score(y_test, preds)

    if show_report:

        print("\nAccuracy:", acc)

        print("\nConfusion matrix:")
        print(confusion_matrix(y_test, preds))

        print("\nClassification report:")

        print(
            classification_report(
                y_test,
                preds,
                target_names=["Rock", "Mine"]
            )
        )

    return preds, dms, drs, acc


# =========================
# FIGURES 2 AND 3:
# TYY AND ATTRACTORS
# =========================

def plot_TYY_vs_targets(
    mine_sample500,
    rock_sample500,
    T_mine,
    T_rock,
    A_mine,
    A_rock
):

    # Extract active features

    Y_m_active = mine_sample500[0:60]
    Y_r_active = rock_sample500[60:120]

    # Tensor outputs

    TYY_m = forward_tensor(T_mine, Y_m_active)
    TYY_r = forward_tensor(T_rock, Y_r_active)

    idx = np.arange(1, OUT_DIM + 1)

    # --------------------------------------------------------
    # FIGURE 2: MINE - SYSTEM G
    # --------------------------------------------------------

    fig, ax = create_figure()

    ax.plot(
        idx,
        TYY_m,
        label="TYY (Mine)",
        color="red",
        linewidth=LINE_WIDTH
    )

    ax.plot(
        idx,
        A_mine,
        label="System G attractor",
        color="black",
        linewidth=LINE_WIDTH
    )

    ax.set_xlabel("Index", weight="bold")
    ax.set_ylabel("Value", weight="bold")

    ax.set_xlim(1, OUT_DIM)

    format_axes(ax)

    save_pdf(
        fig,
        "Figure_2_Mine_System_G.pdf"
    )

    plt.show()
    plt.close(fig)

    # --------------------------------------------------------
    # FIGURE 3: ROCK - SYSTEM M
    # --------------------------------------------------------

    fig, ax = create_figure()

    ax.plot(
        idx,
        TYY_r,
        label="TYY (Rock)",
        color="red",
        linewidth=LINE_WIDTH
    )

    ax.plot(
        idx,
        A_rock,
        label="System M attractor",
        color="black",
        linewidth=LINE_WIDTH
    )

    ax.set_xlabel("Index", weight="bold")
    ax.set_ylabel("Value", weight="bold")

    ax.set_xlim(1, OUT_DIM)

    format_axes(ax)

    save_pdf(
        fig,
        "Figure_3_Rock_System_M.pdf"
    )

    plt.show()
    plt.close(fig)


# =========================
# MAIN
# =========================

def main():

    # Load Sonar dataset

    X60, y = load_sonar_data(DATA_FILE)

    print("Sonar dataset shape:", X60.shape)

    # Generate System G and System M targets

    A_mine, A_rock = build_targets()

    print("\nAttractor target information:")
    print("--------------------------------")
    print("System G target length:", len(A_mine))
    print("System M target length:", len(A_rock))
    print("Integration time:", T_SPAN)
    print("Sampling points:", N)

    print("\nSeed results:")

    results = []

    first_run_objects = None

    for seed in SEEDS:

        np.random.seed(seed)

        X_train60, X_test60, y_train, y_test = train_test_split(
            X60,
            y,
            test_size=0.25,
            random_state=seed,
            stratify=y
        )

        X_train500 = extend_dataset(X_train60, y_train)
        X_test500 = extend_dataset(X_test60, y_test)

        T_mine, T_rock = train_dual_tensors(
            X_train500,
            y_train,
            A_mine,
            A_rock,
            epochs=EPOCHS
        )

        _, _, _, acc = evaluate_model(
            X_test500,
            y_test,
            T_mine,
            T_rock,
            A_mine,
            A_rock,
            show_report=False
        )

        print(f"Seed {seed}: Accuracy = {acc:.6f}")

        results.append(acc)

        if first_run_objects is None:

            mine_sample500 = pick_one_sample(
                X_test500,
                y_test,
                1
            )

            rock_sample500 = pick_one_sample(
                X_test500,
                y_test,
                0
            )

            first_run_objects = (
                mine_sample500,
                rock_sample500,
                T_mine,
                T_rock
            )

    print(f"\nMean accuracy: {np.mean(results):.6f}")
    print(f"Std accuracy : {np.std(results):.6f}")

    mine_sample500, rock_sample500, T_mine, T_rock = (
        first_run_objects
    )

    # -------------------------
    # GENERATE AND SAVE FIGURES
    # -------------------------

    # plot_two_close_samples(X60, y)

    plot_TYY_vs_targets(
        mine_sample500,
        rock_sample500,
        T_mine,
        T_rock,
        A_mine,
        A_rock
    )

    # -------------------------
    # SAVE ARRAYS
    # -------------------------

    np.save("/content/T_mine.npy", T_mine)
    np.save("/content/T_rock.npy", T_rock)

    np.save("/content/A_mine.npy", A_mine)
    np.save("/content/A_rock.npy", A_rock)

    print("\nSaved arrays:")
    print("T_mine.npy:", T_mine.shape)
    print("T_rock.npy:", T_rock.shape)
    print("A_mine.npy:", A_mine.shape)
    print("A_rock.npy:", A_rock.shape)

    # -------------------------
    # VERIFY PDF FILES
    # -------------------------

    pdf_files = [
        "Figure_2_Mine_System_G.pdf",
        "Figure_3_Rock_System_M.pdf"
    ]

    print("\nPDF FILE VERIFICATION")
    print("---------------------")

    for filename in pdf_files:

        filepath = os.path.join(PDF_DIR, filename)

        if os.path.isfile(filepath) and os.path.getsize(filepath) > 0:

            print(
                f"{filename}: "
                f"{os.path.getsize(filepath):,} bytes"
            )

        else:

            raise RuntimeError(
                f"PDF missing or empty: {filepath}"
            )

    # -------------------------
    # DOWNLOAD PDF FILES
    # -------------------------

    print("\nDownloading PDF files...")

    for filename in pdf_files:

        filepath = os.path.join(PDF_DIR, filename)

        files.download(filepath)

    print("\nAll PDF files have been saved and submitted for download.")


if __name__ == "__main__":
    main()
