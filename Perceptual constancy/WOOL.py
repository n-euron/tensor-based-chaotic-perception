# -*- coding: utf-8 -*-

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import gc
from scipy.integrate import solve_ivp

# =========================================================
# Hyperparameters & Constants
# =========================================================

SEED = 42
INIT_STD = 1e-3

EPOCHS = {
    "red":   {"a": 20, "b": 20, "c": 20, "d": 20},
    "green": {"a": 20, "b": 20, "c": 20, "d": 20},
    "blue":  {"a": 20, "b": 20, "c": 20, "d": 20},
}

LEARNING_RATES = {
    "red":   {"a": 1e-4, "b": 1e-4, "c": 1e-4, "d": 1e-4},
    "green": {"a": 1e-4, "b": 1e-4, "c": 1e-4, "d": 1e-4},
    "blue":  {"a": 1e-4, "b": 1e-4, "c": 1e-4, "d": 1e-4},
}

IMG_SIZE = 32
PATCH = 4

NUM_SAMPLES = 4
N_PER_SAMPLE = IMG_SIZE * IMG_SIZE
BLOCK_SIZE = N_PER_SAMPLE
NUM_BLOCKS = NUM_SAMPLES
FULL_DIM = NUM_BLOCKS * BLOCK_SIZE

# Dataset folder
DATASET_FOLDER = "Wool"

CLASS_NAMES = ["sample_a", "sample_b", "sample_c", "sample_d"]
CLASS_BLOCK = {"a": 0, "b": 1, "c": 2, "d": 3}

TRAIN_RATIO = 0.75
TEST_RATIO = 0.25
NUM_TEST_SAMPLES = 4

SEED_SPLIT = SEED
SEED_SELECTION = SEED + 1

# =========================================================
# Sprott R Parameters
# =========================================================

SPROTT_A = 0.9
SPROTT_B = 0.4

DT = 0.01

INITIAL_CONDITIONS = {
    "a": (1.0, 1.0, -1.0),
    "b": (-2.0, 2.0, -2.0),
    "c": (2.0, 0.0, 2.0),
    "d": (-1.0, -1.0, 0.5)
}

CHANNELS = {
    "red": {
        "index": 2,
        "name": "Red",
        "target": "Sprott R x",
        "color": "red",
        "filename": "target_vs_tyy_red.png",
        "lr": LEARNING_RATES["red"],
        "epochs": EPOCHS["red"]
    },
    "green": {
        "index": 1,
        "name": "Green",
        "target": "Sprott R y",
        "color": "green",
        "filename": "target_vs_tyy_green.png",
        "lr": LEARNING_RATES["green"],
        "epochs": EPOCHS["green"]
    },
    "blue": {
        "index": 0,
        "name": "Blue",
        "target": "Sprott R z",
        "color": "blue",
        "filename": "target_vs_tyy_blue.png",
        "lr": LEARNING_RATES["blue"],
        "epochs": EPOCHS["blue"]
    }
}

PRED_COLORS = [
    "#000000",
    "#6A3D9A",
    "#E69F00",
    "#555555"
]

# =========================================================
# Target Generators: Sprott R System
# =========================================================

def normalize_series(x):

    x = np.asarray(x, dtype=np.float64)

    xmin = np.min(x)
    xmax = np.max(x)

    if xmax == xmin:
        return np.zeros_like(x, dtype=np.float32)

    return (
        2.0 * (x - xmin) / (xmax - xmin) - 1.0
    ).astype(np.float32)


def sprott_r_system(t, state, a=SPROTT_A, b=SPROTT_B):

    x, y, z = state

    dx = a - y
    dy = b + z
    dz = x * y - z

    return [dx, dy, dz]


def sprott_r_targets(n_steps, init_xyz, dt=DT):

    t_eval = np.arange(n_steps, dtype=np.float64) * dt

    sol = solve_ivp(
        sprott_r_system,
        (0.0, t_eval[-1] + dt),
        init_xyz,
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10
    )

    if not sol.success:
        raise RuntimeError(
            f"Sprott R integration failed: {sol.message}"
        )

    if not np.all(np.isfinite(sol.y)):
        raise RuntimeError(
            f"Non-finite values encountered for initial condition {init_xyz}."
        )

    return {
        "x": normalize_series(sol.y[0]),
        "y": normalize_series(sol.y[1]),
        "z": normalize_series(sol.y[2])
    }


# =========================================================
# Four Independent Sprott R Initial Conditions
# =========================================================

sprott_r_target_components = {
    cls: sprott_r_targets(FULL_DIM, ic)
    for cls, ic in INITIAL_CONDITIONS.items()
}

TARGETS = {
    "red": {
        cls: sprott_r_target_components[cls]["x"]
        for cls in CLASS_BLOCK
    },
    "green": {
        cls: sprott_r_target_components[cls]["y"]
        for cls in CLASS_BLOCK
    },
    "blue": {
        cls: sprott_r_target_components[cls]["z"]
        for cls in CLASS_BLOCK
    }
}

# =========================================================
# Morton Order & Graph Construction
# =========================================================

def part1by1(n: int) -> int:

    n &= 0x0000FFFF
    n = (n | (n << 8)) & 0x00FF00FF
    n = (n | (n << 4)) & 0x0F0F0F0F
    n = (n | (n << 2)) & 0x33333333
    n = (n | (n << 1)) & 0x55555555

    return n


def morton2D(x: int, y: int) -> int:

    return (part1by1(y) << 1) | part1by1(x)


def build_graph():

    coords = [
        (r, c)
        for r in range(IMG_SIZE)
        for c in range(IMG_SIZE)
    ]

    coords.sort(
        key=lambda rc: morton2D(rc[1], rc[0])
    )

    base_neighbors = [
        set() for _ in range(N_PER_SAMPLE)
    ]

    patch_nodes = {}

    for idx, (r, c) in enumerate(coords):

        pr, pc = r // PATCH, c // PATCH

        patch_nodes.setdefault(
            (pr, pc), []
        ).append(idx)

    pnum = IMG_SIZE // PATCH

    for pr in range(pnum):
        for pc in range(pnum):

            ids = patch_nodes[(pr, pc)]

            for i in ids:
                base_neighbors[i].update(ids)

    for pr in range(pnum):
        for pc in range(pnum):

            src_ids = patch_nodes[(pr, pc)]

            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):

                    if dr == 0 and dc == 0:
                        continue

                    nr = pr + dr
                    nc = pc + dc

                    if 0 <= nr < pnum and 0 <= nc < pnum:

                        dst_ids = patch_nodes[(nr, nc)]

                        for i in src_ids:
                            for j in dst_ids:
                                base_neighbors[i].add(j)

    neighbors = [
        set() for _ in range(FULL_DIM)
    ]

    for i in range(FULL_DIM):

        base_i = i % N_PER_SAMPLE

        for sample_index in range(NUM_SAMPLES):

            offset = sample_index * N_PER_SAMPLE

            for j in base_neighbors[base_i]:
                neighbors[i].add(offset + j)

    return [
        sorted(list(neighbor_set))
        for neighbor_set in neighbors
    ]


adj = build_graph()

print(
    f"Adjacency graph built: {len(adj)} nodes | "
    f"Average degree: "
    f"{sum(len(x) for x in adj) / len(adj):.2f}"
)

# =========================================================
# Google Drive & Dataset Search
# =========================================================

try:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
except Exception:
    pass


def find_folder_by_name(root, target_name):

    for dirpath, _, _ in os.walk(root):

        if os.path.basename(dirpath).lower() == target_name.lower():
            return dirpath

    return None


search_roots = [
    "/content/drive/MyDrive",
    "/content/drive/Shareddrives"
]

KTH_ROOT = None

for base in search_roots:

    if os.path.isdir(base):

        found = find_folder_by_name(
            base, DATASET_FOLDER
        )

        if found is not None:
            KTH_ROOT = found
            break


if KTH_ROOT is not None:
    print("Found wool dataset:", KTH_ROOT)
else:
    raise RuntimeError(
        f"{DATASET_FOLDER} folder not detected in Drive."
    )

# =========================================================
# Image Loading: Individual Color Channels
# =========================================================

def load_channel(path, channel_index):

    img = cv2.imread(path)

    if img is None:
        return None

    channel = img[:, :, channel_index]

    channel = cv2.resize(
        channel,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return (
        channel.astype(np.float32).flatten()
        / 255.0
    )


def get_class_from_path(path):

    p = path.lower().replace("\\", "/")

    if "/sample_a/" in p:
        return "a"

    if "/sample_b/" in p:
        return "b"

    if "/sample_c/" in p:
        return "c"

    if "/sample_d/" in p:
        return "d"

    return None


def find_image_files(root):

    exts = [
        "*.png", "*.jpg", "*.jpeg",
        "*.bmp", "*.tif", "*.tiff"
    ]

    files = []

    for ext in exts:

        files.extend(
            glob.glob(
                os.path.join(root, "**", ext),
                recursive=True
            )
        )

    return sorted(files)


# =========================================================
# Create One Fixed Train/Test Split
# =========================================================

def create_fixed_split(kth_root):

    image_files = find_image_files(kth_root)

    if len(image_files) == 0:
        raise RuntimeError("No image files found.")

    class_files = {
        cls: [] for cls in CLASS_BLOCK
    }

    for fp in image_files:

        cls = get_class_from_path(fp)

        if cls in class_files:
            class_files[cls].append(fp)

    rng = np.random.default_rng(SEED_SPLIT)

    train_files = {}
    test_files = {}

    for cls in CLASS_BLOCK:

        files = sorted(class_files[cls])
        n_total = len(files)

        if n_total < 2:
            raise RuntimeError(
                f"Subclass {cls.upper()} has fewer than two images."
            )

        indices = rng.permutation(n_total)

        n_test = max(
            1,
            int(round(TEST_RATIO * n_total))
        )

        n_test = min(n_test, n_total - 1)

        test_indices = indices[:n_test]
        train_indices = indices[n_test:]

        train_files[cls] = [
            files[i] for i in train_indices
        ]

        test_files[cls] = [
            files[i] for i in test_indices
        ]

        print(f"\nWool subclass {cls.upper()}:")
        print(f"  Total: {n_total}")
        print(
            f"  Training: {len(train_files[cls])} "
            f"({100 * len(train_files[cls])/n_total:.1f}%)"
        )
        print(
            f"  Testing: {len(test_files[cls])} "
            f"({100 * len(test_files[cls])/n_total:.1f}%)"
        )

    return train_files, test_files


train_files, test_files = create_fixed_split(KTH_ROOT)

# =========================================================
# Select Four Test Images Per Subclass
# =========================================================

def select_test_samples(test_files):

    rng = np.random.default_rng(SEED_SELECTION)

    selected = {}

    for cls in CLASS_BLOCK:

        candidates = test_files[cls]

        if len(candidates) < NUM_TEST_SAMPLES:

            raise RuntimeError(
                f"Subclass {cls.upper()} has only "
                f"{len(candidates)} test images. "
                f"Four are required."
            )

        indices = rng.choice(
            len(candidates),
            size=NUM_TEST_SAMPLES,
            replace=False
        )

        selected[cls] = [
            candidates[i] for i in indices
        ]

        for i, fp in enumerate(selected[cls], 1):

            print(
                f"Selected wool test image {i}, "
                f"subclass {cls.upper()}: {fp}"
            )

    return selected


selected_test_files = select_test_samples(test_files)

# =========================================================
# Reduced Sparse Tensor Model Functions
# =========================================================

def build_reduced_tensor_models(
    adj,
    block_size=1024,
    num_blocks=4
):

    full_dim = block_size * num_blocks
    reduced_models = {}

    for b in range(num_blocks):

        start = b * block_size
        end = start + block_size

        rows = []
        cols = {}
        W = {}

        for i in range(full_dim):

            idx = np.asarray(
                adj[i], dtype=np.int64
            )

            if idx.size == 0:
                continue

            keep = idx[
                (idx >= start) & (idx < end)
            ]

            if keep.size == 0:
                continue

            rows.append(i)
            cols[i] = keep

            W[i] = np.zeros(
                (keep.size, keep.size),
                dtype=np.float32
            )

        reduced_models[b] = {
            "rows": np.asarray(rows, dtype=np.int64),
            "cols": cols,
            "W": W
        }

        total_w = sum(
            W[i].size for i in W
        )

        print(
            f"Block {b}: {len(rows)} active rows, "
            f"{total_w:,} weights allocated."
        )

    return reduced_models


def forward_reduced_sparse_tensor(
    model, Y, full_dim=4096
):

    O = np.zeros(full_dim, dtype=np.float32)

    rows = model["rows"]
    cols = model["cols"]
    W = model["W"]

    for i in rows:

        idx = cols[i]
        y_local = Y[idx]

        if not np.any(y_local):
            continue

        O[i] = np.float32(
            y_local @ W[i] @ y_local
        )

    return O


def sgd_train_step_reduced_sparse_tensor(
    model, Y, A, lr, full_dim=4096
):

    O = np.zeros(full_dim, dtype=np.float32)
    sse = 0.0

    rows = model["rows"]
    cols = model["cols"]
    W = model["W"]

    for i in rows:

        idx = cols[i]
        y_local = Y[idx]

        if not np.any(y_local):
            continue

        Wi = W[i]

        pred = np.float32(
            y_local @ Wi @ y_local
        )

        O[i] = pred

        err = np.float32(pred - A[i])

        sse += 0.5 * float(err * err)

        Wi -= (
            np.float32(lr * err)
            * np.outer(
                y_local, y_local
            ).astype(np.float32)
        )

    return sse, O


# =========================================================
# Prepare Channel-Specific Training Data
# =========================================================

def prepare_channel_data(channel_index, targets):

    train_data = []
    test_data = []

    for cls, block_idx in CLASS_BLOCK.items():

        start = block_idx * BLOCK_SIZE
        end = start + BLOCK_SIZE

        A = np.asarray(
            targets[cls][:FULL_DIM],
            dtype=np.float32
        )

        for fp in train_files[cls]:

            y_raw = load_channel(fp, channel_index)

            if y_raw is None:
                raise RuntimeError(
                    f"Could not read image: {fp}"
                )

            Y = np.zeros(
                FULL_DIM, dtype=np.float32
            )

            Y[start:end] = y_raw[:BLOCK_SIZE]

            train_data.append({
                "cls": cls,
                "block_idx": block_idx,
                "Y": Y,
                "A": A,
                "image_path": fp
            })

        for fp in test_files[cls]:

            y_raw = load_channel(fp, channel_index)

            if y_raw is None:
                raise RuntimeError(
                    f"Could not read image: {fp}"
                )

            Y = np.zeros(
                FULL_DIM, dtype=np.float32
            )

            Y[start:end] = y_raw[:BLOCK_SIZE]

            test_data.append({
                "cls": cls,
                "block_idx": block_idx,
                "Y": Y,
                "A": A,
                "image_path": fp
            })

    return train_data, test_data


# =========================================================
# Train One Channel Independently
# =========================================================

def train_channel(
    channel_name,
    channel_index,
    targets,
    learning_rates,
    epochs
):

    print("\n" + "=" * 65)
    print(f"STARTING {channel_name.upper()} CHANNEL")
    print("TARGET SYSTEM: SPROTT R")
    print("=" * 65)

    train_data, test_data = prepare_channel_data(
        channel_index,
        targets
    )

    reduced_models = build_reduced_tensor_models(
        adj=adj,
        block_size=BLOCK_SIZE,
        num_blocks=NUM_BLOCKS
    )

    for cls, block_idx in CLASS_BLOCK.items():

        class_lr = float(learning_rates[cls])
        class_epochs = int(epochs[cls])

        if class_lr <= 0:
            raise ValueError(
                f"Learning rate for {channel_name}/{cls} must be positive."
            )

        if class_epochs < 1:
            raise ValueError(
                f"Epoch count for {channel_name}/{cls} must be at least 1."
            )

        class_train_data = [
            sample for sample in train_data
            if sample["cls"] == cls
        ]

        if not class_train_data:
            raise RuntimeError(
                f"No training samples found for subclass {cls.upper()}."
            )

        print("\n" + "-" * 60)
        print(
            f"{channel_name.upper()} | WOOL SUBCLASS {cls.upper()} | "
            f"Learning rate: {class_lr:.2e} | Epochs: {class_epochs}"
        )
        print(f"Training images: {len(class_train_data)}")
        print("-" * 60)

        rng = np.random.default_rng(
            SEED + channel_index * 100 + block_idx
        )

        model = reduced_models[block_idx]

        for epoch in range(class_epochs):

            losses = []
            perm = rng.permutation(len(class_train_data))

            for k in perm:

                sample = class_train_data[k]

                loss, _ = sgd_train_step_reduced_sparse_tensor(
                    model=model,
                    Y=sample["Y"],
                    A=sample["A"],
                    lr=class_lr,
                    full_dim=FULL_DIM
                )

                losses.append(loss)

            epoch_loss = (
                float(np.mean(losses))
                if losses else np.nan
            )

            print(
                f"{channel_name.upper()} subclass {cls.upper()} "
                f"epoch {epoch + 1:04d}/{class_epochs:04d} "
                f"- loss: {epoch_loss:.6e}"
            )

        print(
            f"{channel_name.upper()} subclass {cls.upper()} training completed."
        )

    print(f"\n{channel_name.upper()} channel training completed.")

    return reduced_models


# =========================================================
# Predict From Selected Test Images
# =========================================================

def predict_test_sample(
    cls,
    sample_index,
    reduced_models,
    channel_index
):

    fp = selected_test_files[cls][sample_index]

    y_raw = load_channel(fp, channel_index)

    if y_raw is None:
        raise RuntimeError(
            f"Could not read selected image: {fp}"
        )

    block_idx = CLASS_BLOCK[cls]

    start = block_idx * BLOCK_SIZE
    end = start + BLOCK_SIZE

    Y = np.zeros(
        FULL_DIM, dtype=np.float32
    )

    Y[start:end] = y_raw[:BLOCK_SIZE]

    pred = forward_reduced_sparse_tensor(
        model=reduced_models[block_idx],
        Y=Y,
        full_dim=FULL_DIM
    )

    return pred


# =========================================================
# Plot Main Target vs Four TYY Predictions
# =========================================================

TYY_data = {}


def plot_channel_results(
    channel_name,
    channel_info,
    targets,
    reduced_models
):

    print(
        f"\nPlotting {channel_name.upper()} channel..."
    )

    sample_order = ["a", "b", "c", "d"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(16, 10),
        sharex=True,
        sharey=False
    )

    axes = axes.ravel()

    main_color = channel_info["color"]

    for ax, cls in zip(axes, sample_order):

        ax.set_facecolor("white")

        t = np.arange(FULL_DIM)

        target = np.asarray(
            targets[cls][:FULL_DIM],
            dtype=np.float32
        )

        ax.plot(
            t,
            target,
            color=main_color,
            lw=3.2,
            alpha=1.0,
            linestyle="-",
            zorder=1
        )

        for sample_idx in range(NUM_TEST_SAMPLES):

            pred = predict_test_sample(
                cls=cls,
                sample_index=sample_idx,
                reduced_models=reduced_models,
                channel_index=channel_info["index"]
            )

            pred = np.asarray(
                pred[:FULL_DIM],
                dtype=np.float32
            )

            ax.plot(
                t,
                pred,
                color=PRED_COLORS[sample_idx],
                lw=1.8,
                alpha=0.95,
                linestyle="-",
                zorder=2 + sample_idx
            )

            key = (
                f"{channel_name}_sample_{cls}_"
                f"{sample_idx + 1}"
            )

            TYY_data[key] = pred.copy()

        if cls in ["a", "c"]:

            ax.set_ylabel(
                "Amplitude",
                fontsize=22,
                fontweight="bold",
                color="black",
                labelpad=10
            )

        else:
            ax.set_ylabel("")

        ax.set_title(
            f"Wool Sample {cls.upper()}",
            fontsize=24,
            fontweight="bold",
            color="black",
            pad=12
        )

        ax.tick_params(
            axis="both",
            colors="black",
            labelsize=16,
            width=1.5,
            length=6
        )

        for tick in (
            ax.get_xticklabels()
            + ax.get_yticklabels()
        ):
            tick.set_fontweight("bold")

        ax.grid(False)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.spines["left"].set_color("black")
        ax.spines["left"].set_linewidth(1.5)

        ax.spines["bottom"].set_color("black")
        ax.spines["bottom"].set_linewidth(1.5)

    axes[2].set_xlabel(
        "Time step",
        fontsize=22,
        fontweight="bold",
        color="black",
        labelpad=10
    )

    axes[3].set_xlabel(
        "Time step",
        fontsize=22,
        fontweight="bold",
        color="black",
        labelpad=10
    )

    fig.tight_layout(
        pad=0.5,
        w_pad=0.2,
        h_pad=0.2
    )

    fig.savefig(
        channel_info["filename"],
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.show()

    print(
        f"Saved {channel_info['filename']}"
    )


# =========================================================
# BLOCK 1: RED CHANNEL WITH SPROTT R X
# Independent epochs and learning rates for subclasses A-D
# =========================================================

red_models = train_channel(
    channel_name="red",
    channel_index=CHANNELS["red"]["index"],
    targets=TARGETS["red"],
    learning_rates=CHANNELS["red"]["lr"],
    epochs=CHANNELS["red"]["epochs"]
)

plot_channel_results(
    channel_name="red",
    channel_info=CHANNELS["red"],
    targets=TARGETS["red"],
    reduced_models=red_models
)

gc.collect()


# =========================================================
# BLOCK 2: GREEN CHANNEL WITH SPROTT R Y
# Independent epochs and learning rates for subclasses A-D
# =========================================================

green_models = train_channel(
    channel_name="green",
    channel_index=CHANNELS["green"]["index"],
    targets=TARGETS["green"],
    learning_rates=CHANNELS["green"]["lr"],
    epochs=CHANNELS["green"]["epochs"]
)

plot_channel_results(
    channel_name="green",
    channel_info=CHANNELS["green"],
    targets=TARGETS["green"],
    reduced_models=green_models
)

gc.collect()


# =========================================================
# BLOCK 3: BLUE CHANNEL WITH SPROTT R Z
# Independent epochs and learning rates for subclasses A-D
# =========================================================

blue_models = train_channel(
    channel_name="blue",
    channel_index=CHANNELS["blue"]["index"],
    targets=TARGETS["blue"],
    learning_rates=CHANNELS["blue"]["lr"],
    epochs=CHANNELS["blue"]["epochs"]
)

plot_channel_results(
    channel_name="blue",
    channel_info=CHANNELS["blue"],
    targets=TARGETS["blue"],
    reduced_models=blue_models
)

gc.collect()


# =========================================================
# Save All Reconstructed TYY Series
# =========================================================

TYY_FILE = "reconstructed_TYY_all_channels.npz"

np.savez_compressed(
    TYY_FILE,
    **TYY_data
)

print(
    f"\nSaved {len(TYY_data)} TYY series to {TYY_FILE}"
)


# =========================================================
# BLOCK 4: RECONSTRUCT FOUR 2D ATTRACTORS (Y-Z)
#
# Y coordinate: Green-channel TYY (Sprott R y)
# Z coordinate: Blue-channel TYY (Sprott R z)
#
# One selected test sample per subclass.
# All reconstructed attractors are black.
# =========================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 11)
)

sample_order = ["a", "b", "c", "d"]

axes = axes.ravel()

for ax, cls in zip(axes, sample_order):

    sample_index = 1

    y = TYY_data[
        f"green_sample_{cls}_{sample_index}"
    ]

    z = TYY_data[
        f"blue_sample_{cls}_{sample_index}"
    ]

    ax.plot(
        y, z,
        color="black",
        linewidth=0.9,
        alpha=0.95
    )

    ax.set_title(
        f"Wool Sample {cls.upper()}",
        fontsize=22,
        fontweight="bold",
        color="black",
        pad=5
    )

    ax.set_xlabel(
        "Green TYY",
        fontsize=18,
        fontweight="bold",
        color="black",
        labelpad=7
    )

    ax.set_ylabel(
        "Blue TYY",
        fontsize=18,
        fontweight="bold",
        color="black",
        labelpad=7
    )

    ax.tick_params(
        axis="both",
        labelsize=14,
        colors="black",
        width=1.5,
        length=5
    )

    for tick in (
        ax.get_xticklabels()
        + ax.get_yticklabels()
    ):
        tick.set_fontweight("bold")

    ax.grid(False)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color("black")
    ax.spines["left"].set_linewidth(1.5)

    ax.spines["bottom"].set_color("black")
    ax.spines["bottom"].set_linewidth(1.5)

fig.subplots_adjust(
    left=0.09,
    right=0.97,
    bottom=0.08,
    top=0.94,
    wspace=0.22,
    hspace=0.25
)

fig.savefig(
    "four_reconstructed_2D_attractors.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    "four_reconstructed_2D_attractors.pdf",
    format="pdf",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

print("\nSaved four reconstructed 2D attractors:")
print("four_reconstructed_2D_attractors.png")
print("four_reconstructed_2D_attractors.pdf")