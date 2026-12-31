from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

# ============================================================
# Sonar dataset:
# 1. PCA scatter plot
# 2. Find closest Mine-Rock pair
# 3. Plot their original 60-dimensional vectors
# ============================================================

DATA_PATH = Path(r"F:\pnas\python codes\Sonar\sonar.all-data")

PCA_OUTPUT = DATA_PATH.parent / "sonar_pca_scatter.png"
VECTOR_OUTPUT = DATA_PATH.parent / "closest_mine_rock_vectors.png"
CLASS_COLORS = {
    "M": "#1f77b4",  # Matplotlib default blue
    "R": "#ff7f0e"   # Matplotlib default orange
}
# ============================================================
# 1) Load data
# ============================================================

if not DATA_PATH.is_file():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, header=None)

X_all = df.iloc[:, :-1].to_numpy(dtype=np.float64)
labels = df.iloc[:, -1].astype(str).str.strip().to_numpy()

if X_all.shape[1] != 60:
    raise ValueError(f"Expected 60 features, found {X_all.shape[1]}")

# ============================================================
# 2) Encode labels
# ============================================================

encoder = LabelEncoder()
y_all = encoder.fit_transform(labels)

# ============================================================
# 3) Standardize features
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_all)

# ============================================================
# 4) PCA to 2D
# ============================================================

pca = PCA(n_components=2, random_state=42)

X_pca = pca.fit_transform(X_scaled)

evr = pca.explained_variance_ratio_

# ============================================================
# 5) Plot PCA scatter
# ============================================================

fig1, ax1 = plt.subplots(figsize=(8, 6))

for cls in np.unique(y_all):

    idx = (y_all == cls)
    cls_name = encoder.inverse_transform([cls])[0]

    ax1.scatter(
    X_pca[idx, 0],
    X_pca[idx, 1],
    s=45,
    alpha=0.75,
    color=CLASS_COLORS[cls_name],
    edgecolors="k",
    linewidths=0.3,
    label=f"Class {cls_name}"
)

ax1.set_xlabel(
    f"PC1 ({evr[0] * 100:.1f}% variance)",
    fontsize=20,
    fontweight="bold"
)

ax1.set_ylabel(
    f"PC2 ({evr[1] * 100:.1f}% variance)",
    fontsize=20,
    fontweight="bold"
)

ax1.legend(
    fontsize=24,
    prop={"weight": "bold"}
)


ax1.grid(False)

fig1.tight_layout()

fig1.savefig(PCA_OUTPUT, dpi=300)

plt.show()

print(f"Saved PCA plot to: {PCA_OUTPUT}")

print(
    f"Explained variance by PC1+PC2: "
    f"{(evr[0] + evr[1]) * 100:.2f}%"
)

# ============================================================
# 6) Find the closest Mine-Rock pair in original 60D feature space
# ============================================================

mine_idx = np.where(labels == "M")[0]
rock_idx = np.where(labels == "R")[0]

if len(mine_idx) == 0 or len(rock_idx) == 0:
    raise ValueError("Could not find both Mine (M) and Rock (R) samples.")

# Pairwise Euclidean distances using ORIGINAL features
distances = np.linalg.norm(
    X_all[mine_idx][:, None, :] -
    X_all[rock_idx][None, :, :],
    axis=2
)

# Locate the global minimum distance
i, j = np.unravel_index(
    np.argmin(distances),
    distances.shape
)

mine_sample_idx = mine_idx[i]
rock_sample_idx = rock_idx[j]

# Extract original 60-dimensional vectors
mine_vector = X_all[mine_sample_idx]
rock_vector = X_all[rock_sample_idx]

print("\nClosest Mine-Rock pair:")
print(f"Mine sample index: {mine_sample_idx}")
print(f"Rock sample index: {rock_sample_idx}")
print(f"Euclidean distance (original 60D): {distances[i, j]:.6f}")

print("\nVector dimensions:")
print(f"Mine: {mine_vector.shape}")
print(f"Rock: {rock_vector.shape}")

# ============================================================
# 7) Plot the two original 60-dimensional vectors
# ============================================================

fig2, ax2 = plt.subplots(figsize=(10, 5))

x = np.arange(1, 61)

ax2.plot(
    x, mine_vector,
    color=CLASS_COLORS["M"],
    linewidth=5,
    label="Mine"
)

ax2.plot(
    x, rock_vector,
    color=CLASS_COLORS["R"],
    linewidth=5,
    label="Rock"
)

ax2.set_xlabel(
    "Feature index",
    fontsize=20,
    fontweight="bold"
)

ax2.set_ylabel(
    "Amplitude",
    fontsize=20,
    fontweight="bold"
)

ax2.tick_params(
    axis="both",
    labelsize=12
)

ax2.legend(
    fontsize=24,
    prop={"weight": "bold"}
)

ax2.grid(False)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

fig2.tight_layout()

# ============================================================
# 8) Save and show
# ============================================================

fig2.savefig(VECTOR_OUTPUT, dpi=300)

plt.show()

print(f"\nSaved vector plot to: {VECTOR_OUTPUT}")