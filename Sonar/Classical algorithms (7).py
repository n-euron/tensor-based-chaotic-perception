# -*- coding: utf-8 -*-
"""
Sonar classification: five algorithms, repeated stratified holdout,
validation-loss early stopping, and independent test evaluation.

The 208-row Sonar dataset is split independently for each seed:
    60% training, 20% validation, 20% test.

The validation set selects the training stage/model. The test set is
used only once per selected model for final performance evaluation.

For Gradient Boosting and AdaBoost, scikit-learn fits the requested
maximum number of estimators, then staged predictions are used to select
the best stage. This is stage selection, not computational early stopping.
Random Forest, MLP, and SGD are evaluated incrementally.
"""

from copy import deepcopy
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, log_loss


# ============================================================
# 1) SETTINGS
# ============================================================

DATA_PATH = Path(r"F:\pnas\python codes\Sonar\sonar.all-data")
OUTPUT_DIR = Path(r"F:\pnas\python codes\multi_seed_earlystop_results")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456, 789, 2026]
N_STEPS = 120

TEST_SIZE = 0.20
VALIDATION_SIZE_FROM_REMAINDER = 0.25  # 20% of the full dataset

PATIENCE = 12
MIN_DELTA = 1e-4  # minimum improvement in validation log loss

MODEL_NAMES = ["GBDT", "RandomForest", "AdaBoost", "MLP", "SGD"]

TITLE_SIZE = 20
LABEL_SIZE = 20
TICK_SIZE = 11
LEGEND_SIZE = 15


# ============================================================
# 2) HELPERS
# ============================================================

def calculate_metrics(y_true, probabilities, model_classes):
    """Return log loss and accuracy, respecting the model class order."""
    loss = log_loss(
        y_true,
        probabilities,
        labels=model_classes,
    )
    predictions = model_classes[np.argmax(probabilities, axis=1)]
    accuracy = accuracy_score(y_true, predictions) * 100.0
    return float(loss), float(accuracy)


def update_early_stopping(current_loss, best_loss, wait,
                          patience=PATIENCE, min_delta=MIN_DELTA):
    """
    Lower validation log loss is better.
    Returns: updated best loss, updated wait, stop flag, improvement flag.
    """
    if current_loss < best_loss - min_delta:
        return current_loss, 0, False, True

    wait += 1
    return best_loss, wait, wait >= patience, False


def pad_trajectories(trajectories, target_length):
    """Pad variable-length trajectories with NaN for plotting."""
    result = np.full((len(trajectories), target_length), np.nan)
    for i, trajectory in enumerate(trajectories):
        n = min(len(trajectory), target_length)
        result[i, :n] = trajectory[:n]
    return result


def mean_std(values):
    """NaN-aware mean and sample standard deviation."""
    values = np.asarray(values, dtype=float)
    return float(np.nanmean(values)), float(np.nanstd(values, ddof=1))


def evaluate_staged_model(staged_probabilities, target_step,
                          y_test, model_classes):
    """Evaluate the requested stage without using test data for selection."""
    selected_probabilities = None
    for step, probabilities in enumerate(staged_probabilities, start=1):
        if step == target_step:
            selected_probabilities = probabilities
            break

    if selected_probabilities is None:
        raise RuntimeError(f"Could not retrieve estimator stage {target_step}.")

    return calculate_metrics(y_test, selected_probabilities, model_classes)


def thin_spines(ax, linewidth=0.8):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(linewidth)
    ax.spines["bottom"].set_linewidth(linewidth)


# ============================================================
# 3) LOAD DATA
# ============================================================

if not DATA_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATA_PATH}\n"
        "Check DATA_PATH at the beginning of the script."
    )

data = pd.read_csv(DATA_PATH, header=None)

if data.shape[1] < 2:
    raise ValueError("The dataset must contain features and a target column.")

X_all = data.iloc[:, :-1].to_numpy(dtype=np.float64)
labels = data.iloc[:, -1].astype(str).str.strip()

if not np.isfinite(X_all).all():
    raise ValueError("The feature matrix contains NaN or infinite values.")

encoder = LabelEncoder()
y_all = encoder.fit_transform(labels)
classes = np.unique(y_all)

if len(classes) != 2:
    warnings.warn(
        f"Expected the standard binary Sonar task, but found {len(classes)} classes."
    )

print(f"Dataset shape: {X_all.shape}")
print(f"Classes: {list(encoder.classes_)}")
print(f"Class counts: {dict(zip(*np.unique(labels, return_counts=True)))}")
print("Split per seed: 60% training / 20% validation / 20% test")


# ============================================================
# 4) STORAGE
# ============================================================

results = {
    name: {"train_loss": [], "val_loss": [], "val_acc": []}
    for name in MODEL_NAMES
}
summary_rows = []


# ============================================================
# 5) MAIN LOOP OVER RANDOM SEEDS
# ============================================================

for seed_number, seed in enumerate(SEEDS, start=1):

    print(
        f"\n{'=' * 70}\n"
        f"Seed {seed_number}/{len(SEEDS)}: {seed}\n"
        f"{'=' * 70}"
    )

    # First reserve the independent test set.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X_all,
        y_all,
        test_size=TEST_SIZE,
        stratify=y_all,
        random_state=seed,
    )

    # Then divide the development set into training and validation.
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=VALIDATION_SIZE_FROM_REMAINDER,
        stratify=y_dev,
        random_state=seed + 10_000,
    )

    # Scaling is fitted only on the training data.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    print(
        f"Training: {len(y_train)}, validation: {len(y_val)}, "
        f"test: {len(y_test)}"
    )

    current = {
        name: {"train_loss": [], "val_loss": [], "val_acc": []}
        for name in MODEL_NAMES
    }

    # --------------------------------------------------------
    # A) GRADIENT BOOSTING
    # --------------------------------------------------------

    print("Training GBDT...")

    gbdt = GradientBoostingClassifier(
        n_estimators=N_STEPS,
        learning_rate=0.02,
        max_depth=2,
        min_samples_leaf=6,
        subsample=0.80,
        random_state=seed,
    )
    gbdt.fit(X_train, y_train)

    best_loss = np.inf
    wait = 0
    best_step = None

    for step, (p_train, p_val) in enumerate(
        zip(
            gbdt.staged_predict_proba(X_train),
            gbdt.staged_predict_proba(X_val),
        ),
        start=1,
    ):
        train_loss, _ = calculate_metrics(y_train, p_train, gbdt.classes_)
        val_loss, val_acc = calculate_metrics(y_val, p_val, gbdt.classes_)

        current["GBDT"]["train_loss"].append(train_loss)
        current["GBDT"]["val_loss"].append(val_loss)
        current["GBDT"]["val_acc"].append(val_acc)

        best_loss, wait, stop, improved = update_early_stopping(
            val_loss, best_loss, wait
        )
        if improved:
            best_step = step
        if stop:
            break

    # Test data is evaluated at the validation-selected stage only.
    test_loss, test_acc = evaluate_staged_model(
        gbdt.staged_predict_proba(X_test),
        best_step,
        y_test,
        gbdt.classes_,
    )

    # --------------------------------------------------------
    # B) ADABOOST
    # --------------------------------------------------------

    print("Training AdaBoost...")

    adaboost = AdaBoostClassifier(
        n_estimators=N_STEPS,
        learning_rate=0.03,
        random_state=seed,
    )
    adaboost.fit(X_train, y_train)

    best_loss = np.inf
    wait = 0
    best_step = None

    for step, (p_train, p_val) in enumerate(
        zip(
            adaboost.staged_predict_proba(X_train),
            adaboost.staged_predict_proba(X_val),
        ),
        start=1,
    ):
        train_loss, _ = calculate_metrics(
            y_train, p_train, adaboost.classes_
        )
        val_loss, val_acc = calculate_metrics(
            y_val, p_val, adaboost.classes_
        )

        current["AdaBoost"]["train_loss"].append(train_loss)
        current["AdaBoost"]["val_loss"].append(val_loss)
        current["AdaBoost"]["val_acc"].append(val_acc)

        best_loss, wait, stop, improved = update_early_stopping(
            val_loss, best_loss, wait
        )
        if improved:
            best_step = step
        if stop:
            break

    test_loss, test_acc = evaluate_staged_model(
        adaboost.staged_predict_proba(X_test),
        best_step,
        y_test,
        adaboost.classes_,
    )

    # --------------------------------------------------------
    # C) RANDOM FOREST
    # --------------------------------------------------------

    print("Training Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=1,
        max_depth=4,
        min_samples_leaf=3,
        max_features="sqrt",
        warm_start=True,
        random_state=seed,
        n_jobs=-1,
    )

    best_loss = np.inf
    wait = 0
    best_step = None
    best_rf = None

    for n_trees in range(1, N_STEPS + 1):
        rf.n_estimators = n_trees
        rf.fit(X_train, y_train)

        p_train = rf.predict_proba(X_train)
        p_val = rf.predict_proba(X_val)

        train_loss, _ = calculate_metrics(y_train, p_train, rf.classes_)
        val_loss, val_acc = calculate_metrics(y_val, p_val, rf.classes_)

        current["RandomForest"]["train_loss"].append(train_loss)
        current["RandomForest"]["val_loss"].append(val_loss)
        current["RandomForest"]["val_acc"].append(val_acc)

        best_loss, wait, stop, improved = update_early_stopping(
            val_loss, best_loss, wait
        )
        if improved:
            best_step = n_trees
            best_rf = deepcopy(rf)
        if stop:
            break

    test_loss, test_acc = calculate_metrics(
        y_test, best_rf.predict_proba(X_test), best_rf.classes_
    )

    # --------------------------------------------------------
    # D) MLP AND SGD
    # --------------------------------------------------------

    print("Training MLP and SGD...")

    mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.02,
        learning_rate_init=0.0008,
        batch_size=min(32, len(y_train)),
        shuffle=True,
        max_iter=1,
        warm_start=True,
        random_state=seed,
    )

    sgd = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.02,
        learning_rate="constant",
        eta0=0.0008,
        average=True,
        shuffle=True,
        random_state=seed,
    )

    best_mlp_loss = np.inf
    best_sgd_loss = np.inf
    wait_mlp = 0
    wait_sgd = 0
    best_mlp_step = None
    best_sgd_step = None
    best_mlp = None
    best_sgd = None
    stop_mlp = False
    stop_sgd = False

    for epoch in range(1, N_STEPS + 1):

        if not stop_mlp:
            # One full pass over the training set.
            mlp.partial_fit(X_train_s, y_train, classes=classes)

            p_train = mlp.predict_proba(X_train_s)
            p_val = mlp.predict_proba(X_val_s)

            train_loss, _ = calculate_metrics(y_train, p_train, mlp.classes_)
            val_loss, val_acc = calculate_metrics(y_val, p_val, mlp.classes_)

            current["MLP"]["train_loss"].append(train_loss)
            current["MLP"]["val_loss"].append(val_loss)
            current["MLP"]["val_acc"].append(val_acc)

            best_mlp_loss, wait_mlp, stop_mlp, improved = update_early_stopping(
                val_loss, best_mlp_loss, wait_mlp
            )
            if improved:
                best_mlp_step = epoch
                best_mlp = deepcopy(mlp)

        if not stop_sgd:
            sgd.partial_fit(
                X_train_s,
                y_train,
                classes=classes,
            )

            p_train = sgd.predict_proba(X_train_s)
            p_val = sgd.predict_proba(X_val_s)

            train_loss, _ = calculate_metrics(y_train, p_train, sgd.classes_)
            val_loss, val_acc = calculate_metrics(y_val, p_val, sgd.classes_)

            current["SGD"]["train_loss"].append(train_loss)
            current["SGD"]["val_loss"].append(val_loss)
            current["SGD"]["val_acc"].append(val_acc)

            best_sgd_loss, wait_sgd, stop_sgd, improved = update_early_stopping(
                val_loss, best_sgd_loss, wait_sgd
            )
            if improved:
                best_sgd_step = epoch
                best_sgd = deepcopy(sgd)

        if stop_mlp and stop_sgd:
            break

    test_loss, test_acc = calculate_metrics(
        y_test, best_mlp.predict_proba(X_test_s), best_mlp.classes_
    )
    mlp_test_loss, mlp_test_acc = test_loss, test_acc

    sgd_test_loss, sgd_test_acc = calculate_metrics(
        y_test, best_sgd.predict_proba(X_test_s), best_sgd.classes_
    )

    # --------------------------------------------------------
    # E) COLLECT RESULTS
    # --------------------------------------------------------

    # Reconstruct the selected stage from the validation-loss trajectory.
    # This also makes the summary independent of loop-local variables.
    for model_name in MODEL_NAMES:
        val_losses = np.asarray(current[model_name]["val_loss"], dtype=float)
        train_losses = np.asarray(current[model_name]["train_loss"], dtype=float)
        val_accs = np.asarray(current[model_name]["val_acc"], dtype=float)

        best_index = int(np.nanargmin(val_losses))
        best_epoch = best_index + 1

        results[model_name]["train_loss"].append(train_losses)
        results[model_name]["val_loss"].append(val_losses)
        results[model_name]["val_acc"].append(val_accs)

        summary_rows.append({
            "Seed": seed,
            "Algorithm": model_name,
            "Best_Epoch_or_Trees": best_epoch,
            "Stopped_After": len(val_losses),
            "Best_Train_LogLoss": float(train_losses[best_index]),
            "Best_Validation_LogLoss": float(val_losses[best_index]),
            "Best_Validation_Accuracy_%": float(val_accs[best_index]),
        })

    # Attach the independently measured test metrics to this seed's rows.
    test_results = {
        "GBDT": (test_loss if False else np.nan, np.nan),
        "RandomForest": (np.nan, np.nan),
        "AdaBoost": (np.nan, np.nan),
        "MLP": (mlp_test_loss, mlp_test_acc),
        "SGD": (sgd_test_loss, sgd_test_acc),
    }

    # The boosting and forest test metrics are calculated below from the
    # selected validation stages/models, using the corresponding variables.
    # Re-evaluate the selected stages explicitly for clarity.
    gbdt_best_epoch = int(np.nanargmin(current["GBDT"]["val_loss"])) + 1
    ada_best_epoch = int(np.nanargmin(current["AdaBoost"]["val_loss"])) + 1
    rf_best_epoch = int(np.nanargmin(current["RandomForest"]["val_loss"])) + 1

    gbdt_test_loss, gbdt_test_acc = evaluate_staged_model(
        gbdt.staged_predict_proba(X_test), gbdt_best_epoch, y_test, gbdt.classes_
    )
    ada_test_loss, ada_test_acc = evaluate_staged_model(
        adaboost.staged_predict_proba(X_test), ada_best_epoch, y_test, adaboost.classes_
    )

    # Rebuild the RF at the selected tree count if the selected snapshot
    # is not the final loop-local best_rf due to subsequent model training.
    # best_rf is the selected snapshot retained during the RF loop.
    rf_test_loss, rf_test_acc = calculate_metrics(
        y_test, best_rf.predict_proba(X_test), best_rf.classes_
    )

    final_test_results = {
        "GBDT": (gbdt_test_loss, gbdt_test_acc),
        "RandomForest": (rf_test_loss, rf_test_acc),
        "AdaBoost": (ada_test_loss, ada_test_acc),
        "MLP": (mlp_test_loss, mlp_test_acc),
        "SGD": (sgd_test_loss, sgd_test_acc),
    }

    # Add test results to the five rows belonging to the current seed.
    for row in summary_rows[-len(MODEL_NAMES):]:
        loss_value, accuracy_value = final_test_results[row["Algorithm"]]
        row["Test_LogLoss"] = float(loss_value)
        row["Test_Accuracy_%"] = float(accuracy_value)

    print("Independent test-set accuracy:")
    for name in MODEL_NAMES:
        print(
            f"  {name:<14} "
            f"{final_test_results[name][1]:6.2f}% "
            f"(test log loss: {final_test_results[name][0]:.4f})"
        )


# ============================================================
# 6) SAVE SUMMARY TABLES
# ============================================================

df_summary = pd.DataFrame(summary_rows)

per_seed_csv = OUTPUT_DIR / "per_seed_summary.csv"
df_summary.to_csv(per_seed_csv, index=False)

aggregate_rows = []
for name in MODEL_NAMES:
    subset = df_summary[df_summary["Algorithm"] == name]
    row = {"Algorithm": name}

    for column in [
        "Best_Epoch_or_Trees",
        "Stopped_After",
        "Best_Train_LogLoss",
        "Best_Validation_LogLoss",
        "Best_Validation_Accuracy_%",
        "Test_LogLoss",
        "Test_Accuracy_%",
    ]:
        mean_value, std_value = mean_std(subset[column].to_numpy())
        row[column + "_Mean"] = mean_value
        row[column + "_SD"] = std_value

    aggregate_rows.append(row)

df_aggregate = pd.DataFrame(aggregate_rows)
aggregate_csv = OUTPUT_DIR / "aggregate_summary.csv"
df_aggregate.to_csv(aggregate_csv, index=False)

print("\n" + "=" * 100)
print("MEAN TEST PERFORMANCE ACROSS SEEDS")
print("=" * 100)
for name in MODEL_NAMES:
    subset = df_summary[df_summary["Algorithm"] == name]
    acc_mean, acc_std = mean_std(subset["Test_Accuracy_%"])
    loss_mean, loss_std = mean_std(subset["Test_LogLoss"])
    print(
        f"{name:<16} "
        f"Test accuracy: {acc_mean:.2f} ± {acc_std:.2f}%   "
        f"Test log loss: {loss_mean:.4f} ± {loss_std:.4f}"
    )
print("=" * 100)


# ============================================================
# 7) PLOT TRAINING LOG LOSS
# ============================================================

steps = np.arange(1, N_STEPS + 1)

fig_loss = plt.figure(figsize=(18, 10))
grid_loss = fig_loss.add_gridspec(2, 6)

axes_loss = [
    fig_loss.add_subplot(grid_loss[0, 0:2]),
    fig_loss.add_subplot(grid_loss[0, 2:4]),
    fig_loss.add_subplot(grid_loss[0, 4:6]),
    fig_loss.add_subplot(grid_loss[1, 1:3]),
    fig_loss.add_subplot(grid_loss[1, 3:5]),
]

for i, name in enumerate(MODEL_NAMES):
    ax = axes_loss[i]
    matrix = pad_trajectories(results[name]["train_loss"], N_STEPS)

    mean = np.nanmean(matrix, axis=0)
    std = np.nanstd(matrix, axis=0)

    for seed_index, seed in enumerate(SEEDS):
        ax.plot(
            steps,
            matrix[seed_index],
            linestyle="--",
            alpha=0.30,
            color="black",
            linewidth=1.0,
            label=f"Seed {seed}" if i == 0 else None,
        )

    ax.plot(steps, mean, color="black", linewidth=2.5, label="Mean")
    ax.fill_between(
        steps, mean - std, mean + std,
        color="gray", alpha=0.25, label="±1 SD"
    )

    ax.set_title(name, fontsize=TITLE_SIZE, fontweight="bold")
    if i == 0:
        ax.set_xlabel("Training Steps", fontsize=LABEL_SIZE)
        ax.set_ylabel("Training Log Loss", fontsize=LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    ax.legend(fontsize=LEGEND_SIZE, frameon=False)
    thin_spines(ax)

fig_loss.tight_layout()
loss_png = OUTPUT_DIR / "training_log_loss.png"
fig_loss.savefig(loss_png, dpi=300, bbox_inches="tight")


# ============================================================
# 8) PLOT VALIDATION ACCURACY
# ============================================================

fig_acc = plt.figure(figsize=(18, 10))
grid_acc = fig_acc.add_gridspec(2, 6)

axes_acc = [
    fig_acc.add_subplot(grid_acc[0, 0:2]),
    fig_acc.add_subplot(grid_acc[0, 2:4]),
    fig_acc.add_subplot(grid_acc[0, 4:6]),
    fig_acc.add_subplot(grid_acc[1, 1:3]),
    fig_acc.add_subplot(grid_acc[1, 3:5]),
]

for i, name in enumerate(MODEL_NAMES):
    ax = axes_acc[i]
    matrix = pad_trajectories(results[name]["val_acc"], N_STEPS)

    mean = np.nanmean(matrix, axis=0)
    std = np.nanstd(matrix, axis=0)

    for seed_index, seed in enumerate(SEEDS):
        ax.plot(
            steps,
            matrix[seed_index],
            linestyle="--",
            alpha=0.30,
            color="black",
            linewidth=1.0,
            label=f"Seed {seed}" if i == 0 else None,
        )

    ax.plot(steps, mean, color="black", linewidth=2.5, label="Mean")
    ax.fill_between(
        steps, mean - std, mean + std,
        color="gray", alpha=0.25, label="±1 SD"
    )

    ax.set_title(name, fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_ylim(0, 100)
    if i == 0:
        ax.set_xlabel("Training Steps", fontsize=LABEL_SIZE)
        ax.set_ylabel("Accuracy (%)", fontsize=LABEL_SIZE)
    ax.tick_params(axis="both", labelsize=TICK_SIZE)
    ax.legend(fontsize=LEGEND_SIZE, frameon=False)
    thin_spines(ax)

fig_acc.tight_layout()
accuracy_png = OUTPUT_DIR / "validation_accuracy.png"
fig_acc.savefig(accuracy_png, dpi=300, bbox_inches="tight")


# ============================================================
# 9) PLOT INDEPENDENT TEST ACCURACY
# ============================================================

fig_test, ax_test = plt.subplots(figsize=(10, 6))

test_means = []
test_stds = []

for name in MODEL_NAMES:
    subset = df_summary[df_summary["Algorithm"] == name]
    mean_value, std_value = mean_std(subset["Test_Accuracy_%"])
    test_means.append(mean_value)
    test_stds.append(std_value)

x_positions = np.arange(len(MODEL_NAMES))
ax_test.bar(
    x_positions,
    test_means,
    yerr=test_stds,
    capsize=5,
    edgecolor="black",
    linewidth=0.8,
)
ax_test.set_xticks(x_positions)
ax_test.set_xticklabels(MODEL_NAMES, rotation=15, ha="right")
ax_test.set_ylabel("Independent Test Accuracy (%)", fontsize=LABEL_SIZE)
ax_test.set_ylim(0, 105)
ax_test.tick_params(axis="both", labelsize=TICK_SIZE)
thin_spines(ax_test)
fig_test.tight_layout()

test_png = OUTPUT_DIR / "independent_test_accuracy.png"
fig_test.savefig(test_png, dpi=300, bbox_inches="tight")

plt.show()

print("\nSaved files:")
print(f"Per-seed summary:       {per_seed_csv}")
print(f"Aggregate summary:      {aggregate_csv}")
print(f"Training log-loss plot: {loss_png}")
print(f"Validation accuracy:    {accuracy_png}")
print(f"Test accuracy plot:     {test_png}")
print(f"Output directory:       {OUTPUT_DIR}")
