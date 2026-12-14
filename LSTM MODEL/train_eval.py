"""Train an LSTM on public movement data and evaluate it on group data."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


FEATURES = [
    "mean_speed_mps", "max_speed_mps", "min_speed_mps", "std_speed_mps",
    "mean_acceleration_mps2", "max_acceleration_mps2", "min_acceleration_mps2",
    "std_acceleration_mps2", "total_distance_m", "mean_bearing_degrees",
    "mean_turning_magnitude_degrees", "max_turning_magnitude_degrees",
]
LABEL = "activity"
CLASSES = ["walking", "running", "cycling"]


class ActivityLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=2,
                            dropout=0.2, batch_first=True)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden_size, num_classes))

    def forward(self, x):
        _, (hidden, _) = self.lstm(x)
        return self.classifier(hidden[-1])


def load_data(path, name):
    df = pd.read_csv(path)
    missing = [c for c in FEATURES + [LABEL] if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    df = df.copy()
    df[LABEL] = df[LABEL].astype(str).str.strip().str.lower()
    df = df[df[LABEL].isin(CLASSES)].copy()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(subset=FEATURES + [LABEL], inplace=True)
    print(f"{name}: {len(df):,} usable rows ({before - len(df):,} dropped)")
    if df.empty:
        raise ValueError(f"No usable rows in {name}")
    return df


def sequence_arrays(df, group_cols, sort_cols, scaler, encoder, length):
    """Create a left-padded history ending at each row; IDs/times only order data."""
    xs, ys = [], []
    for _, part in df.groupby(group_cols, sort=False, dropna=False):
        part = part.copy()
        ordering = list(sort_cols)
        if "start_time" in ordering:
            part["_time_order"] = pd.to_datetime(part["start_time"], errors="coerce", format="mixed")
            ordering = ["_time_order"] + [c for c in ordering if c != "start_time"]
        part = part.sort_values(ordering, kind="stable", na_position="last")
        values = scaler.transform(part[FEATURES].to_numpy(dtype=np.float32))
        labels = encoder.transform(part[LABEL].to_numpy())
        for end, label in enumerate(labels):
            start = max(0, end - length + 1)
            window = values[start:end + 1]
            if len(window) < length:
                window = np.concatenate((np.repeat(window[:1], length - len(window), axis=0), window))
            xs.append(window)
            ys.append(label)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_dir = Path(__file__).resolve().parent
    parser.add_argument("--train-csv", type=Path,
                        default=project_dir / "geolife_public_dataset_final.csv")
    parser.add_argument("--test-csv", type=Path,
                        default=project_dir / "Group_Dataset.csv")
    parser.add_argument("--sequence-length", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.sequence_length < 1:
        parser.error("--sequence-length must be at least 1")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    public = load_data(args.train_csv, "Public training data")
    group = load_data(args.test_csv, "Group test data")
    encoder = LabelEncoder().fit(CLASSES)
    group_cols = [c for c in ("trajectory_file", "activity_interval_id") if c in public.columns]
    sort_cols = [c for c in ("start_time", "window_id", "segment_id") if c in public.columns]
    if not group_cols:
        group_cols = [LABEL]
    if not sort_cols:
        sort_cols = [LABEL]

    # Keep complete trajectories together when making the validation split.
    source_group = group_cols[0]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=args.seed)
    fit_idx, val_idx = next(splitter.split(public, groups=public[source_group].astype(str)))
    fit_df, val_df = public.iloc[fit_idx].copy(), public.iloc[val_idx].copy()
    scaler = StandardScaler().fit(fit_df[FEATURES].to_numpy(dtype=np.float32))
    x_train, y_train = sequence_arrays(fit_df, group_cols, sort_cols, scaler, encoder, args.sequence_length)
    x_val, y_val = sequence_arrays(val_df, group_cols, sort_cols, scaler, encoder, args.sequence_length)
    if not len(x_train) or not len(x_val):
        raise ValueError("Could not create train/validation sequences")

    counts = np.bincount(y_train, minlength=len(CLASSES))
    weights = np.zeros(len(CLASSES), dtype=np.float32)
    present = counts > 0
    weights[present] = len(y_train) / (present.sum() * counts[present])
    model = ActivityLSTM(len(FEATURES), 64, len(CLASSES)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
                        batch_size=args.batch_size, shuffle=True)
    val_x = torch.from_numpy(x_val).to(device)
    val_y = torch.from_numpy(y_val).to(device)

    best_loss, best_state, stale = float("inf"), None, 0
    train_losses, validation_losses = [], []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            validation_loss = loss_fn(model(val_x), val_y).item()
        mean_train_loss = train_loss / len(x_train)
        train_losses.append(mean_train_loss)
        validation_losses.append(validation_loss)
        print(f"Epoch {epoch:02d}/{args.epochs}: train loss={mean_train_loss:.4f}, "
              f"validation loss={validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss, stale = validation_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale == 5:
                print("Early stopping after 5 epochs without validation improvement")
                break
    if best_state:
        model.load_state_dict(best_state)

    test_groups = [c for c in ("user_id", "track_id") if c in group.columns] or [LABEL]
    test_sort = [c for c in ("segment_id", "start_time") if c in group.columns] or [LABEL]
    if "start_time" in test_sort:
        group = group.copy()
        group["_time_order"] = pd.to_datetime(group["start_time"], errors="coerce", format="mixed")
        group = group.sort_values(test_groups + ["_time_order"] +
                                  [c for c in test_sort if c != "start_time"],
                                  kind="stable", na_position="last").drop(columns="_time_order").reset_index(drop=True)
    x_test, y_test = sequence_arrays(group, test_groups, test_sort, scaler, encoder, args.sequence_length)
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.from_numpy(x_test).to(device)).argmax(dim=1).cpu().numpy()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_test, y_pred, labels=np.arange(len(CLASSES)),
                                   target_names=encoder.classes_, zero_division=0, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(CLASSES)))
    print("\nGroup dataset results (class order: " + str(list(encoder.classes_)) + ")")
    print(classification_report(y_test, y_pred, labels=np.arange(len(CLASSES)),
                                target_names=encoder.classes_, zero_division=0))
    print("Confusion matrix (true rows, predicted columns):\n", matrix)

    # Training and validation loss by epoch.
    fig, ax = plt.subplots(figsize=(8, 5))
    epochs_run = np.arange(1, len(train_losses) + 1)
    ax.plot(epochs_run, train_losses, marker="o", label="Training loss")
    ax.plot(epochs_run, validation_losses, marker="o", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training and validation loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "training_validation_loss.png", dpi=160)
    plt.close(fig)

    # Save a count-based confusion matrix so the small test set stays interpretable.
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(encoder.classes_)), labels=encoder.classes_)
    ax.set_yticks(np.arange(len(encoder.classes_)), labels=encoder.classes_)
    ax.set_xlabel("Predicted activity")
    ax.set_ylabel("True activity")
    ax.set_title("Group test set: confusion matrix (counts)")
    threshold = matrix.max() / 2 if matrix.size and matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > threshold else "black", fontsize=12)
    fig.colorbar(image, ax=ax, label="Number of rows")
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Plot precision, recall, and F1 for each activity on the 0-1 scale.
    metric_names = ["precision", "recall", "f1-score"]
    metric_values = [[report[name][metric] for metric in metric_names]
                     for name in encoder.classes_]
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(encoder.classes_))
    bar_width = 0.24
    for i, metric in enumerate(metric_names):
        ax.bar(positions + (i - 1) * bar_width,
               [values[i] for values in metric_values], bar_width, label=metric)
    ax.set_xticks(positions, labels=encoder.classes_)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Group test set: per-activity scores")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output_dir / "class_metrics.png", dpi=160)
    plt.close(fig)

    # Show actual and predicted class for every test row using color-coded activity bands.
    actual_names = encoder.inverse_transform(y_test)
    predicted_names = encoder.inverse_transform(y_pred)
    palette = plt.get_cmap("tab10")
    colors = [palette(i) for i in range(len(encoder.classes_))]
    class_color = {name: colors[i] for i, name in enumerate(encoder.classes_)}
    fig, ax = plt.subplots(figsize=(max(9, len(y_test) * 0.42), 3.6))
    for row, names in enumerate((actual_names, predicted_names)):
        for col, name in enumerate(names):
            ax.add_patch(plt.Rectangle((col, row), 1, 1, color=class_color[name]))
    ax.set_xlim(0, len(y_test))
    ax.set_ylim(0, 2)
    ax.set_yticks([0.5, 1.5], labels=["Actual", "Predicted"])
    ax.set_xticks(np.arange(len(y_test)) + 0.5)
    ax.set_xticklabels(np.arange(1, len(y_test) + 1), rotation=90)
    ax.set_xlabel("Test row (in prediction CSV order)")
    ax.set_title("Actual vs predicted activity")
    ax.set_xticks(np.arange(len(y_test) + 1), minor=True)
    ax.set_yticks([0, 1, 2], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)
    legend_handles = [plt.Rectangle((0, 0), 1, 1, color=class_color[name], label=name)
                      for name in encoder.classes_]
    ax.legend(handles=legend_handles, title="Activity", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(args.output_dir / "actual_vs_predicted.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    comparison = pd.DataFrame({
        "test_row": np.arange(1, len(y_test) + 1),
        "actual_activity": actual_names,
        "predicted_activity": predicted_names,
    })
    comparison["correct"] = comparison["actual_activity"] == comparison["predicted_activity"]
    comparison.to_csv(args.output_dir / "actual_vs_predicted.csv", index=False)

    group["predicted_activity"] = encoder.inverse_transform(y_pred)
    group.to_csv(args.output_dir / "group_predictions.csv", index=False)
    (args.output_dir / "evaluation_report.json").write_text(json.dumps({
        "classes": list(encoder.classes_), "sequence_length": args.sequence_length,
        "test_rows": len(y_test), "classification_report": report,
        "confusion_matrix_true_rows_predicted_columns": matrix.tolist(),
    }, indent=2), encoding="utf-8")
    torch.save({"model_state_dict": model.state_dict(), "features": FEATURES,
                "classes": list(encoder.classes_), "sequence_length": args.sequence_length,
                "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()},
               args.output_dir / "activity_lstm.pt")
    print(f"Saved predictions, metrics, model, and graphs in {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
