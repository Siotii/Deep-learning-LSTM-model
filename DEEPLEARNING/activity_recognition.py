"""Activity recognition from GPS with CNN and LSTM.

Before running, install packages in the VS Code terminal:
    python -m pip install numpy pandas scikit-learn torch

Put CSV files in this folder. Required columns per GPS point:
    user_id, activity_id, timestamp, latitude, longitude, activity

Example:
    python activity_recognition.py

Edit PUBLIC_CSV and STRAVA_CSV below to match your filenames.
"""

from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, accuracy_score

# Change these to the names of your CSV files.
PUBLIC_CSV = "LSTM MODEL/geolife_public_dataset_final.csv"
STRAVA_CSV = "LSTM MODEL/Group_Dataset.csv"
OUTPUT_FOLDER = "model_output"
WINDOW_SIZE = 64
EPOCHS = 20
BATCH_SIZE = 64

FEATURE_NAMES = ["north_m", "east_m", "speed_mps", "acceleration_mps2", "turn"]


def load_data():
    files = [name for name in [PUBLIC_CSV, STRAVA_CSV] if Path(name).exists()]
    if not files:
        raise FileNotFoundError(
            "Put your CSV files beside this script and set PUBLIC_CSV / STRAVA_CSV at the top."
        )
    data = pd.concat([pd.read_csv(name) for name in files], ignore_index=True)
    required = ["activity_id", "timestamp", "latitude", "longitude", "activity"]
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    if "user_id" not in data:
        data["user_id"] = "one_user"
        print("Warning: no user_id column; the split will hold out activities, not people.")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True, errors="coerce")
    data["latitude"] = pd.to_numeric(data["latitude"], errors="coerce")
    data["longitude"] = pd.to_numeric(data["longitude"], errors="coerce")
    data["activity"] = data["activity"].astype(str).str.strip().str.lower()
    data = data.dropna(subset=["timestamp", "latitude", "longitude", "activity"])
    return data.sort_values(["user_id", "activity_id", "timestamp"])


def gps_features(track):
    lat = np.radians(track["latitude"].to_numpy(dtype=float))
    lon = np.radians(track["longitude"].to_numpy(dtype=float))
    times = track["timestamp"].astype("int64").to_numpy(dtype=float) / 1e9
    dt = np.diff(times, prepend=times[0])
    dt[0] = 1.0
    dt = np.clip(dt, 0.2, 60)
    north = np.diff(lat, prepend=lat[0]) * 6_371_000
    east = np.diff(lon, prepend=lon[0]) * 6_371_000 * np.cos(lat)
    speed = np.hypot(north, east) / dt
    acceleration = np.diff(speed, prepend=speed[0]) / dt
    heading = np.arctan2(east, north)
    turn = np.diff(heading, prepend=heading[0])
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    features = np.column_stack([north, east, speed, acceleration, turn])
    features[0] = 0
    return np.nan_to_num(features, nan=0, posinf=0, neginf=0).astype(np.float32)


def make_windows(data):
    windows, labels, users = [], [], []
    step = WINDOW_SIZE // 2
    for (_, _), track in data.groupby(["user_id", "activity_id"]):
        activity_labels = track["activity"].unique()
        if len(activity_labels) != 1:
            continue
        points = gps_features(track)
        if len(points) < WINDOW_SIZE // 2:
            continue
        for start in range(0, len(points), step):
            chunk = points[start:start + WINDOW_SIZE]
            if len(chunk) < WINDOW_SIZE // 2:
                break
            if len(chunk) < WINDOW_SIZE:
                chunk = np.pad(chunk, ((0, WINDOW_SIZE - len(chunk)), (0, 0)), mode="edge")
            windows.append(chunk)
            labels.append(activity_labels[0])
            users.append(str(track["user_id"].iloc[0]))
    if not windows:
        raise ValueError("No usable activities. Check your CSV columns and GPS points.")
    return np.stack(windows), np.array(labels), np.array(users)


class CNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(5, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            nn.Flatten(), nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.layers(x.transpose(1, 2))


class LSTM(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.sequence = nn.LSTM(5, 64, batch_first=True)
        self.output = nn.Linear(64, classes)

    def forward(self, x):
        sequence, _ = self.sequence(x)
        return self.output(sequence[:, -1, :])


def train_model(name, model, train_loader, valid_loader, mean, std, device):
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x = (x.to(device) - mean) / std
            y = y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
        model.eval()
        valid_losses = []
        with torch.no_grad():
            for x, y in valid_loader:
                x = (x.to(device) - mean) / std
                valid_losses.append(loss_fn(model(x), y.to(device)).item())
        print(f"{name} epoch {epoch + 1}/{EPOCHS}, validation loss: {np.mean(valid_losses):.4f}")
    return model


def main():
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)

    data = load_data()
    x, labels, users = make_windows(data)
    class_names = sorted(set(labels))
    if len(class_names) < 2:
        raise ValueError("Your data must contain at least two activity types.")
    label_ids = {name: i for i, name in enumerate(class_names)}
    y = np.array([label_ids[name] for name in labels], dtype=np.int64)

    # Split by person when there are 3+ people, otherwise hold out whole activities/windows.
    if len(set(users)) >= 3:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=7)
        train_valid, test = next(splitter.split(x, y, groups=users))
        splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=8)
        train_rel, valid_rel = next(splitter2.split(x[train_valid], y[train_valid], groups=users[train_valid]))
        train, valid = train_valid[train_rel], train_valid[valid_rel]
    else:
        print("Using a random window split; results may be overly optimistic for unseen people.")
        order = np.random.permutation(len(x))
        a, b = int(0.7 * len(x)), int(0.85 * len(x))
        train, valid, test = order[:a], order[a:b], order[b:]

    x_train = torch.tensor(x[train])
    x_valid, x_test = torch.tensor(x[valid]), torch.tensor(x[test])
    y_train, y_valid, y_test = (torch.tensor(y[i]) for i in (train, valid, test))
    mean = x_train.mean((0, 1)).view(1, 1, -1)
    std = x_train.std((0, 1), unbiased=False).clamp_min(1e-6).view(1, 1, -1)
    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(TensorDataset(x_valid, y_valid), batch_size=BATCH_SIZE)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=BATCH_SIZE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(OUTPUT_FOLDER)
    output.mkdir(exist_ok=True)

    for name, model in [("cnn", CNN(len(class_names))), ("lstm", LSTM(len(class_names)))]:
        model = train_model(name, model, train_loader, valid_loader, mean.to(device), std.to(device), device)
        model.eval()
        predictions = []
        with torch.no_grad():
            for batch, _ in test_loader:
                batch = (batch.to(device) - mean.to(device)) / std.to(device)
                predictions.extend(model(batch).argmax(1).cpu().numpy())
        print(f"\n{name.upper()} test accuracy: {accuracy_score(y_test.numpy(), predictions):.3f}")
        print(classification_report(y_test.numpy(), predictions, labels=list(range(len(class_names))), target_names=class_names, zero_division=0))
        torch.save({
            "model": model.cpu().state_dict(),
            "model_type": name,
            "classes": class_names,
            "features": FEATURE_NAMES,
            "mean": mean.view(-1).tolist(),
            "std": std.view(-1).tolist(),
            "window_size": WINDOW_SIZE,
        }, output / f"{name}.pt")
    print(f"\nSaved CNN and LSTM models in: {output.resolve()}")


if __name__ == "__main__":
    main()
