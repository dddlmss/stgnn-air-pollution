from pathlib import Path
import math

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.airkorea_dataset import (
    load_monthly_excel_files,
    preprocess_airkorea_dataframe,
    build_tensor_table_for_years,
    AirKoreaWindowDataset,
    FEATURE_COLS,
)
from src.models.stgnn_pm25 import STGNN_PM25, masked_mae, masked_rmse


def build_distance_free_graph(num_nodes: int, edge_dim: int = 2):
    adj = torch.ones(num_nodes, num_nodes, dtype=torch.bool)
    edge_attr = torch.zeros(num_nodes, num_nodes, edge_dim, dtype=torch.float32)
    return adj, edge_attr


def train_one_epoch(model, loader, optimizer, device, edge_attr, adj):
    model.train()
    total_loss = 0.0

    for batch in loader:
        x_hist = batch["x_hist"].to(device)
        y = batch["y"].to(device)

        optimizer.zero_grad()

        preds = model(
            x_hist=x_hist,
            edge_attr=edge_attr.to(device),
            adj=adj.to(device),
            horizon=y.shape[1],
            teacher_forcing_ratio=0.3,
            y_future=y,
        )

        loss = masked_mae(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def evaluate(model, loader, device, edge_attr, adj):
    model.eval()
    total_mae = 0.0
    total_rmse = 0.0

    for batch in loader:
        x_hist = batch["x_hist"].to(device)
        y = batch["y"].to(device)

        preds = model(
            x_hist=x_hist,
            edge_attr=edge_attr.to(device),
            adj=adj.to(device),
            horizon=y.shape[1],
            teacher_forcing_ratio=0.0,
            y_future=None,
        )

        total_mae += masked_mae(preds, y).item()
        total_rmse += masked_rmse(preds, y).item()

    n = max(len(loader), 1)
    return total_mae / n, total_rmse / n


@torch.no_grad()
def evaluate_ema_baseline(loader, device, pm25_index=0, alpha=0.5):
    """
    EMA over the input window:
    EMA_t = alpha * x_t + (1-alpha) * EMA_{t-1}
    Predict next PM2.5 as final EMA of PM2.5 history.
    """
    total_mae = 0.0
    total_rmse = 0.0

    for batch in loader:
        x_hist = batch["x_hist"].to(device)   # [B, T, N, F]
        y = batch["y"].to(device)             # [B, 1, N] if horizon=1

        pm25_hist = x_hist[..., pm25_index]   # [B, T, N]

        ema = pm25_hist[:, 0, :]              # [B, N]
        for t in range(1, pm25_hist.shape[1]):
            ema = alpha * pm25_hist[:, t, :] + (1 - alpha) * ema

        pred = ema.unsqueeze(1)               # [B, 1, N]

        total_mae += masked_mae(pred, y).item()
        total_rmse += masked_rmse(pred, y).item()

    n = max(len(loader), 1)
    return total_mae / n, total_rmse / n


def split_train_val_last_portion(X: np.ndarray, Y: np.ndarray, val_ratio: float = 0.2):
    T = len(X)
    split = int(T * (1 - val_ratio))
    return (X[:split], Y[:split]), (X[split:], Y[split:])


def main():
    project_root = Path(__file__).resolve().parents[2]
    raw_dir = project_root / "data" / "raw"

    input_len = 24
    horizon = 1
    batch_size = 32

    # 1) load
    df = load_monthly_excel_files(
        root_dir=raw_dir,
        years=(2023, 2024, 2025),
        months=(3, 4, 5),
    )

    # 2) preprocess
    df, stations = preprocess_airkorea_dataframe(df, min_station_coverage=0.95)

    print("\n================ DEBUG: DATAFRAME ================")

    print("Time range:")
    print(df["측정일시"].min(), "→", df["측정일시"].max())

    print("\nYear distribution:")
    print(df["year"].value_counts().sort_index())

    print("\nStations used:")
    print(stations)

    print("Number of stations:", len(stations))

    # safer first restriction: 8 stable stations
    stations = stations[:8]
    print("Using stations:", stations)

    # 3) explicit year split
    X_trainval, Y_trainval, trainval_times = build_tensor_table_for_years(df, stations, years=(2023, 2024))
    X_test, Y_test, test_times = build_tensor_table_for_years(df, stations, years=(2025,))

    print("\n================ DEBUG: TENSORS ================")

    print("Train+Val X shape:", X_trainval.shape)
    print("Train+Val Y shape:", Y_trainval.shape)

    print("Test X shape:", X_test.shape)
    print("Test Y shape:", Y_test.shape)



    # 4) split 2023-2024 into train/val chronologically
    (X_train, Y_train), (X_val, Y_val) = split_train_val_last_portion(X_trainval, Y_trainval, val_ratio=0.2)

    train_ds = AirKoreaWindowDataset(X_train, Y_train, input_len=input_len, horizon=horizon, stride=1)
    val_ds   = AirKoreaWindowDataset(X_val, Y_val, input_len=input_len, horizon=horizon, stride=1)
    test_ds  = AirKoreaWindowDataset(X_test, Y_test, input_len=input_len, horizon=horizon, stride=1)

    print("\n================ DEBUG: DATASETS ================")

    print("Train samples:", len(train_ds))
    print("Val samples:", len(val_ds))
    print("Test samples:", len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 5) graph
    num_nodes = len(stations)
    adj, edge_attr = build_distance_free_graph(num_nodes=num_nodes, edge_dim=2)

    # 6) model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = STGNN_PM25(
        node_input_dim=len(FEATURE_COLS),
        edge_input_dim=2,
        hidden_dim=64,
        msg_dim=64,
        gru_hidden_dim=64,
        pm25_index=0,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    # 7) EMA baseline first
    ema_val_mae, ema_val_rmse = evaluate_ema_baseline(val_loader, device, pm25_index=0, alpha=0.5)
    ema_test_mae, ema_test_rmse = evaluate_ema_baseline(test_loader, device, pm25_index=0, alpha=0.5)

    print("\nEMA baseline")
    print(f"Val  MAE  : {ema_val_mae:.4f}")
    print(f"Val  RMSE : {ema_val_rmse:.4f}")
    print(f"Test MAE  : {ema_test_mae:.4f}")
    print(f"Test RMSE : {ema_test_rmse:.4f}")

    # 8) train STGNN
    best_val_mae = math.inf
    best_path = project_root / "best_stgnn_pm25.pt"

    for epoch in range(1, 31):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, edge_attr, adj)
        val_mae, val_rmse = evaluate(model, val_loader, device, edge_attr, adj)

        print(
            f"Epoch {epoch:03d} | "
            f"train MAE {train_loss:.4f} | "
            f"val MAE {val_mae:.4f} | "
            f"val RMSE {val_rmse:.4f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(model.state_dict(), best_path)
            print(f"Saved best model to {best_path}")

    # 9) final test
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=False))
    test_mae, test_rmse = evaluate(model, test_loader, device, edge_attr, adj)

    print("\nSTGNN final test")
    print(f"Test MAE  : {test_mae:.4f}")
    print(f"Test RMSE : {test_rmse:.4f}")

    print("\nComparison")
    print(f"EMA   Test MAE  : {ema_test_mae:.4f}")
    print(f"STGNN Test MAE  : {test_mae:.4f}")
    print(f"EMA   Test RMSE : {ema_test_rmse:.4f}")
    print(f"STGNN Test RMSE : {test_rmse:.4f}")


if __name__ == "__main__":
    main()