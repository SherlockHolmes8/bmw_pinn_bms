import os
import sys
import math
import sqlite3
import pandas as pd
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(ROOT_DIR)

from src.models.gru_pinn_model import BatteryGRUPINN

TRAIN_DB = os.path.join(ROOT_DIR, "data", "battery_telemetry.db")
TEST_DB = os.path.join(ROOT_DIR, "data", "battery_test_data.db")
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "models_saved", "gru_bms_v1.pth")


def load_cycles_padded(db_path: str):
    """Veritabanındaki her cycle_id'yi ayrı sekans olarak yükler ve maskeli tensör döndürür."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM telemetry ORDER BY cycle_id, timestamp", conn)
    conn.close()

    groups = [g for _, g in df.groupby("cycle_id", sort=True)]
    max_len = max(len(g) for g in groups)
    n_cycles = len(groups)

    X = torch.zeros((n_cycles, max_len, 3), dtype=torch.float32)
    Y = torch.zeros((n_cycles, max_len, 2), dtype=torch.float32)
    mask = torch.zeros((n_cycles, max_len, 1), dtype=torch.float32)

    for i, g in enumerate(groups):
        L = len(g)
        X[i, :L, 0] = torch.tensor(g["current_a"].values, dtype=torch.float32)
        X[i, :L, 1] = torch.tensor(g["voltage_v"].values, dtype=torch.float32)
        X[i, :L, 2] = torch.tensor(g["dt"].values, dtype=torch.float32)

        Y[i, :L, 0] = torch.tensor(g["temp_surface_k"].values, dtype=torch.float32)
        Y[i, :L, 1] = torch.tensor(g["temp_core_k"].values, dtype=torch.float32)
        mask[i, :L, 0] = 1.0

    return X, Y, mask


def train_and_evaluate():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GRU Eğitimi Başlıyor... Cihaz: {device}")

    X_train, Y_train, mask_train = load_cycles_padded(TRAIN_DB)
    X_train, Y_train, mask_train = X_train.to(device), Y_train.to(device), mask_train.to(device)

    model = BatteryGRUPINN(hidden_size=32, num_layers=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    epochs = 1500
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    best_loss = float("inf")
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    print("--- DENEY 02: SAF VERİ ODAKLI DURUM-UZAYI GRU (FİZİK KAPALI) ---")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        T_pred, _ = model(X_train)
        diff_sq = (T_pred - Y_train) ** 2
        loss = (diff_sq * mask_train).sum() / (mask_train.sum() * 2.0)

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        if loss_val < best_loss:
            best_loss = loss_val
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

        if epoch % 250 == 0 or epoch == epochs - 1:
            rmse = math.sqrt(loss_val)
            best_rmse = math.sqrt(best_loss)
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:4d} | Train RMSE: {rmse:.4f} K | "
                f"Best: {best_rmse:.4f} K | GradNorm: {grad_norm:.2f} | LR: {lr_now:.6f}"
            )

    # --- GÖRÜNMEYEN 1C TEST SETİ DEĞERLENDİRMESİ ---
    print("\n--- GÖRÜNMEYEN TEST SONUÇLARI (1C SAKİN SÜRÜŞ + 30 DK SOĞUMA) ---")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=True))
    model.eval()

    X_test, Y_test, mask_test = load_cycles_padded(TEST_DB)
    X_test, Y_test = X_test.to(device), Y_test.to(device)

    with torch.no_grad():
        T_pred_test, _ = model(X_test)

    valid_len = int(mask_test[0].sum().item())
    err_surf = (T_pred_test[0, :valid_len, 0] - Y_test[0, :valid_len, 0]).abs()
    err_core = (T_pred_test[0, :valid_len, 1] - Y_test[0, :valid_len, 1]).abs()

    surf_mae = err_surf.mean().item()
    surf_rmse = math.sqrt((err_surf ** 2).mean().item())
    surf_max = err_surf.max().item()

    core_mae = err_core.mean().item()
    core_rmse = math.sqrt((err_core ** 2).mean().item())
    core_max = err_core.max().item()

    print(f"Test Örnek Sayısı : {valid_len}")
    print(f"[YÜZEY] MAE: {surf_mae:.4f} K | RMSE: {surf_rmse:.4f} K | Max Sapma: {surf_max:.4f} K")
    print(f"[ÇEKİRDEK] MAE: {core_mae:.4f} K | RMSE: {core_rmse:.4f} K | Max Sapma: {core_max:.4f} K")
    print("(Referans 5x64 MLP Test RMSE: 10.4676 K | Max Sapma: 31.9506 K)")


if __name__ == "__main__":
    train_and_evaluate()