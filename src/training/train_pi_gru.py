import os
import sys
import math
import sqlite3
import pandas as pd
import torch

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.append(ROOT_DIR)

from src.models.pi_gru_model import BatteryPIGRU
from src.physics.constants import T_AMBIENT

TRAIN_DB = os.path.join(ROOT_DIR, "data", "battery_telemetry.db")
TEST_DB = os.path.join(ROOT_DIR, "data", "battery_test_data.db")
MODEL_SAVE_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_bms_v2.pth")


def load_cycles_padded(db_path: str):
    """cycle_id bazında sensör girdilerini, sıcaklık hedeflerini, Q_gen ve SOC_0'ı yükler."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM telemetry ORDER BY cycle_id, timestamp", conn)
    conn.close()

    groups = [g for _, g in df.groupby("cycle_id", sort=True)]
    max_len = max(len(g) for g in groups)
    n_cycles = len(groups)

    X = torch.zeros((n_cycles, max_len, 3), dtype=torch.float32)
    Y_temp = torch.zeros((n_cycles, max_len, 2), dtype=torch.float32)
    Y_q = torch.zeros((n_cycles, max_len, 1), dtype=torch.float32)
    soc_0 = torch.ones((n_cycles, 1), dtype=torch.float32)
    mask = torch.zeros((n_cycles, max_len, 1), dtype=torch.float32)

    for i, g in enumerate(groups):
        L = len(g)
        X[i, :L, 0] = torch.tensor(g["current_a"].values, dtype=torch.float32)
        X[i, :L, 1] = torch.tensor(g["voltage_v"].values, dtype=torch.float32)
        X[i, :L, 2] = torch.tensor(g["dt"].values, dtype=torch.float32)

        Y_temp[i, :L, 0] = torch.tensor(g["temp_surface_k"].values, dtype=torch.float32)
        Y_temp[i, :L, 1] = torch.tensor(g["temp_core_k"].values, dtype=torch.float32)
        Y_q[i, :L, 0] = torch.tensor(g["heat_gen_w_m3"].values, dtype=torch.float32)
        soc_0[i, 0] = float(g["initial_soc"].iloc[0])
        mask[i, :L, 0] = 1.0

    T_avg_0 = 0.5 * (Y_temp[:, 0, 0:1] + Y_temp[:, 0, 1:2])
    return X, Y_temp, Y_q, T_avg_0, soc_0, mask


def verify_step_equivalence(model, X_test, T_avg_0_test, soc_0_test, device):
    """forward() ile tek adımlık ONNX forward_step() arayüzünün birebir eşitliğini test eder."""
    model.eval()
    with torch.no_grad():
        T_seq, _, _ = model(X_test[:, :10, :], T_avg_0=T_avg_0_test, soc_0=soc_0_test)

        h = torch.zeros((model.num_layers, 1, model.hidden_size), device=device)
        T_avg = T_avg_0_test.clone()
        soc = soc_0_test.clone()
        T_amb = torch.full((1, 1), float(T_AMBIENT), device=device)

        step_preds = []
        for t in range(10):
            T_s, T_c, T_avg, _, h, soc = model.forward_step(
                X_test[:, t, 0:1], X_test[:, t, 1:2], X_test[:, t, 2:3],
                h, T_avg, soc, T_amb
            )
            step_preds.append(torch.cat([T_s, T_c], dim=-1))

        T_step = torch.stack(step_preds, dim=1)
        max_diff = (T_seq - T_step).abs().max().item()
    return max_diff


def train_and_evaluate():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PI-GRU (Deney 04) Eğitimi Başlıyor... Cihaz: {device}")

    X_train, Y_temp_train, Y_q_train, T_avg_0_train, soc_0_train, mask_train = load_cycles_padded(TRAIN_DB)
    X_train = X_train.to(device)
    Y_temp_train = Y_temp_train.to(device)
    Y_q_train = Y_q_train.to(device)
    T_avg_0_train = T_avg_0_train.to(device)
    soc_0_train = soc_0_train.to(device)
    mask_train = mask_train.to(device)

    rest_mask_train = ((X_train[:, :, 0:1].abs() <= 0.1) & (mask_train > 0.5)).float()

    model = BatteryPIGRU(hidden_size=32, num_layers=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    epochs = 1200
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    Q_SCALE = 2192.6  # Yeni kalibre hA/V: (Q_hat - Q_true) / Q_SCALE -> Kelvin cinsinden
    W_Q = 0.25
    W_REST = 1.00     # Dinlenme fazında gerçek PyBaMM gevşeme ısısına (Y_q_train) bağla

    best_loss = float("inf")
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    print("--- DENEY 04: PI-GRU (6 DÖNGÜ | SOC_0 | VOLUME-AVG HEATING | REST REF) ---")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        T_pred, Q_hat, _ = model(X_train, T_avg_0=T_avg_0_train, soc_0=soc_0_train)

        loss_temp = (((T_pred - Y_temp_train) ** 2) * mask_train).sum() / (mask_train.sum() * 2.0)
        q_err_k_sq = ((Q_hat - Y_q_train) / Q_SCALE) ** 2
        loss_q_kelvin = (q_err_k_sq * mask_train).sum() / mask_train.sum()
        loss_q_rest = (q_err_k_sq * rest_mask_train).sum() / rest_mask_train.sum().clamp(min=1.0)

        loss = loss_temp + W_Q * loss_q_kelvin + W_REST * loss_q_rest

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        loss_val = loss.item()
        if loss_val < best_loss:
            best_loss = loss_val
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

        if epoch % 200 == 0 or epoch == epochs - 1:
            t_rmse = math.sqrt(loss_temp.item())
            q_rmse = math.sqrt(((((Q_hat - Y_q_train) ** 2) * mask_train).sum() / mask_train.sum()).item())
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"Epoch {epoch:4d} | Train T_RMSE: {t_rmse:.4f} K | "
                f"Q_RMSE: {q_rmse:7.1f} W/m3 | GradNorm: {grad_norm:6.2f} | LR: {lr_now:.6f}"
            )

    # --- GÖRÜNMEYEN 1C TEST SETİ DEĞERLENDİRMESİ VE OTOPSİ ---
    print("\n--- GÖRÜNMEYEN TEST SONUÇLARI (1C SAKİN SÜRÜŞ + 30 DK SOĞUMA) ---")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device, weights_only=True))
    model.eval()

    X_test, Y_temp_test, Y_q_test, T_avg_0_test, soc_0_test, mask_test = load_cycles_padded(TEST_DB)
    X_test = X_test.to(device)
    Y_temp_test = Y_temp_test.to(device)
    Y_q_test = Y_q_test.to(device)
    T_avg_0_test = T_avg_0_test.to(device)
    soc_0_test = soc_0_test.to(device)

    with torch.no_grad():
        T_pred_test, Q_hat_test, _, Q_comp_test = model(
            X_test, T_avg_0=T_avg_0_test, soc_0=soc_0_test, return_components=True
        )

    valid_len = int(mask_test[0].sum().item())
    err_surf = (T_pred_test[0, :valid_len, 0] - Y_temp_test[0, :valid_len, 0]).abs()
    err_core = (T_pred_test[0, :valid_len, 1] - Y_temp_test[0, :valid_len, 1]).abs()
    q_err_test = math.sqrt(((Q_hat_test[0, :valid_len, 0] - Y_q_test[0, :valid_len, 0]) ** 2).mean().item())

    rho_cp, hA_V, tau_th = model.get_thermal_params()
    step_diff = verify_step_equivalence(model, X_test, T_avg_0_test, soc_0_test, device)

    surf_rmse = math.sqrt((err_surf ** 2).mean().item())
    core_rmse = math.sqrt((err_core ** 2).mean().item())

    print(f"Test Örnek Sayısı : {valid_len}")
    print(f"[YÜZEY]    MAE: {err_surf.mean().item():.4f} K | RMSE: {surf_rmse:.4f} K | Max Sapma: {err_surf.max().item():.4f} K")
    print(f"[ÇEKİRDEK] MAE: {err_core.mean().item():.4f} K | RMSE: {core_rmse:.4f} K | Max Sapma: {err_core.max().item():.4f} K")
    print(f"[ISI Q]    Test Q_RMSE: {q_err_test:.1f} W/m3")
    print(f"[FİZİK]    Kalibre rho_cp: {rho_cp.item():.1f} | hA/V: {hA_V.item():.1f} | tau_th: {tau_th.item():.1f} s")
    print(f"[ONNX]     forward vs forward_step Max Fark: {step_diff:.2e} K")

    # --- 3 REJİM OTOPSİSİ ---
    print("\n--- REJİM BAZLI HATA OTOPSİSİ (YÜZEY) ---")
    I_t = X_test[0, :valid_len, 0]
    V_t = X_test[0, :valid_len, 1]
    Q_true = Y_q_test[0, :valid_len, 0]
    Q_pred = Q_hat_test[0, :valid_len, 0]

    regimes = [
        ("High-SOC", (I_t > 0.1) & (V_t >= 3.5)),
        ("Low-SOC",  (I_t > 0.1) & (V_t < 3.5)),
        ("Rest",     I_t.abs() <= 0.1),
    ]
    for name, cond in regimes:
        rmse_r = math.sqrt((err_surf[cond] ** 2).mean().item())
        max_r = err_surf[cond].max().item()
        print(
            f"{name:10s} | N={int(cond.sum()):3d} | RMSE: {rmse_r:.4f} K | Max: {max_r:.4f} K | "
            f"TrueQ: {Q_true[cond].mean().item():7.1f} | PredQ: {Q_pred[cond].mean().item():7.1f} W/m3"
        )

    # --- 3 ISI BİLEŞENİ DOĞRULAMASI ---
    print("\n--- ISI BİLEŞENİ AYRIŞTIRMA KONTROLÜ (W/m3) ---")
    q_ohm = Q_comp_test[0, :valid_len, 0]
    q_ent = Q_comp_test[0, :valid_len, 1]
    q_rel = Q_comp_test[0, :valid_len, 2]
    for name, cond in [("Discharge", I_t > 0.1), ("Rest", I_t.abs() <= 0.1)]:
        print(
            f"{name:10s} | Ohmic: {q_ohm[cond].mean().item():7.1f} | "
            f"Entropic: {q_ent[cond].mean().item():7.1f} | "
            f"Relax: {q_rel[cond].mean().item():6.1f} | "
            f"TotalPred: {Q_pred[cond].mean().item():7.1f} (True: {Q_true[cond].mean().item():7.1f})"
        )

    print("\n--- EVRİM TABLOSU (GÖRÜNMEYEN 1C + 30 DK SOĞUMA TESTİ) ---")
    print("Deney 01 (5x64 MLP)        : Yüzey RMSE 10.4676 K | Max Sapma 31.9506 K")
    print("Deney 02 (Saf Veri GRU)    : Yüzey RMSE  3.0462 K | Max Sapma  7.2824 K")
    print("Deney 03 (PI-GRU v1)       : Yüzey RMSE  1.8850 K | Max Sapma  4.0918 K")
    print(f"Deney 04 (PI-GRU v2)       : Yüzey RMSE  {surf_rmse:.4f} K | Max Sapma  {err_surf.max().item():.4f} K")


if __name__ == "__main__":
    train_and_evaluate()