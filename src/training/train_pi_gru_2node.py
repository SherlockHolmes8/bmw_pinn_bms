import os
import sys
import math
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT_DIR)

from src.models.pi_gru_model import BatteryPIGRU
from src.models.pi_gru_2node_model import BatteryPIGRU_2Node, CELL_VOLUME_M3
from src.training.validate_real_m50 import (
    MAT_PATH,
    MODEL_PATH as V2_MODEL_PATH,
    DT_GRID,
    extract_warwick_drives,
    metrics,
)

SAVE_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1.pth")


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_dt_phase_lag(dT_pred: np.ndarray, dT_true: np.ndarray, dt_grid: float = 5.0):
    """Gerçek dT = T_core - T_surf ile tahmin edilen dT arasındaki çapraz korelasyon gecikmesi (s)."""
    a = dT_pred - np.mean(dT_pred)
    b = dT_true - np.mean(dT_true)
    best_lag, best_r = 0, -1.0
    for lag in range(-24, 61):  # -120s .. +300s
        if lag >= 0:
            x1, x2 = a[:len(a) - lag], b[lag:]
        else:
            x1, x2 = a[-lag:], b[:len(b) + lag]
        denom = (np.linalg.norm(x1) * np.linalg.norm(x2)) + 1e-12
        r = float(np.dot(x1, x2) / denom)
        if r > best_r:
            best_r, best_lag = r, lag
    return best_lag * dt_grid, best_r


def build_tensor_batch(drive_list, dt_grid: float = 5.0):
    """Sürüş listesini ortak minimum uzunlukta (B, L, 4) tensör paketine dönüştürür."""
    min_len = min(len(d["I"]) for d in drive_list)
    B = len(drive_list)

    x = torch.zeros((B, min_len, 4), dtype=torch.float32)
    T_surf = torch.zeros((B, min_len), dtype=torch.float32)
    T_core = torch.zeros((B, min_len), dtype=torch.float32)
    T_core_0 = torch.zeros((B, 1), dtype=torch.float32)
    T_surf_0 = torch.zeros((B, 1), dtype=torch.float32)
    soc_0 = torch.zeros((B, 1), dtype=torch.float32)
    T_amb = torch.zeros((B, 1), dtype=torch.float32)

    for b, d in enumerate(drive_list):
        x[b, :, 0] = torch.from_numpy(d["I"][:min_len])
        x[b, :, 1] = torch.from_numpy(d["I_rms"][:min_len])
        x[b, :, 2] = torch.from_numpy(d["V"][:min_len])
        x[b, :, 3] = dt_grid

        T_surf[b] = torch.from_numpy(d["T_surf"][:min_len])
        T_core[b] = torch.from_numpy(d["T_core"][:min_len])

        T_surf_0[b, 0] = float(d["T_surf"][0])
        T_core_0[b, 0] = float(d["T_core"][0]) if d["core_valid"] else float(d["T_surf"][0])
        soc_0[b, 0] = float(d["soc_0"])
        T_amb[b, 0] = float(d["t_amb_k"])

    return x, T_surf, T_core, T_core_0, T_surf_0, soc_0, T_amb


def integrate_2node_from_Q(Q_seq, T_core_0, T_surf_0, T_amb, c_c, c_s, g_in, g_out, dt_val: float = 5.0):
    """Sabit dt için verilen Q_seq tensörünü (B, L) 2-düğümlü kesin çözücü ile entegre eder."""
    B, L = Q_seq.shape
    t_amb_vec = T_amb.view(B)
    theta_c = T_core_0.view(B) - t_amb_vec
    theta_s = T_surf_0.view(B) - t_amb_vec

    dt_t = torch.tensor(dt_val, dtype=Q_seq.dtype, device=Q_seq.device)
    m00, m01, m10, m11 = BatteryPIGRU_2Node.compute_2x2_transition(dt_t, c_c, c_s, g_in, g_out)

    ts_list, tc_list = [], []
    for t in range(L):
        theta_c, theta_s = BatteryPIGRU_2Node.thermal_step_from_M(
            theta_c, theta_s, Q_seq[:, t], g_in, g_out, m00, m01, m10, m11
        )
        ts_list.append(theta_s + t_amb_vec)
        tc_list.append(theta_c + t_amb_vec)

    return torch.stack(ts_list, dim=1), torch.stack(tc_list, dim=1)


def get_teacher_Q_for_drives(teacher: BatteryPIGRU, drives, dt_grid: float = 5.0):
    """Donuk pi_gru_bms_v2 öğretmeninden her sürüş için Q_pybamm (W/m^3) üretir."""
    q_list = []
    teacher.eval()
    with torch.no_grad():
        for d in drives:
            L = len(d["I"])
            x3 = torch.zeros((1, L, 3), dtype=torch.float32)
            x3[0, :, 0] = torch.from_numpy(d["I"])
            x3[0, :, 1] = torch.from_numpy(d["V"])
            x3[0, :, 2] = dt_grid
            T_avg_0 = float(0.5 * (d["T_surf"][0] + d["T_core"][0])) if d["core_valid"] else float(d["T_surf"][0])
            _, Q_hat, _ = teacher(
                x3,
                T_avg_0=torch.tensor([[T_avg_0]], dtype=torch.float32),
                soc_0=torch.tensor([[d["soc_0"]]], dtype=torch.float32),
                T_amb=d["t_amb_k"],
            )
            q_list.append(Q_hat[0, :, 0].numpy())
    return q_list


def stage_b1a_ablation(teacher: BatteryPIGRU, drives):
    """
    Aşama B.1a: GRU %100 Donuk (pi_gru_bms_v2 Q_hat) + Yalnızca 4 Fiziksel 2-Node Parametre Fit.
    Sadece VP010 üzerinde fit edilir, görünmeyen VP012 ve VP011 üzerinde değerlendirilir.
    """
    print("\n" + "=" * 78)
    print("AŞAMA B.1a: SAF 2-DÜĞÜMLÜ FİZİK ABLASYONU (GRU %100 DONUK | SADECE 4 PARAMETRE)")
    print("=" * 78)

    q_all = get_teacher_Q_for_drives(teacher, drives, DT_GRID)
    vp010_idx = [i for i, d in enumerate(drives) if d["cell"] == "VP010"]
    vp010_drives = [drives[i] for i in vp010_idx]

    x_tr, Ts_tr, Tc_tr, Tc0_tr, Ts0_tr, _, Tamb_tr = build_tensor_batch(vp010_drives, DT_GRID)
    L_tr = x_tr.shape[1]
    Q_tr = torch.stack([torch.from_numpy(q_all[i][:L_tr]) for i in vp010_idx], dim=0)

    # Sadece 4 fiziksel parametreyi tutan yardımcı model
    phys = BatteryPIGRU_2Node(hidden_size=32, num_layers=1)
    opt = torch.optim.Adam([phys.raw_c_tot, phys.raw_phi, phys.raw_g_in, phys.raw_g_out], lr=0.05)

    for ep in range(300):
        opt.zero_grad()
        c_c, c_s, g_in, g_out, _, _ = phys.get_thermal_params()
        Ts_hat, Tc_hat = integrate_2node_from_Q(Q_tr, Tc0_tr, Ts0_tr, Tamb_tr, c_c, c_s, g_in, g_out, DT_GRID)
        dT_hat = Tc_hat - Ts_hat
        dT_true = Tc_tr - Ts_tr
        loss = (
            torch.mean((Ts_hat - Ts_tr) ** 2)
            + torch.mean((Tc_hat - Tc_tr) ** 2)
            + 0.5 * torch.mean((dT_hat - dT_true) ** 2)
        )
        loss.backward()
        opt.step()

    si = phys.get_si_summary()
    print(
        f"VP010 Fit Parametreleri: c_tot={si['c_tot_vol']/1e6:.3f}e6 J/m3K | phi={si['phi_core']:.3f} | "
        f"g_in={si['g_in_vol']:.1f} | g_out={si['g_out_vol']:.1f} W/m3K"
    )
    print(
        f"  -> SI Hücre Birimleri: C_core={si['C_core_J_K']:.2f} J/K | C_surf={si['C_surf_J_K']:.2f} J/K | "
        f"R_in={si['R_in_K_W']:.2f} K/W | R_out={si['R_out_K_W']:.2f} K/W | "
        f"tau_fast={si['tau_fast_s']:.1f}s | tau_slow={si['tau_slow_s']:.1f}s"
    )

    stats = {"VP010_s": [], "VP010_c": [], "VP012_s": [], "VP012_c": [], "VP011_s": [], "VP012_dt": [], "VP012_lag": []}
    with torch.no_grad():
        c_c, c_s, g_in, g_out, _, _ = phys.get_thermal_params()
        for d, q_np in zip(drives, q_all):
            Q_t = torch.from_numpy(q_np).unsqueeze(0)
            Tc0 = torch.tensor([[float(d["T_core"][0]) if d["core_valid"] else float(d["T_surf"][0])]])
            Ts0 = torch.tensor([[float(d["T_surf"][0])]])
            Tamb = torch.tensor([[float(d["t_amb_k"])]])
            Ts_hat, Tc_hat = integrate_2node_from_Q(Q_t, Tc0, Ts0, Tamb, c_c, c_s, g_in, g_out, DT_GRID)

            ts_p = Ts_hat[0].numpy()
            tc_p = Tc_hat[0].numpy()
            ms = metrics(ts_p, d["T_surf"])
            stats[f"{d['cell']}_s"].append(ms["rmse"])

            if d["core_valid"]:
                mc = metrics(tc_p, d["T_core"])
                stats[f"{d['cell']}_c"].append(mc["rmse"])
                drv = d["drv_steps"]
                dT_p = tc_p[:drv] - ts_p[:drv]
                dT_t = d["T_core"][:drv] - d["T_surf"][:drv]
                m_dt = metrics(dT_p, dT_t)
                lag_s, lag_r = compute_dt_phase_lag(dT_p, dT_t, DT_GRID)
                if d["cell"] == "VP012":
                    stats["VP012_dt"].append(m_dt["rmse"])
                    stats["VP012_lag"].append(lag_s)
                c_str = f"Core={mc['rmse']:.3f}K (Max={mc['max']:.2f}K) | dT={m_dt['rmse']:.3f}K | Lag={lag_s:+.0f}s (r={lag_r:.3f})"
            else:
                c_str = "Core=[TERS KUTUP HARİÇ]"

            tag = "[FIT ]" if d["cell"] == "VP010" else "[TEST]"
            print(f"  {tag} {d['cell']} | {d['label']} | Surf={ms['rmse']:.3f}K (Max={ms['max']:.2f}K) | {c_str}")

    print(
        f"-> B.1a Özet | VP010(Fit): Surf={np.mean(stats['VP010_s']):.4f}K Core={np.mean(stats['VP010_c']):.4f}K | "
        f"VP012(Kör): Surf={np.mean(stats['VP012_s']):.4f}K Core={np.mean(stats['VP012_c']):.4f}K "
        f"dT={np.mean(stats['VP012_dt']):.3f}K Lag={np.mean(stats['VP012_lag']):+.0f}s | "
        f"VP011(Kör Yüzey): {np.mean(stats['VP011_s']):.4f}K"
    )
    return si, q_all


def build_synthetic_multic_distill_batch(teacher: BatteryPIGRU, dt_grid: float = 5.0):
    """
    Sim-to-Real öncesi çoklu C-rate (0.5C, 1.0C, 1.5C, 2.0C + dinlenme) bilgisini
    pi_gru_bms_v2 öğretmeninden damıtmak için sentetik elektriksel profiller üretir.
    """
    c_rates = [0.5, 1.0, 1.5, 2.0]
    L = 360  # 30 dakika (5s adımla)
    B = len(c_rates)
    x4 = torch.zeros((B, L, 4), dtype=torch.float32)
    x3 = torch.zeros((B, L, 3), dtype=torch.float32)
    soc0 = torch.full((B, 1), 0.95, dtype=torch.float32)

    for b, cr in enumerate(c_rates):
        i_val = cr * 5.0
        soc = 0.95
        for t in range(L):
            curr = i_val if t < 240 else 0.0
            soc = max(0.05, soc - curr * dt_grid / (5.0 * 3600.0))
            volt = float(np.clip(3.20 + 0.98 * soc - 0.035 * curr, 2.8, 4.2))
            x4[b, t, 0] = curr
            x4[b, t, 1] = abs(curr)
            x4[b, t, 2] = volt
            x4[b, t, 3] = dt_grid
            x3[b, t, 0] = curr
            x3[b, t, 1] = volt
            x3[b, t, 2] = dt_grid

    teacher.eval()
    with torch.no_grad():
        _, Q_teach, _ = teacher(
            x3,
            T_avg_0=torch.full((B, 1), 298.15),
            soc_0=soc0,
            T_amb=298.15,
        )
    return x4, soc0, Q_teach.squeeze(-1)


def stage_b1b_sim_to_real(teacher: BatteryPIGRU, drives, init_si: dict, q_all):
    """
    Aşama B.1b: BatteryPIGRU_2Node tam Sim-to-Real transferi.
    1) Çoklu C-rate + VP010 üzerinde pi_gru_bms_v2 Q_hat damıtması (hızlı vektörel ön-ısınma).
    2) YALNIZCA VP010 üzerinde uçtan uca 2-node + ısı bileşeni ince ayarı (sıfır VP012/VP011 sızıntısı).
    """
    print("\n" + "=" * 78)
    print("AŞAMA B.1b: SIM-TO-REAL 2-DÜĞÜMLÜ PI-GRU EĞİTİMİ (YALNIZCA VP010 -> KÖR VP012/VP011)")
    print("=" * 78)

    vp010_idx = [i for i, d in enumerate(drives) if d["cell"] == "VP010"]
    vp010_drives = [drives[i] for i in vp010_idx]
    x_tr, Ts_tr, Tc_tr, Tc0_tr, Ts0_tr, soc0_tr, Tamb_tr = build_tensor_batch(vp010_drives, DT_GRID)
    L_tr = x_tr.shape[1]
    Q_vp010_teach = torch.stack([torch.from_numpy(q_all[i][:L_tr]) for i in vp010_idx], dim=0)

    # Sentetik multi-C damıtma paketi (yüksek C-rate genellemesini korumak için)
    x_syn, soc0_syn, Q_syn_teach = build_synthetic_multic_distill_batch(teacher, DT_GRID)

    model = BatteryPIGRU_2Node(
        hidden_size=32,
        num_layers=1,
        q_nom_ah=5.0,
        init_c_tot=init_si["c_tot_vol"],
        init_phi=init_si["phi_core"],
        init_g_in=init_si["g_in_vol"],
        init_g_out=init_si["g_out_vol"],
    )

    # --- ADIM 1: Vektörel Isı Damıtması (Ön-Isınma, ~3 sn) ---
    print("Adım 1/2: PyBaMM öğretmeninden çoklu C-rate ısı başlığı ön-ısınması (200 epoch)...")
    neural_params = list(model.gru.parameters()) + list(model.heat_head.parameters())
    opt_pre = torch.optim.AdamW(neural_params, lr=5e-3, weight_decay=1e-4)

    for ep in range(200):
        opt_pre.zero_grad()
        q_vp, _, _, q_rel_vp, _, _ = model.predict_heat_sequence(x_tr, soc0_tr)
        q_sy, _, _, q_rel_sy, _, _ = model.predict_heat_sequence(x_syn, soc0_syn)
        rest_vp = (x_tr[:, :, 1] < 0.05).float()
        loss_pre = (
            torch.mean(((q_vp - Q_vp010_teach) / 10000.0) ** 2)
            + torch.mean(((q_sy - Q_syn_teach) / 10000.0) ** 2)
            + 0.5 * torch.mean(((q_rel_vp * rest_vp) / 1000.0) ** 2)
        )
        loss_pre.backward()
        torch.nn.utils.clip_grad_norm_(neural_params, 2.0)
        opt_pre.step()
    print(f"  -> Ön-ısınma tamamlandı | Son Q damıtma kaybı: {loss_pre.item():.5f}")

    # --- ADIM 2: Yalnızca VP010 Üzerinde Uçtan Uca 2-Node Sim-to-Real İnce Ayar ---
    print("Adım 2/2: VP010 üzerinde uçtan uca 2-düğümlü Sim-to-Real transferi (450 epoch)...")
    phys_params = [model.raw_c_tot, model.raw_phi, model.raw_g_in, model.raw_g_out]
    opt = torch.optim.AdamW(
        [
            {"params": neural_params, "lr": 1.2e-3, "weight_decay": 1.5e-3},
            {"params": phys_params, "lr": 1.5e-2, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=450, eta_min=5e-5)

    rest_mask = (x_tr[:, :, 1] < 0.05).float()
    best_loss = float("inf")
    best_state = None

    for ep in range(450):
        model.train()
        opt.zero_grad()

        T_pred, Q_hat, _, Q_comp = model(
            x_tr, Tc0_tr, Ts0_tr, soc0_tr, Tamb_tr, return_components=True
        )
        Ts_hat = T_pred[:, :, 0]
        Tc_hat = T_pred[:, :, 1]
        dT_hat = Tc_hat - Ts_hat
        dT_true = Tc_tr - Ts_tr

        # 1. Yüzey & Çekirdek sıcaklık kaybı + doğrudan çekirdek-yüzey gradyanı (faz kilidi)
        loss_surf = torch.mean((Ts_hat - Ts_tr) ** 2)
        loss_core = torch.mean((Tc_hat - Tc_tr) ** 2)
        loss_dt = torch.mean((dT_hat - dT_true) ** 2)

        # 2. Pasif soğuma (I=0) fazında sahte ısı üretimini yasakla
        q_rest = Q_hat.squeeze(-1) * rest_mask
        loss_rest_q = torch.mean((q_rest / 1000.0) ** 2)

        # 3. Çoklu C-rate çıpası (yüksek akım fiziğinin dağılmasını önler)
        q_sy, _, _, _, _, _ = model.predict_heat_sequence(x_syn, soc0_syn)
        loss_anchor = torch.mean(((q_sy - Q_syn_teach) / 15000.0) ** 2)

        loss = (
            1.0 * loss_surf
            + 1.2 * loss_core
            + 1.5 * loss_dt
            + 0.10 * loss_rest_q
            + 0.03 * loss_anchor
        )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item()
        opt.step()
        sched.step()

        # En iyi ağırlık seçimi SADECE VP010 eğitim metriğine göre yapılır (sıfır sızıntı)
        track_val = (loss_surf + loss_core + loss_dt).item()
        if track_val < best_loss:
            best_loss = track_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep % 90 == 0 or ep == 449:
            s_rmse = math.sqrt(loss_surf.item())
            c_rmse = math.sqrt(loss_core.item())
            dt_rmse = math.sqrt(loss_dt.item())
            print(
                f"  Epoch {ep:3d} | VP010 Surf={s_rmse:.4f}K | Core={c_rmse:.4f}K | "
                f"dT={dt_rmse:.4f}K | RestQ_L={loss_rest_q.item():.4f} | Grad={grad_norm:.2f}"
            )

    model.load_state_dict(best_state)
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"Model kaydedildi: {SAVE_PATH}")
    return model


def evaluate_full_report(model: BatteryPIGRU_2Node, drives):
    model.eval()
    si = model.get_si_summary()

    print("\n" + "=" * 78)
    print("FAZ B.1b NİHAİ SONUÇLAR — GÖRÜNMEYEN GERÇEK HÜCRELERDE KÖR DOĞRULAMA")
    print("=" * 78)
    print(
        f"[FİZİK 2-NODE] c_tot={si['c_tot_vol']/1e6:.3f}e6 J/m3K | phi_core={si['phi_core']:.3f} | "
        f"g_in={si['g_in_vol']:.1f} | g_out={si['g_out_vol']:.1f} W/m3K"
    )
    print(
        f"[SI HÜCRE]     C_core={si['C_core_J_K']:.2f} J/K | C_surf={si['C_surf_J_K']:.2f} J/K | "
        f"R_in={si['R_in_K_W']:.2f} K/W | R_out={si['R_out_K_W']:.2f} K/W | "
        f"tau_fast={si['tau_fast_s']:.1f}s | tau_slow={si['tau_slow_s']:.1f}s\n"
    )

    stats = {
        "VP010_s": [], "VP010_c": [], "VP010_dt": [], "VP010_lag": [],
        "VP012_s": [], "VP012_c": [], "VP012_dt": [], "VP012_lag": [],
        "VP011_s": [],
    }
    comp_rows = []

    with torch.no_grad():
        for d in drives:
            x, Ts_t, Tc_t, Tc0, Ts0, soc0, Tamb = build_tensor_batch([d], DT_GRID)
            T_pred, Q_hat, _, Q_comp = model(x, Tc0, Ts0, soc0, Tamb, return_components=True)

            ts_p = T_pred[0, :, 0].numpy()
            tc_p = T_pred[0, :, 1].numpy()
            ms = metrics(ts_p, d["T_surf"])
            stats[f"{d['cell']}_s"].append(ms["rmse"])

            if d["core_valid"]:
                mc = metrics(tc_p, d["T_core"])
                stats[f"{d['cell']}_c"].append(mc["rmse"])
                drv = d["drv_steps"]
                dT_p = tc_p[:drv] - ts_p[:drv]
                dT_true = d["T_core"][:drv] - d["T_surf"][:drv]
                m_dt = metrics(dT_p, dT_true)
                lag_s, lag_r = compute_dt_phase_lag(dT_p, dT_true, DT_GRID)
                stats[f"{d['cell']}_dt"].append(m_dt["rmse"])
                stats[f"{d['cell']}_lag"].append(lag_s)
                c_str = (
                    f"Core={mc['rmse']:.3f}K (Max={mc['max']:.2f}K, Bias={mc['bias']:+.2f}K) | "
                    f"dT={m_dt['rmse']:.3f}K | Lag={lag_s:+.0f}s (r={lag_r:.3f})"
                )
            else:
                c_str = "Core=[TERS KUTUP HARİÇ]"

            tag = "[EĞT ]" if d["cell"] == "VP010" else "[KÖR ]"
            print(f"  {tag} {d['cell']} | {d['label']} | Surf={ms['rmse']:.3f}K (Max={ms['max']:.2f}K) | {c_str}")

            if d["cell"] == "VP012":
                drv = d["drv_steps"]
                qc = Q_comp[0].numpy()
                comp_rows.append((
                    d["label"],
                    float(qc[:drv, 0].mean()),
                    float(qc[:drv, 1].mean()),
                    float(qc[:drv, 2].mean()),
                    float(Q_hat[0, :drv, 0].mean().item()),
                    float(Q_hat[0, drv:, 0].mean().item()),
                ))

    print("\n--- KÖR HÜCRE (VP012) ISI BİLEŞENİ AYRIŞTIRMA OTOPSİSİ (W/m3) ---")
    for lbl, qo, ql, qr, qtot, qrest in comp_rows:
        print(
            f"  {lbl} | Ohmic={qo:7.1f} | Entropic/Lin={ql:+7.1f} | Relax={qr:6.1f} | "
            f"TotalDrv={qtot:7.1f} | RestAvg={qrest:5.1f}"
        )

    # ONNX forward vs forward_step parite testi (VP012 Low-SOC üzerinde)
    vp012_low = [d for d in drives if d["cell"] == "VP012"][-1]
    x, _, _, Tc0, Ts0, soc0, Tamb = build_tensor_batch([vp012_low], DT_GRID)
    with torch.no_grad():
        T_seq, _, _ = model(x, Tc0, Ts0, soc0, Tamb)
        h_s = torch.zeros((model.num_layers, 1, model.hidden_size), dtype=torch.float32)
        tc_s, ts_s, soc_s = Tc0.clone(), Ts0.clone(), soc0.clone()
        step_surf, step_core = [], []
        for t in range(x.shape[1]):
            ts_s, tc_s, _, soc_s, h_s = model.forward_step(
                x[:, t:t+1, 0], x[:, t:t+1, 1], x[:, t:t+1, 2], x[:, t:t+1, 3],
                tc_s, ts_s, soc_s, h_s, Tamb
            )
            step_surf.append(ts_s[0, 0].item())
            step_core.append(tc_s[0, 0].item())
        max_diff_s = float(np.max(np.abs(T_seq[0, :, 0].numpy() - np.array(step_surf))))
        max_diff_c = float(np.max(np.abs(T_seq[0, :, 1].numpy() - np.array(step_core))))
    print(f"\n[ONNX PARİTE] forward vs forward_step Max Fark -> Surf: {max_diff_s:.2e} K | Core: {max_diff_c:.2e} K")

    print("\n--- GERÇEK LG M50 (KÖR VP012) EVRİM ÖZETİ ---")
    print("  Aşama 1 (Saf Zero-Shot, 1-Node+Fourier)       : Surf 1.328K | Core 1.152K | Lag +278s")
    print("  Aşama 2 (Tek Skaler hA/V, 1-Node+Fourier)     : Surf 0.444K | Core 0.697K | Lag +278s")
    print(
        f"  Faz B.1b (Sim-to-Real 2-Node PI-GRU, VP012)   : "
        f"Surf {np.mean(stats['VP012_s']):.4f}K | Core {np.mean(stats['VP012_c']):.4f}K | "
        f"dT {np.mean(stats['VP012_dt']):.3f}K | Lag {np.mean(stats['VP012_lag']):+.0f}s"
    )
    print(f"  Faz B.1b (Kör VP011 Yüzey, 3 Sürüş Ort.)      : Surf {np.mean(stats['VP011_s']):.4f}K")


def main():
    set_seed(42)
    print("Warwick LG M50 LoadProfile verisi hazırlanıyor...")
    drives = extract_warwick_drives(MAT_PATH, dt_grid=DT_GRID)

    teacher = BatteryPIGRU(hidden_size=32, num_layers=1)
    teacher.load_state_dict(torch.load(V2_MODEL_PATH, map_location="cpu", weights_only=True))
    teacher.eval()

    init_si, q_all = stage_b1a_ablation(teacher, drives)
    model_2node = stage_b1b_sim_to_real(teacher, drives, init_si, q_all)
    evaluate_full_report(model_2node, drives)


if __name__ == "__main__":
    main()