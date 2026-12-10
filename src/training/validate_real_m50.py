import os
import sys
import math
import h5py
import numpy as np
import torch
from scipy.optimize import minimize_scalar

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT_DIR)

from src.models.pi_gru_model import BatteryPIGRU
from src.physics.constants import RADIUS_MAX, THERMAL_COND_RADIAL

MAT_PATH = os.path.join(
    ROOT_DIR, "data", "external", "warwick_m50", "CoreTemperature_AgeingStudy",
    "LoadProfileTesting", "LoadProfile_dataTable.mat"
)
MODEL_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_bms_v2.pth")
DT_GRID = 5.0  # pi_gru_bms_v2 eğitim zaman adımı (5s)


def to_str(obj) -> str:
    return "".join(chr(int(c)) for c in obj[()].T.flatten() if int(c) > 0)


def extract_warwick_drives(mat_path: str, dt_grid: float = 5.0):
    """
    VP010, VP011, VP012 hücrelerindeki 3 dinamik sürüş + 60 dk pasif soğuma sekansını
    (Seg 03-04: High-SOC, Seg 08-09: Mid-SOC, Seg 13-14: Low-SOC) kayıpsız çıkarır.
    - mA -> A, akım işareti PyBaMM konvansiyonuna çevrilir (I_model = -I_warwick).
    - SOC_0, tam 4.20V CV şarj sonundaki (Seg 02 sonu, SOC=1.0) Coulomb entegrasyonundan hesaplanır.
    - 5s pencerelerde ortalamalar alınır; ayrıca RMS/Mean ısı farkı da kaydedilir.
    """
    drives = []
    with h5py.File(mat_path, "r") as f:
        mcos = f["#subsystem#"]["MCOS"][()].flatten()
        cols = f[mcos[12]][()].T.flatten()
        cells = [to_str(f[r]) for r in f[mcos[2]][()].T.flatten()]

        def get_arr(col_idx: int, cell_idx: int) -> np.ndarray:
            col_cell = f[cols[col_idx]]
            ref = col_cell[0, cell_idx] if col_cell.shape[0] == 1 else col_cell[cell_idx, 0]
            return f[ref][()].flatten()

        # (sürüş_seg_idx, soğuma_seg_idx, isim)
        drive_specs = [
            (3, 4, "High-SOC (~4.17V)"),
            (8, 9, "Mid-SOC  (~3.99V)"),
            (13, 14, "Low-SOC  (~3.69V)"),
        ]

        for ci, cname in enumerate(cells):
            prog_t = get_arr(8, ci)
            status = get_arr(6, ci)
            volt = get_arr(10, ci)
            curr_a = get_arr(11, ci) / 1000.0  # mA -> A (Warwick: deşarj negatif)
            cap_ah = get_arr(12, ci) / 1000.0  # mAh -> Ah
            surf_10hz = get_arr(14, ci)        # 10 Hz (°C)
            core_10hz = get_arr(15, ci)        # 10 Hz (°C)

            changes = np.where(np.diff(status) != 0)[0] + 1
            bounds = np.concatenate([[0], changes, [len(prog_t)]])

            # Tam 4.20V CC-CV şarj sonrası (Seg 01 sonu) ölçülen referans kapasite
            q_ref_ah = float(cap_ah[bounds[2] - 1])
            seg2_end_idx = bounds[3]

            # Seg 02 sonundan itibaren kümülatif Coulomb değişimi (şarj +, deşarj -)
            dt_all = np.diff(prog_t, prepend=prog_t[0])
            dt_all[0] = 0.0
            d_ah = (curr_a * dt_all) / 3600.0
            cum_ah_from_full = np.cumsum(d_ah) - np.sum(d_ah[:seg2_end_idx])

            core_valid = (cname != "VP011")

            for drv_seg, rest_seg, label in drive_specs:
                i_start = bounds[drv_seg]
                i_drv_end = bounds[drv_seg + 1] - 1
                i_end = bounds[rest_seg + 1] - 1

                t0 = float(prog_t[i_start])
                t_drv_end = float(prog_t[i_drv_end])
                t1 = float(prog_t[i_end])

                # Sürüş öncesi 60 dk dinlenmenin son 5 dakikası -> gerçek T_amb
                th_amb_s = max(0, int((t0 - 300.0) * 10))
                th_amb_e = int(t0 * 10)
                t_amb_surf_c = float(np.mean(surf_10hz[th_amb_s:th_amb_e]))
                t_amb_core_c = float(np.mean(core_10hz[th_amb_s:th_amb_e]))
                t_amb_k = (0.5 * (t_amb_surf_c + t_amb_core_c) if core_valid else t_amb_surf_c) + 273.15

                # Gerçek başlangıç SOC_0 (Seg 02 sonunda 1.00 referansı)
                soc_0 = float(np.clip(1.0 + cum_ah_from_full[i_start] / q_ref_ah, 0.0, 1.0))

                # 5.0 s zaman gridi üzerinde enerji & yük korunumlu pencere ortalamaları
                n_steps = int((t1 - t0) // dt_grid)
                t_edges = t0 + np.arange(n_steps + 1) * dt_grid
                e_edges = np.searchsorted(prog_t, t_edges)

                I_mod = np.zeros(n_steps, dtype=np.float32)
                I_rms = np.zeros(n_steps, dtype=np.float32)
                V_mod = np.zeros(n_steps, dtype=np.float32)
                T_surf_k = np.zeros(n_steps, dtype=np.float32)
                T_core_k = np.zeros(n_steps, dtype=np.float32)
                t_rel = np.arange(n_steps, dtype=np.float32) * dt_grid

                for k in range(n_steps):
                    a, b = int(e_edges[k]), int(e_edges[k + 1])
                    if b <= a:
                        a = max(0, b - 1)
                        b = a + 1
                    seg_i = -curr_a[a:b]  # PyBaMM işareti: deşarj (+), rejeneratif şarj (-)
                    I_mod[k] = float(np.mean(seg_i))
                    I_rms[k] = float(np.sqrt(np.mean(seg_i ** 2)))
                    V_mod[k] = float(np.mean(volt[a:b]))

                    # Termal (10 Hz, t_edges[k+1] pencere sonuna hizalı 1s ortalama)
                    th_b = min(len(surf_10hz), int(round(t_edges[k + 1] * 10)))
                    th_a = max(0, th_b - 10)
                    T_surf_k[k] = float(np.mean(surf_10hz[th_a:th_b])) + 273.15
                    T_core_k[k] = float(np.mean(core_10hz[th_a:th_b])) + 273.15

                drv_steps = int((t_drv_end - t0) // dt_grid)

                drives.append({
                    "cell": cname,
                    "label": label,
                    "core_valid": core_valid,
                    "q_ref_ah": q_ref_ah,
                    "soc_0": soc_0,
                    "t_amb_k": t_amb_k,
                    "t_rel": t_rel,
                    "drv_steps": drv_steps,
                    "I": I_mod,
                    "I_rms": I_rms,
                    "V": V_mod,
                    "T_surf": T_surf_k,
                    "T_core": T_core_k,
                })
    return drives


def fit_cooling_tau(t_rel: np.ndarray, T_meas: np.ndarray, t_amb: float, start_idx: int):
    """60 dk pasif soğuma fazından (I=0) doğrudan deneysel termal zaman sabitini (tau_real) fit eder."""
    # Soğuma başladıktan 60s sonra başla (iç radyal dengeleme geçsin), 30 dk boyunca fit et
    i0 = start_idx + int(60 / DT_GRID)
    i1 = min(len(t_rel), start_idx + int(1800 / DT_GRID))
    t_c = t_rel[i0:i1] - t_rel[i0]
    y_c = T_meas[i0:i1] - t_amb
    dT0 = float(y_c[0])
    if dT0 < 0.3:
        return float("nan"), float("nan")

    def loss_fn(tau):
        pred = dT0 * np.exp(-t_c / tau)
        return float(np.mean((pred - y_c) ** 2))

    res = minimize_scalar(loss_fn, bounds=(100.0, 2500.0), method="bounded")
    rmse = math.sqrt(res.fun)
    return float(res.x), rmse


def integrate_thermal(Q_hat: np.ndarray, T_avg_0: float, T_amb: float, rho_cp: float, hA_V: float, dt: float = 5.0):
    """Verilen Q_hat ve fiziksel parametrelerle Exact Exponential Euler + Fourier ayrımı."""
    tau = rho_cp / hA_V
    alpha = math.exp(-dt / tau)
    T_avg = np.zeros_like(Q_hat)
    T_curr = T_avg_0
    for k in range(len(Q_hat)):
        T_curr = T_amb + alpha * (T_curr - T_amb) + (1.0 - alpha) * (Q_hat[k] / hA_V)
        T_avg[k] = T_curr

    fourier_coeff = (RADIUS_MAX ** 2) / (4.0 * THERMAL_COND_RADIAL)
    dT = Q_hat * fourier_coeff
    T_core = T_avg + 0.5 * dT
    T_surf = T_avg - 0.5 * dT
    return T_surf, T_core, T_avg


def metrics(pred: np.ndarray, true: np.ndarray):
    diff = pred - true
    return {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "max": float(np.max(np.abs(diff))),
        "bias": float(np.mean(diff)),
    }


def main():
    print("Warwick LG M50 LoadProfile verisi çıkarılıyor (5s pencere ortalamaları)...")
    drives = extract_warwick_drives(MAT_PATH, dt_grid=DT_GRID)

    model = BatteryPIGRU(hidden_size=32, num_layers=1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    rho_cp_m, hA_V_m, tau_m = [x.item() for x in model.get_thermal_params()]
    print(f"Yüklenen Model: pi_gru_bms_v2 | rho_cp={rho_cp_m:.1f} | hA/V={hA_V_m:.1f} | tau={tau_m:.1f}s")

    # -------------------------------------------------------------------------
    # ÖN ADIM: Deneysel Pasif Soğuma Zaman Sabiti (Modelden Tamamen Bağımsız)
    # -------------------------------------------------------------------------
    print("\n=== 0. DENEYSEL FİZİK TEŞHİSİ (60 DK PASİF SOĞUMA + 5S RMS ORANI) ===")
    taus_exp = []
    for d in drives:
        T_avg_true = 0.5 * (d["T_surf"] + d["T_core"]) if d["core_valid"] else d["T_surf"]
        tau_r, fit_rmse = fit_cooling_tau(d["t_rel"], T_avg_true, d["t_amb_k"], d["drv_steps"])
        hA_V_exp = rho_cp_m / tau_r if not math.isnan(tau_r) else float("nan")
        if d["core_valid"] and not math.isnan(tau_r):
            taus_exp.append(tau_r)

        # 5s pencere ortalamasının I^2 enerji koruma oranı
        i_drv = d["I"][:d["drv_steps"]]
        irms_drv = d["I_rms"][:d["drv_steps"]]
        e_ratio = float(np.mean(i_drv ** 2) / (np.mean(irms_drv ** 2) + 1e-12))

        dT_max = float(np.max(d["T_core"] - d["T_surf"])) if d["core_valid"] else float("nan")
        print(
            f"  {d['cell']} | {d['label']} | SOC_0={d['soc_0']:.2f} | T_amb={d['t_amb_k']-273.15:.2f}C | "
            f"tau_real={tau_r:5.1f}s (fit={fit_rmse:.3f}K, eq hA/V={hA_V_exp:6.1f}) | "
            f"I^2_5s/1kHz={e_ratio:.3f} | Max(Core-Surf)={dT_max:4.2f}K"
        )

    tau_real_med = float(np.median(taus_exp))
    print(f"  -> Medyan Deneysel Soğuma Sabiti (VP010+VP012): tau_real = {tau_real_med:.1f} s "
          f"(PyBaMM modeli: {tau_m:.1f} s | Fark: {((tau_real_med/tau_m)-1)*100:+.1f}%)")

    # -------------------------------------------------------------------------
    # AŞAMA 1: SAF ZERO-SHOT (GRU + Fizik Sabitleri %100 Donuk)
    # -------------------------------------------------------------------------
    print("\n=== AŞAMA 1: SAF ZERO-SHOT (pi_gru_bms_v2 %100 DONUK, SIFIR KALİBRASYON) ===")
    q_cache = []
    zs_surf_rmses, zs_core_rmses = [], []

    for d in drives:
        L = len(d["I"])
        x = torch.zeros((1, L, 3), dtype=torch.float32)
        x[0, :, 0] = torch.from_numpy(d["I"])
        x[0, :, 1] = torch.from_numpy(d["V"])
        x[0, :, 2] = DT_GRID

        T_avg_0 = float(0.5 * (d["T_surf"][0] + d["T_core"][0])) if d["core_valid"] else float(d["T_surf"][0])
        with torch.no_grad():
            T_pred, Q_hat, _, Q_comp = model(
                x,
                T_avg_0=torch.tensor([[T_avg_0]], dtype=torch.float32),
                soc_0=torch.tensor([[d["soc_0"]]], dtype=torch.float32),
                T_amb=d["t_amb_k"],
                return_components=True,
            )

        T_s_pred = T_pred[0, :, 0].numpy()
        T_c_pred = T_pred[0, :, 1].numpy()
        q_np = Q_hat[0, :, 0].numpy()
        q_cache.append((q_np, T_avg_0, Q_comp[0].numpy()))

        ms = metrics(T_s_pred, d["T_surf"])
        if d["core_valid"]:
            mc = metrics(T_c_pred, d["T_core"])
            zs_surf_rmses.append(ms["rmse"])
            zs_core_rmses.append(mc["rmse"])
            core_str = f"Core RMSE={mc['rmse']:.3f}K (Max={mc['max']:.2f}K, Bias={mc['bias']:+.2f}K)"
        else:
            core_str = "Core=[TERS KUTUP HARİÇ]"

        print(
            f"  {d['cell']} | {d['label']} | "
            f"Surf RMSE={ms['rmse']:.3f}K (Max={ms['max']:.2f}K, Bias={ms['bias']:+.2f}K) | "
            f"{core_str} | Q_drv={q_np[:d['drv_steps']].mean():.0f} W/m3"
        )

    print(f"  -> Saf Zero-Shot Ortalama (VP010+VP012, 6 Sürüş): "
          f"Surf RMSE = {np.mean(zs_surf_rmses):.4f} K | Core RMSE = {np.mean(zs_core_rmses):.4f} K")

    # -------------------------------------------------------------------------
    # AŞAMA 2: YALNIZCA İKLİM ODASI hA/V KALİBRASYONU (GRU %100 DONUK)
    # -------------------------------------------------------------------------
    print("\n=== AŞAMA 2: YALNIZCA İKLİM ODASI hA/V KALİBRASYONU (VP010 FIT -> VP012 & VP011 TEST) ===")

    def vp010_loss(hA_V_cand):
        sq_errs = []
        for d, (q_np, T_avg_0, _) in zip(drives, q_cache):
            if d["cell"] != "VP010":
                continue
            Ts, Tc, _ = integrate_thermal(q_np, T_avg_0, d["t_amb_k"], rho_cp_m, hA_V_cand, DT_GRID)
            sq_errs.append(np.mean((Ts - d["T_surf"]) ** 2))
            sq_errs.append(np.mean((Tc - d["T_core"]) ** 2))
        return float(np.mean(sq_errs))

    res_h = minimize_scalar(vp010_loss, bounds=(500.0, 25000.0), method="bounded")
    hA_V_cal = float(res_h.x)
    tau_cal = rho_cp_m / hA_V_cal
    print(f"  VP010'dan Kalibre Edilen İklim Odası hA/V = {hA_V_cal:.1f} W/m3K "
          f"(PyBaMM: {hA_V_m:.1f} | Oran: {hA_V_cal/hA_V_m:.2f}x | Eşdeğer tau: {tau_cal:.1f}s)")

    cal_stats = {"VP010_s": [], "VP010_c": [], "VP012_s": [], "VP012_c": [], "VP011_s": []}
    for d, (q_np, T_avg_0, _) in zip(drives, q_cache):
        Ts, Tc, _ = integrate_thermal(q_np, T_avg_0, d["t_amb_k"], rho_cp_m, hA_V_cal, DT_GRID)
        ms = metrics(Ts, d["T_surf"])
        cal_stats[f"{d['cell']}_s"].append(ms["rmse"])
        if d["core_valid"]:
            mc = metrics(Tc, d["T_core"])
            cal_stats[f"{d['cell']}_c"].append(mc["rmse"])
            core_str = f"Core RMSE={mc['rmse']:.3f}K (Max={mc['max']:.2f}K, Bias={mc['bias']:+.2f}K)"
        else:
            core_str = "Core=[TERS KUTUP HARİÇ]"
        tag = "[FIT ]" if d["cell"] == "VP010" else "[TEST]"
        print(
            f"  {tag} {d['cell']} | {d['label']} | "
            f"Surf RMSE={ms['rmse']:.3f}K (Max={ms['max']:.2f}K, Bias={ms['bias']:+.2f}K) | {core_str}"
        )

    print(
        f"  -> Kalibre Sonuçlar -> "
        f"VP010 (Fit): Surf={np.mean(cal_stats['VP010_s']):.4f}K, Core={np.mean(cal_stats['VP010_c']):.4f}K | "
        f"VP012 (Görünmeyen Hücre): Surf={np.mean(cal_stats['VP012_s']):.4f}K, Core={np.mean(cal_stats['VP012_c']):.4f}K | "
        f"VP011 (Yüzey): Surf={np.mean(cal_stats['VP011_s']):.4f}K"
    )

    # -------------------------------------------------------------------------
    # AŞAMA 3: ÇEKİRDEK-YÜZEY FARKI VE FAZ GECİKMESİ OTOPSİSİ (FAZ B'YE KÖPRÜ)
    # -------------------------------------------------------------------------
    print("\n=== AŞAMA 3: ÇEKİRDEK-YÜZEY (T_core - T_surf) VE FAZ GECİKMESİ OTOPSİSİ ===")
    fourier_coeff = (RADIUS_MAX ** 2) / (4.0 * THERMAL_COND_RADIAL)
    for d, (q_np, _, _) in zip(drives, q_cache):
        if not d["core_valid"]:
            continue
        drv = d["drv_steps"]
        dT_true = d["T_core"][:drv] - d["T_surf"][:drv]
        dT_four = q_np[:drv] * fourier_coeff

        # Gerçek dT ile kararlı-durum Fourier dT arasındaki çapraz korelasyon gecikmesi (lag)
        a = dT_four - dT_four.mean()
        b = dT_true - dT_true.mean()
        best_lag, best_r = 0, -1.0
        for lag in range(-24, 61):  # -120s .. +300s (5s adımla)
            if lag >= 0:
                x1, x2 = a[:len(a) - lag], b[lag:]
            else:
                x1, x2 = a[-lag:], b[:len(b) + lag]
            r = float(np.dot(x1, x2) / ((np.linalg.norm(x1) * np.linalg.norm(x2)) + 1e-12))
            if r > best_r:
                best_r, best_lag = r, lag

        m_dt = metrics(dT_four, dT_true)
        print(
            f"  {d['cell']} | {d['label']} | "
            f"True dT: mean={dT_true.mean():.2f}K max={dT_true.max():.2f}K | "
            f"Fourier dT: mean={dT_four.mean():.2f}K max={dT_four.max():.2f}K | "
            f"dT RMSE={m_dt['rmse']:.3f}K | Faz Gecikmesi={best_lag*DT_GRID:+.0f}s (r={best_r:.3f})"
        )


if __name__ == "__main__":
    main()