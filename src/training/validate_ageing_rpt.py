import os
import sys
import math
import h5py
import numpy as np
import torch
from scipy.optimize import minimize_scalar

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT_DIR)

from src.models.pi_gru_2node_model import BatteryPIGRU_2Node, CELL_VOLUME_M3
from src.training.validate_real_m50 import DT_GRID, metrics

RPT_PATH = os.path.join(
    ROOT_DIR, "data", "external", "warwick_m50", "CoreTemperature_AgeingStudy",
    "LongTermAgeing_450cycles", "LongTerm_RPT_dataTable.mat"
)
MODEL_2NODE_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1.pth")


def to_str(obj) -> str:
    arr = obj[()]
    return "".join(chr(int(c)) for c in arr.T.flatten() if int(c) > 0) if arr.size else ""


def is_ref_ds(obj) -> bool:
    return isinstance(obj, h5py.Dataset) and h5py.check_ref_dtype(obj.dtype) is not None


def get_elem(f, ds, idx: int):
    if not is_ref_ds(ds):
        return ds
    ref = ds[0, idx] if ds.shape[0] == 1 else ds[idx, 0]
    return f[ref] if ref else None


def get_rpt_arr(f, col_ds, row: int, rpt: int):
    sub = get_elem(f, get_elem(f, col_ds, row), rpt)
    if sub is None or is_ref_ds(sub):
        return None
    return sub[()].flatten()


def clean_1d(t: np.ndarray, y: np.ndarray) -> np.ndarray:
    fin = np.isfinite(y)
    if np.all(fin):
        return y
    if not np.any(fin):
        return np.zeros_like(y)
    return np.interp(t, t[fin], y[fin])


def detect_thermal_sampling(core: np.ndarray, t_dur_s: float):
    """
    CoreTemp tepe noktası (Step 9 bitişi) gerisindeki deşarj yükselme süresinden
    gerçek örnekleme frekansını (Hz) otomatik tespit eder.
    """
    n_th = len(core)
    idx_pk = int(np.nanargmax(core))
    peak_val = float(core[idx_pk])

    best_hz, best_score = 1.0, float("inf")
    for hz in (1.0, 2.0, 5.0, 10.0, 20.0, 25.0):
        # Step 9 başlangıcı (t_dur_s önce) ve öncesi (-300s) düz ortam platosu olmalı
        i_start = idx_pk - int(round(t_dur_s * hz))
        i_pre = i_start - int(round(300.0 * hz))
        i_mid = idx_pk - int(round(0.5 * t_dur_s * hz))
        i_cool = idx_pk + int(round(1200.0 * hz))
        if i_pre < 0 or i_cool >= n_th:
            continue

        pre_seg = core[i_pre:i_start]
        if not np.all(np.isfinite(pre_seg)):
            continue

        t_pre_std = float(np.std(pre_seg))
        t_pre_mean = float(np.mean(pre_seg))
        t_mid_val = float(core[i_mid])
        t_cool_val = float(core[i_cool])

        # Fiziksel 1C deşarj imzası:
        # 1) Öncesi düz (~24..28C), 2) Ortası yükselmiş (>+3C), 3) +20 dk sonra belirgin soğumuş
        rise_total = peak_val - t_pre_mean
        rise_mid = t_mid_val - t_pre_mean
        cool_drop = peak_val - t_cool_val
        if rise_total < 8.0 or rise_mid < 2.0 or cool_drop < 4.0:
            continue

        # Deşarj başından 180s sonra yükselme başlamış olmalı; öncesinde düz olmalı
        i_after = i_start + int(round(180.0 * hz))
        rise_onset = float(core[i_after]) - t_pre_mean
        if rise_onset < 0.3 or rise_onset > 6.0:
            continue

        score = t_pre_std + abs(rise_mid / rise_total - 0.50) * 5.0
        if score < best_score:
            best_score = score
            best_hz = hz

    return best_hz, idx_pk, (best_score < float("inf"))


def extract_rpt_discharges(rpt_path: str, dt_grid: float = 5.0):
    """
    VP010, VP011, VP012 için RPT[01..09] içindeki Step 9 (1C deşarj) + Step 11 (60 dk soğuma)
    sekanslarını çıkarır, otomatik frekans/ofset hizalar ve kalite kontrolünden geçirir.
    """
    records = []
    skipped = []

    with h5py.File(rpt_path, "r") as f:
        mcos = f["#subsystem#"]["MCOS"][()].flatten()
        col_names = [to_str(f[r]) for r in f[mcos[60]][()].T.flatten()]
        col_refs = f[mcos[55]][()].T.flatten()
        col_map = {name: f[col_refs[i]] for i, name in enumerate(col_names)}

        for row, cname in [(3, "VP010"), (4, "VP011"), (5, "VP012")]:
            for rpt_idx in range(1, 10):
                pt = get_rpt_arr(f, col_map["ProgTime"], row, rpt_idx)
                st = get_rpt_arr(f, col_map["Step"], row, rpt_idx)
                volt = get_rpt_arr(f, col_map["Voltage_V_"], row, rpt_idx)
                curr = get_rpt_arr(f, col_map["Current_A_"], row, rpt_idx)
                surf = get_rpt_arr(f, col_map["SurfTemp_C_"], row, rpt_idx)
                core = get_rpt_arr(f, col_map["CoreTemp_C_"], row, rpt_idx)

                m9 = (st == 9)
                m11 = (st == 11)
                if not np.any(m9) or not np.any(m11):
                    skipped.append((cname, rpt_idx, "Step 9 veya Step 11 eksik"))
                    continue

                i9 = np.where(m9)[0]
                i11 = np.where(m11)[0]
                t0 = float(pt[i9[0]])
                t_drv_end = float(pt[i9[-1]])
                t1 = float(pt[i11[-1]])
                t_dur = t_drv_end - t0

                # Elektriksel pencere (NaN temizliği)
                e_mask = (pt >= t0) & (pt <= t1)
                pt_w = pt[e_mask]
                curr_w = clean_1d(pt_w, curr[e_mask])
                volt_w = clean_1d(pt_w, volt[e_mask])

                # Gerçek 1C deşarj kapasitesi (Step 9 Coulomb entegrasyonu)
                pt9 = pt[i9]
                c9 = clean_1d(pt9, curr[i9])
                dt9 = np.diff(pt9, prepend=pt9[0])
                dt9[0] = 0.0
                q_actual_ah = float(-np.sum(c9 * dt9) / 3600.0)

                # Termal örnekleme frekansı ve keskin tepe hizalaması
                hz, idx_pk, ok_hz = detect_thermal_sampling(core, t_dur)
                if not ok_hz:
                    skipped.append((cname, rpt_idx, f"Termal 1C tepe imzası doğrulanamadı (N_th={len(core):,})"))
                    continue

                # t_thermal(idx_pk) == t_drv_end olacak şekilde ofset:
                # idx(t_prog) = idx_pk + (t_prog - t_drv_end) * hz
                offset_s = (idx_pk / hz) - t_drv_end

                # 5s gridine enerji & yük korunumlu pencereleme
                n_steps = int((t1 - t0) // dt_grid)
                t_edges = t0 + np.arange(n_steps + 1) * dt_grid
                e_edges = np.searchsorted(pt_w, t_edges)

                I_mod = np.zeros(n_steps, dtype=np.float32)
                I_rms = np.zeros(n_steps, dtype=np.float32)
                V_mod = np.zeros(n_steps, dtype=np.float32)
                T_surf_k = np.zeros(n_steps, dtype=np.float32)
                T_core_k = np.zeros(n_steps, dtype=np.float32)
                t_rel = np.arange(n_steps, dtype=np.float32) * dt_grid

                # Başlangıç ortam sıcaklığı (t0 öncesi 180s ortalama)
                amb_e = int(round(idx_pk + (t0 - t_drv_end) * hz))
                amb_s = max(0, amb_e - int(round(180.0 * hz)))
                if amb_e <= amb_s or not np.all(np.isfinite(core[amb_s:amb_e])) or not np.all(np.isfinite(surf[amb_s:amb_e])):
                    skipped.append((cname, rpt_idx, "T_amb penceresi geçersiz/NaN"))
                    continue

                t_amb_surf_c = float(np.mean(surf[amb_s:amb_e]))
                t_amb_core_c = float(np.mean(core[amb_s:amb_e]))
                # Sensörler arası statik ofset farkı (kalibrasyon kontrolü için kaydet)
                sensor_offset_c = t_amb_core_c - t_amb_surf_c
                t_amb_k = 0.5 * (t_amb_surf_c + t_amb_core_c) + 273.15

                valid_th = True
                for k in range(n_steps):
                    a, b = int(e_edges[k]), int(e_edges[k + 1])
                    if b <= a:
                        a = max(0, b - 1)
                        b = a + 1
                    seg_i = -curr_w[a:b]  # PyBaMM işareti: deşarj (+)
                    I_mod[k] = float(np.mean(seg_i))
                    I_rms[k] = float(np.sqrt(np.mean(seg_i ** 2)))
                    V_mod[k] = float(np.mean(volt_w[a:b]))

                    th_b = int(round(idx_pk + (t_edges[k + 1] - t_drv_end) * hz))
                    th_a = max(0, th_b - max(1, int(round(hz))))
                    if th_b > len(core) or th_a < 0 or th_b <= th_a:
                        valid_th = False
                        break
                    s_seg = surf[th_a:th_b]
                    c_seg = core[th_a:th_b]
                    if not (np.all(np.isfinite(s_seg)) and np.all(np.isfinite(c_seg))):
                        valid_th = False
                        break
                    T_surf_k[k] = float(np.mean(s_seg)) + 273.15
                    T_core_k[k] = float(np.mean(c_seg)) + 273.15

                if not valid_th:
                    skipped.append((cname, rpt_idx, "Termal pencere sınır dışı veya NaN"))
                    continue

                # Sensör bütünlüğü kontrolü (kopmuş/kayan yüzey termokuplu filtresi)
                corr = float(np.corrcoef(T_surf_k, T_core_k)[0, 1])
                if corr < 0.90 or abs(sensor_offset_c) > 1.5:
                    skipped.append((
                        cname, rpt_idx,
                        f"Sensör anomalisi (corr={corr:.3f}, T0_offset={sensor_offset_c:+.2f}K)"
                    ))
                    continue

                drv_steps = int(t_dur // dt_grid)
                records.append({
                    "cell": cname,
                    "rpt": rpt_idx,
                    "cycles_est": rpt_idx * 50,
                    "q_actual_ah": q_actual_ah,
                    "hz": hz,
                    "offset_s": offset_s,
                    "sensor_offset_c": sensor_offset_c,
                    "corr": corr,
                    "t_amb_k": t_amb_k,
                    "t_rel": t_rel,
                    "drv_steps": drv_steps,
                    "I": I_mod,
                    "I_rms": I_rms,
                    "V": V_mod,
                    "T_surf": T_surf_k,
                    "T_core": T_core_k,
                })

    # Her hücrenin kendi RPT[01] kapasitesine göre normalize SOH (ve 4.85 Ah taze referans SOH)
    q0_by_cell = {}
    for r in records:
        if r["cell"] not in q0_by_cell:
            q0_by_cell[r["cell"]] = r["q_actual_ah"]
    for r in records:
        r["soh_rel"] = r["q_actual_ah"] / q0_by_cell[r["cell"]]

    return records, skipped


def fit_cooling_tau(t_rel: np.ndarray, T_meas: np.ndarray, t_amb: float, start_idx: int):
    i0 = start_idx + int(90 / DT_GRID)
    i1 = min(len(t_rel), start_idx + int(2400 / DT_GRID))
    t_c = t_rel[i0:i1] - t_rel[i0]
    y_c = T_meas[i0:i1] - t_amb
    dT0 = float(y_c[0])
    if dT0 < 1.0:
        return float("nan"), float("nan")

    res = minimize_scalar(
        lambda tau: float(np.mean((dT0 * np.exp(-t_c / tau) - y_c) ** 2)),
        bounds=(100.0, 2500.0),
        method="bounded",
    )
    return float(res.x), math.sqrt(res.fun)


def run_2node_with_scales(
    model: BatteryPIGRU_2Node,
    rec: dict,
    g_out_override: float | None = None,
    alpha_ohmic: float = 1.0,
    use_actual_q_nom: bool = False,
):
    """
    Modelin GRU ağırlıklarına dokunmadan, istenirse test tezgahı g_out'u,
    SOH kapasitesi (q_nom_ah) ve tek skaler Ohmik direnç çarpanı (alpha_ohmic) ile
    açık-döngü 2-node tahmin üretir.
    """
    orig_q = model.q_nom_ah
    if use_actual_q_nom:
        model.q_nom_ah = rec["q_actual_ah"]

    L = len(rec["I"])
    x = torch.zeros((1, L, 4), dtype=torch.float32)
    x[0, :, 0] = torch.from_numpy(rec["I"])
    x[0, :, 1] = torch.from_numpy(rec["I_rms"])
    x[0, :, 2] = torch.from_numpy(rec["V"])
    x[0, :, 3] = DT_GRID

    soc_0 = torch.tensor([[1.0]], dtype=torch.float32)

    with torch.no_grad():
        _, q_ohmic, q_lin, q_relax, _, _ = model.predict_heat_sequence(x, soc_0)
        q_tot = alpha_ohmic * q_ohmic + q_lin + q_relax

        c_c, c_s, g_in, g_out_m, _, _ = model.get_thermal_params()
        g_out = torch.tensor(g_out_override, dtype=torch.float32) if g_out_override is not None else g_out_m

        dt_t = torch.tensor(DT_GRID, dtype=torch.float32)
        m00, m01, m10, m11 = BatteryPIGRU_2Node.compute_2x2_transition(dt_t, c_c, c_s, g_in, g_out)

        t_amb = rec["t_amb_k"]
        theta_c = torch.tensor([float(rec["T_core"][0]) - t_amb], dtype=torch.float32)
        theta_s = torch.tensor([float(rec["T_surf"][0]) - t_amb], dtype=torch.float32)

        ts_list, tc_list = [], []
        for t in range(L):
            theta_c, theta_s = BatteryPIGRU_2Node.thermal_step_from_M(
                theta_c, theta_s, q_tot[:, t], g_in, g_out, m00, m01, m10, m11
            )
            ts_list.append(float(theta_s.item() + t_amb))
            tc_list.append(float(theta_c.item() + t_amb))

    model.q_nom_ah = orig_q
    return np.array(ts_list, dtype=np.float32), np.array(tc_list, dtype=np.float32), q_tot[0].numpy()


def main():
    print("LongTerm_RPT_dataTable.mat (0-450 döngü, 1C deşarj + 60 dk soğuma) çıkarılıyor...")
    records, skipped = extract_rpt_discharges(RPT_PATH, dt_grid=DT_GRID)

    print(f"Temiz RPT Kaydı: {len(records)} / 27 | Hariç Tutulan: {len(skipped)}")
    for c, r, reason in skipped:
        print(f"  [HARİÇ] {c} RPT[{r:02d}] -> {reason}")

    model = BatteryPIGRU_2Node(hidden_size=32, num_layers=1)
    model.load_state_dict(torch.load(MODEL_2NODE_PATH, map_location="cpu", weights_only=True))
    model.eval()
    si = model.get_si_summary()
    print(
        f"\nModel: pi_gru_2node_v1 | c_tot={si['c_tot_vol']/1e6:.3f}e6 | "
        f"g_in={si['g_in_vol']:.1f} | g_out={si['g_out_vol']:.1f} | tau_slow={si['tau_slow_s']:.1f}s"
    )

    # -------------------------------------------------------------------------
    # AŞAMA B.2a: SAF ZERO-SHOT 1C & YAŞLANMA STRES TESTİ + RPT SOĞUMA FİZİĞİ
    # -------------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("AŞAMA B.2a: SAF ZERO-SHOT (1C TAM DEŞARJ + 50..450 DÖNGÜ | pi_gru_2node_v1 %100 DONUK)")
    print("=" * 86)

    taus_rpt = []
    zs_surf, zs_core = [], []
    for rec in records:
        T_avg_true = 0.5 * (rec["T_surf"] + rec["T_core"])
        tau_r, fit_r = fit_cooling_tau(rec["t_rel"], T_avg_true, rec["t_amb_k"], rec["drv_steps"])
        if not math.isnan(tau_r):
            taus_rpt.append(tau_r)

        ts_p, tc_p, _ = run_2node_with_scales(model, rec, g_out_override=None, alpha_ohmic=1.0, use_actual_q_nom=False)
        ms = metrics(ts_p, rec["T_surf"])
        mc = metrics(tc_p, rec["T_core"])
        zs_surf.append(ms["rmse"])
        zs_core.append(mc["rmse"])

        dT_max = float(np.max(rec["T_core"] - rec["T_surf"]))
        print(
            f"  {rec['cell']} RPT[{rec['rpt']:02d}] (~{rec['cycles_est']:3d}c) | "
            f"Q={rec['q_actual_ah']:.3f}Ah (SOH={rec['soh_rel']*100:5.1f}%) | "
            f"Hz={rec['hz']:3.0f} off={rec['offset_s']:+6.0f}s | tau={tau_r:5.1f}s | "
            f"Surf={ms['rmse']:.3f}K (B={ms['bias']:+.2f}K) | "
            f"Core={mc['rmse']:.3f}K (Max={mc['max']:.2f}K, B={mc['bias']:+.2f}K) | dTmax={dT_max:.2f}K"
        )

    print(
        f"-> B.2a Saf Zero-Shot Ort. (N={len(records)}): "
        f"Surf RMSE = {np.mean(zs_surf):.4f} K | Core RMSE = {np.mean(zs_core):.4f} K | "
        f"Medyan RPT tau_real = {np.median(taus_rpt):.1f} s (LoadProfile: {si['tau_slow_s']:.1f} s)"
    )

    # -------------------------------------------------------------------------
    # AŞAMA B.2b: RPT TEST TEZGAHI g_out KALİBRASYONU (YALNIZCA VP010 RPT[01])
    # -------------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("AŞAMA B.2b: TEK SKALER RPT TEZGAH g_out HİZALAMASI (VP010 RPT[01]) -> YAŞLANMA KAYMASI")
    print("=" * 86)

    ref_rec = next(r for r in records if r["cell"] == "VP010" and r["rpt"] == 1)

    def ref_gout_loss(g_out_cand):
        ts_p, tc_p, _ = run_2node_with_scales(
            model, ref_rec, g_out_override=g_out_cand, alpha_ohmic=1.0, use_actual_q_nom=True
        )
        return float(np.mean((ts_p - ref_rec["T_surf"]) ** 2) + np.mean((tc_p - ref_rec["T_core"]) ** 2))

    res_g = minimize_scalar(ref_gout_loss, bounds=(1500.0, 15000.0), method="bounded")
    g_out_rpt = float(res_g.x)
    R_out_rpt = 1.0 / (g_out_rpt * CELL_VOLUME_M3)
    print(
        f"  VP010 RPT[01] Fit -> g_out_rpt = {g_out_rpt:.1f} W/m3K (R_out = {R_out_rpt:.2f} K/W | "
        f"LoadProfile g_out = {si['g_out_vol']:.1f} W/m3K, Oran = {g_out_rpt/si['g_out_vol']:.2f}x)"
    )

    # Her kayıt için: (1) Sadece g_out_rpt + q_actual (alpha=1.0), (2) Oracle tek skaler alpha_age*
    b2b_stats = {"VP010_s": [], "VP010_c": [], "VP011_s": [], "VP011_c": [], "VP012_s": [], "VP012_c": []}
    oracle_alphas = []

    for rec in records:
        ts_b, tc_b, _ = run_2node_with_scales(
            model, rec, g_out_override=g_out_rpt, alpha_ohmic=1.0, use_actual_q_nom=True
        )
        ms_b = metrics(ts_b, rec["T_surf"])
        mc_b = metrics(tc_b, rec["T_core"])
        b2b_stats[f"{rec['cell']}_s"].append(ms_b["rmse"])
        b2b_stats[f"{rec['cell']}_c"].append(mc_b["rmse"])

        # En iyi tek skaler Ohmik direnç çarpanı (alpha_age*)
        def alpha_loss(a_cand):
            ts_a, tc_a, _ = run_2node_with_scales(
                model, rec, g_out_override=g_out_rpt, alpha_ohmic=a_cand, use_actual_q_nom=True
            )
            return float(np.mean((ts_a - rec["T_surf"]) ** 2) + np.mean((tc_a - rec["T_core"]) ** 2))

        res_a = minimize_scalar(alpha_loss, bounds=(0.70, 2.20), method="bounded")
        a_star = float(res_a.x)
        ts_a, tc_a, _ = run_2node_with_scales(
            model, rec, g_out_override=g_out_rpt, alpha_ohmic=a_star, use_actual_q_nom=True
        )
        ms_a = metrics(ts_a, rec["T_surf"])
        mc_a = metrics(tc_a, rec["T_core"])
        oracle_alphas.append((rec, a_star, ms_a, mc_a))

        print(
            f"  {rec['cell']} RPT[{rec['rpt']:02d}] (SOH={rec['soh_rel']*100:5.1f}%) | "
            f"[Sabit a=1.0] Surf={ms_b['rmse']:.3f}K Core={mc_b['rmse']:.3f}K (Bias={mc_b['bias']:+.2f}K) | "
            f"[SOH a*={a_star:.3f}] Surf={ms_a['rmse']:.3f}K Core={mc_a['rmse']:.3f}K"
        )

    # -------------------------------------------------------------------------
    # AŞAMA B.2c: GENELLEYEN SOH -> DİRENÇ YASASI (VP010 FIT -> KÖR VP011 & VP012)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 86)
    print("AŞAMA B.2c: SOH -> DİRENÇ YASASI GENELLEMESİ (VP010 FIT -> KÖR VP011 & VP012 TEST)")
    print("=" * 86)

    vp010_pairs = [(1.0 - r["soh_rel"], a) for r, a, _, _ in oracle_alphas if r["cell"] == "VP010"]
    x_fade = np.array([p[0] for p in vp010_pairs], dtype=np.float64)
    y_alpha = np.array([p[1] for p in vp010_pairs], dtype=np.float64)
    slope, intercept = np.polyfit(x_fade, y_alpha, 1)
    r_fade = float(np.corrcoef(x_fade, y_alpha)[0, 1]) if len(x_fade) > 2 else float("nan")
    print(f"  VP010 Yaşlanma Yasası: alpha_age(SOH) = {intercept:.3f} + {slope:.2f} * (1 - SOH)  (r = {r_fade:+.3f})")

    law_stats = {"VP010_s": [], "VP010_c": [], "VP011_s": [], "VP011_c": [], "VP012_s": [], "VP012_c": []}
    for rec, a_star, _, _ in oracle_alphas:
        a_pred = float(intercept + slope * (1.0 - rec["soh_rel"]))
        ts_l, tc_l, _ = run_2node_with_scales(
            model, rec, g_out_override=g_out_rpt, alpha_ohmic=a_pred, use_actual_q_nom=True
        )
        ms_l = metrics(ts_l, rec["T_surf"])
        mc_l = metrics(tc_l, rec["T_core"])
        law_stats[f"{rec['cell']}_s"].append(ms_l["rmse"])
        law_stats[f"{rec['cell']}_c"].append(mc_l["rmse"])

    print("\n--- FAZ B.2 ÖZET TABLOSU (50..450 DÖNGÜ, 1C TAM DEŞARJ + 60 DK SOĞUMA) ---")
    for cname in ("VP010", "VP011", "VP012"):
        tag = "[FIT ]" if cname == "VP010" else "[KÖR ]"
        print(
            f"  {tag} {cname} | "
            f"Sabit (a=1.0): Surf={np.mean(b2b_stats[f'{cname}_s']):.4f}K Core={np.mean(b2b_stats[f'{cname}_c']):.4f}K | "
            f"SOH Yasası: Surf={np.mean(law_stats[f'{cname}_s']):.4f}K Core={np.mean(law_stats[f'{cname}_c']):.4f}K"
        )


if __name__ == "__main__":
    main()