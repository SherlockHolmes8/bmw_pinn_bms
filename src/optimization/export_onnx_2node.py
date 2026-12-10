import inspect
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT_DIR)

try:
    import onnxruntime as ort
except ImportError as exc:
    raise ImportError("onnxruntime kurulu değil. Kurmak için: pip install onnx onnxruntime") from exc

from src.models.pi_gru_2node_model import BatteryPIGRU_2Node
from src.physics.thermal_observer import ThermalObserver2Node
from src.training.validate_real_m50 import MAT_PATH, DT_GRID, extract_warwick_drives, metrics
from src.training.validate_ageing_rpt import RPT_PATH, extract_rpt_discharges

PTH_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1.pth")
ONNX_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1.onnx")
META_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1_meta.json")

INPUT_NAMES = [
    "I_mean", "I_rms", "V", "dt",
    "T_core_prev", "T_surf_prev", "soc_prev", "h_prev",
    "T_sink", "alpha_ohmic", "g_out", "q_nom_ah",
]
OUTPUT_NAMES = [
    "T_surf_next", "T_core_next",
    "q_tot", "q_ohmic", "q_lin", "q_relax",
    "soc_next", "h_next",
]


class ONNXStep2NodeWrapper(nn.Module):
    """
    BatteryPIGRU_2Node modelini tek adımlık (stateful) ONNX çıkarımı için sarar.
    İç hücre sabitleri (c_c, c_s, g_in) sabit tampon olarak gömülür;
    dış soğutma (g_out, T_sink), yaşlanma direnç çarpanı (alpha_ohmic) ve
    gerçek kapasite (q_nom_ah) çalışma zamanı girdisi olarak dışarıdan alınır.
    """

    def __init__(self, base_model: BatteryPIGRU_2Node):
        super().__init__()
        self.gru = base_model.gru
        self.heat_head = base_model.heat_head
        with torch.no_grad():
            c_c, c_s, g_in, g_out, _, _ = base_model.get_thermal_params()
        self.register_buffer("c_c", c_c.detach().clone().to(torch.float32))
        self.register_buffer("c_s", c_s.detach().clone().to(torch.float32))
        self.register_buffer("g_in", g_in.detach().clone().to(torch.float32))
        self.default_g_out = float(g_out.item())

    def forward(
        self,
        I_mean,
        I_rms,
        V,
        dt,
        T_core_prev,
        T_surf_prev,
        soc_prev,
        h_prev,
        T_sink,
        alpha_ohmic,
        g_out,
        q_nom_ah,
    ):
        soc_next = torch.clamp(soc_prev - I_mean * dt / (q_nom_ah * 3600.0), 0.0, 1.0)

        feats = torch.stack(
            [
                I_mean / 5.0,
                (I_rms * I_rms) / 25.0,
                (V - 3.6) / 0.6,
                (soc_next - 0.5) * 2.0,
                I_rms / 5.0,
            ],
            dim=-1,
        )  # (B, 1, 5)

        h_out, h_next = self.gru(feats, h_prev)
        raw = self.heat_head(h_out)

        r_vol = 400.0 + 4100.0 * torch.sigmoid(raw[:, :, 0])
        q_ohmic = alpha_ohmic * r_vol * (I_rms * I_rms)
        q_lin = 6000.0 * torch.tanh(raw[:, :, 1]) * I_mean
        q_relax = 2000.0 * torch.sigmoid(raw[:, :, 2] - 2.0)
        q_tot = q_ohmic + q_lin + q_relax

        m00, m01, m10, m11 = BatteryPIGRU_2Node.compute_2x2_transition(
            dt, self.c_c, self.c_s, self.g_in, g_out
        )
        theta_c_next, theta_s_next = BatteryPIGRU_2Node.thermal_step_from_M(
            T_core_prev - T_sink, T_surf_prev - T_sink, q_tot, self.g_in, g_out, m00, m01, m10, m11
        )

        T_surf_next = theta_s_next + T_sink
        T_core_next = theta_c_next + T_sink
        return T_surf_next, T_core_next, q_tot, q_ohmic, q_lin, q_relax, soc_next, h_next


def export_model() -> tuple[BatteryPIGRU_2Node, dict]:
    base = BatteryPIGRU_2Node(hidden_size=32, num_layers=1)
    base.load_state_dict(torch.load(PTH_PATH, map_location="cpu", weights_only=True))
    base.eval()

    wrapper = ONNXStep2NodeWrapper(base).eval()
    si = base.get_si_summary()

    dummy = (
        torch.tensor([[2.0]], dtype=torch.float32),               # I_mean
        torch.tensor([[2.2]], dtype=torch.float32),               # I_rms
        torch.tensor([[3.8]], dtype=torch.float32),               # V
        torch.tensor([[5.0]], dtype=torch.float32),               # dt
        torch.tensor([[298.15]], dtype=torch.float32),            # T_core_prev
        torch.tensor([[298.15]], dtype=torch.float32),            # T_surf_prev
        torch.tensor([[0.85]], dtype=torch.float32),              # soc_prev
        torch.zeros((1, 1, 32), dtype=torch.float32),             # h_prev
        torch.tensor([[298.15]], dtype=torch.float32),            # T_sink
        torch.tensor([[1.0]], dtype=torch.float32),               # alpha_ohmic
        torch.tensor([[wrapper.default_g_out]], dtype=torch.float32),  # g_out
        torch.tensor([[5.0]], dtype=torch.float32),               # q_nom_ah
    )

    dyn_axes = {name: {0: "batch"} for name in INPUT_NAMES if name != "h_prev"}
    dyn_axes["h_prev"] = {1: "batch"}
    for name in OUTPUT_NAMES:
        dyn_axes[name] = {1: "batch"} if name == "h_next" else {0: "batch"}

    export_kwargs = dict(
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes=dyn_axes,
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy, ONNX_PATH, **export_kwargs)

    with torch.no_grad():
        c_c, c_s, g_in, g_out, c_tot, phi = [float(x.item()) for x in base.get_thermal_params()]

    meta = {
        "model_name": "pi_gru_2node_v1",
        "cell_chemistry": "LG Chem INR21700-M50 (NMC811 / SiOx-Graphite)",
        "hidden_size": 32,
        "num_layers": 1,
        "nominal_dt_s": 5.0,
        "nominal_q_ah": 5.0,
        "thermal_params_volumetric": {
            "c_c": c_c,
            "c_s": c_s,
            "c_tot": c_tot,
            "phi_core": phi,
            "phi_core_note": "Upper bound active (0.897 vs 0.900); treat as effective lumped split.",
            "g_in": g_in,
            "g_out_loadprofile_default": g_out,
            "g_out_rpt_chamber": 4903.8,
        },
        "thermal_params_si": si,
        "empirical_ageing_law": {
            "description": "Empirical Ohmic multiplier fitted on VP010 RPT[01..09] (LG M50 1C); not a universal law.",
            "alpha_0": 1.084,
            "k_fade": 1.96,
            "formula": "alpha_ohmic = alpha_0 + k_fade * (1.0 - SOH_rel)",
        },
        "observer_defaults": {
            "sigma_proc_per_sqrt_s": 0.04,
            "proc_corr": 0.85,
            "sigma_ntc_k": 0.15,
            "init_std_k": 0.50,
        },
        "inputs": INPUT_NAMES,
        "outputs": OUTPUT_NAMES,
    }
    with open(META_PATH, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    size_kb = os.path.getsize(ONNX_PATH) / 1024.0
    print(f"[EXPORT] ONNX oluşturuldu: {ONNX_PATH} ({size_kb:.1f} KB)")
    print(f"[EXPORT] Metadata kaydedildi: {META_PATH}")
    return base, meta


def run_onnx_sequence(
    sess: ort.InferenceSession,
    meta: dict,
    I_mean: np.ndarray,
    I_rms: np.ndarray,
    V: np.ndarray,
    dt_arr: np.ndarray,
    t_core_0: float,
    t_surf_0: float,
    soc_0: float,
    t_sink: float,
    alpha_ohmic: float,
    g_out: float,
    q_nom_ah: float,
    t_surf_meas_seq: np.ndarray | None = None,
):
    """
    ONNX Runtime üzerinde tam sekansı tek adımlı (stateful) koşturur.
    t_surf_meas_seq is None -> Saf Open-Loop.
    t_surf_meas_seq verilirse -> Observer-Assisted (ThermalObserver2Node).
    """
    tp = meta["thermal_params_volumetric"]
    obs_cfg = meta["observer_defaults"]
    observer = ThermalObserver2Node(
        c_c=tp["c_c"],
        c_s=tp["c_s"],
        g_in=tp["g_in"],
        **obs_cfg,
    ) if t_surf_meas_seq is not None else None

    L = len(I_mean)
    ts_out = np.zeros(L, dtype=np.float32)
    tc_out = np.zeros(L, dtype=np.float32)

    tc_prev = np.array([[t_core_0]], dtype=np.float32)
    ts_prev = np.array([[t_surf_0]], dtype=np.float32)
    soc_prev = np.array([[soc_0]], dtype=np.float32)
    h_prev = np.zeros((1, 1, 32), dtype=np.float32)

    t_sink_arr = np.array([[t_sink]], dtype=np.float32)
    alpha_arr = np.array([[alpha_ohmic]], dtype=np.float32)
    g_out_arr = np.array([[g_out]], dtype=np.float32)
    q_nom_arr = np.array([[q_nom_ah]], dtype=np.float32)

    t0 = time.perf_counter()
    for k in range(L):
        feed = {
            "I_mean": np.array([[I_mean[k]]], dtype=np.float32),
            "I_rms": np.array([[I_rms[k]]], dtype=np.float32),
            "V": np.array([[V[k]]], dtype=np.float32),
            "dt": np.array([[dt_arr[k]]], dtype=np.float32),
            "T_core_prev": tc_prev,
            "T_surf_prev": ts_prev,
            "soc_prev": soc_prev,
            "h_prev": h_prev,
            "T_sink": t_sink_arr,
            "alpha_ohmic": alpha_arr,
            "g_out": g_out_arr,
            "q_nom_ah": q_nom_arr,
        }
        ts_next, tc_next, _, _, _, _, soc_next, h_next = sess.run(OUTPUT_NAMES, feed)

        if observer is not None:
            upd = observer.step(
                t_core_pred=float(tc_next[0, 0]),
                t_surf_pred=float(ts_next[0, 0]),
                dt=float(dt_arr[k]),
                g_out=float(g_out),
                t_surf_meas=float(t_surf_meas_seq[k]),
            )
            tc_prev = np.array([[upd["t_core_est"]]], dtype=np.float32)
            ts_prev = np.array([[upd["t_surf_est"]]], dtype=np.float32)
            tc_out[k] = upd["t_core_est"]
            ts_out[k] = upd["t_surf_est"]
        else:
            tc_prev = tc_next
            ts_prev = ts_next
            tc_out[k] = float(tc_next[0, 0])
            ts_out[k] = float(ts_next[0, 0])

        soc_prev = soc_next
        h_prev = h_next

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return ts_out, tc_out, elapsed_ms / max(L, 1)


def main():
    base_model, meta = export_model()
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    g_out_lp = meta["thermal_params_volumetric"]["g_out_loadprofile_default"]
    g_out_rpt = meta["thermal_params_volumetric"]["g_out_rpt_chamber"]
    a0 = meta["empirical_ageing_law"]["alpha_0"]
    k_fade = meta["empirical_ageing_law"]["k_fade"]

    # -------------------------------------------------------------------------
    # TEST 1: 107 DK KESİNTİSİZ ONNX RUNTIME vs PYTORCH PARİTESİ (VP012 Low-SOC)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("TEST 1: ONNX RUNTIME vs PYTORCH PARİTESİ (107 DK KESİNTİSİZ AÇIK DÖNGÜ - VP012)")
    print("=" * 84)
    drives = extract_warwick_drives(MAT_PATH, dt_grid=DT_GRID)
    vp012_drives = [d for d in drives if d["cell"] == "VP012"]
    d_low = vp012_drives[-1]
    L = len(d_low["I"])

    x_pt = torch.zeros((1, L, 4), dtype=torch.float32)
    x_pt[0, :, 0] = torch.from_numpy(d_low["I"])
    x_pt[0, :, 1] = torch.from_numpy(d_low["I_rms"])
    x_pt[0, :, 2] = torch.from_numpy(d_low["V"])
    x_pt[0, :, 3] = DT_GRID
    with torch.no_grad():
        T_pt, _, _ = base_model(
            x_pt,
            T_core_0=torch.tensor([[float(d_low["T_core"][0])]]),
            T_surf_0=torch.tensor([[float(d_low["T_surf"][0])]]),
            soc_0=torch.tensor([[float(d_low["soc_0"])]]),
            T_amb=float(d_low["t_amb_k"]),
        )
    ts_pt = T_pt[0, :, 0].numpy()
    tc_pt = T_pt[0, :, 1].numpy()

    ts_ort, tc_ort, ms_per_step = run_onnx_sequence(
        sess, meta,
        d_low["I"], d_low["I_rms"], d_low["V"], np.full(L, DT_GRID, dtype=np.float32),
        float(d_low["T_core"][0]), float(d_low["T_surf"][0]), float(d_low["soc_0"]),
        float(d_low["t_amb_k"]), 1.0, g_out_lp, 5.0,
        t_surf_meas_seq=None,
    )
    diff_s = float(np.max(np.abs(ts_pt - ts_ort)))
    diff_c = float(np.max(np.abs(tc_pt - tc_ort)))
    print(f"  Süre: {L*DT_GRID/60:.1f} dk ({L} adım) | ONNX vs PyTorch Max Fark -> Surf: {diff_s:.2e} K | Core: {diff_c:.2e} K")
    print(f"  Çıkarım Hızı: {ms_per_step:.4f} ms/adım ({1000.0/ms_per_step:,.0f} adım/saniye, CPU)")

    # -------------------------------------------------------------------------
    # TEST 2: DEĞİŞKEN dt + OTURUM SIFIRLAMA + ÇOKLU HÜCRE İZOLASYONU
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("TEST 2: DEĞİŞKEN dt (1s/5s/10s/30s) & ÇOKLU OTURUM İZOLASYONU (CELL A vs CELL B)")
    print("=" * 84)
    var_dt = np.array([1.0, 2.0, 5.0, 10.0, 30.0] * 20, dtype=np.float32)
    i_a = np.full(len(var_dt), 5.0, dtype=np.float32)   # 1C sıcak hücre A
    i_b = np.full(len(var_dt), 0.5, dtype=np.float32)   # 0.1C soğuk hücre B
    v_a = np.full(len(var_dt), 3.6, dtype=np.float32)
    v_b = np.full(len(var_dt), 4.0, dtype=np.float32)

    ts_a1, tc_a1, _ = run_onnx_sequence(sess, meta, i_a, i_a, v_a, var_dt, 298.15, 298.15, 0.9, 298.15, 1.0, g_out_lp, 5.0)
    ts_b1, tc_b1, _ = run_onnx_sequence(sess, meta, i_b, i_b, v_b, var_dt, 298.15, 298.15, 0.9, 298.15, 1.0, g_out_lp, 5.0)
    ts_a2, tc_a2, _ = run_onnx_sequence(sess, meta, i_a, i_a, v_a, var_dt, 298.15, 298.15, 0.9, 298.15, 1.0, g_out_lp, 5.0)
    reset_err = float(max(np.max(np.abs(tc_a1 - tc_a2)), np.max(np.abs(ts_a1 - ts_a2))))
    finite_ok = bool(np.all(np.isfinite(tc_a1)) and np.all(np.isfinite(tc_b1)))
    print(f"  Değişken dt sonluluk: {finite_ok} | Cell A Son Core={tc_a1[-1]-273.15:.2f}C | Cell B Son Core={tc_b1[-1]-273.15:.2f}C")
    print(f"  Oturum Sıfırlama & İzolasyon Farkı (A1 vs A2): {reset_err:.2e} K")

    # -------------------------------------------------------------------------
    # TEST 3: CANLI BMS I_rms FALLBACK DUYARLILIĞI (I_rms = |I_mean|)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("TEST 3: I_rms FALLBACK DUYARLILIĞI (VP012 LoadProfile | I_rms vs |I_mean|)")
    print("=" * 84)
    rms_core_exact, rms_core_fb = [], []
    for d in vp012_drives:
        dt_seq = np.full(len(d["I"]), DT_GRID, dtype=np.float32)
        _, tc_ex, _ = run_onnx_sequence(
            sess, meta, d["I"], d["I_rms"], d["V"], dt_seq,
            float(d["T_core"][0]), float(d["T_surf"][0]), float(d["soc_0"]), float(d["t_amb_k"]), 1.0, g_out_lp, 5.0
        )
        _, tc_fb, _ = run_onnx_sequence(
            sess, meta, d["I"], np.abs(d["I"]), d["V"], dt_seq,
            float(d["T_core"][0]), float(d["T_surf"][0]), float(d["soc_0"]), float(d["t_amb_k"]), 1.0, g_out_lp, 5.0
        )
        m_ex = metrics(tc_ex, d["T_core"])
        m_fb = metrics(tc_fb, d["T_core"])
        rms_core_exact.append(m_ex["rmse"])
        rms_core_fb.append(m_fb["rmse"])
        print(f"  {d['label']} | Exact I_rms Core={m_ex['rmse']:.4f}K | Fallback |I_mean| Core={m_fb['rmse']:.4f}K (Fark={m_fb['rmse']-m_ex['rmse']:+.4f}K)")
    print(f"  -> Ortalama Etki: {np.mean(rms_core_exact):.4f} K -> {np.mean(rms_core_fb):.4f} K ({np.mean(rms_core_fb)-np.mean(rms_core_exact):+.4f} K)")

    # -------------------------------------------------------------------------
    # TEST 4: OPEN-LOOP vs OBSERVER-ASSISTED (YÜZEY NTC GERİ BESLEMESİ)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("TEST 4A: VP012 LOADPROFILE — OPEN-LOOP vs OBSERVER-ASSISTED (KÖR HÜCRE)")
    print("=" * 84)
    ol_s, ol_c, ob_s, ob_c = [], [], [], []
    for d in vp012_drives:
        dt_seq = np.full(len(d["I"]), DT_GRID, dtype=np.float32)
        ts_ol, tc_ol, _ = run_onnx_sequence(
            sess, meta, d["I"], d["I_rms"], d["V"], dt_seq,
            float(d["T_core"][0]), float(d["T_surf"][0]), float(d["soc_0"]), float(d["t_amb_k"]),
            1.0, g_out_lp, 5.0, t_surf_meas_seq=None,
        )
        ts_ob, tc_ob, _ = run_onnx_sequence(
            sess, meta, d["I"], d["I_rms"], d["V"], dt_seq,
            float(d["T_core"][0]), float(d["T_surf"][0]), float(d["soc_0"]), float(d["t_amb_k"]),
            1.0, g_out_lp, 5.0, t_surf_meas_seq=d["T_surf"],
        )
        ms_ol, mc_ol = metrics(ts_ol, d["T_surf"]), metrics(tc_ol, d["T_core"])
        ms_ob, mc_ob = metrics(ts_ob, d["T_surf"]), metrics(tc_ob, d["T_core"])
        ol_s.append(ms_ol["rmse"]); ol_c.append(mc_ol["rmse"])
        ob_s.append(ms_ob["rmse"]); ob_c.append(mc_ob["rmse"])
        print(
            f"  {d['label']} | [Open-Loop] Surf={ms_ol['rmse']:.3f}K Core={mc_ol['rmse']:.3f}K (Max={mc_ol['max']:.2f}K) | "
            f"[Observer] Surf={ms_ob['rmse']:.3f}K Core={mc_ob['rmse']:.3f}K (Max={mc_ob['max']:.2f}K)"
        )
    print(
        f"  -> VP012 LoadProfile Ort. | Open-Loop: Surf={np.mean(ol_s):.4f}K Core={np.mean(ol_c):.4f}K | "
        f"Observer-Assisted: Surf={np.mean(ob_s):.4f}K Core={np.mean(ob_c):.4f}K"
    )

    print("\n" + "=" * 84)
    print("TEST 4B: 450 DÖNGÜ 1C RPT (KÖR VP011 & VP012) — OPEN-LOOP vs OBSERVER-ASSISTED")
    print("=" * 84)
    rpt_records, _ = extract_rpt_discharges(RPT_PATH, dt_grid=DT_GRID)
    for cname in ("VP011", "VP012"):
        recs = [r for r in rpt_records if r["cell"] == cname]
        ol_c_list, ob_c_list, ob_s_list = [], [], []
        for r in recs:
            dt_seq = np.full(len(r["I"]), DT_GRID, dtype=np.float32)
            alpha_pred = a0 + k_fade * (1.0 - r["soh_rel"])
            _, tc_ol, _ = run_onnx_sequence(
                sess, meta, r["I"], r["I_rms"], r["V"], dt_seq,
                float(r["T_core"][0]), float(r["T_surf"][0]), 1.0, float(r["t_amb_k"]),
                alpha_pred, g_out_rpt, r["q_actual_ah"], t_surf_meas_seq=None,
            )
            ts_ob, tc_ob, _ = run_onnx_sequence(
                sess, meta, r["I"], r["I_rms"], r["V"], dt_seq,
                float(r["T_core"][0]), float(r["T_surf"][0]), 1.0, float(r["t_amb_k"]),
                alpha_pred, g_out_rpt, r["q_actual_ah"], t_surf_meas_seq=r["T_surf"],
            )
            ol_c_list.append(metrics(tc_ol, r["T_core"])["rmse"])
            ob_c_list.append(metrics(tc_ob, r["T_core"])["rmse"])
            ob_s_list.append(metrics(ts_ob, r["T_surf"])["rmse"])
        print(
            f"  [KÖR] {cname} (N={len(recs)} RPT, 50..450c) | "
            f"[Open-Loop + SOH] Core={np.mean(ol_c_list):.4f}K | "
            f"[Observer-Assisted + SOH] Surf={np.mean(ob_s_list):.4f}K Core={np.mean(ob_c_list):.4f}K"
        )


if __name__ == "__main__":
    main()