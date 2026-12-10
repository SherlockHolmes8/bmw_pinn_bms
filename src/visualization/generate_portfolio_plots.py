import json
import os
import sys
import numpy as np
import torch
import onnxruntime as ort
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
sys.path.append(ROOT_DIR)

from src.models.pi_gru_2node_model import BatteryPIGRU_2Node
from src.optimization.export_onnx_2node import ONNX_PATH, META_PATH, PTH_PATH, run_onnx_sequence
from src.training.validate_real_m50 import MAT_PATH, DT_GRID, extract_warwick_drives, metrics
from src.training.validate_ageing_rpt import RPT_PATH, extract_rpt_discharges

FIG_DIR = os.path.join(ROOT_DIR, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.framealpha": 0.94,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_fig1_vp012_tracking(sess, meta, vp012_drives):
    """Şekil 1: Kör VP012 Low-SOC (107 dk) Open-Loop vs Observer-Assisted + Hata + dT."""
    d = vp012_drives[-1]
    t_min = d["t_rel"] / 60.0
    drv_end_min = d["drv_steps"] * DT_GRID / 60.0
    dt_seq = np.full(len(d["I"]), DT_GRID, dtype=np.float32)
    g_out_lp = meta["thermal_params_volumetric"]["g_out_loadprofile_default"]

    ts_ol, tc_ol, _ = run_onnx_sequence(
        sess, meta, d["I"], d["I_rms"], d["V"], dt_seq,
        float(d["T_core"][0]), float(d["T_surf"][0]), float(d["soc_0"]),
        float(d["t_amb_k"]), 1.0, g_out_lp, 5.0, t_surf_meas_seq=None,
    )
    ts_ob, tc_ob, _ = run_onnx_sequence(
        sess, meta, d["I"], d["I_rms"], d["V"], dt_seq,
        float(d["T_core"][0]), float(d["T_surf"][0]), float(d["soc_0"]),
        float(d["t_amb_k"]), 1.0, g_out_lp, 5.0, t_surf_meas_seq=d["T_surf"],
    )

    tc_true = d["T_core"] - 273.15
    ts_true = d["T_surf"] - 273.15
    tc_ol_c, ts_ol_c = tc_ol - 273.15, ts_ol - 273.15
    tc_ob_c, ts_ob_c = tc_ob - 273.15, ts_ob - 273.15

    mc_ol = metrics(tc_ol, d["T_core"])
    ms_ol = metrics(ts_ol, d["T_surf"])
    mc_ob = metrics(tc_ob, d["T_core"])
    dT_true = tc_true - ts_true
    dT_ol = tc_ol_c - ts_ol_c
    dT_ob = tc_ob_c - ts_ob_c
    m_dt = metrics(dT_ol[:d["drv_steps"]], dT_true[:d["drv_steps"]])

    fig, axes = plt.subplots(
        3, 1, figsize=(11.5, 9.8), sharex=True,
        gridspec_kw={"height_ratios": [1.55, 1.0, 1.0]},
    )

    # Panel A: Sıcaklık Takibi
    ax = axes[0]
    ax.plot(t_min, tc_true, color="#111827", lw=2.0, label="Measured Core (Thermocouple)")
    ax.plot(t_min, ts_true, color="#6B7280", lw=1.6, ls=":", label="Measured Surface (NTC / TC)")
    ax.plot(t_min, tc_ol_c, color="#DC2626", lw=1.7, ls="--",
            label=f"2-Node PI-GRU Core [Open-Loop] (RMSE={mc_ol['rmse']:.3f} K, Max={mc_ol['max']:.2f} K)")
    ax.plot(t_min, ts_ol_c, color="#2563EB", lw=1.4, ls="--", alpha=0.85,
            label=f"2-Node PI-GRU Surf [Open-Loop] (RMSE={ms_ol['rmse']:.3f} K)")
    ax.plot(t_min, tc_ob_c, color="#059669", lw=1.9,
            label=f"2-Node PI-GRU + Observer Core [NTC-Assisted] (RMSE={mc_ob['rmse']:.3f} K, Max={mc_ob['max']:.2f} K)")
    ax.axvline(drv_end_min, color="#9CA3AF", ls="-.", lw=1.2)
    ax.set_ylim(23.75, 31.3)
    ax.text(
        drv_end_min + 1.5, 23.92,
        "Passive Cooling Starts (I = 0 A)",
        fontsize=9, color="#4B5563", va="bottom", ha="left",
    )
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Blind Cell VP012 (Low-SOC Dynamic EV Drive + 60 min Rest) — ONNX Runtime Validation")
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: Çekirdek Sıcaklık Hatası
    ax = axes[1]
    ax.axhline(0.0, color="#111827", lw=0.9)
    ax.axhspan(-0.5, 0.5, color="#D1FAE5", alpha=0.35, label="±0.5 K Target Band")
    ax.plot(t_min, tc_ol_c - tc_true, color="#DC2626", lw=1.5, label="Core Error [Open-Loop]")
    ax.plot(t_min, tc_ob_c - tc_true, color="#059669", lw=1.6, label="Core Error [Observer-Assisted]")
    ax.axvline(drv_end_min, color="#9CA3AF", ls="-.", lw=1.2)
    ax.set_ylim(-1.30, 0.75)
    ax.set_ylabel("Core Error (K)")
    ax.set_title("Core Temperature Residual Error (Predicted − Measured)")
    ax.legend(loc="upper right", fontsize=8.8)

    # Panel C: Çekirdek-Yüzey Gradyanı (dT)
    ax = axes[2]
    ax.plot(t_min, dT_true, color="#111827", lw=1.9, label="Measured ΔT (Core − Surface)")
    ax.plot(t_min, dT_ol, color="#D97706", lw=1.6, ls="--",
            label=f"Open-Loop ΔT (Drive RMSE={m_dt['rmse']:.3f} K | Residual Lag ≈ +40 s)")
    ax.plot(t_min, dT_ob, color="#059669", lw=1.3, alpha=0.85, label="Observer-Assisted ΔT")
    ax.axvline(drv_end_min, color="#9CA3AF", ls="-.", lw=1.2)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("ΔT = T_core − T_surf (K)")
    ax.set_title("Internal Radial Thermal Gradient Tracking (Dynamic 2-Node ODE vs Steady-State Fourier)")
    ax.legend(loc="upper right", fontsize=8.8)

    out_path = os.path.join(FIG_DIR, "fig1_vp012_sim2real_tracking.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[FIG 1] Kaydedildi: {out_path}")


def plot_fig2_ageing_and_evolution(sess, meta, rpt_records):
    """Şekil 2: 50-450 Döngü 1C Yaşlanma Genellemesi + 450. Döngü İzi + Model Evrimi."""
    g_out_rpt = meta["thermal_params_volumetric"]["g_out_rpt_chamber"]
    a0 = meta["empirical_ageing_law"]["alpha_0"]
    k_fade = meta["empirical_ageing_law"]["k_fade"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.1))

    # Panel A: Kör VP011 & VP012 Döngü Bazlı Çekirdek RMSE
    ax = axes[0]
    colors = {"VP011": "#2563EB", "VP012": "#DC2626"}
    for cname in ("VP011", "VP012"):
        recs = [r for r in rpt_records if r["cell"] == cname]
        cyc = [r["cycles_est"] for r in recs]
        rmse_fix, rmse_soh = [], []
        for r in recs:
            dt_seq = np.full(len(r["I"]), DT_GRID, dtype=np.float32)
            a_pred = a0 + k_fade * (1.0 - r["soh_rel"])
            _, tc_f, _ = run_onnx_sequence(
                sess, meta, r["I"], r["I_rms"], r["V"], dt_seq,
                float(r["T_core"][0]), float(r["T_surf"][0]), 1.0, float(r["t_amb_k"]),
                1.0, g_out_rpt, r["q_actual_ah"], None,
            )
            _, tc_s, _ = run_onnx_sequence(
                sess, meta, r["I"], r["I_rms"], r["V"], dt_seq,
                float(r["T_core"][0]), float(r["T_surf"][0]), 1.0, float(r["t_amb_k"]),
                a_pred, g_out_rpt, r["q_actual_ah"], None,
            )
            rmse_fix.append(metrics(tc_f, r["T_core"])["rmse"])
            rmse_soh.append(metrics(tc_s, r["T_core"])["rmse"])

        ax.plot(cyc, rmse_fix, ls="--", marker="o", alpha=0.65, color=colors[cname],
                label=f"{cname} Fixed α=1.0 (Avg {np.mean(rmse_fix):.2f} K)")
        ax.plot(cyc, rmse_soh, ls="-", marker="s", lw=2.0, color=colors[cname],
                label=f"{cname} Empirical SOH Law (Avg {np.mean(rmse_soh):.2f} K)")

    ax.set_ylim(0.35, 2.65)
    ax.set_xlabel("Ageing Checkpoints (~Cycles)")
    ax.set_ylabel("Open-Loop Core RMSE (K)")
    ax.set_title("A. Blind 1C Ageing Stress Test (50–450 cyc)")
    ax.legend(fontsize=7.9, loc="upper left")

    # Panel B: VP012 RPT[09] (~450 döngü, 1C tam deşarj + soğuma) Çekirdek Sıcaklık İzi
    ax = axes[1]
    r_aged = [r for r in rpt_records if r["cell"] == "VP012" and r["rpt"] == 9][0]
    dt_seq = np.full(len(r_aged["I"]), DT_GRID, dtype=np.float32)
    a_pred = a0 + k_fade * (1.0 - r_aged["soh_rel"])
    _, tc_fix, _ = run_onnx_sequence(
        sess, meta, r_aged["I"], r_aged["I_rms"], r_aged["V"], dt_seq,
        float(r_aged["T_core"][0]), float(r_aged["T_surf"][0]), 1.0, float(r_aged["t_amb_k"]),
        1.0, g_out_rpt, r_aged["q_actual_ah"], None,
    )
    _, tc_soh, _ = run_onnx_sequence(
        sess, meta, r_aged["I"], r_aged["I_rms"], r_aged["V"], dt_seq,
        float(r_aged["T_core"][0]), float(r_aged["T_surf"][0]), 1.0, float(r_aged["t_amb_k"]),
        a_pred, g_out_rpt, r_aged["q_actual_ah"], None,
    )
    t_m = r_aged["t_rel"] / 60.0
    m_fix = metrics(tc_fix, r_aged["T_core"])
    m_soh = metrics(tc_soh, r_aged["T_core"])
    ax.plot(t_m, r_aged["T_core"] - 273.15, color="#111827", lw=2.0, label="Measured Core (VP012, ~450 cyc)")
    ax.plot(t_m, tc_fix - 273.15, color="#9CA3AF", ls="--", lw=1.7,
            label=f"Fresh Params α=1.0 (RMSE={m_fix['rmse']:.2f} K)")
    ax.plot(t_m, tc_soh - 273.15, color="#DC2626", lw=1.9,
            label=f"SOH-Adapted α={a_pred:.2f} (RMSE={m_soh['rmse']:.2f} K)")
    ax.set_ylim(26.2, 45.8)
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Core Temperature (°C)")
    ax.set_title("B. Blind VP012 at ~450 Cycles (1C +15 K)")
    ax.legend(fontsize=8.1, loc="upper right")

    # Panel C: Gerçek VP012 Üzerinde Mimari Evrim
    ax = axes[2]
    stages = [
        "1-Node\nZero-Shot",
        "1-Node\n+ hA/V Fit",
        "2-Node\n(GRU Frozen)",
        "2-Node\nOpen-Loop",
        "2-Node +\nObserver",
    ]
    core_vals = [1.152, 0.697, 0.476, 0.327, 0.148]
    bar_colors = ["#9CA3AF", "#60A5FA", "#F59E0B", "#DC2626", "#059669"]
    bars = ax.bar(stages, core_vals, color=bar_colors, width=0.58, edgecolor="#1F2937", linewidth=0.7)
    for bar, val in zip(bars, core_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.03, f"{val:.3f} K",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 1.35)
    ax.set_ylabel("Blind VP012 Core RMSE (K)")
    ax.set_title("C. Architecture Ablation on Real VP012")
    ax.tick_params(axis="x", labelsize=8.5)

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig2_ageing_450cycles_soh.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[FIG 2] Kaydedildi: {out_path}")


def plot_fig3_physics_and_observer(vp012_drives):
    """Şekil 3: Isı Ayrıştırma Otopsisi (VP012) & Open-Loop vs Observer Karşılaştırması."""
    model = BatteryPIGRU_2Node(hidden_size=32, num_layers=1)
    model.load_state_dict(torch.load(PTH_PATH, map_location="cpu", weights_only=True))
    model.eval()

    labels = ["High-SOC\n(~4.17 V)", "Mid-SOC\n(~3.99 V)", "Low-SOC\n(~3.69 V)"]
    ohmic_vals, entropic_vals, relax_vals = [], [], []

    with torch.no_grad():
        for d in vp012_drives:
            L = len(d["I"])
            x = torch.zeros((1, L, 4), dtype=torch.float32)
            x[0, :, 0] = torch.from_numpy(d["I"])
            x[0, :, 1] = torch.from_numpy(d["I_rms"])
            x[0, :, 2] = torch.from_numpy(d["V"])
            x[0, :, 3] = DT_GRID
            _, _, _, q_comp = model(
                x,
                T_core_0=torch.tensor([[float(d["T_core"][0])]]),
                T_surf_0=torch.tensor([[float(d["T_surf"][0])]]),
                soc_0=torch.tensor([[float(d["soc_0"])]]),
                T_amb=float(d["t_amb_k"]),
                return_components=True,
            )
            qc = q_comp[0, :d["drv_steps"]].numpy()
            ohmic_vals.append(float(qc[:, 0].mean()) / 1000.0)
            entropic_vals.append(float(qc[:, 1].mean()) / 1000.0)
            relax_vals.append(float(qc[:, 2].mean()) / 1000.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel A: Isı Bileşeni Ayrışımı
    ax = axes[0]
    x_pos = np.arange(len(labels))
    w = 0.25
    b1 = ax.bar(x_pos - w, ohmic_vals, width=w, color="#DC2626", label="Ohmic Joule (R_vol · I_rms²)")
    b2 = ax.bar(x_pos, entropic_vals, width=w, color="#2563EB", label="Entropic / Linear (α · I_mean)")
    b3 = ax.bar(x_pos + w, relax_vals, width=w, color="#10B981", label="Relaxation (≥ 0)")
    ax.axhline(0.0, color="#111827", lw=0.9)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            offset = 0.28 if v >= 0 else -0.72
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + offset, f"{v:+.1f}",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(-3.1, 13.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Drive Heat Generation (kW/m³)")
    ax.set_title("A. Learned Heat Decomposition on Blind VP012")
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: Open-Loop vs Observer-Assisted (Temas Kayması Dersi)
    ax = axes[1]
    groups = ["VP012 LoadProfile\n(Good NTC Contact)", "VP011 1C RPT\n(50–450 cyc)", "VP012 1C RPT\n(50–450 cyc)"]
    ol_vals = [0.327, 0.553, 0.723]
    ob_vals = [0.148, 0.810, 1.422]
    gx = np.arange(len(groups))
    gw = 0.32
    r1 = ax.bar(gx - gw / 2, ol_vals, width=gw, color="#1D4ED8", label="Open-Loop (No NTC Feedback)")
    r2 = ax.bar(gx + gw / 2, ob_vals, width=gw, color="#059669", label="Observer-Assisted (Surface NTC)")
    for bars in (r1, r2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.03, f"{v:.3f} K",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylim(0.0, 1.88)
    ax.set_xticks(gx)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("Blind Core Temperature RMSE (K)")
    ax.set_title("B. Open-Loop vs Observer-Assisted (Sensor Drift Lesson)")
    ax.annotate(
        "Surface TC contact drift at 1C\n→ justifies innovation guardrail",
        xy=(2.0, 1.32),
        xytext=(0.76, 1.54),
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF2F2", edgecolor="#FCA5A5", alpha=0.95),
        fontsize=8.3,
        color="#991B1B",
        fontweight="bold",
    )
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig3_physics_and_deployment.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[FIG 3] Kaydedildi: {out_path}")


def main():
    with open(META_PATH, "r", encoding="utf-8") as fp:
        meta = json.load(fp)
    sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

    print("Warwick LoadProfile ve LongTerm RPT verileri grafikler için yükleniyor...")
    drives = extract_warwick_drives(MAT_PATH, dt_grid=DT_GRID)
    vp012_drives = [d for d in drives if d["cell"] == "VP012"]
    rpt_records, _ = extract_rpt_discharges(RPT_PATH, dt_grid=DT_GRID)

    plot_fig1_vp012_tracking(sess, meta, vp012_drives)
    plot_fig2_ageing_and_evolution(sess, meta, rpt_records)
    plot_fig3_physics_and_observer(vp012_drives)
    print("\nTüm portföy grafikleri başarıyla güncellendi -> reports/figures/")


if __name__ == "__main__":
    main()