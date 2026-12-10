import pybamm
import pandas as pd
import numpy as np
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.data.db_manager import save_to_db
from src.physics.constants import RADIUS_MAX, THERMAL_COND_RADIAL

def run_ev_simulation() -> pd.DataFrame:
    print("PyBaMM DFN Modeli Başlatılıyor... (6 Döngü | Volume-Averaged Heating | period=5s)")
    parameter_values = pybamm.ParameterValues("Chen2020")

    # Her eleman: (initial_soc, steps_tuple)
    cycles = [
        # cycle_id=0: Karmaşık Referans Döngü
        (1.0, (
            "Rest for 2 minutes",
            "Discharge at 1C for 10 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Discharge at 3C for 5 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Charge at 2C for 10 minutes or until 4.18 V",
            "Discharge at 0.5C for 15 minutes or until 2.6 V",
            "Rest for 5 minutes",
        )),
        # cycle_id=1: Otoban + Hızlı Şarj (Yüksek Termal Stres)
        (1.0, (
            "Rest for 1 minute",
            "Discharge at 2.5C for 8 minutes or until 2.6 V",
            "Rest for 3 minutes",
            "Discharge at 3C for 5 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Charge at 2C for 10 minutes or until 4.18 V",
            "Rest for 5 minutes",
        )),
        # cycle_id=2: Şehir İçi Dur-Kalk & Rejeneratif Frenleme
        (1.0, (
            "Discharge at 1.5C for 5 minutes or until 2.6 V",
            "Rest for 1 minute",
            "Charge at 1C for 2 minutes or until 4.18 V",
            "Discharge at 2C for 3 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Charge at 1.5C for 2 minutes or until 4.18 V",
            "Discharge at 1C for 5 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Discharge at 2C for 4 minutes or until 2.6 V",
            "Charge at 1C for 2 minutes or until 4.18 V",
            "Rest for 5 minutes",
        )),
        # cycle_id=3: Uzun Orta Yük + Uzun Pasif Soğuma Eğrisi
        (1.0, (
            "Rest for 1 minute",
            "Discharge at 1.5C for 20 minutes or until 2.6 V",
            "Rest for 15 minutes",
        )),
        # cycle_id=4 (YENİ): %100 -> ~%5 SOC Karma Akımlı Derin Deşarj (1C yok)
        (1.0, (
            "Rest for 1 minute",
            "Discharge at 1.5C for 18 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Discharge at 2C for 6 minutes or until 2.6 V",
            "Rest for 2 minutes",
            "Discharge at 0.6C for 35 minutes or until 2.6 V",
            "Rest for 15 minutes",
        )),
        # cycle_id=5 (YENİ): %65 Başlangıç SOC + Dinamik Yük + Düşük SOC Rejeneratif + Derin Deşarj
        (0.65, (
            "Rest for 1 minute",
            "Discharge at 1.8C for 10 minutes or until 2.6 V",
            "Charge at 1C for 3 minutes or until 4.18 V",
            "Rest for 2 minutes",
            "Discharge at 1.4C for 8 minutes or until 2.6 V",
            "Charge at 0.8C for 2 minutes or until 4.18 V",
            "Discharge at 0.75C for 25 minutes or until 2.6 V",
            "Rest for 15 minutes",
        )),
    ]

    all_dfs = []
    for cycle_id, (init_soc, steps) in enumerate(cycles):
        print(f"  -> Döngü {cycle_id} çözülüyor (SOC_0={init_soc:.2f})...")
        experiment = pybamm.Experiment([steps], period="5 seconds")
        model = pybamm.lithium_ion.DFN({"thermal": "lumped"})
        sim = pybamm.Simulation(
            model,
            experiment=experiment,
            parameter_values=parameter_values,
            solver=pybamm.IDAKLUSolver(),
        )

        try:
            solution = sim.solve(initial_soc=init_soc)
        except pybamm.SolverError as e:
            print(f"Çözücü Hatası (cycle_id={cycle_id}): {e}")
            sys.exit(1)

        t_sec = np.array(solution["Time [s]"].entries).flatten()
        current_amps = np.array(solution["Current [A]"].entries).flatten()
        voltage_volts = np.array(solution["Terminal voltage [V]"].entries).flatten()
        temp_avg_k = np.array(solution["Volume-averaged cell temperature [K]"].entries).flatten()
        heat_gen_w_m3 = np.array(solution["Volume-averaged total heating [W.m-3]"].entries).flatten()

        delta_t = (heat_gen_w_m3 * (RADIUS_MAX ** 2)) / (4.0 * THERMAL_COND_RADIAL)
        temp_core = temp_avg_k + (delta_t * 0.5)
        temp_surface = temp_avg_k - (delta_t * 0.5)

        df_cycle = pd.DataFrame({
            "cycle_id": cycle_id,
            "initial_soc": init_soc,
            "timestamp": t_sec,
            "current_a": current_amps,
            "voltage_v": voltage_volts,
            "heat_gen_w_m3": heat_gen_w_m3,
            "temp_surface_k": temp_surface,
            "temp_core_k": temp_core,
        })

        df_cycle = df_cycle.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
        df_cycle["dt"] = np.diff(df_cycle["timestamp"].values, prepend=df_cycle["timestamp"].values[0])
        df_cycle = df_cycle[[
            "cycle_id", "initial_soc", "timestamp", "dt", "current_a",
            "voltage_v", "heat_gen_w_m3", "temp_surface_k", "temp_core_k"
        ]]

        ah_net = np.sum(df_cycle["current_a"].values * df_cycle["dt"].values) / 3600.0
        soc_end = init_soc - (ah_net / 5.0)
        all_dfs.append(df_cycle)
        print(
            f"     [OK] Döngü {cycle_id}: {len(df_cycle):4d} satır | "
            f"SOC: {init_soc:.2f}->{soc_end:.2f} | "
            f"V_min: {df_cycle['voltage_v'].min():.2f}V | "
            f"T_surf: {df_cycle['temp_surface_k'].min():.1f}-{df_cycle['temp_surface_k'].max():.1f} K"
        )

    return pd.concat(all_dfs, ignore_index=True)

if __name__ == "__main__":
    telemetry_df = run_ev_simulation()
    save_to_db(telemetry_df)
    print("\n--- Veri Seti Özeti ---")
    print(f"Toplam Satır (Çeşitlendirilmiş Veri): {len(telemetry_df)}")