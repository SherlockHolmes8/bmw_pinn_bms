import pybamm
import sqlite3
import pandas as pd
import os
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
import numpy as np
from src.physics.constants import RADIUS_MAX, THERMAL_COND_RADIAL

# Veritabanını 'data' klasörüne kaydet
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
TEST_DB_PATH = os.path.join(ROOT_DIR, "data", "battery_test_data.db")


def generate_unseen_test_data():
    print("Şehir içi (Sakin) sürüş profili simülasyonu başlıyor... (period=5s)")

    # BMW 21700 NMC811 Hücre Parametreleri
    parameter_values = pybamm.ParameterValues("Chen2020")

    # Görünmeyen test deneyi: Sabit 1C Deşarj + 30 dk soğuma (şarj yok)
    experiment = pybamm.Experiment(
        [
            ("Discharge at 1C for 1 hour or until 3.0 V",
             "Rest for 30 minutes")
        ],
        period="5 seconds"
    )

    model = pybamm.lithium_ion.DFN(options={"thermal": "lumped"})
    solver = pybamm.IDAKLUSolver()

    sim = pybamm.Simulation(
        model,
        parameter_values=parameter_values,
        experiment=experiment,
        solver=solver
    )

    solution = sim.solve(initial_soc=1.0)

    t_sec = np.array(solution["Time [s]"].entries).flatten()
    current_amps = np.array(solution["Current [A]"].entries).flatten()
    voltage_volts = np.array(solution["Terminal voltage [V]"].entries).flatten()
    temp_avg_k = np.array(solution["Volume-averaged cell temperature [K]"].entries).flatten()
    heat_gen_w_m3 = np.array(solution["Volume-averaged total heating [W.m-3]"].entries).flatten()

    delta_t = (heat_gen_w_m3 * (RADIUS_MAX ** 2)) / (4.0 * THERMAL_COND_RADIAL)
    temp_core = temp_avg_k + (delta_t * 0.5)
    temp_surface = temp_avg_k - (delta_t * 0.5)

    df_test = pd.DataFrame({
        "cycle_id": 99,
        "initial_soc": 1.0,
        "timestamp": t_sec,
        "current_a": current_amps,
        "voltage_v": voltage_volts,
        "heat_gen_w_m3": heat_gen_w_m3,
        "temp_surface_k": temp_surface,
        "temp_core_k": temp_core,
    })

    df_test = df_test.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    df_test["dt"] = np.diff(df_test["timestamp"].values, prepend=df_test["timestamp"].values[0])
    df_test = df_test[[
        "cycle_id", "initial_soc", "timestamp", "dt", "current_a",
        "voltage_v", "heat_gen_w_m3", "temp_surface_k", "temp_core_k"
    ]]

    # Veritabanına Yazma
    os.makedirs(os.path.dirname(TEST_DB_PATH), exist_ok=True)
    conn = sqlite3.connect(TEST_DB_PATH)
    conn.execute('PRAGMA journal_mode=WAL;')
    df_test.to_sql("telemetry", conn, if_exists="replace", index=False)
    conn.close()

    print(
        f"Test verisi başarıyla üretildi: {TEST_DB_PATH} | "
        f"Toplam Satır: {len(df_test)} | "
        f"T_surf aralığı: {df_test['temp_surface_k'].min():.1f}-{df_test['temp_surface_k'].max():.1f} K"
    )

if __name__ == "__main__":
    generate_unseen_test_data()