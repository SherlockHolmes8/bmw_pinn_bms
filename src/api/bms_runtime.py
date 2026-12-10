import json
import os
import threading
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import onnxruntime as ort

from src.physics.thermal_observer import ThermalObserver2Node

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
DEFAULT_ONNX_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1.onnx")
DEFAULT_META_PATH = os.path.join(ROOT_DIR, "models_saved", "pi_gru_2node_v1_meta.json")

OUTPUT_NAMES = [
    "T_surf_next", "T_core_next",
    "q_tot", "q_ohmic", "q_lin", "q_relax",
    "soc_next", "h_next",
]

# NMC811 / LG Chem INR21700-M50 operasyonel güvenlik eşikleri (°C)
TEMP_ELEVATED_C = 45.0
TEMP_CRITICAL_C = 55.0
TEMP_RUNAWAY_RISK_C = 65.0
GRADIENT_ALERT_K = 8.0
INNOVATION_DRIFT_K = 1.5


@dataclass
class CellSessionState:
    session_id: str
    t_core_k: float
    t_surf_k: float
    soc: float
    h: np.ndarray
    observer: ThermalObserver2Node
    step_count: int = 0
    elapsed_s: float = 0.0
    last_mode: str = "open_loop"


class BMSInferenceRuntime:
    """
    2-Düğümlü Stateful ONNX + Koşullu-Doğrusal Kalman Gözlemcisi BMS Çalışma Zamanı.
    - Çoklu hücre oturumlarını (session_id) birbirinden tamamen izole tutar.
    - Open-Loop ve Observer-Assisted modlarını açıkça ayırır.
    """

    def __init__(
        self,
        onnx_path: str = DEFAULT_ONNX_PATH,
        meta_path: str = DEFAULT_META_PATH,
    ):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX modeli bulunamadı: {onnx_path}")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Model metadata bulunamadı: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as fp:
            self.meta = json.load(fp)

        self.onnx_path = onnx_path
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.hidden_size = int(self.meta["hidden_size"])
        self.num_layers = int(self.meta["num_layers"])

        tp = self.meta["thermal_params_volumetric"]
        self.c_c = float(tp["c_c"])
        self.c_s = float(tp["c_s"])
        self.g_in = float(tp["g_in"])
        self.default_g_out = float(tp["g_out_loadprofile_default"])
        self.nominal_q_ah = float(self.meta["nominal_q_ah"])

        age_cfg = self.meta["empirical_ageing_law"]
        self.alpha_0 = float(age_cfg["alpha_0"])
        self.k_fade = float(age_cfg["k_fade"])
        self.obs_defaults = dict(self.meta["observer_defaults"])

        self._lock = threading.Lock()
        self._sessions: dict[str, CellSessionState] = {}

    def _make_observer(self) -> ThermalObserver2Node:
        return ThermalObserver2Node(
            c_c=self.c_c,
            c_s=self.c_s,
            g_in=self.g_in,
            **self.obs_defaults,
        )

    def reset_session(
        self,
        session_id: str,
        initial_temp_c: float = 25.0,
        initial_soc: float = 0.90,
    ) -> CellSessionState:
        t_k = float(initial_temp_c) + 273.15
        soc = float(np.clip(initial_soc, 0.0, 1.0))
        state = CellSessionState(
            session_id=session_id,
            t_core_k=t_k,
            t_surf_k=t_k,
            soc=soc,
            h=np.zeros((self.num_layers, 1, self.hidden_size), dtype=np.float32),
            observer=self._make_observer(),
        )
        with self._lock:
            self._sessions[session_id] = state
        return state

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "session_id": s.session_id,
                    "step_count": s.step_count,
                    "elapsed_s": round(s.elapsed_s, 2),
                    "soc": round(s.soc, 4),
                    "t_core_c": round(s.t_core_k - 273.15, 3),
                    "t_surf_c": round(s.t_surf_k - 273.15, 3),
                    "last_mode": s.last_mode,
                }
                for s in self._sessions.values()
            ]

    def resolve_ageing_params(
        self,
        soh: float | None,
        alpha_ohmic: float | None,
        q_nom_ah: float | None,
    ) -> tuple[float, float]:
        if soh is not None:
            soh_c = float(np.clip(soh, 0.50, 1.05))
            alpha_val = (
                float(alpha_ohmic)
                if alpha_ohmic is not None
                else float(self.alpha_0 + self.k_fade * max(0.0, 1.0 - soh_c))
            )
            q_val = float(q_nom_ah) if q_nom_ah is not None else float(self.nominal_q_ah * soh_c)
            return alpha_val, q_val

        return (
            float(alpha_ohmic) if alpha_ohmic is not None else 1.0,
            float(q_nom_ah) if q_nom_ah is not None else self.nominal_q_ah,
        )

    @staticmethod
    def evaluate_safety(t_core_c: float, t_surf_c: float, innovation_k: float) -> dict:
        dt_grad = t_core_c - t_surf_c
        if t_core_c >= TEMP_RUNAWAY_RISK_C:
            status = "RUNAWAY_RISK"
        elif t_core_c >= TEMP_CRITICAL_C:
            status = "CRITICAL"
        elif t_core_c >= TEMP_ELEVATED_C:
            status = "ELEVATED"
        else:
            status = "NORMAL"

        return {
            "thermal_status": status,
            "gradient_alert": bool(dt_grad >= GRADIENT_ALERT_K),
            "sensor_drift_warning": bool(abs(innovation_k) >= INNOVATION_DRIFT_K),
        }

    def step(
        self,
        session_id: str,
        current_a: float,
        voltage_v: float,
        dt_s: float = 5.0,
        t_sink_c: float = 25.0,
        current_rms_a: float | None = None,
        mode: Literal["open_loop", "observer_assisted"] = "open_loop",
        t_surf_meas_c: float | None = None,
        soh: float | None = None,
        alpha_ohmic: float | None = None,
        g_out: float | None = None,
        q_nom_ah: float | None = None,
        initial_temp_c: float | None = None,
        initial_soc: float = 0.90,
    ) -> dict:
        if mode == "observer_assisted" and t_surf_meas_c is None:
            raise ValueError("mode='observer_assisted' için 't_surf_meas_c' (yüzey NTC) zorunludur.")

        rms_fallback_used = current_rms_a is None
        i_rms = abs(float(current_a)) if rms_fallback_used else float(current_rms_a)
        g_out_eff = float(g_out) if g_out is not None else self.default_g_out
        alpha_eff, q_eff = self.resolve_ageing_params(soh, alpha_ohmic, q_nom_ah)
        t_sink_k = float(t_sink_c) + 273.15

        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                init_t = float(initial_temp_c) if initial_temp_c is not None else float(t_sink_c)
                state = CellSessionState(
                    session_id=session_id,
                    t_core_k=init_t + 273.15,
                    t_surf_k=init_t + 273.15,
                    soc=float(np.clip(initial_soc, 0.0, 1.0)),
                    h=np.zeros((self.num_layers, 1, self.hidden_size), dtype=np.float32),
                    observer=self._make_observer(),
                )
                self._sessions[session_id] = state

            feed = {
                "I_mean": np.array([[float(current_a)]], dtype=np.float32),
                "I_rms": np.array([[i_rms]], dtype=np.float32),
                "V": np.array([[float(voltage_v)]], dtype=np.float32),
                "dt": np.array([[float(dt_s)]], dtype=np.float32),
                "T_core_prev": np.array([[state.t_core_k]], dtype=np.float32),
                "T_surf_prev": np.array([[state.t_surf_k]], dtype=np.float32),
                "soc_prev": np.array([[state.soc]], dtype=np.float32),
                "h_prev": state.h,
                "T_sink": np.array([[t_sink_k]], dtype=np.float32),
                "alpha_ohmic": np.array([[alpha_eff]], dtype=np.float32),
                "g_out": np.array([[g_out_eff]], dtype=np.float32),
                "q_nom_ah": np.array([[q_eff]], dtype=np.float32),
            }

            ts_pred, tc_pred, q_tot, q_ohmic, q_lin, q_relax, soc_next, h_next = self.session.run(
                OUTPUT_NAMES, feed
            )

            t_surf_pred_k = float(ts_pred[0, 0])
            t_core_pred_k = float(tc_pred[0, 0])

            t_meas_k = (float(t_surf_meas_c) + 273.15) if mode == "observer_assisted" else None
            obs_out = state.observer.step(
                t_core_pred=t_core_pred_k,
                t_surf_pred=t_surf_pred_k,
                dt=float(dt_s),
                g_out=g_out_eff,
                t_surf_meas=t_meas_k,
            )

            state.t_core_k = obs_out["t_core_est"]
            state.t_surf_k = obs_out["t_surf_est"]
            state.soc = float(soc_next[0, 0])
            state.h = h_next
            state.step_count += 1
            state.elapsed_s += float(dt_s)
            state.last_mode = obs_out["mode"]

            t_core_c = state.t_core_k - 273.15
            t_surf_c = state.t_surf_k - 273.15
            safety = self.evaluate_safety(t_core_c, t_surf_c, obs_out["innovation_k"])

            return {
                "session_id": session_id,
                "step_count": state.step_count,
                "elapsed_s": round(state.elapsed_s, 3),
                "mode": obs_out["mode"],
                "t_core_c": round(t_core_c, 4),
                "t_surf_c": round(t_surf_c, 4),
                "t_core_open_loop_c": round(t_core_pred_k - 273.15, 4),
                "t_surf_open_loop_c": round(t_surf_pred_k - 273.15, 4),
                "dt_core_surf_k": round(t_core_c - t_surf_c, 4),
                "soc": round(state.soc, 5),
                "heat_w_m3": {
                    "total": round(float(q_tot[0, 0]), 2),
                    "ohmic": round(float(q_ohmic[0, 0]), 2),
                    "entropic_lin": round(float(q_lin[0, 0]), 2),
                    "relax": round(float(q_relax[0, 0]), 2),
                },
                "observer": {
                    "innovation_k": round(obs_out["innovation_k"], 4),
                    "k_core": round(obs_out["k_core"], 4),
                    "k_surf": round(obs_out["k_surf"], 4),
                    "std_core_k": round(obs_out["std_core_k"], 4),
                },
                "effective_params": {
                    "alpha_ohmic": round(alpha_eff, 4),
                    "g_out_w_m3k": round(g_out_eff, 2),
                    "q_nom_ah": round(q_eff, 4),
                    "rms_fallback_used": rms_fallback_used,
                },
                "safety": safety,
            }