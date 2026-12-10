from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.api.bms_runtime import BMSInferenceRuntime

app = FastAPI(
    title="BMW PINN BMS — 2-Node Physics-Informed Thermal Digital Twin API",
    description=(
        "LG Chem INR21700-M50 için Stateful 2-Düğümlü PI-GRU (ONNX Runtime) + "
        "Koşullu-Doğrusal Kalman Gözlemcisi canlı BMS telemetri servisi."
    ),
    version="2.0.0",
)

_runtime: Optional[BMSInferenceRuntime] = None


def get_runtime() -> BMSInferenceRuntime:
    global _runtime
    if _runtime is None:
        _runtime = BMSInferenceRuntime()
    return _runtime


class SessionResetRequest(BaseModel):
    initial_temp_c: float = Field(25.0, ge=-30.0, le=85.0, description="Başlangıç hücre sıcaklığı (°C)")
    initial_soc: float = Field(0.90, ge=0.0, le=1.0, description="Başlangıç şarj durumu (0..1)")


class TelemetryStepRequest(BaseModel):
    session_id: str = Field("cell_001", min_length=1, max_length=64, description="Hücre oturum kimliği")
    current_a: float = Field(..., ge=-25.0, le=25.0, description="Ortalama akım (A) [Deşarj +, Şarj -]")
    current_rms_a: Optional[float] = Field(
        None, ge=0.0, le=25.0, description="Pencere RMS akımı (A); boşsa |current_a| fallback kullanılır"
    )
    voltage_v: float = Field(..., ge=2.0, le=4.5, description="Hücre terminal gerilimi (V)")
    dt_s: float = Field(5.0, gt=0.0, le=60.0, description="Zaman adımı (s)")
    t_sink_c: float = Field(25.0, ge=-30.0, le=70.0, description="Ortam veya soğutma plakası sıcaklığı (°C)")
    mode: Literal["open_loop", "observer_assisted"] = Field(
        "open_loop",
        description="'open_loop' (sensörsüz) veya 'observer_assisted' (yüzey NTC geri beslemeli)",
    )
    t_surf_meas_c: Optional[float] = Field(
        None, ge=-30.0, le=120.0, description="Yüzey NTC sıcaklık ölçümü (°C, observer_assisted için zorunlu)"
    )
    soh: Optional[float] = Field(
        None, ge=0.50, le=1.05, description="Bağıl kapasite SOH (0..1); ampirik LG M50 direnç düzeltmesini uygular"
    )
    alpha_ohmic: Optional[float] = Field(
        None, ge=0.50, le=3.0, description="Doğrudan Ohmik direnç çarpanı (DCIR/HPPC kaynağı varsa)"
    )
    g_out: Optional[float] = Field(
        None, ge=500.0, le=30000.0, description="Çalışma zamanı dış soğutma iletkenliği W/(m^3·K)"
    )
    q_nom_ah: Optional[float] = Field(
        None, ge=1.0, le=10.0, description="Aktif hücre kapasitesi (Ah)"
    )
    initial_temp_c: Optional[float] = Field(
        None, ge=-30.0, le=85.0, description="Yeni oturum ilk sıcaklığı (°C, boşsa t_sink_c)"
    )
    initial_soc: float = Field(0.90, ge=0.0, le=1.0, description="Yeni oturum başlangıç SOC değeri")


@app.get("/health")
def health_check():
    rt = get_runtime()
    return {
        "status": "ok",
        "model": rt.meta["model_name"],
        "chemistry": rt.meta["cell_chemistry"],
        "active_sessions": len(rt.list_sessions()),
        "thermal_params_si": rt.meta["thermal_params_si"],
        "modes_supported": ["open_loop", "observer_assisted"],
    }


@app.get("/sessions")
def list_sessions():
    rt = get_runtime()
    return {"sessions": rt.list_sessions()}


@app.post("/sessions/{session_id}/reset")
def reset_session(session_id: str, req: SessionResetRequest):
    rt = get_runtime()
    st = rt.reset_session(
        session_id=session_id,
        initial_temp_c=req.initial_temp_c,
        initial_soc=req.initial_soc,
    )
    return {
        "status": "reset",
        "session_id": st.session_id,
        "t_core_c": round(st.t_core_k - 273.15, 3),
        "t_surf_c": round(st.t_surf_k - 273.15, 3),
        "soc": st.soc,
    }


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    rt = get_runtime()
    deleted = rt.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Oturum bulunamadı: {session_id}")
    return {"status": "deleted", "session_id": session_id}


@app.post("/predict/step")
def predict_step(req: TelemetryStepRequest):
    rt = get_runtime()
    try:
        return rt.step(
            session_id=req.session_id,
            current_a=req.current_a,
            voltage_v=req.voltage_v,
            dt_s=req.dt_s,
            t_sink_c=req.t_sink_c,
            current_rms_a=req.current_rms_a,
            mode=req.mode,
            t_surf_meas_c=req.t_surf_meas_c,
            soh=req.soh,
            alpha_ohmic=req.alpha_ohmic,
            g_out=req.g_out,
            q_nom_ah=req.q_nom_ah,
            initial_temp_c=req.initial_temp_c,
            initial_soc=req.initial_soc,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc