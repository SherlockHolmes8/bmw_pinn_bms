import math
import pytest
from fastapi.testclient import TestClient

from src.api.main import app, get_runtime

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_sessions():
    rt = get_runtime()
    for s in list(rt.list_sessions()):
        rt.delete_session(s["session_id"])
    yield
    for s in list(rt.list_sessions()):
        rt.delete_session(s["session_id"])


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model"] == "pi_gru_2node_v1"
    assert "observer_assisted" in body["modes_supported"]
    assert 400.0 <= body["thermal_params_si"]["tau_slow_s"] <= 500.0


def test_open_loop_heating_and_passive_cooling():
    client.post("/sessions/cell_phys/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.90})

    # 10 dakika 1C (5 A) deşarj -> çekirdek > yüzey > ortam olmalı
    last_heat = None
    for _ in range(120):
        resp = client.post(
            "/predict/step",
            json={
                "session_id": "cell_phys",
                "current_a": 5.0,
                "current_rms_a": 5.0,
                "voltage_v": 3.70,
                "dt_s": 5.0,
                "t_sink_c": 25.0,
                "mode": "open_loop",
            },
        )
        assert resp.status_code == 200
        last_heat = resp.json()

    assert last_heat["t_core_c"] > last_heat["t_surf_c"] > 26.5
    assert last_heat["dt_core_surf_k"] > 0.5
    assert last_heat["effective_params"]["rms_fallback_used"] is False

    # 15 dakika pasif soğuma (I=0) -> sıcaklıklar ortam sıcaklığına dönmeli
    last_cool = None
    for _ in range(180):
        resp = client.post(
            "/predict/step",
            json={
                "session_id": "cell_phys",
                "current_a": 0.0,
                "current_rms_a": 0.0,
                "voltage_v": 3.80,
                "dt_s": 5.0,
                "t_sink_c": 25.0,
                "mode": "open_loop",
            },
        )
        assert resp.status_code == 200
        last_cool = resp.json()

    assert last_cool["t_core_c"] < last_heat["t_core_c"] - 1.5
    assert last_cool["heat_w_m3"]["total"] < 100.0


def test_observer_assisted_mode_and_sensor_drift_guardrail():
    # observer_assisted modunda t_surf_meas_c zorunluluğu
    bad = client.post(
        "/predict/step",
        json={
            "session_id": "cell_obs",
            "current_a": 3.0,
            "voltage_v": 3.75,
            "mode": "observer_assisted",
        },
    )
    assert bad.status_code == 422

    # Paralel saf Open-Loop vs Observer-Assisted kıyaslaması (NTC 26.5°C daha sıcak okuyor)
    client.post("/sessions/cell_ol/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.80})
    client.post("/sessions/cell_obs/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.80})
    out_ol, out_obs = None, None
    for _ in range(20):
        out_ol = client.post(
            "/predict/step",
            json={
                "session_id": "cell_ol",
                "current_a": 3.0,
                "voltage_v": 3.75,
                "dt_s": 5.0,
                "t_sink_c": 25.0,
                "mode": "open_loop",
            },
        ).json()
        r = client.post(
            "/predict/step",
            json={
                "session_id": "cell_obs",
                "current_a": 3.0,
                "voltage_v": 3.75,
                "dt_s": 5.0,
                "t_sink_c": 25.0,
                "mode": "observer_assisted",
                "t_surf_meas_c": 26.5,
            },
        )
        assert r.status_code == 200
        out_obs = r.json()

    assert out_obs["mode"] == "observer_assisted"
    assert abs(out_obs["t_surf_c"] - 26.5) < 0.25
    assert out_obs["t_core_c"] > out_ol["t_core_c"] + 0.5
    assert out_obs["effective_params"]["rms_fallback_used"] is True

    # 4.5 K hatalı NTC sıçraması -> sensör kayması uyarısı tetiklenmeli
    drift = client.post(
        "/predict/step",
        json={
            "session_id": "cell_obs",
            "current_a": 3.0,
            "voltage_v": 3.75,
            "dt_s": 5.0,
            "t_sink_c": 25.0,
            "mode": "observer_assisted",
            "t_surf_meas_c": 31.0,
        },
    ).json()
    assert drift["safety"]["sensor_drift_warning"] is True


def test_multi_session_isolation_and_reset_determinism():
    client.post("/sessions/hot/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.9})
    client.post("/sessions/cool/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.9})

    # 192 s (3.2 dk) değişken dt dizisi -> 1C hücre > +1.0 K ısınmalı
    dt_seq = [1.0, 2.0, 5.0, 10.0, 30.0] * 4
    hot_trace_1 = []
    for dt_val in dt_seq:
        r_hot = client.post(
            "/predict/step",
            json={"session_id": "hot", "current_a": 5.0, "current_rms_a": 5.0, "voltage_v": 3.6, "dt_s": dt_val},
        ).json()
        r_cool = client.post(
            "/predict/step",
            json={"session_id": "cool", "current_a": 0.2, "current_rms_a": 0.2, "voltage_v": 4.0, "dt_s": dt_val},
        ).json()
        assert math.isfinite(r_hot["t_core_c"]) and math.isfinite(r_cool["t_core_c"])
        hot_trace_1.append(r_hot["t_core_c"])

    assert hot_trace_1[-1] > r_cool["t_core_c"] + 1.0

    # 'hot' oturumunu sıfırlayıp aynı diziyi tekrar çalıştır -> birebir deterministik olmalı
    client.post("/sessions/hot/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.9})
    hot_trace_2 = []
    for dt_val in dt_seq:
        r_hot = client.post(
            "/predict/step",
            json={"session_id": "hot", "current_a": 5.0, "current_rms_a": 5.0, "voltage_v": 3.6, "dt_s": dt_val},
        ).json()
        hot_trace_2.append(r_hot["t_core_c"])

    assert max(abs(a - b) for a, b in zip(hot_trace_1, hot_trace_2)) == 0.0


def test_soh_ageing_increases_thermal_rise():
    client.post("/sessions/fresh/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.95})
    client.post("/sessions/aged/reset", json={"initial_temp_c": 25.0, "initial_soc": 0.95})

    for _ in range(60):
        out_fresh = client.post(
            "/predict/step",
            json={"session_id": "fresh", "current_a": 5.0, "current_rms_a": 5.0, "voltage_v": 3.65, "alpha_ohmic": 1.0},
        ).json()
        out_aged = client.post(
            "/predict/step",
            json={"session_id": "aged", "current_a": 5.0, "current_rms_a": 5.0, "voltage_v": 3.65, "soh": 0.85},
        ).json()

    assert out_aged["effective_params"]["alpha_ohmic"] > 1.25
    assert out_aged["t_core_c"] > out_fresh["t_core_c"] + 0.8