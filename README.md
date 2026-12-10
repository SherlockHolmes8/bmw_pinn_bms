# Physics-Informed BMS Thermal Digital Twin (2-Node PI-GRU + Kalman Observer)

[![CI/CD Pipeline](https://github.com/SherlockHolmes8/bmw_pinn_bms/actions/workflows/mlops_pipeline.yml/badge.svg)](https://github.com/SherlockHolmes8/bmw_pinn_bms/actions/workflows/mlops_pipeline.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-28.3%20KB%20%7C%2010k%20steps%2Fs-005CED?logo=onnx&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Production%20Serving-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-~200%20MB%20Lean%20Image-2496ED?logo=docker&logoColor=white)

> **Language:** [English](#english) | [Türkçe](#türkçe)

---

<a id="english"></a>
## English

### Overview

In commercial electric vehicle (EV) battery packs, internal cell core temperature cannot be measured directly with physical sensors, yet thermal runaway initiates at the core. Pure physics-based PDE/electrochemical solvers (e.g., PyBaMM DFN) are too compute-heavy for embedded Battery Management Systems (BMS), while black-box neural networks often struggle to generalize across unseen drive cycles and aged cells.

This repository delivers an end-to-end **Sim-to-Real Thermal Digital Twin** for automotive **21700 NMC811/Graphite cylindrical cells (`LG Chem INR21700-M50`)**. It combines a **2-Node Dynamic Physics-Informed GRU (`BatteryPIGRU_2Node`)** using an exact closed-form Sylvester $2 \times 2$ matrix exponential solver with a pure-NumPy **Conditionally-Linear Kalman Observer**, packaged as a **28.3 KB stateful ONNX engine** behind a lean FastAPI microservice.

### Key Highlights

* **Blind Sim-to-Real Core Estimation (`VP012`):** Calibrated strictly on a single real cell (`VP010`, zero data leakage) and tested blind on `VP012` across 3 SOC levels (107 min dynamic EV drive + 60 min passive cooling):
  * **Open-Loop (Sensorless):** `0.327 K` Core RMSE | `0.330 K` Surface RMSE | `0.070 K` $\Delta T$ RMSE (phase lag reduced from `+278 s` to `+40 s`).
  * **Observer-Assisted (Surface NTC Feedback):** `0.148 K` Core RMSE (-55%) | `0.015 K` Surface RMSE (`0.172 K` RMSE and `0.54 K` Max error on Low-SOC drive).
* **Physically Interpretable (Not a Black Box):** Without explicit thermal-constant supervision, the model recovered the cell's slow cooling time constant at **`451.0 s`** (independent passive cooling measurement: **`449.4 s`**, 0.35% deviation) and spontaneously separated rising low-SOC Ohmic Joule heating (`+8.2 → +11.8 kW/m³`) from NMC811 endothermic entropic cooling (`-0.6 → -2.2 kW/m³`).
* **450-Cycle 1C Ageing Generalization:** With GRU weights frozen, a single empirical SOH resistance multiplier ($\alpha_{\text{age}}(\text{SOH}) = 1.084 + 1.96\,(1 - \text{SOH}_{\text{rel}})$) calibrated only on `VP010` reduced 1C (`+15 K`) full-discharge blind core RMSE across 50–450 cycles to **`0.553 K` (`VP011`, -54%)** and **`0.722 K` (`VP012`, -47%)**.
* **Production BMS Runtime:** **`28.3 KB`** stateful ONNX model (12 inputs / 8 outputs), **`0.0958 ms/step`** on CPU (**`10,436 steps/sec`**), PyTorch parity within `2.75e-4 K`, thread-safe multi-cell FastAPI service, `1.5 K` surface sensor-drift innovation guardrail, lightweight `~200 MB` non-root Docker image (no PyTorch/PyBaMM at runtime), and automated GitHub Actions CI (`9/9 pytest` + Docker `/health` smoke test).

---

### Visual Validation

#### 1. Blind Real-Cell Sim-to-Real Tracking (`VP012` Low-SOC Dynamic EV Drive + 60 min Rest)
![Blind VP012 Sim-to-Real Tracking](reports/figures/fig1_vp012_sim2real_tracking.png)
*ONNX Runtime validation on unseen cell `VP012`. The observer-assisted core trajectory stays within the `±0.5 K` band for nearly the entire drive (`RMSE = 0.172 K`, `Max = 0.54 K`), while the dynamic 2-Node ODE closely tracks the radial thermal gradient $\Delta T = T_{\text{core}} - T_{\text{surf}}$ (`Drive RMSE = 0.077 K`).*

#### 2. 450-Cycle 1C Ageing Stress Test & Architecture Ablation
![450-Cycle Ageing and Ablation](reports/figures/fig2_ageing_450cycles_soh.png)
*(A) Blind 1C ageing error across 50–450 cycles for `VP011` and `VP012`. (B) Blind `VP012` at ~450 cycles (`+15 K` 1C discharge): SOH-adapted $\alpha=1.21$ cuts core RMSE from `1.22 K` to `0.49 K`. (C) Five-stage architecture progression on real blind `VP012` from `1.152 K` down to `0.148 K`.*

#### 3. Learned Heat Decomposition & Sensor Drift Guardrail Lesson
![Learned Heat Decomposition and Sensor Drift Lesson](reports/figures/fig3_physics_and_deployment.png)
*(A) Learned physical heat decomposition on blind `VP012` showing rising Ohmic heating and negative entropic/linear heat at lower SOC. (B) While NTC feedback cuts LoadProfile core RMSE by 55% (`0.327 → 0.148 K`), thermocouple contact drift during high-flux 1C RPT pulls observer core estimates downward (`0.723 → 1.422 K`), motivating the runtime `1.5 K` innovation guardrail.*

---

### Benchmark Results

#### A. Synthetic Sim-Space Progression (PyBaMM DFN `Chen2020` — Unseen 1,036-Step 1C Discharge + Rest)

| Experiment / Architecture | Train RMSE | Unseen Surf RMSE | Unseen Core RMSE | Unseen Max Error | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Exp 01:** 5×64 MLP Baseline | `0.160 K` | `10.468 K` | — | `31.951 K` | Memorizes absolute timestamps; fails out-of-distribution |
| **Exp 02:** Pure Data GRU (32h) | `0.140 K` | `3.046 K` | `3.227 K` | `7.654 K` | Captures thermal inertia but drifts without physics |
| **Exp 03:** State-Space PI-GRU v1 | `0.236 K` | `1.885 K` | `1.983 K` | `4.209 K` | Exact exponential Euler integrator; low-SOC gap identified |
| **Exp 04:** State-Space PI-GRU v2 | `0.148 K` | `0.628 K` | `0.665 K` | `1.302 K` | Absolute SOC + volumetric heat target breaks `<1.0 K` |

#### B. Real-Cell Blind Validation (`LG Chem INR21700-M50`, Blind Cell `VP012`, 3 SOC × 107 min)

| Stage / Architecture | Surf RMSE | Core RMSE | $\Delta T$ RMSE | Phase Lag ($r$) |
| :--- | :---: | :---: | :---: | :---: |
| **Stage 1:** 1-Node Zero-Shot (Steady-State Fourier) | `1.328 K` | `1.152 K` | `0.410 K` | `+278 s` (`0.51`) |
| **Stage 2:** 1-Node + Scalar $hA/V$ Calibration (`VP010`) | `0.444 K` | `0.697 K` | `0.410 K` | `+278 s` (`0.51`) |
| **Phase B.1a:** 2-Node Dynamic ODE (GRU Frozen) | `0.388 K` | `0.476 K` | `0.180 K` | `+167 s` (`0.985`) |
| **Phase B.1b:** 2-Node PI-GRU Open-Loop (Sim-to-Real) | `0.330 K` | `0.327 K` | `0.070 K` | **`+40 s` (`0.991`)** |
| **Phase C:** 2-Node PI-GRU + Kalman Observer (Surface NTC) | **`0.015 K`** | **`0.148 K`** | — | Real-Time Corrected |

*Blind `VP011` surface RMSE in Phase B.1b: `0.244 K` (`VP011` LoadProfile core channel was isolated due to verified inverted K-type thermocouple polarity, $r = -0.9934$).*

#### C. 50–450 Cycle 1C Ageing Stress Test (22 Clean RPT Records; 5 Anomalous Records Auto-Filtered)

| Cell & Role | Fixed Fresh $\alpha=1.0$ (Surf / Core) | Empirical SOH Law (Surf / Core) | Core RMSE Gain |
| :--- | :---: | :---: | :---: |
| **`VP010`** *(Calibration Reference, N=8)* | `1.184 K` / `1.367 K` | `1.218 K` / **`0.794 K`** | **-42%** |
| **`VP011`** *(Blind Test, N=7)* | `1.082 K` / `1.199 K` | `0.829 K` / **`0.553 K`** | **-54%** |
| **`VP012`** *(Blind Test, N=7)* | `0.973 K` / `1.366 K` | `1.023 K` / **`0.722 K`** | **-47%** |

---

### System Architecture & Learned Physics

```text
[ I_mean, I_rms, V, dt, SOC_prev ]
               │
               ▼
   ┌───────────────────────┐      Q_tot = α_age · Q_ohmic + Q_lin + Q_relax
   │  1-Layer 32-Unit GRU  │ ─────────────────────────────────────────────┐
   └───────────────────────┘                                              ▼
                                                     ┌─────────────────────────────────┐
   [ T_core_prev, T_surf_prev, T_sink, g_out ] ────► │ Exact 2×2 Sylvester Matrix Exp. │
                                                     │   (2-Node Dynamic Thermal ODE)  │
                                                     └────────────────┬────────────────┘
                                                                      │ (T_core_pred, T_surf_pred)
                                                                      ▼
                                                     ┌─────────────────────────────────┐
   [ Optional Surface NTC (T_surf_meas) ] ─────────► │ Conditionally-Linear Kalman     │
                                                     │ Observer (Joseph Form + 1.5 K   │
                                                     │ Sensor Drift Guardrail)         │
                                                     └────────────────┬────────────────┘
                                                                      ▼
                                               (T_core_est, T_surf_est, ΔT, Safety Status)
```

* **Learned Physical Constants (`VP010`):** Total volumetric heat capacity `2.259 MJ/(m³·K)`, $C_{\text{core}} = 49.16\text{ J/K}$, $C_{\text{surf}} = 5.62\text{ J/K}$, $R_{\text{in}} = 2.79\text{ K/W}$, $R_{\text{out}} = 5.91\text{ K/W}$, $\tau_{\text{fast}} = 10.1\text{ s}$, $\tau_{\text{slow}} = 451.0\text{ s}$.
* **RMS Current Preservation:** Including `I_rms` alongside `I_mean` preserves the ~7.8% Ohmic energy otherwise lost under 5 s boxcar averaging; when unavailable on low-rate hardware, fallback to `|I_mean|` introduces only `+0.095 K` average RMSE shift.
* **NMC811 Runtime Safety Tiers:** `NORMAL` (`< 45 °C`), `ELEVATED` (`≥ 45 °C`), `CRITICAL` (`≥ 55 °C`), `RUNAWAY_RISK` (`≥ 65 °C`), `gradient_alert` ($\Delta T \ge 8.0\text{ K}$), and `sensor_drift_warning` ($\vert{}T_{\text{surf,meas}} - T_{\text{surf,pred}}\vert{} \ge 1.5\text{ K}$).

---

### Quick Start

#### 1. Local Development & Testing
```bash
git clone [https://github.com/SherlockHolmes8/bmw_pinn_bms.git](https://github.com/SherlockHolmes8/bmw_pinn_bms.git)
cd bmw_pinn_bms
pip install -r requirements.txt

# Run all physics & end-to-end API/ONNX tests (9 tests)
pytest -v

# Start the live FastAPI BMS server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
Interactive Swagger UI and exact request/response schemas are available at `http://127.0.0.1:8000/docs`.

#### 2. Lean Production Docker Container (`~200 MB`, Zero PyTorch)
```bash
docker build -t pinn-bms-digital-twin:latest .
docker run -d --name bms_twin -p 8000:8000 pinn-bms-digital-twin:latest
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

#### API Endpoints (`src/api/main.py`)
| Method & Route | Description |
| :--- | :--- |
| `GET /health` | Runtime readiness, ONNX model metadata, and active session count |
| `GET /sessions` | List all active thread-safe multi-cell digital twin sessions |
| `POST /predict/step` | Advance a cell session by one step (`open_loop` or `observer_assisted`) |
| `POST /sessions/{session_id}/reset` | Deterministically reset thermal/SOC/GRU/Kalman state (`0.00 K` drift) |
| `DELETE /sessions/{session_id}` | Remove a cell session from memory |

---

### Repository Structure

```text
bmw_pinn_bms/
├── .github/workflows/mlops_pipeline.yml   # CI: 9/9 pytest + Docker build & /health smoke test
├── models_saved/
│   ├── pi_gru_2node_v1.onnx               # 28.3 KB stateful production ONNX model (12 in / 8 out)
│   ├── pi_gru_2node_v1_meta.json          # Calibrated physics constants, ageing law & constraints
│   └── pi_gru_2node_v1.pth                # Reference PyTorch checkpoint
├── reports/figures/                       # 300-DPI validation & ablation figures (Fig 1–3)
├── src/
│   ├── api/                               # FastAPI service & thread-safe ONNX/Kalman runtime
│   ├── data/                              # PyBaMM synthetic generator & Warwick HDF5/MAT probes
│   ├── models/                            # Architectural evolution: MLP -> GRU -> PI-GRU -> 2-Node
│   ├── optimization/                      # Stateful ONNX exporter & Integrated Gradients (XAI)
│   ├── physics/                           # Constants, heat generation, Arrhenius, Kalman observer
│   ├── streaming/                         # Real-time telemetry client
│   ├── training/                          # Training pipelines, blind M50 & 450-cycle RPT validators
│   └── visualization/                     # Portfolio figure generator (ONNX Runtime backed)
├── tests/                                 # Physics unit tests & end-to-end API/runtime tests
├── Dockerfile                             # Lean production container (numpy, onnxruntime, fastapi)
└── requirements.txt
```

---

### Engineering Scope, Known Constraints & Future Work

Recorded transparently in `models_saved/pi_gru_2node_v1_meta.json`:
1. **Effective Lumped Core Capacity (`phi_core = 0.897`):** Sits near its `0.90` regularization bound and should be interpreted as an effective lumped parameter rather than a standalone physical material constant.
2. **Empirical Ageing Scaling:** $\alpha_{\text{age}}(\text{SOH})$ is calibrated specifically for `LG Chem INR21700-M50` cells (including a `1.084` fresh-cell offset). Production fleet deployments should pair it with online DCIR/HPPC resistance estimation.
3. **Thermal Boundary Transfer:** Learned `g_out` and `T_sink` reflect forced-air laboratory climate chambers; vehicle integration requires recalibrating `g_out` and coolant inlet temperature for liquid cooling plates.
4. **Sampling Resolution:** The `5 s` training grid relative to $\tau_{\text{fast}} = 10.1\text{ s}$ and thermocouple sheath inertia leave a residual `~+40 s` phase lag during rapid transients.

**Next Milestones:** Variable coolant-flow boundary conditions, online DCIR estimator coupling, and Hardware-in-the-Loop (HIL) benchmarking on automotive microcontrollers.

### Dataset & References

* **Experimental Dataset:** University of Warwick & The Faraday Institution — *LG Chem INR21700-M50 Core Temperature & Ageing Study* (`DOI: 10.17632/bf6fksxpp2.2`). Large `.mat` files and local SQLite databases are excluded via `.gitignore`.
* **Electrochemical Baseline:** PyBaMM Doyle-Fuller-Newman (DFN) thermal-electrochemical model (`Chen2020` parameter set).

---

<a id="türkçe"></a>
## Türkçe

### Proje Özeti

Ticari elektrikli araç (EV) batarya paketlerinde hücre içi çekirdek sıcaklığı fiziksel sensörlerle doğrudan ölçülemez; ancak termal kaçak (thermal runaway) tam olarak çekirdekten başlar. Saf elektrokimyasal/PDE çözücüleri (ör. PyBaMM DFN) gömülü Batarya Yönetim Sistemleri (BMS) için hesaplama açısından ağırdır; saf kara kutu sinir ağları ise görmedikleri sürüş profillerinde ve yaşlanmış hücrelerde genelleme kaybı yaşar.

Bu proje, otomotiv standardı **21700 NMC811/Grafit silindirik hücreler (`LG Chem INR21700-M50`)** için uçtan uca tasarlanmış ve gerçek laboratuvar verileriyle doğrulanmış bir **Simülasyondan Gerçeğe (Sim-to-Real) Termal Dijital İkiz** sunar. Sistem; ONNX uyumlu kapalı form Sylvester $2\times 2$ matris üsteli çözücülü **2-Düğümlü Fizik Bilgili GRU (`BatteryPIGRU_2Node`)** mimarisini, saf NumPy tabanlı **Koşullu-Doğrusal Kalman Gözlemcisi** ile birleştirerek **28.3 KB** boyutunda durum korumalı bir ONNX motoru ve hafif FastAPI mikroservisi olarak çalıştırır.

*(Tüm 300 DPI mühendislik doğrulama grafikleri — **Fig 1**, **Fig 2**, **Fig 3** — yukarıdaki [Visual Validation](#visual-validation) bölümünde yer almaktadır.)*

### Öne Çıkan Bulgular

* **Kör Gerçek Hücre Doğrulaması (`VP012`):** Yalnızca tek bir gerçek hücre (`VP010`) üzerinde sıfır veri sızıntısıyla kalibre edilip hiç görülmemiş `VP012` hücresinde (3 farklı SOC seviyesi × 107 dk dinamik EV sürüşü + 60 dk pasif soğuma) test edildi:
  * **Açık Döngü (Sensörsüz):** `0.327 K` Çekirdek RMSE | `0.330 K` Yüzey RMSE | `0.070 K` $\Delta T$ RMSE (çekirdek–yüzey faz gecikmesi `+278 s` → `+40 s`).
  * **Gözlemci Destekli (Yüzey NTC Geri Beslemesi):** `0.148 K` Çekirdek RMSE (-%55) | `0.015 K` Yüzey RMSE (Low-SOC sürüşte `0.172 K` RMSE, `0.54 K` azami sapma).
* **Yorumlanabilir Fizik:** Modele doğrudan termal sabit etiketi verilmeden, hücrenin gerçek pasif soğuma zaman sabiti **`451.0 s`** olarak öğrenildi (bağımsız deneysel ölçüm: **`449.4 s`**, %0.35 sapma). Düşük SOC'de artan Ohmik Joule ısınması (`+8.2 → +11.8 kW/m³`) ile NMC811 endotermik entropik soğuması (`-0.6 → -2.2 kW/m³`) kendiliğinden ayrıştırıldı.
* **450 Döngü 1C Yaşlanma Genellemesi:** GRU ağırlıkları dondurulmuş halde, yalnızca `VP010`'dan çıkarılan tek parametreli SOH direnç yasası ($\alpha_{\text{age}}(\text{SOH}) = 1.084 + 1.96\,(1 - \text{SOH}_{\text{rel}})$) ile 50–450 döngü arasındaki 1C (`+15 K`) tam deşarj kör çekirdek RMSE'si **`VP011`'de `0.553 K` (-%54)**, **`VP012`'de `0.722 K` (-%47)** seviyesine indirildi.
* **Canlı Üretim Mimarisi:** **`28.3 KB`** stateful ONNX modeli (12 girdi / 8 çıktı), CPU'da **`0.0958 ms/adım`** (**`10,436 adım/sn`**), PyTorch ile `2.75e-4 K` içinde sayısal parite, iş parçacığı güvenli (thread-safe) çoklu hücre FastAPI servisi, 1C yüksek ısı akısındaki yüzey temas kaymasını yakalayan **`1.5 K` inovasyon kalkanı**, PyTorch/PyBaMM içermeyen `~200 MB` kök yetkisiz Docker imajı ve GitHub Actions otomatik CI/CD hattı (`9/9 pytest` + Docker `/health` testi).

### Özet Performans Tablosu

| Doğrulama Senaryosu | Model / Mod | Yüzey RMSE | Çekirdek RMSE | Not |
| :--- | :--- | :---: | :---: | :--- |
| Sentetik PyBaMM (Görünmeyen 1C) | 5×64 Referans MLP | `10.468 K` | — | Mutlak zaman damgası ezberi (`Max 31.95 K`) |
| Sentetik PyBaMM (Görünmeyen 1C) | Saf Veri GRU → PI-GRU v2 | `3.046 → 0.628 K` | `3.227 → 0.665 K` | `<1.0 K` hedefi aşıldı |
| Gerçek Kör `VP012` (LoadProfile) | 1-Düğüm Sıfır Atışlı (Fourier) | `1.328 K` | `1.152 K` | `+278 s` faz gecikmesi |
| Gerçek Kör `VP012` (LoadProfile) | 2-Düğüm PI-GRU (Açık Döngü) | `0.330 K` | `0.327 K` | `+40 s` faz gecikmesi (`ΔT RMSE 0.070 K`) |
| Gerçek Kör `VP012` (LoadProfile) | 2-Düğüm + Kalman Gözlemcisi | **`0.015 K`** | **`0.148 K`** | Çekirdek hatasında **-%55** düşüş |
| Gerçek Kör `VP011` / `VP012` (50–450 Döngü 1C) | 2-Düğüm + Ampirik SOH Yasası | `0.829 / 1.023 K` | **`0.553 / 0.722 K`** | Sabit `α=1.0`'a göre **-%54 / -%47** düşüş |

### Hızlı Başlangıç

```bash
# 1) Yerel kurulum ve tüm testlerin koşulması (9/9 pytest)
git clone [https://github.com/SherlockHolmes8/bmw_pinn_bms.git](https://github.com/SherlockHolmes8/bmw_pinn_bms.git)
cd bmw_pinn_bms
pip install -r requirements.txt
pytest -v

# 2) Canlı FastAPI BMS servisini başlatma (Swagger arayüzü: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs))
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# 3) Hafif üretim Docker konteyneri (~200 MB, sıfır PyTorch)
docker build -t pinn-bms-digital-twin:latest .
docker run -d --name bms_twin -p 8000:8000 pinn-bms-digital-twin:latest
```

### Mühendislik Kısıtları ve Gelecek Çalışmalar

Model meta verilerinde (`models_saved/pi_gru_2node_v1_meta.json`) şeffaf biçimde belgelenen sınırlar:
1. `phi_core = 0.897` değeri `0.90` üst düzenleme sınırına yakındır ve etkin toplu parametre olarak yorumlanmalıdır.
2. $\alpha_{\text{age}}(\text{SOH})$ çarpanı LG M50 hücrelerine özgü ampirik bir kalibrasyondur; araç filosunda çevrimiçi DCIR/HPPC direnç kestirimi ile desteklenmelidir.
3. Laboratuvar iklim odası ısı transfer sınır koşulları (`g_out`, `T_sink`), araç içi sıvı soğutma plakasına geçişte yeniden kalibre edilmelidir.
4. `5 s` örnekleme adımı ve sensör kılıf ataleti nedeniyle hızlı geçişlerde yaklaşık `+40 s` artık faz gecikmesi kalır.

### Veri Seti Referansı

* Warwick Üniversitesi & Faraday Enstitüsü — *LG Chem INR21700-M50 Core Temperature & Ageing Study* (`DOI: 10.17632/bf6fksxpp2.2`). Büyük `.mat` dosyaları ve yerel SQLite veritabanları `.gitignore` ile depo dışında tutulmuştur.