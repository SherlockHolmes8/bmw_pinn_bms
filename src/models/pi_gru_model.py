import torch
import torch.nn as nn
import torch.nn.functional as F
from src.physics.constants import T_AMBIENT, RADIUS_MAX, THERMAL_COND_RADIAL


class BatteryPIGRU(nn.Module):
    """
    Hard-Constraint Durum-Uzayı Physics-Informed GRU (Deney 04).
    GRU sıcaklığı değil, 3 fiziksel bileşene ayrılmış ısı üretimini (Q_hat) tahmin eder.
    SOC_0 + Coulomb entegrasyonu ile mutlak SOC izler; sıcaklığı türevlenebilir
    Exact Exponential Euler entegratörü + Fourier yasasıyla hesaplar.
    """
    def __init__(
        self,
        hidden_size: int = 32,
        num_layers: int = 1,
        rho_cp_init: float = 1768177.7,
        hA_V_init: float = 2192.6,
        q_nom_ah: float = 5.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rho_cp_init = rho_cp_init
        self.hA_V_init = hA_V_init
        self.q_nom_ah = q_nom_ah
        self.fourier_coeff = (RADIUS_MAX ** 2) / (4.0 * THERMAL_COND_RADIAL)

        # Girdiler: [I_norm, I_sq_norm, V_norm, dt_norm, soc_norm]
        self.gru = nn.GRU(
            input_size=5,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # 3 fiziksel ısı bileşeni başlığı: [raw_ohmic, raw_entropic, raw_relax]
        self.heat_head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.Tanh(),
            nn.Linear(32, 3),
        )

        # Taban hata 0.0074 K doğrulandığı için ±%10 sınırlandırılmış kalibrasyon bandı
        self.raw_rho_cp_delta = nn.Parameter(torch.tensor(0.0))
        self.raw_hA_V_delta = nn.Parameter(torch.tensor(0.0))

    def get_thermal_params(self):
        rho_cp = self.rho_cp_init * (1.0 + 0.10 * torch.tanh(self.raw_rho_cp_delta))
        hA_V = self.hA_V_init * (1.0 + 0.10 * torch.tanh(self.raw_hA_V_delta))
        tau_th = rho_cp / hA_V
        return rho_cp, hA_V, tau_th

    def _build_features(self, I: torch.Tensor, V: torch.Tensor, dt: torch.Tensor, soc: torch.Tensor):
        I_norm = I / 15.0               # 3C = 15A
        I_sq_norm = (I ** 2) / 225.0    # Ohmik ölçek
        V_norm = (V - 3.6) / 0.6        # Voltaj ölçeği
        dt_norm = dt / 5.0              # period = 5s
        soc_norm = (soc - 0.5) * 2.0    # [0, 1] -> [-1, 1] mutlak SOC izleyici
        return torch.cat([I_norm, I_sq_norm, V_norm, dt_norm, soc_norm], dim=-1)

    def _compute_heat(self, gru_out: torch.Tensor, I: torch.Tensor):
        raw = self.heat_head(gru_out)
        I_norm = I / 15.0

        # 1. Ohmik / Geri Döndürülemez Isı (>= 0, I=0 iken cebirsel olarak 0)
        q_ohmic = (I_norm ** 2) * F.softplus(raw[..., 0:1] + 1.0) * 2.5e5

        # 2. Entropik / Tersinir Isı (işaretli, I=0 iken cebirsel olarak 0; gerçek hücre fazı için korunur)
        q_entropic = I_norm * raw[..., 1:2] * 5.0e4

        # 3. Gevşeme / Polarizasyon Isısı (±5,000 W/m^3 daraltılmış sınır)
        q_relax = torch.tanh(raw[..., 2:3]) * 5.0e3

        q_total = q_ohmic + q_entropic + q_relax
        q_components = torch.cat([q_ohmic, q_entropic, q_relax], dim=-1)
        return q_total, q_components

    def forward(
        self,
        x: torch.Tensor,
        T_avg_0: torch.Tensor = None,
        soc_0: torch.Tensor = None,
        T_amb: float = T_AMBIENT,
        h0: torch.Tensor = None,
        return_components: bool = False,
    ):
        """
        Tam sekans açık-döngü (open-loop) geçişi (Eğitim ve toplu test için).
        x       : (B, L, 3) -> [current_a, voltage_v, dt]
        T_avg_0 : (B, 1)    -> Başlangıç ortalama sıcaklığı (sadece t=0)
        soc_0   : (B, 1)    -> Başlangıç SOC değeri [0.0, 1.0] (sadece t=0)
        """
        B, L, _ = x.shape
        device, dtype = x.device, x.dtype

        I = x[:, :, 0:1]
        V = x[:, :, 1:2]
        dt = x[:, :, 2:3]

        if soc_0 is None:
            soc_0_t = torch.ones((B, 1, 1), device=device, dtype=dtype)
        else:
            soc_0_t = soc_0.unsqueeze(1)

        # Mutlak SOC takibi: SOC_t = SOC_0 - integral(I dt) / Q_nom
        q_ah = torch.cumsum((I * dt) / 3600.0, dim=1)
        soc = soc_0_t - (q_ah / self.q_nom_ah)
        x_in = self._build_features(I, V, dt, soc)

        gru_out, h_n = self.gru(x_in, h0)
        Q_hat, q_components = self._compute_heat(gru_out, I)

        _, hA_V, tau_th = self.get_thermal_params()
        alpha = torch.exp(-dt / tau_th)

        if T_avg_0 is None:
            T_curr = torch.full((B, 1), float(T_AMBIENT), device=device, dtype=dtype)
        else:
            T_curr = T_avg_0

        if not torch.is_tensor(T_amb):
            T_amb_t = torch.full((B, 1), float(T_amb), device=device, dtype=dtype)
        else:
            T_amb_t = T_amb

        # Türevlenebilir Exact Exponential Euler Termal Entegratörü (Teacher Forcing YOK)
        T_avg_steps = []
        for t in range(L):
            a_t = alpha[:, t, :]
            q_t = Q_hat[:, t, :]
            T_curr = T_amb_t + a_t * (T_curr - T_amb_t) + (1.0 - a_t) * (q_t / hA_V)
            T_avg_steps.append(T_curr)

        T_avg = torch.stack(T_avg_steps, dim=1)

        # Radyal Fourier Ayrımı
        delta_T = Q_hat * self.fourier_coeff
        T_core = T_avg + 0.5 * delta_T
        T_surf = T_avg - 0.5 * delta_T

        T_pred = torch.cat([T_surf, T_core], dim=-1)
        if return_components:
            return T_pred, Q_hat, h_n, q_components
        return T_pred, Q_hat, h_n

    def forward_step(
        self,
        I_t: torch.Tensor,
        V_t: torch.Tensor,
        dt_t: torch.Tensor,
        h_prev: torch.Tensor,
        T_avg_prev: torch.Tensor,
        soc_prev: torch.Tensor,
        T_amb: torch.Tensor,
    ):
        """
        Tek adımlık stateful çıkarım (Canlı FastAPI oturumu & ONNX export arayüzü).
        Tüm skaler girdiler (B, 1), h_prev ise (num_layers, B, hidden_size) şeklindedir.
        """
        soc_next = soc_prev - (I_t * dt_t) / (3600.0 * self.q_nom_ah)
        x_step = self._build_features(
            I_t.unsqueeze(1), V_t.unsqueeze(1), dt_t.unsqueeze(1), soc_next.unsqueeze(1)
        )

        gru_out, h_next = self.gru(x_step, h_prev)
        Q_hat, _ = self._compute_heat(gru_out, I_t.unsqueeze(1))
        Q_hat = Q_hat.squeeze(1)

        _, hA_V, tau_th = self.get_thermal_params()
        alpha = torch.exp(-dt_t / tau_th)
        T_avg_next = T_amb + alpha * (T_avg_prev - T_amb) + (1.0 - alpha) * (Q_hat / hA_V)

        delta_T = Q_hat * self.fourier_coeff
        T_core = T_avg_next + 0.5 * delta_T
        T_surf = T_avg_next - 0.5 * delta_T

        return T_surf, T_core, T_avg_next, Q_hat, h_next, soc_next