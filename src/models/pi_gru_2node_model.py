import math
import torch
import torch.nn as nn

from src.physics.constants import RADIUS_MAX

# LG Chem INR21700-M50 nominal silindir hacmi (R=10.5 mm, H=70 mm)
CELL_HEIGHT_M = 0.070
CELL_VOLUME_M3 = math.pi * (RADIUS_MAX ** 2) * CELL_HEIGHT_M
Q_NOM_AH_DEFAULT = 5.0


def _inv_sigmoid_bounded(val: float, low: float, high: float) -> float:
    p = min(max((val - low) / (high - low), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


class BatteryPIGRU_2Node(nn.Module):
    """
    2 Düğümlü Dinamik Çekirdek-Yüzey Fizik-Bilgili GRU (Faz B.1).
    - Girdi x: (B, L, 4) -> [I_mean (A), I_rms (A), V (V), dt (s)]
      (PyBaMM işareti: Deşarj pozitif +, Rejeneratif şarj negatif -)
    - Fiziksel Isı Ayrışımı:
        Q_ohmic = R_vol(h_t) * I_rms^2      (kesin pozitif, [400, 4500] Ohm/m^3)
        Q_lin   = alpha_lin(h_t) * I_mean   (işaretli elektrokimyasal + entropik)
        Q_relax = q_relax(h_t)              (kesin negatif olmayan gevşeme ısısı)
    - Termal Entegratör:
        Sylvester formülü ile kapalı form kesin 2x2 matris üsteli (ONNX uyumlu).
    """

    # Fiziksel parametre sınırları (LG Chem INR21700-M50 + iklim odası)
    C_TOT_MIN, C_TOT_MAX = 1.40e6, 3.20e6   # J/(m^3·K) (gerçek 21700: ~2.1-2.7e6)
    PHI_MIN, PHI_MAX = 0.40, 0.90           # Çekirdek termal kütle oranı (c_c / c_tot)
    G_IN_MIN, G_IN_MAX = 2000.0, 45000.0    # W/(m^3·K) -> R_in ~ [0.9, 20.6] K/W
    G_OUT_MIN, G_OUT_MAX = 1000.0, 15000.0  # W/(m^3·K) -> R_out ~ [2.7, 41.2] K/W

    def __init__(
        self,
        hidden_size: int = 32,
        num_layers: int = 1,
        q_nom_ah: float = Q_NOM_AH_DEFAULT,
        init_c_tot: float = 2.30e6,
        init_phi: float = 0.75,
        init_g_in: float = 10000.0,
        init_g_out: float = 5000.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.q_nom_ah = float(q_nom_ah)

        # 5 fiziksel girdi kanalı: [I_mean/5, I_rms^2/25, (V-3.6)/0.6, 2*(SOC-0.5), I_rms/5]
        self.gru = nn.GRU(
            input_size=5,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        # Isı üretim başlığı: [r_raw, alpha_raw, relax_raw]
        self.heat_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 3),
        )

        # 4 öğrenilebilir, fiziksel sınırlı 2-düğümlü termal parametre
        self.raw_c_tot = nn.Parameter(
            torch.tensor(_inv_sigmoid_bounded(init_c_tot, self.C_TOT_MIN, self.C_TOT_MAX), dtype=torch.float32)
        )
        self.raw_phi = nn.Parameter(
            torch.tensor(_inv_sigmoid_bounded(init_phi, self.PHI_MIN, self.PHI_MAX), dtype=torch.float32)
        )
        self.raw_g_in = nn.Parameter(
            torch.tensor(_inv_sigmoid_bounded(init_g_in, self.G_IN_MIN, self.G_IN_MAX), dtype=torch.float32)
        )
        self.raw_g_out = nn.Parameter(
            torch.tensor(_inv_sigmoid_bounded(init_g_out, self.G_OUT_MIN, self.G_OUT_MAX), dtype=torch.float32)
        )

    def set_thermal_params(self, c_tot: float, phi: float, g_in: float, g_out: float) -> None:
        with torch.no_grad():
            self.raw_c_tot.fill_(_inv_sigmoid_bounded(c_tot, self.C_TOT_MIN, self.C_TOT_MAX))
            self.raw_phi.fill_(_inv_sigmoid_bounded(phi, self.PHI_MIN, self.PHI_MAX))
            self.raw_g_in.fill_(_inv_sigmoid_bounded(g_in, self.G_IN_MIN, self.G_IN_MAX))
            self.raw_g_out.fill_(_inv_sigmoid_bounded(g_out, self.G_OUT_MIN, self.G_OUT_MAX))

    def get_thermal_params(self):
        c_tot = self.C_TOT_MIN + (self.C_TOT_MAX - self.C_TOT_MIN) * torch.sigmoid(self.raw_c_tot)
        phi = self.PHI_MIN + (self.PHI_MAX - self.PHI_MIN) * torch.sigmoid(self.raw_phi)
        g_in = self.G_IN_MIN + (self.G_IN_MAX - self.G_IN_MIN) * torch.sigmoid(self.raw_g_in)
        g_out = self.G_OUT_MIN + (self.G_OUT_MAX - self.G_OUT_MIN) * torch.sigmoid(self.raw_g_out)
        c_c = phi * c_tot
        c_s = (1.0 - phi) * c_tot
        return c_c, c_s, g_in, g_out, c_tot, phi

    def get_si_summary(self) -> dict:
        with torch.no_grad():
            c_c, c_s, g_in, g_out, c_tot, phi = [x.item() for x in self.get_thermal_params()]
            a = g_in / c_c
            b = g_in / c_s
            d = g_out / c_s
            tr = -(a + b + d)
            det = a * d
            sd = math.sqrt(max(tr * tr - 4.0 * det, 1e-12))
            lam_slow = 0.5 * (tr + sd)
            lam_fast = 0.5 * (tr - sd)
            return {
                "c_tot_vol": c_tot,
                "phi_core": phi,
                "g_in_vol": g_in,
                "g_out_vol": g_out,
                "C_core_J_K": c_c * CELL_VOLUME_M3,
                "C_surf_J_K": c_s * CELL_VOLUME_M3,
                "R_in_K_W": 1.0 / (g_in * CELL_VOLUME_M3),
                "R_out_K_W": 1.0 / (g_out * CELL_VOLUME_M3),
                "tau_fast_s": -1.0 / lam_fast,
                "tau_slow_s": -1.0 / lam_slow,
            }

    @staticmethod
    def compute_2x2_transition(dt, c_c, c_s, g_in, g_out):
        """
        Sylvester formülü ile M(dt) = exp(A * dt) matrisinin 4 elemanını hesaplar.
        ONNX uyumlu, branch-free, her dt > 0 için koşulsuz kararlı.
        """
        a = g_in / c_c
        b = g_in / c_s
        d = g_out / c_s

        tr = -(a + b + d)
        det = a * d
        disc = torch.clamp(tr * tr - 4.0 * det, min=1e-12)
        sqrt_disc = torch.sqrt(disc)

        lam1 = 0.5 * (tr + sqrt_disc)  # Yavaş özdeğer (0'a yakın negatif)
        lam2 = 0.5 * (tr - sqrt_disc)  # Hızlı özdeğer (daha negatif)

        e1 = torch.exp(lam1 * dt)
        e2 = torch.exp(lam2 * dt)

        c1 = (e1 - e2) / sqrt_disc
        c0 = e1 - lam1 * c1

        m00 = c0 - a * c1
        m01 = a * c1
        m10 = b * c1
        m11 = c0 - (b + d) * c1
        return m00, m01, m10, m11

    @staticmethod
    def thermal_step_from_M(theta_c, theta_s, Q_tot, g_in, g_out, m00, m01, m10, m11):
        """
        Exact Zero-Order Hold 2-node güncellemesi:
            theta_{k+1} = theta_ss + M(dt) @ (theta_k - theta_ss)
        """
        theta_s_ss = Q_tot / g_out
        theta_c_ss = theta_s_ss + Q_tot / g_in

        dc = theta_c - theta_c_ss
        ds = theta_s - theta_s_ss

        theta_c_next = theta_c_ss + m00 * dc + m01 * ds
        theta_s_next = theta_s_ss + m10 * dc + m11 * ds
        return theta_c_next, theta_s_next

    def compute_heat_from_hidden(self, h_out, I_mean, I_rms):
        """
        GRU çıktısından 3 fiziksel ısı bileşenini üretir (W/m^3).
        """
        raw = self.heat_head(h_out)
        r_raw = raw[..., 0]
        a_raw = raw[..., 1]
        rel_raw = raw[..., 2]

        # 1. Ohmik Joule ısısı: R_vol in [400, 4500] Ohm/m^3 (~10..110 mOhm)
        r_vol = 400.0 + 4100.0 * torch.sigmoid(r_raw)
        q_ohmic = r_vol * (I_rms ** 2)

        # 2. İşaretli elektrokimyasal + entropik ısı: alpha_lin in [-6000, +6000] V/m^3
        alpha_lin = 6000.0 * torch.tanh(a_raw)
        q_lin = alpha_lin * I_mean

        # 3. Gevşeme ısısı: [0, 2000] W/m^3 (dinlenmede sahte soğutma yasak)
        q_relax = 2000.0 * torch.sigmoid(rel_raw - 2.0)

        q_tot = q_ohmic + q_lin + q_relax
        return q_tot, q_ohmic, q_lin, q_relax

    def predict_heat_sequence(self, x, soc_0):
        """
        Yalnızca GRU + ısı başlığını çalıştırır (hızlı vektörel ön-ısınma / damıtma için).
        x: (B, L, 4) -> [I_mean, I_rms, V, dt]
        """
        B, L, _ = x.shape
        I_mean = x[:, :, 0]
        I_rms = x[:, :, 1]
        V = x[:, :, 2]
        dt = x[:, :, 3]

        # Sıralı clamped Coulomb SOC (forward_step ile birebir aynı sınır davranışı)
        soc_list = []
        soc_curr = soc_0.squeeze(-1)
        inv_q_coulomb = 1.0 / (self.q_nom_ah * 3600.0)
        for t in range(L):
            soc_curr = torch.clamp(soc_curr - I_mean[:, t] * dt[:, t] * inv_q_coulomb, 0.0, 1.0)
            soc_list.append(soc_curr)
        soc_seq = torch.stack(soc_list, dim=1)

        feats = torch.stack(
            [
                I_mean / 5.0,
                (I_rms ** 2) / 25.0,
                (V - 3.6) / 0.6,
                (soc_seq - 0.5) * 2.0,
                I_rms / 5.0,
            ],
            dim=-1,
        )

        h_out, h_n = self.gru(feats)
        q_tot, q_ohmic, q_lin, q_relax = self.compute_heat_from_hidden(h_out, I_mean, I_rms)
        return q_tot, q_ohmic, q_lin, q_relax, soc_seq, h_n

    def forward(
        self,
        x,
        T_core_0,
        T_surf_0,
        soc_0,
        T_amb,
        return_components: bool = False,
    ):
        """
        Açık-döngü tam sekans tahmini.
        Çıktı T_pred: (B, L, 2) -> [:, :, 0] = T_surf (K), [:, :, 1] = T_core (K)
        """
        B, L, _ = x.shape
        dt = x[:, :, 3]

        q_tot, q_ohmic, q_lin, q_relax, _, h_n = self.predict_heat_sequence(x, soc_0)
        c_c, c_s, g_in, g_out, _, _ = self.get_thermal_params()

        if not torch.is_tensor(T_amb):
            t_amb_vec = torch.full((B,), float(T_amb), dtype=x.dtype, device=x.device)
        else:
            t_amb_vec = T_amb.view(B).to(dtype=x.dtype, device=x.device)

        theta_c = T_core_0.view(B) - t_amb_vec
        theta_s = T_surf_0.view(B) - t_amb_vec

        # Sabit dt için 2x2 geçiş matrisini döngü dışında tek sefer hesapla
        dt_const = bool(torch.max(torch.abs(dt - dt[0, 0])).item() < 1e-6)
        if dt_const:
            m00_c, m01_c, m10_c, m11_c = self.compute_2x2_transition(dt[0, 0], c_c, c_s, g_in, g_out)

        t_surf_list = []
        t_core_list = []
        for t in range(L):
            if dt_const:
                m00, m01, m10, m11 = m00_c, m01_c, m10_c, m11_c
            else:
                m00, m01, m10, m11 = self.compute_2x2_transition(dt[:, t], c_c, c_s, g_in, g_out)

            theta_c, theta_s = self.thermal_step_from_M(
                theta_c, theta_s, q_tot[:, t], g_in, g_out, m00, m01, m10, m11
            )
            t_surf_list.append(theta_s + t_amb_vec)
            t_core_list.append(theta_c + t_amb_vec)

        T_surf_seq = torch.stack(t_surf_list, dim=1)
        T_core_seq = torch.stack(t_core_list, dim=1)
        T_pred = torch.stack([T_surf_seq, T_core_seq], dim=-1)  # [Surf, Core]
        Q_out = q_tot.unsqueeze(-1)

        if return_components:
            Q_comp = torch.stack([q_ohmic, q_lin, q_relax], dim=-1)
            return T_pred, Q_out, h_n, Q_comp
        return T_pred, Q_out, h_n

    def forward_step(
        self,
        I_mean,
        I_rms,
        V,
        dt,
        T_core_prev,
        T_surf_prev,
        soc_prev,
        h_prev,
        T_amb,
    ):
        """
        ONNX / FastAPI canlı BMS yayını için tek adımlık durumlu (stateful) çıkarım.
        Tüm skaler/vektör girdiler shape (B, 1) (h_prev: (num_layers, B, hidden_size)).
        """
        inv_q_coulomb = 1.0 / (self.q_nom_ah * 3600.0)
        soc_next = torch.clamp(soc_prev - I_mean * dt * inv_q_coulomb, 0.0, 1.0)

        feats = torch.stack(
            [
                I_mean / 5.0,
                (I_rms ** 2) / 25.0,
                (V - 3.6) / 0.6,
                (soc_next - 0.5) * 2.0,
                I_rms / 5.0,
            ],
            dim=-1,
        )  # (B, 1, 5)

        h_out, h_next = self.gru(feats, h_prev)
        q_tot, _, _, _ = self.compute_heat_from_hidden(h_out, I_mean, I_rms)

        c_c, c_s, g_in, g_out, _, _ = self.get_thermal_params()
        m00, m01, m10, m11 = self.compute_2x2_transition(dt, c_c, c_s, g_in, g_out)

        theta_c_prev = T_core_prev - T_amb
        theta_s_prev = T_surf_prev - T_amb
        theta_c_next, theta_s_next = self.thermal_step_from_M(
            theta_c_prev, theta_s_prev, q_tot, g_in, g_out, m00, m01, m10, m11
        )

        T_surf_next = theta_s_next + T_amb
        T_core_next = theta_c_next + T_amb
        return T_surf_next, T_core_next, q_tot, soc_next, h_next