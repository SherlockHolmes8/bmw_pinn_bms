import math
import numpy as np


class ThermalObserver2Node:
    """
    2-Düğümlü Dinamik Termal Model için Koşullu-Doğrusal Kalman Gözlemcisi.
    Durum vektörü: x = [T_core, T_surf]^T (K)
    Ölçüm modeli : y = C @ x + v,  C = [0, 1]  (yalnızca yüzey NTC sensörü)

    - T_surf_meas is None -> Open-Loop (düzeltme yok, yalnızca kovaryans tahmini).
    - T_surf_meas verilirse -> Observer-Assisted (Joseph formu ile garantili PSD güncelleme).
    """

    def __init__(
        self,
        c_c: float,
        c_s: float,
        g_in: float,
        sigma_proc_per_sqrt_s: float = 0.04,
        proc_corr: float = 0.85,
        sigma_ntc_k: float = 0.15,
        init_std_k: float = 0.50,
    ):
        self.c_c = float(c_c)
        self.c_s = float(c_s)
        self.g_in = float(g_in)
        self.sigma_proc_per_sqrt_s = float(sigma_proc_per_sqrt_s)
        self.proc_corr = float(proc_corr)
        self.r_meas = float(sigma_ntc_k ** 2)
        self.init_var = float(init_std_k ** 2)
        self.P = np.eye(2, dtype=np.float64) * self.init_var

    def reset(self, init_std_k: float | None = None) -> None:
        var = self.init_var if init_std_k is None else float(init_std_k ** 2)
        self.P = np.eye(2, dtype=np.float64) * var

    def _transition_matrix(self, dt: float, g_out: float) -> np.ndarray:
        """Sylvester formülü ile kesin 2x2 durum geçiş matrisi M(dt) = exp(A * dt)."""
        a = self.g_in / self.c_c
        b = self.g_in / self.c_s
        d = g_out / self.c_s

        tr = -(a + b + d)
        det = a * d
        sqrt_disc = math.sqrt(max(tr * tr - 4.0 * det, 1e-12))

        lam1 = 0.5 * (tr + sqrt_disc)
        lam2 = 0.5 * (tr - sqrt_disc)

        e1 = math.exp(lam1 * dt)
        e2 = math.exp(lam2 * dt)

        c1 = (e1 - e2) / sqrt_disc
        c0 = e1 - lam1 * c1

        return np.array(
            [
                [c0 - a * c1, a * c1],
                [b * c1, c0 - (b + d) * c1],
            ],
            dtype=np.float64,
        )

    def step(
        self,
        t_core_pred: float,
        t_surf_pred: float,
        dt: float,
        g_out: float,
        t_surf_meas: float | None = None,
    ) -> dict:
        """
        ONNX tek adımlık fizik tahminini alır; yüzey NTC ölçümü varsa Kalman düzeltmesi uygular.
        """
        M = self._transition_matrix(float(dt), float(g_out))
        q_var = (self.sigma_proc_per_sqrt_s ** 2) * max(float(dt), 1e-3)
        Q = np.array(
            [
                [q_var, self.proc_corr * q_var],
                [self.proc_corr * q_var, q_var],
            ],
            dtype=np.float64,
        )

        P_pred = M @ self.P @ M.T + Q

        if t_surf_meas is None:
            self.P = P_pred
            return {
                "mode": "open_loop",
                "t_core_est": float(t_core_pred),
                "t_surf_est": float(t_surf_pred),
                "innovation_k": 0.0,
                "k_core": 0.0,
                "k_surf": 0.0,
                "std_core_k": float(math.sqrt(max(self.P[0, 0], 0.0))),
            }

        # C = [0, 1] -> S = P_pred[1, 1] + R, K = P_pred[:, 1] / S
        innov = float(t_surf_meas) - float(t_surf_pred)
        S = float(P_pred[1, 1] + self.r_meas)
        k_core = float(P_pred[0, 1] / S)
        k_surf = float(P_pred[1, 1] / S)

        t_core_est = float(t_core_pred + k_core * innov)
        t_surf_est = float(t_surf_pred + k_surf * innov)

        # Joseph formu: P = (I - K C) P_pred (I - K C)^T + K R K^T
        K = np.array([[k_core], [k_surf]], dtype=np.float64)
        C = np.array([[0.0, 1.0]], dtype=np.float64)
        I_KC = np.eye(2, dtype=np.float64) - K @ C
        self.P = I_KC @ P_pred @ I_KC.T + (K @ K.T) * self.r_meas

        return {
            "mode": "observer_assisted",
            "t_core_est": t_core_est,
            "t_surf_est": t_surf_est,
            "innovation_k": innov,
            "k_core": k_core,
            "k_surf": k_surf,
            "std_core_k": float(math.sqrt(max(self.P[0, 0], 0.0))),
        }