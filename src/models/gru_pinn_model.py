import torch
import torch.nn as nn
from src.physics.constants import T_AMBIENT


class BatteryGRUPINN(nn.Module):
    """
    Tek Yönlü (Causal) Durum-Uzayı GRU Termal Dijital İkizi.
    Girdi : (batch, seq_len, 3) -> [current_a, voltage_v, dt]
    Çıktı : (batch, seq_len, 2) -> [T_surface_k, T_core_k]
    """
    def __init__(self, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # İçeride [I, I^2, V, dt] olmak üzere 4 fiziksel özellik oluşturulur
        self.gru = nn.GRU(
            input_size=4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.Tanh(),
            nn.Linear(32, 2)
        )

    def forward(self, x: torch.Tensor, h0: torch.Tensor = None):
        # Gömülü fiziksel ölçekleme (ONNX / canlı BMS uyumlu)
        I_norm = x[:, :, 0:1] / 15.0               # ~[-0.7, 1.0] (3C = 15A)
        I_sq_norm = (x[:, :, 0:1] ** 2) / 225.0    # Ohmik ısınma ipucu (I^2)
        V_norm = (x[:, :, 1:2] - 3.6) / 0.6        # ~[-1.7, 1.0]
        dt_norm = x[:, :, 2:3] / 5.0               # period=5s -> ~1.0

        x_in = torch.cat([I_norm, I_sq_norm, V_norm, dt_norm], dim=-1)

        gru_out, h_n = self.gru(x_in, h0)
        out = self.head(gru_out)

        # Çıkışı ortam sıcaklığına sabitle (Kelvin)
        T_pred = (out * 25.0) + T_AMBIENT
        return T_pred, h_n