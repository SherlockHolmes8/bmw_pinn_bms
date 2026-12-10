import torch
import torch.nn as nn
from src.physics.constants import RADIUS_MAX, T_AMBIENT

class BatteryPINN(nn.Module):
    # [DÜZELTME] Underfitting'i engellemek için varsayılan model kapasitesini artırdık
    def __init__(self, hidden_layers=5, neurons_per_layer=64):
        super().__init__()

        layers = [nn.Linear(3, neurons_per_layer), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons_per_layer, neurons_per_layer))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(neurons_per_layer, 1))
        self.network = nn.Sequential(*layers)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, x):
        # Girdi Normalizasyonu (Inputs scaling)
        x_scaled = x.clone()
        x_scaled[:, 0] = x_scaled[:, 0] / 3100.0  # 51 dk (3060 s) -> [0, 1]
        x_scaled[:, 1] = x_scaled[:, 1] / RADIUS_MAX  # [0, 1]
        x_scaled[:, 2] = x_scaled[:, 2] / 20.0  # Akımı [0, 1] aralığına çek

        out = self.network(x_scaled)

        # Çıktı Kaydırma (Output Shifting)
        # Model 0 üretse bile sonuç 298.15 K (oda sıcaklığı) çıkacak. Başlangıç hatası sıfırlanır.
        return (out * 20.0) + T_AMBIENT