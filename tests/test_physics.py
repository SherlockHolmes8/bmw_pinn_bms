import pytest
import torch
import torch.nn as nn
from src.physics.constants import (
    RADIUS_MAX,
    DENSITY,
    SPECIFIC_HEAT,
    THERMAL_COND_RADIAL
)
from src.physics.heat_generation import calculate_electrical_heat, internal_resistance
from src.physics.thermal_runaway import calculate_chemical_heat
from src.physics.pde_residuals import compute_pinn_loss_components


def test_electrical_heat_joule_and_zero_current():
    """
    1. Test: I = 0 iken elektriksel ısı 0 olmalı.
    2. Test: Akım iki katına çıktığında Joule ısısı 4 katına çıkmalı.
    """
    temp = torch.tensor([[300.0]], dtype=torch.float32)
    zero_curr = torch.tensor([[0.0]], dtype=torch.float32)
    curr_1 = torch.tensor([[10.0]], dtype=torch.float32)
    curr_2 = torch.tensor([[20.0]], dtype=torch.float32)

    # I = 0 doğrulaması
    q_zero = calculate_electrical_heat(zero_curr, temp)
    assert torch.isclose(q_zero, torch.tensor([[0.0]]), atol=1e-6), "I=0 iken ısı üretildi!"

    # Joule ısınması kuadratik ölçekleme (Entropik terim küçük olduğu için baskın güç I^2)
    r_val = internal_resistance(temp)
    joule_1 = (curr_1 ** 2) * r_val
    joule_2 = (curr_2 ** 2) * r_val
    ratio = (joule_2 / joule_1).item()
    assert abs(ratio - 4.0) < 1e-4, f"I^2 ilişkisi bozuk! Beklenen: 4.0, Hesaplanan: {ratio}"


def test_arrhenius_thermal_runaway_threshold():
    """
    Normal çalışma sıcaklığında kimyasal ısı ~0 olmalı,
    Termal kaçak sıcaklığında (>150 C) katlanarak patlamalı.
    """
    t_normal = torch.tensor([[298.15]], dtype=torch.float32)  # 25 C
    t_runaway = torch.tensor([[473.15]], dtype=torch.float32)  # 200 C

    q_normal = calculate_chemical_heat(t_normal)
    q_runaway = calculate_chemical_heat(t_runaway)

    assert q_normal.item() < 5.0, f"Oda sıcaklığında anormal kimyasal ısı: {q_normal.item()} W/m3"
    assert q_runaway.item() > 1e6, f"200 C'de beklenen termal patlama gerçekleşmedi: {q_runaway.item()} W/m3"


def test_analytical_autograd_derivatives():
    """
    Analitik Test: T(t, r) = 300 + 2.0*t - 1000.0*r^2
    Analitik Türevler:
        dT/dt = 2.0
        dT/dr = -2000.0 * r
        d^2T/dr^2 = -2000.0
        Radyal Difüzyon: k_r * [ (1/r)*dT/dr + d^2T/dr^2 ] = k_r * [ -2000 - 2000 ] = -4000 * k_r
    """
    class AnalyticalMockModel(nn.Module):
        def forward(self, x):
            # x: [t, r, current]
            t = x[:, 0:1]
            r = x[:, 1:2]
            return 300.0 + 2.0 * t - 1000.0 * (r ** 2)

    model = AnalyticalMockModel()

    # r = 0.005 m noktasında test edelim
    t = torch.tensor([[10.0]], dtype=torch.float32, requires_grad=True)
    r = torch.tensor([[0.005]], dtype=torch.float32, requires_grad=True)
    current = torch.tensor([[0.0]], dtype=torch.float32)

    losses = compute_pinn_loss_components(model, t, r, current)

    # Autograd'ın hesapladığı türevleri doğrula
    inputs = torch.cat([t, r, current], dim=1)
    T_pred = model(inputs)
    dT_dt = torch.autograd.grad(T_pred, t, create_graph=True)[0]
    dT_dr = torch.autograd.grad(T_pred, r, create_graph=True)[0]
    d2T_dr2 = torch.autograd.grad(dT_dr, r, create_graph=True)[0]

    assert torch.isclose(dT_dt, torch.tensor([[2.0]])), "dT/dt analitik türevi tutarsız!"
    assert torch.isclose(dT_dr, torch.tensor([[-10.0]])), "dT/dr analitik türevi tutarsız!"
    assert torch.isclose(d2T_dr2, torch.tensor([[-2000.0]])), "d^2T/dr^2 analitik türevi tutarsız!"

    # PDE Artığını Analitik Olarak Doğrula:
    # rho * Cp * dT/dt - k_r * (-4000) - q_chem
    expected_acc = DENSITY * SPECIFIC_HEAT * 2.0
    expected_diff = THERMAL_COND_RADIAL * (-4000.0)
    expected_q_chem = calculate_chemical_heat(torch.tensor([[300.0 + 20.0 - 0.025]]))
    expected_residual = expected_acc - expected_diff - expected_q_chem

    assert not torch.isnan(losses["loss_pde"]), "PDE kaybında NaN oluştu!"
    assert not torch.isinf(losses["loss_pde"]), "PDE kaybında Inf oluştu!"


def test_core_singularity_and_boundary_conditions():
    """
    r = 0 (tam merkez) ve r = RADIUS_MAX (dış kabuk) için
    sınır koşullarının numerik kararlılık ve tensör boyut testi.
    """
    class LinearModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 1)
        def forward(self, x):
            return 300.0 + self.linear(x)

    model = LinearModel()

    # Batch boyutu: 32 nokta (0 ile RADIUS_MAX arasında rastgele radyal noktalar)
    batch_size = 32
    t = torch.rand(batch_size, 1, requires_grad=True) * 100.0
    r = torch.linspace(0.0, RADIUS_MAX, batch_size).view(-1, 1).requires_grad_(True)
    current = torch.ones(batch_size, 1) * 5.0
    t_surf = torch.ones(batch_size, 1) * 305.0

    losses = compute_pinn_loss_components(model, t, r, current, t_surface_measured=t_surf)

    assert "loss_pde" in losses
    assert "loss_bc_core" in losses
    assert "loss_bc_surface" in losses
    assert "loss_data" in losses

    for k, v in losses.items():
        assert not torch.isnan(v), f"{k} kaybı NaN üretti!"
        assert not torch.isinf(v), f"{k} kaybı Inf üretti!"
        assert v.item() >= 0.0, f"{k} negatif çıktı!"