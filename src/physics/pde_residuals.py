import torch
from src.physics.constants import (
    DENSITY,
    SPECIFIC_HEAT,
    THERMAL_COND_RADIAL,
    CONVECTIVE_COEFF,
    T_AMBIENT,
    RADIUS_MAX
)
from src.physics.heat_generation import calculate_electrical_heat
from src.physics.thermal_runaway import calculate_chemical_heat

def compute_pinn_loss_components(
    model: torch.nn.Module,
    t: torch.Tensor,
    r: torch.Tensor,
    current: torch.Tensor,
    t_surface_measured: torch.Tensor = None
) -> dict:
    """
    PyTorch Autograd kullanarak termodinamik ve sınır koşulu kalıntılarını hesaplar.
    Girdiler:
        t: (N, 1) -> Zaman tensörü (requires_grad=True olmalı)
        r: (N, 1) -> Radyal konum [0, RADIUS_MAX] (requires_grad=True olmalı)
        current: (N, 1) -> Telemetriden gelen akım
        t_surface_measured: (N_surf, 1) -> Gerçek yüzey sensör ölçümü
    """
    # 1. Modelden sıcaklık kestirimi T(t, r)
    inputs = torch.cat([t, r, current], dim=1)
    T_pred = model(inputs)

    # 2. Birinci Derece Zamansal Türev: dT/dt
    dT_dt = torch.autograd.grad(
        outputs=T_pred, inputs=t, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True, allow_unused=True
    )[0]
    if dT_dt is None: dT_dt = torch.zeros_like(T_pred)

    # 3. Birinci Derece Radyal Türev: dT/dr
    dT_dr = torch.autograd.grad(
        outputs=T_pred, inputs=r, grad_outputs=torch.ones_like(T_pred),
        create_graph=True, retain_graph=True, allow_unused=True
    )[0]
    if dT_dr is None: dT_dr = torch.zeros_like(T_pred)

    # 4. İkinci Derece Radyal Türev: d^2T/dr^2
    d2T_dr2 = torch.autograd.grad(
        outputs=dT_dr, inputs=r, grad_outputs=torch.ones_like(dT_dr),
        create_graph=True, retain_graph=True, allow_unused=True
    )[0]
    if d2T_dr2 is None: d2T_dr2 = torch.zeros_like(dT_dr)

    # r = 0 singularitesini (1/r patlamasını) engellemek için epsilon düzenlemesi
    r_safe = torch.clamp(r, min=1e-5)

    # 5. Kaynak Terimleri (Elektriksel Joule + Arrhenius Kimyasal)
    q_elec = calculate_electrical_heat(current, T_pred)
    q_chem = calculate_chemical_heat(T_pred)
    q_total = q_elec + q_chem

    # 6. Radyal Difüzyon Terimi: k_r * [ (1/r) * dT/dr + d^2T/dr^2 ]
    thermal_diffusion = THERMAL_COND_RADIAL * ((1.0 / r_safe) * dT_dr + d2T_dr2)

    # 7. Enerji Depolama Terimi: rho * C_p * dT/dt
    energy_accumulation = DENSITY * SPECIFIC_HEAT * dT_dt

    # 8. PDE Artığı (Kalan): Hedef = 0
    pde_residual = energy_accumulation - thermal_diffusion - q_total
    loss_pde = torch.mean(pde_residual ** 2)

    # 9. Sınır Koşulu 1: Çekirdekte Simetri (r = 0 -> dT/dr = 0)
    # Sadece r'nin 0'a yakın olduğu noktalardaki gradyanı filtrele
    core_mask = (r < 1e-4)
    if core_mask.sum() > 0:
        loss_bc_core = torch.mean(dT_dr[core_mask] ** 2)
    else:
        loss_bc_core = torch.tensor(0.0, device=t.device)

    # 10. Sınır Koşulu 2: Yüzeyde Konvektif Isı Kaybı (r = R -> -k_r * dT/dr = h * (T_surf - T_amb))
    surf_mask = (r >= (RADIUS_MAX - 1e-4))
    if surf_mask.sum() > 0:
        flux_conduction = -THERMAL_COND_RADIAL * dT_dr[surf_mask]
        flux_convection = CONVECTIVE_COEFF * (T_pred[surf_mask] - T_AMBIENT)
        loss_bc_surface = torch.mean((flux_conduction - flux_convection) ** 2)
    else:
        loss_bc_surface = torch.tensor(0.0, device=t.device)

    losses = {
        "loss_pde": loss_pde,
        "loss_bc_core": loss_bc_core,
        "loss_bc_surface": loss_bc_surface
    }

    # 11. Eğer yüzey sıcaklık telemetrisi (data) sağlandıysa:
    # Sadece gerçek ölçümü olan (sıfırdan büyük) yüzey noktalarını dahil et;
    # r_colloc için verilen 0.0 dolgularının surf_mask'a sızmasını engelle.
    if t_surface_measured is not None:
        data_mask = surf_mask & (t_surface_measured > 0.0)
        if data_mask.sum() > 0:
            loss_data = torch.mean((T_pred[data_mask] - t_surface_measured[data_mask]) ** 2)
            losses["loss_data"] = loss_data

    return losses