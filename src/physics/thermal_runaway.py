import torch
from src.physics.constants import (
    R_GAS,
    A_SEI, E_A_SEI, H_SEI,
    A_ANODE, E_A_ANODE, H_ANODE,
    A_CATHODE, E_A_CATHODE, H_CATHODE,
    DENSITY
)


def calculate_chemical_heat(
        temperature: torch.Tensor,
        c_sei: torch.Tensor = None,
        c_anode: torch.Tensor = None,
        c_cathode: torch.Tensor = None
) -> torch.Tensor:
    """
    Arrhenius tabanlı 3 kademeli ekzotermik reaksiyon kinetiği.
    Girdi:
        temperature: (N, 1) -> Lokal sıcaklık (Kelvin)
        c_sei, c_anode, c_cathode: Reaktif bileşenlerin konsantrasyon oranları [0, 1]
    Çıktı:
        q_dot_chem: (N, 1) -> Kimyasal reaksiyon kaynaklı ısı yoğunluğu (W / m^3)
    """
    if c_sei is None:
        c_sei = torch.ones_like(temperature)
    if c_anode is None:
        c_anode = torch.ones_like(temperature)
    if c_cathode is None:
        c_cathode = torch.ones_like(temperature)

    # Sıcaklık numerik taşmaları önlemek için alt sınırla kısıtlanır
    t_clamped = torch.clamp(temperature, min=250.0, max=1500.0)

    # 1. SEI Bozunma Reaksiyon Hızı
    k_sei = A_SEI * torch.exp(-E_A_SEI / (R_GAS * t_clamped))
    r_sei = c_sei * k_sei

    # 2. Anot - Elektrolit Reaksiyon Hızı
    k_anode = A_ANODE * torch.exp(-E_A_ANODE / (R_GAS * t_clamped))
    r_anode = c_anode * k_anode

    # 3. Katot Parçalanma Reaksiyon Hızı
    k_cathode = A_CATHODE * torch.exp(-E_A_CATHODE / (R_GAS * t_clamped))
    r_cathode = c_cathode * k_cathode

    # Hacimsel reaksiyon ısısı salınımı (W / m^3)
    q_chem = DENSITY * (
            (H_SEI * r_sei) +
            (H_ANODE * r_anode) +
            (H_CATHODE * r_cathode)
    )

    return q_chem