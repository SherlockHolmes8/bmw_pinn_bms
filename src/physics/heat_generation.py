import torch
from src.physics.constants import (
    VOLUME,
    ENTROPIC_COEFF,
    INTERNAL_RESISTANCE_REF,
    T_AMBIENT
)


def internal_resistance(T: torch.Tensor) -> torch.Tensor:
    """
    Sıcaklığa bağlı iç direnç değişimi (Arrhenius benzeri empirik yaklaşım).
    """
    # [DÜZELTME] T = 0 veya negatif değerlerin 1/T ile sonsuza gitmesini engelle
    T_safe = torch.clamp(T, min=250.0, max=1500.0)
    return INTERNAL_RESISTANCE_REF * torch.exp(450.0 * ((1.0 / T_safe) - (1.0 / T_AMBIENT)))


def calculate_electrical_heat(
        current: torch.Tensor,
        temperature: torch.Tensor
) -> torch.Tensor:
    """
    Bernardi Isı Üretimi: Joule Isınması + Entropik Tersinir Isı.
    Girdi Boyutları:
        current: (N, 1) -> Hücre akımı (Amper, deşarj: pozitif, şarj: negatif)
        temperature: (N, 1) -> Hücre sıcaklığı (Kelvin)
    Çıktı:
        q_dot_elec: (N, 1) -> Hacimsel ısı üretim yoğunluğu (W / m^3)
    """
    r_int = internal_resistance(temperature)

    # 1. Geri dönüşümsüz Joule Isısı (I^2 * R)
    q_joule = (current ** 2) * r_int

    # 2. Geri dönüşümlü Entropik Isı (I * T * dE/dT)
    q_entropic = current * temperature * ENTROPIC_COEFF

    # Toplam elektriksel ısı gücü (Watt)
    q_total_watts = q_joule + q_entropic

    # Hacimsel yoğunluğa çevrim (W / m^3)
    return q_total_watts / VOLUME