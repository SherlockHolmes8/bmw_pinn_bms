"""
Otomotiv standardı 21700 NMC811/Grafit Lityum-İyon Hücre Termodinamik Sabitleri.
Referans: COMSOL Multiphysics Battery Module & Sandia National Laboratories.
"""

# Geometrik Parametreler (21700 Silindirik Hücre)
RADIUS_MAX = 0.0105  # Yarıçap (m) -> 10.5 mm
HEIGHT = 0.0700      # Yükseklik (m) -> 70.0 mm
VOLUME = 3.1415926535 * (RADIUS_MAX ** 2) * HEIGHT  # m^3 (~2.42e-5 m^3)

# Termofiziksel Özellikler
DENSITY = 2700.0            # Yoğunluk (kg/m^3)
SPECIFIC_HEAT = 1100.0      # Özgül Isı Kapasitesi C_p (J / (kg * K))
THERMAL_COND_RADIAL = 1.2   # Radyal Isı İletim Katsayısı k_r (W / (m * K))
CONVECTIVE_COEFF = 15.0     # Doğal/Zorlanmış Konveksiyon Isı Transfer Katsayısı h (W / (m^2 * K))
T_AMBIENT = 298.15          # Standart Ortam Sıcaklığı (25 °C -> Kelvin)

# Elektrokimyasal Termodinamik
ENTROPIC_COEFF = -0.0003    # Entropik Isı Katsayısı dE_ocv / dT (V / K)
INTERNAL_RESISTANCE_REF = 0.025  # Nominal İç Direnç R_0 (Ohm @ 25 °C)

# Evrensel Gaz Sabiti
R_GAS = 8.31446261815324    # J / (mol * K)

# Arrhenius Termal Kaçak Kinetiği (3 Aşamalı Ayrışma Modeli)
# 1. Aşama: Anot Katı Elektrolit Arayüzü (SEI) Ayrışması
A_SEI = 1.66e15             # Frekans faktörü (1/s)
E_A_SEI = 1.35e5            # Aktivasyon enerjisi (J/mol)
H_SEI = 2.57e5              # Reaksiyon entalpisi (J/kg)

# 2. Aşama: Anot - Elektrolit Ekzotermik Reaksiyonu
A_ANODE = 2.50e13           # Frekans faktörü (1/s)
E_A_ANODE = 1.40e5          # Aktivasyon enerjisi (J/mol)
H_ANODE = 1.71e6            # Reaksiyon entalpisi (J/kg)

# 3. Aşama: Katot - Elektrolit Parçalanması (Yüksek Sıcaklık Patlaması)
A_CATHODE = 6.70e13         # Frekans faktörü (1/s)
E_A_CATHODE = 1.40e5        # Aktivasyon enerjisi (J/mol)
H_CATHODE = 8.00e5          # Reaksiyon entalpisi (J/kg)