import torch
import numpy as np
from captum.attr import IntegratedGradients
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from src.models.pinn_model import BatteryPINN


def explain_model_decision():
    print("Açıklanabilir Yapay Zeka (XAI) Modülü Başlatılıyor...")

    # 1. Modeli Yükle
    device = torch.device("cpu")
    model = BatteryPINN(hidden_layers=4, neurons_per_layer=64)
    model.load_state_dict(torch.load("models_saved/pinn_bms_v1.pth", map_location=device))
    model.eval()

    # 2. Kritik Bir Durum Simülasyonu
    # t=500.0 sn, r=0.005 m (çekirdeğe yakın), I=15.0 A (Yüksek hızlı şarj)
    critical_telemetry = torch.tensor([[500.0, 0.005, 15.0]], dtype=torch.float32, requires_grad=True)

    # Modelin Tahmini
    predicted_core_temp = model(critical_telemetry).item()
    print(f"\n[Kritik Senaryo Tahmini] İç Çekirdek Sıcaklığı: {predicted_core_temp:.2f} K")

    # 3. Integrated Gradients ile Karar Ayrıştırması
    ig = IntegratedGradients(model)

    # Baseline (Sıfır Referans Noktası): Her şey 0
    baseline = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)

    # Hesaplama
    attributions, delta = ig.attribute(critical_telemetry, baseline, return_convergence_delta=True)

    # 4. Sonuçları Yorumlama
    features = ["Zaman (t)", "Radyal Konum (r)", "Akım (I)"]
    attr_np = attributions.detach().numpy().flatten()

    # Katkıları oransal (%) hale getirelim
    total_attr = np.sum(np.abs(attr_np))
    if total_attr == 0: total_attr = 1e-6  # Bölme hatası engelleme

    print("\n--- XAI Sonuçları: Sıcaklığa Neler Etki Etti? ---")
    for i, feature in enumerate(features):
        impact_percentage = (np.abs(attr_np[i]) / total_attr) * 100
        direction = "Arttırıcı (+)" if attr_np[i] > 0 else "Azaltıcı (-)"
        print(f"{feature}: {direction} Etki - Önem Oranı: %{impact_percentage:.1f}")

    print(f"(Yakınsama Deltası: {delta.item():.4f} - 0'a yakın olması XAI'nin doğruluğunu kanıtlar)")


if __name__ == "__main__":
    explain_model_decision()