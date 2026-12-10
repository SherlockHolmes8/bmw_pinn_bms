import sqlite3
import pandas as pd
import torch
import numpy as np
import os
import sys

# Dizin hatası almamak için projeyi path'e ekliyoruz
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.pinn_model import BatteryPINN
from src.physics.constants import RADIUS_MAX

# Dizin ayarları
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
TEST_DB_PATH = os.path.join(ROOT_DIR, "data", "battery_test_data.db")
MODEL_PATH = os.path.join(ROOT_DIR, "models_saved", "pinn_bms_v1.pth")

def evaluate_model():
    print("Model değerlendirmesi (Evaluation) başlıyor...")
    device = torch.device("cpu")

    # 1. Yeni ve Görünmeyen Test Verisini Oku
    conn = sqlite3.connect(TEST_DB_PATH)
    df_test = pd.read_sql("SELECT * FROM telemetry", conn)
    conn.close()

    # PyTorch Tensörlerine Çevir
    t_test = torch.tensor(df_test['timestamp'].values, dtype=torch.float32).view(-1, 1)
    I_test = torch.tensor(df_test['current_a'].values, dtype=torch.float32).view(-1, 1)
    
    # Modelden bağımsız olan 'gerçek' (ground-truth) çekirdek sıcaklığı
    T_core_true = df_test['temp_core_k'].values

    # 2. Eğitilmiş Modeli (8x128 mimarisiyle) Yükle
    model = BatteryPINN(hidden_layers=5, neurons_per_layer=64).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()  # Çıkarım moduna al

    # 3. Görünmeyen Veri Üzerinde Tahmin Yap (Inference)
    # Collocation (merkez) noktası RADIUS_CORE (0.005 m)
    r_test = torch.full((len(df_test), 1), 0.005, device=device)
    
    # Girdileri (t, r, I) birleştir
    inputs = torch.cat([t_test, r_test, I_test], dim=1)
    
    # Eğitilmiş sinir ağından tahmin al ve Numpy dizisine çevir
    with torch.no_grad():
        T_core_pred = model(inputs).numpy().flatten()

    # 4. Endüstriyel Hata Metriklerini Hesapla (MAE ve RMSE)
    # MAE (Mean Absolute Error): Ortalama kaç derece saptığımızı gösterir (Yorumlaması en kolay olan).
    mae = np.mean(np.abs(T_core_true - T_core_pred))
    
    # RMSE (Root Mean Squared Error): Büyük hataları daha sert cezalandırır.
    rmse = np.sqrt(np.mean((T_core_true - T_core_pred)**2))
    
    # Modelin ürettiği maksimum sapma
    max_error = np.max(np.abs(T_core_true - T_core_pred))

    print("\n--- TEST SONUÇLARI (GÖRÜNMEYEN 1C SAKİN SÜRÜŞ VERİSİ) ---")
    print(f"Toplam Test Edilen Örnek: {len(df_test)}")
    print(f"MAE (Ortalama Mutlak Hata) : {mae:.4f} Kelvin")
    print(f"RMSE (Kök Ortalama Kare Hata) : {rmse:.4f} Kelvin")
    print(f"Max Sapma (Maximum Error) : {max_error:.4f} Kelvin")
    print("---------------------------------------------------------")

if __name__ == "__main__":
    evaluate_model()