"""
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.pinn_model import BatteryPINN
from src.training.dataset import BatteryTelemetryDataset
from src.physics.pde_residuals import compute_pinn_loss_components
from src.physics.constants import RADIUS_MAX


def train_pinn():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim başlıyor... Kullanılan Cihaz: {device}")

    model = BatteryPINN(hidden_layers=5, neurons_per_layer=64).to(device)
    dataset = BatteryTelemetryDataset()
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=500)
    epochs = 15000

    # [DÜZELTME 1] Dinamik Ağırlıklandırma Başlangıç Parametreleri
    W_DATA = 1.0
    W_PDE = 1e-10
    W_BC = 1e-3
    alpha_ema = 0.99  # Exponential Moving Average (EMA) katsayısı - Dalgalanmayı önler

    best_loss = float('inf')
    patience_counter = 0
    early_stopping_patience = 2000

    for epoch in range(epochs):
        for t, I, t_surf, t_core in dataloader:
            t, I, t_surf = t.to(device), I.to(device), t_surf.to(device)
            t.requires_grad_(True)

            optimizer.zero_grad()
            batch_size = t.shape[0]

            r_colloc = (torch.rand(batch_size, 1, device=device) * RADIUS_MAX).requires_grad_(True)
            r_surf = torch.full((batch_size, 1), RADIUS_MAX, device=device).requires_grad_(True)

            r_combined = torch.cat([r_colloc, r_surf], dim=0)
            t_combined = torch.cat([t, t], dim=0)
            I_combined = torch.cat([I, I], dim=0)
            t_surf_combined = torch.cat([torch.zeros_like(t_surf), t_surf], dim=0)

            losses = compute_pinn_loss_components(
                model=model, t=t_combined, r=r_combined, current=I_combined, t_surface_measured=t_surf_combined
            )

            loss_data = losses.get("loss_data", torch.tensor(0.0, device=device))
            loss_pde = losses.get("loss_pde", torch.tensor(0.0, device=device))
            loss_bc_core = losses.get("loss_bc_core", torch.tensor(0.0, device=device))
            loss_bc_surface = losses.get("loss_bc_surface", torch.tensor(0.0, device=device))

            # [DÜZELTME 2] DİNAMİK KAYIP DENGELEME MOTORU (Adaptive Balancing)
            with torch.no_grad():
                # PDE ağırlığını dinamik olarak veri kaybı ölçeğine hizala
                if loss_pde.item() > 0:
                    target_w_pde = loss_data.item() / loss_pde.item()
                    W_PDE = (alpha_ema * W_PDE) + ((1.0 - alpha_ema) * target_w_pde)

                # Sınır koşulu ağırlıklarını dinamik olarak hizala
                if loss_bc_surface.item() > 0:
                    target_w_bc = loss_data.item() / loss_bc_surface.item()
                    W_BC = (alpha_ema * W_BC) + ((1.0 - alpha_ema) * target_w_bc)

            # Yeni dinamik ağırlıklarla toplam kaybı hesapla
            loss_total = (W_DATA * loss_data) + (W_PDE * loss_pde) + (W_BC * loss_bc_core) + (W_BC * loss_bc_surface)

            loss_total.backward()
            optimizer.step()

        # =================================================================
        # İÇ DÖNGÜ BURADA BİTİYOR, İŞLEMLER DIŞ DÖNGÜ (EPOCH) HİZASINDA!
        # =================================================================

        # Her epoch sonunda Scheduler'ı durumdan haberdar et
        tracking_metric = loss_data.item()
        scheduler.step(tracking_metric)

        # En İyi Modeli Kaydetme Mantığı
        if tracking_metric < best_loss:
            best_loss = tracking_metric
            patience_counter = 0
            os.makedirs("models_saved", exist_ok=True)
            torch.save(model.state_dict(), "models_saved/pinn_bms_v1.pth")
        else:
            patience_counter += 1

        if epoch % 1000 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch:5d} | Data Loss: {tracking_metric:.4f} | Best Loss: {best_loss:.4f} | W_PDE (Dinamik): {W_PDE:.2e} | LR: {current_lr:.6f}")

        if patience_counter >= early_stopping_patience:
            print(f"\n[EARLY STOPPING] Model {epoch}. epoch'ta ezberlemeye (overfitting) veya platoya girmeye başladı.")
            print(f"Eğitim kesildi! Diske kaydedilen en kusursuz Data Loss: {best_loss:.4f}")
            break

    print("Eğitim Süreci Tamamlandı.")


if __name__ == "__main__":
    train_pinn()



import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.pinn_model import BatteryPINN
from src.training.dataset import BatteryTelemetryDataset
from src.physics.pde_residuals import compute_pinn_loss_components
from src.physics.constants import RADIUS_MAX


def train_pinn():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim başlıyor... Kullanılan Cihaz: {device}")
    print("--- DENEY 01: BASELINE & OVERFIT TESTİ AKTİF ---")

    model = BatteryPINN(hidden_layers=5, neurons_per_layer=64).to(device)

    # [DENEY 01 MÜDAHALESİ - BÖLÜM 1]: Veri İzolasyonu
    full_dataset = BatteryTelemetryDataset()
    subset_indices = list(range(min(64, len(full_dataset))))  # Sadece ilk 64 satırı al
    dataset = Subset(full_dataset, subset_indices)
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=500)
    epochs = 5000  # Ezber testi için 5000 fazlasıyla yeterli

    # [DENEY 01 MÜDAHALESİ - BÖLÜM 2]: Fizik ve EMA Tamamen Uyutuldu
    # W_PDE ve W_BC sıfırlandı. Ağ şu an fizikten bihaber, sadece sıcaklığı ezberlemeye çalışacak.
    W_DATA = 1.0
    W_PDE = 0.0
    W_BC = 0.0

    best_loss = float('inf')

    # Early stopping değişkenlerini sildik, hakem sahadan alındı!

    for epoch in range(epochs):
        for t, I, t_surf, t_core in dataloader:
            t, I, t_surf = t.to(device), I.to(device), t_surf.to(device)
            t.requires_grad_(True)

            optimizer.zero_grad()
            batch_size = t.shape[0]

            r_colloc = (torch.rand(batch_size, 1, device=device) * RADIUS_MAX).requires_grad_(True)
            r_surf = torch.full((batch_size, 1), RADIUS_MAX, device=device).requires_grad_(True)

            r_combined = torch.cat([r_colloc, r_surf], dim=0)
            t_combined = torch.cat([t, t], dim=0)
            I_combined = torch.cat([I, I], dim=0)
            t_surf_combined = torch.cat([torch.zeros_like(t_surf), t_surf], dim=0)

            losses = compute_pinn_loss_components(
                model=model, t=t_combined, r=r_combined, current=I_combined, t_surface_measured=t_surf_combined
            )

            loss_data = losses.get("loss_data", torch.tensor(0.0, device=device))

            # EMA bloğu tamamen silindi!
            # Toplam kayıp = SADECE VERİ KAYBI
            loss_total = loss_data

            loss_total.backward()
            optimizer.step()

        tracking_metric = loss_data.item()
        scheduler.step(tracking_metric)

        if tracking_metric < best_loss:
            best_loss = tracking_metric
            os.makedirs("models_saved", exist_ok=True)
            torch.save(model.state_dict(), "models_saved/pinn_bms_v1.pth")

        # Daha hızlı aksiyon görmek için her 500 epoch'ta bir yazdıralım
        if epoch % 500 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f"Epoch {epoch:5d} | Pure Data Loss (MSE): {tracking_metric:.4f} | Best: {best_loss:.4f} | LR: {current_lr:.6f}")

        # [DENEY 01 MÜDAHALESİ - BÖLÜM 3]: Early Stopping (break komutu) tamamen iptal edildi.
        # Model 5000'e kadar nefessiz koşmaya zorlanacak.

    print("Deney 01 Eğitim Süreci Tamamlandı.")


if __name__ == "__main__":
    train_pinn()

"""

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import os
import sys
import math

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.pinn_model import BatteryPINN
from src.training.dataset import BatteryTelemetryDataset
from src.physics.pde_residuals import compute_pinn_loss_components
from src.physics.constants import RADIUS_MAX


def train_pinn():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim başlıyor... Kullanılan Cihaz: {device}")
    print("--- DENEY 01 (FAZ 2): NORMALİZASYON & GRADYAN KALKANI AKTİF ---")

    model = BatteryPINN(hidden_layers=5, neurons_per_layer=64).to(device)

    # Veri İzolasyonu ve Scaler'a Erişim
    # Tam Veri Seti (666 Satır) ile Baseline Testi
    dataset = BatteryTelemetryDataset()
    dataloader = DataLoader(dataset, batch_size=len(dataset), shuffle=True)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=500)
    epochs = 5000

    W_DATA = 1.0
    W_PDE = 0.0
    W_BC = 0.0

    best_loss = float('inf')

    for epoch in range(epochs):
        for t, I, t_surf, t_core in dataloader:
            t, I, t_surf = t.to(device), I.to(device), t_surf.to(device)
            t.requires_grad_(True)

            optimizer.zero_grad()
            batch_size = t.shape[0]

            r_colloc = (torch.rand(batch_size, 1, device=device) * RADIUS_MAX).requires_grad_(True)
            r_surf = torch.full((batch_size, 1), RADIUS_MAX, device=device).requires_grad_(True)

            r_combined = torch.cat([r_colloc, r_surf], dim=0)
            t_combined = torch.cat([t, t], dim=0)
            I_combined = torch.cat([I, I], dim=0)
            t_surf_combined = torch.cat([torch.zeros_like(t_surf), t_surf], dim=0)

            losses = compute_pinn_loss_components(
                model=model, t=t_combined, r=r_combined, current=I_combined, t_surface_measured=t_surf_combined
            )

            loss_data = losses.get("loss_data", torch.tensor(0.0, device=device))
            loss_total = loss_data

            loss_total.backward()

            # [FAZ 2] GRADYAN KALKANI VE TAKİBİ
            # Olası patlamaları önlemek için türevleri sınırla (Kırpma)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

        tracking_metric = loss_data.item()
        scheduler.step(tracking_metric)

        if tracking_metric < best_loss:
            best_loss = tracking_metric
            os.makedirs("models_saved", exist_ok=True)
            torch.save(model.state_dict(), "models_saved/pinn_bms_v1.pth")

        if epoch % 500 == 0:
            current_lr = optimizer.param_groups[0]['lr']
            # loss_data doğrudan Kelvin^2 (MSE) cinsinden olduğu için karekökü gerçek RMSE (K) verir.
            rmse_kelvin = math.sqrt(tracking_metric)
            best_rmse_kelvin = math.sqrt(best_loss)

            print(
                f"Epoch {epoch:5d} | RMSE (Kelvin): {rmse_kelvin:.4f} K | Best RMSE: {best_rmse_kelvin:.4f} K | GradNorm: {grad_norm:.2f} | LR: {current_lr:.6f}")

    print("Deney 01 (Faz 2) Eğitim Süreci Tamamlandı.")


if __name__ == "__main__":
    train_pinn()