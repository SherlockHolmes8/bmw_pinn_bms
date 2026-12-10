import torch
import onnx
import onnxruntime as ort
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.models.pinn_model import BatteryPINN


def export_to_onnx(model_path="models_saved/pinn_bms_v1.pth", onnx_path="models_saved/pinn_bms_v1.onnx"):
    print("PyTorch modeli yükleniyor...")

    device = torch.device("cpu")
    # [DÜZELTME] Modeli yüklerken boyut uyuşmazlığı çıkmaması için yeni kapasiteyi (8x128) belirttik
    model = BatteryPINN(hidden_layers=5, neurons_per_layer=64)

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Dummy Input (Sahte Girdi): [Batch=1, Özellik=3 (Zaman, Yarıçap, Akım)]
    dummy_input = torch.tensor([[10.0, 0.005, 15.0]], dtype=torch.float32)

    print("ONNX dönüşümü başlatılıyor...")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['sensor_telemetry'],
        output_names=['core_temperature'],
    )

    print(f"Model başarıyla {onnx_path} adresine ONNX formatında kaydedildi.")

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX yapısal doğrulama (Sanity Check) BAŞARILI.")


if __name__ == "__main__":
    export_to_onnx()