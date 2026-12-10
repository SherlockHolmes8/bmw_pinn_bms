import os
import importlib.util
import importlib

DATA_DIR = os.path.join("data", "external", "warwick_m50")


def check_packages():
    pkgs = ["scipy", "h5py", "mat73", "pymatreader"]
    status = {p: importlib.util.find_spec(p) is not None for p in pkgs}
    print("Yüklü MAT Okuyucu Paketler:", status)
    return status


def inspect_mat_file(filepath: str, pkgs: dict):
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    with open(filepath, "rb") as f:
        header = f.read(128)
    header_txt = header.decode("ascii", errors="ignore").strip().replace("\x00", "")
    is_v73 = "MATLAB 7.3" in header_txt or header.startswith(b"\x89HDF")

    print(f"\n=== MAT İnceleme: {os.path.relpath(filepath, DATA_DIR)} ({size_mb:.1f} MB) ===")
    print(f"Başlık: {header_txt[:80]}")
    print(f"Format: {'v7.3 (HDF5)' if is_v73 else 'v5 / v7 (Classic MAT)'}")

    if is_v73:
        if not pkgs["h5py"]:
            print("  [UYARI] v7.3 okumak için 'pip install h5py' gerekli.")
            return
        import h5py
        with h5py.File(filepath, "r") as f:
            print("  HDF5 Kök Anahtarlar:", list(f.keys()))
            for k in list(f.keys())[:10]:
                obj = f[k]
                if isinstance(obj, h5py.Group):
                    print(f"    [Group]   {k} -> alt anahtarlar: {list(obj.keys())[:10]}")
                else:
                    print(f"    [Dataset] {k} -> shape={obj.shape}, dtype={obj.dtype}")
    else:
        if not pkgs["scipy"]:
            print("  [UYARI] Classic MAT okumak için 'scipy' gerekli.")
            return
        from scipy.io import whosmat
        vars_info = whosmat(filepath)
        print("  Değişkenler (isim, shape, dtype):")
        for name, shape, dtype in vars_info[:15]:
            print(f"    {name:30s} | shape={shape} | dtype={dtype}")


def inspect_dataset():
    if not os.path.exists(DATA_DIR):
        print(f"Klasör bulunamadı: {DATA_DIR}")
        return

    pkgs = check_packages()

    all_files = []
    for root, _, files in os.walk(DATA_DIR):
        for fn in files:
            all_files.append(os.path.join(root, fn))

    print(f"\nToplam Dosya: {len(all_files)}")
    for p in sorted(all_files):
        size_mb = os.path.getsize(p) / (1024 * 1024)
        print(f"  {os.path.relpath(p, DATA_DIR):65s} ({size_mb:7.1f} MB)")

    # Öncelikli hedef: LoadProfile_dataTable.mat (ve diğer .mat dosyaları)
    mat_files = sorted([p for p in all_files if p.lower().endswith(".mat")])
    priority = [p for p in mat_files if "loadprofile" in os.path.basename(p).lower()]
    others = [p for p in mat_files if p not in priority]

    for mf in priority + others[:2]:
        inspect_mat_file(mf, pkgs)

    # LoadProfile .txt dosyalarından ilk 10 satır önizleme
    txt_files = sorted([p for p in all_files if p.lower().endswith(".txt")])
    for tf in txt_files:
        print(f"\n=== TXT Önizleme: {os.path.relpath(tf, DATA_DIR)} ===")
        with open(tf, "r", encoding="utf-8", errors="ignore") as f:
            for _ in range(10):
                line = f.readline()
                if not line:
                    break
                print(" ", line.rstrip())


if __name__ == "__main__":
    inspect_dataset()