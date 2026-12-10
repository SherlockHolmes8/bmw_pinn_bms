import os
import h5py
import numpy as np

MAT_PATH = os.path.join(
    "data", "external", "warwick_m50", "CoreTemperature_AgeingStudy",
    "LoadProfileTesting", "LoadProfile_dataTable.mat"
)


def to_str(obj) -> str:
    return "".join(chr(int(c)) for c in obj[()].T.flatten() if int(c) > 0)


with h5py.File(MAT_PATH, "r") as f:
    mcos = f["#subsystem#"]["MCOS"][()].flatten()
    cols = f[mcos[12]][()].T.flatten()
    cells = [to_str(f[r]) for r in f[mcos[2]][()].T.flatten()]

    def get_arr(col_idx: int, cell_idx: int) -> np.ndarray:
        col_cell = f[cols[col_idx]]
        ref = col_cell[0, cell_idx] if col_cell.shape[0] == 1 else col_cell[cell_idx, 0]
        return f[ref][()].flatten()

    for ci, cname in enumerate(cells):
        print(f"\n==================== HÜCRE {ci}: {cname} ====================")
        prog_t = get_arr(8, ci)
        step = get_arr(5, ci)
        status = get_arr(6, ci)
        volt = get_arr(10, ci)
        curr_a = get_arr(11, ci) / 1000.0   # mA -> A
        cap_ah = get_arr(12, ci) / 1000.0   # mAh -> Ah

        neg_dt = int(np.sum(np.diff(prog_t) < 0))
        print(f"ProgTime monotonik mi? Negatif dt sayısı = {neg_dt}")

        # Step/Status segmentleri
        changes = np.where((np.diff(step) != 0) | (np.diff(status) != 0))[0] + 1
        bounds = np.concatenate([[0], changes, [len(prog_t)]])
        print(f"Toplam Segment: {len(bounds) - 1} (ilk 15 gösteriliyor):")
        for k in range(min(15, len(bounds) - 1)):
            s, e = bounds[k], bounds[k + 1] - 1
            dur_m = (prog_t[e] - prog_t[s]) / 60.0
            i_seg = curr_a[s:e + 1]
            print(
                f"  Seg {k:02d} | Step={int(step[s])} Status={int(status[s])} | "
                f"t={prog_t[s]:7.1f}->{prog_t[e]:7.1f}s ({dur_m:5.1f} dk) | "
                f"I=[{i_seg.min():6.2f}, {i_seg.max():6.2f}] avg={i_seg.mean():6.2f} A | "
                f"V={volt[s]:.3f}->{volt[e]:.3f} V | Cap={cap_ah[e]:.3f} Ah"
            )

        # Termal sinyali 1 Hz'e indir (10 Hz -> her 10. örnek)
        surf_1hz = get_arr(14, ci)[::10]
        core_1hz = get_arr(15, ci)[::10]
        t_th = np.arange(len(surf_1hz), dtype=np.float64)

        print(
            f"  [TERMAL 1Hz] Süre={t_th[-1]:.0f}s | "
            f"Surf tepe={surf_1hz.max():.2f}C @ t={t_th[np.argmax(surf_1hz)]:.0f}s | "
            f"Core tepe={core_1hz.max():.2f}C @ t={t_th[np.argmax(core_1hz)]:.0f}s | "
            f"Core min={core_1hz.min():.2f}C @ t={t_th[np.argmin(core_1hz)]:.0f}s"
        )

        # Elektrik sinyalini 1 Hz'e indirip I^2 - T_surf çapraz korelasyonu ile lag bul
        t_max_e = int(prog_t[-1])
        t_grid = np.arange(0, t_max_e, 1.0)
        idx_1hz = np.clip(np.searchsorted(prog_t, t_grid), 0, len(prog_t) - 1)
        i2_1hz = curr_a[idx_1hz] ** 2

        # İlk 12.4 saatlik pencerede I^2'nin 300s hareketli ortalaması vs SurfTemp korelasyonu
        kern = np.ones(300) / 300.0
        q_proxy = np.convolve(i2_1hz, kern, mode="same")
        q_z = q_proxy - q_proxy.mean()

        # Termalin tüm 29 saatlik kaydı içinde en iyi eşleşen başlangıç ofsetini tara (60s adımla, sonra 1s ince)
        n_e = len(q_z)
        max_off = len(surf_1hz) - n_e
        best_corr, best_off = -1.0, 0
        for off in range(0, max_off + 1, 60):
            s_win = surf_1hz[off:off + n_e]
            s_z = s_win - s_win.mean()
            denom = (np.linalg.norm(q_z) * np.linalg.norm(s_z)) + 1e-12
            c = float(np.dot(q_z, s_z) / denom)
            if c > best_corr:
                best_corr, best_off = c, off

        # İnce tarama (±120s, 1s adım)
        for off in range(max(0, best_off - 120), min(max_off, best_off + 120) + 1):
            s_win = surf_1hz[off:off + n_e]
            s_z = s_win - s_win.mean()
            denom = (np.linalg.norm(q_z) * np.linalg.norm(s_z)) + 1e-12
            c = float(np.dot(q_z, s_z) / denom)
            if c > best_corr:
                best_corr, best_off = c, off

        # Aynı korelasyon off=0 için kaç?
        s0 = surf_1hz[:n_e] - surf_1hz[:n_e].mean()
        c0 = float(np.dot(q_z, s0) / ((np.linalg.norm(q_z) * np.linalg.norm(s0)) + 1e-12))
        print(f"  [SENKRON]    off=0s korelasyon={c0:.4f} | En iyi ofset={best_off}s (korelasyon={best_corr:.4f})")