import os
import h5py
import numpy as np

RPT_PATH = os.path.join(
    "data", "external", "warwick_m50", "CoreTemperature_AgeingStudy",
    "LongTermAgeing_450cycles", "LongTerm_RPT_dataTable.mat"
)


def to_str(obj) -> str:
    arr = obj[()]
    return "".join(chr(int(c)) for c in arr.T.flatten() if int(c) > 0) if arr.size else ""


def is_ref_ds(obj) -> bool:
    return isinstance(obj, h5py.Dataset) and h5py.check_ref_dtype(obj.dtype) is not None


def get_elem(f, ds, idx: int):
    if not is_ref_ds(ds):
        return ds
    ref = ds[0, idx] if ds.shape[0] == 1 else ds[idx, 0]
    return f[ref] if ref else None


def get_rpt_arr(f, col_ds, row: int, rpt: int):
    sub = get_elem(f, get_elem(f, col_ds, row), rpt)
    if sub is None or is_ref_ds(sub):
        return None
    return sub[()].flatten()


with h5py.File(RPT_PATH, "r") as f:
    mcos = f["#subsystem#"]["MCOS"][()].flatten()
    col_names = [to_str(f[r]) for r in f[mcos[60]][()].T.flatten()]
    col_refs = f[mcos[55]][()].T.flatten()
    col_map = {name: f[col_refs[i]] for i, name in enumerate(col_names)}

    for row, cname in [(3, "VP010"), (4, "VP011"), (5, "VP012")]:
        print(f"\n==================== {cname} (RPT 01..09 | Step 9 + 11) ====================")
        for rpt in range(1, 10):
            pt = get_rpt_arr(f, col_map["ProgTime"], row, rpt)
            st = get_rpt_arr(f, col_map["Step"], row, rpt)
            v = get_rpt_arr(f, col_map["Voltage_V_"], row, rpt)
            curr = get_rpt_arr(f, col_map["Current_A_"], row, rpt)
            cap = get_rpt_arr(f, col_map["Capacity_Ah_"], row, rpt)
            surf = get_rpt_arr(f, col_map["SurfTemp_C_"], row, rpt)
            core = get_rpt_arr(f, col_map["CoreTemp_C_"], row, rpt)

            m9 = (st == 9)
            if not np.any(m9):
                print(f"  RPT[{rpt:02d}] | Step 9 YOK!")
                continue
            i9_idx = np.where(m9)[0]
            t_s, t_e = float(pt[i9_idx[0]]), float(pt[i9_idx[-1]])
            dur_m = (t_e - t_s) / 60.0

            c9 = curr[i9_idx]
            nan_cnt = int(np.sum(~np.isfinite(c9)))
            i_avg = float(np.nanmean(c9))
            i_min = float(np.nanmin(c9))
            v_end = float(np.nanmin(v[i9_idx]))

            # Step 9 kapasitesi (Coulomb entegrasyonu, NaN interpolasyonlu)
            pt9 = pt[i9_idx]
            fin = np.isfinite(c9)
            c9_clean = np.interp(pt9, pt9[fin], c9[fin]) if np.any(fin) else np.zeros_like(c9)
            dt9 = np.diff(pt9, prepend=pt9[0])
            dt9[0] = 0.0
            q_ah = float(-np.sum(c9_clean * dt9) / 3600.0)

            # Termal uzunluk ve tahmini örnekleme oranı (N_th / ProgTime_max)
            n_th = len(core)
            hz_est = n_th / float(pt[-1])
            idx_pk = int(np.nanargmax(core))
            # Eğer dt_th = 1/round(hz_est) ise tepe zamanı:
            t_pk_1hz = idx_pk / max(1.0, round(hz_est))
            lag_vs_end = t_pk_1hz - t_e

            # Step 9 başındaki (T_amb) ve bitişindeki (+0s, +30s, +120s) çekirdek sıcaklıkları
            scale = max(1, int(round(hz_est)))
            i_amb = min(n_th - 1, int(t_s * scale))
            i_end_th = min(n_th - 1, int(t_e * scale))
            probe = [
                round(float(core[min(n_th - 1, max(0, i_end_th + d * scale))]), 2)
                for d in (-30, 0, 30, 120)
            ]

            print(
                f"  RPT[{rpt:02d}] | t9={t_s:6.0f}->{t_e:6.0f}s ({dur_m:4.1f}dk) | "
                f"I={i_avg:5.2f}A (min={i_min:5.2f}, NaN={nan_cnt:2d}) | Q={q_ah:.3f}Ah | Vmin={v_end:.2f}V | "
                f"N_th={n_th:7,} (~{hz_est:4.1f}Hz) | PkLag={lag_vs_end:+6.1f}s | "
                f"T0={core[i_amb]:.2f}C Core[-30,0,+30,+120]={probe}"
            )