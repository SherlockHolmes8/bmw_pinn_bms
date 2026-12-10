import os
import h5py
import numpy as np

RPT_PATH = os.path.join(
    "data", "external", "warwick_m50", "CoreTemperature_AgeingStudy",
    "LongTermAgeing_450cycles", "LongTerm_RPT_dataTable.mat"
)


def mcls(obj) -> str:
    v = obj.attrs.get("MATLAB_class", b"")
    return v.decode("ascii", "ignore") if isinstance(v, (bytes, np.bytes_)) else str(v)


def to_str(obj) -> str:
    arr = obj[()]
    if arr.size == 0:
        return ""
    return "".join(chr(int(c)) for c in arr.T.flatten() if int(c) > 0)


def is_ref_ds(obj) -> bool:
    return isinstance(obj, h5py.Dataset) and h5py.check_ref_dtype(obj.dtype) is not None


def get_elem(f, ds, idx: int):
    if not is_ref_ds(ds):
        return ds
    ref = ds[0, idx] if ds.shape[0] == 1 else ds[idx, 0]
    return f[ref] if ref else None


def get_rpt_arr(f, col_ds, cell_row: int, rpt_idx: int):
    cell_ds = get_elem(f, col_ds, cell_row)
    sub_ds = get_elem(f, cell_ds, rpt_idx)
    if sub_ds is None or not isinstance(sub_ds, h5py.Dataset):
        return None
    if is_ref_ds(sub_ds):
        return sub_ds
    return sub_ds[()].flatten()


def main():
    with h5py.File(RPT_PATH, "r") as f:
        mcos = f["#subsystem#"]["MCOS"][()].flatten()
        col_names = [to_str(f[r]) for r in f[mcos[60]][()].T.flatten()]
        col_refs = f[mcos[55]][()].T.flatten()
        col_map = {name: f[col_refs[i]] for i, name in enumerate(col_names)}

        # 1. VP010 (Satır 3) RPT[01] Protokol Segment Haritası
        print("=== 1. VP010 RPT[01] PROTOKOL SEGMENTLERİ (Step Geçişleri) ===")
        pt = get_rpt_arr(f, col_map["ProgTime"], 3, 1)
        step = get_rpt_arr(f, col_map["Step"], 3, 1)
        volt = get_rpt_arr(f, col_map["Voltage_V_"], 3, 1)
        curr = get_rpt_arr(f, col_map["Current_A_"], 3, 1)
        cap = get_rpt_arr(f, col_map["Capacity_Ah_"], 3, 1)

        changes = np.where(np.diff(step) != 0)[0] + 1
        bounds = np.concatenate([[0], changes, [len(pt)]])
        print(f"Toplam Step Segmenti: {len(bounds) - 1} | ProgTime: {pt[0]:.1f} -> {pt[-1]:.1f}s ({(pt[-1]-pt[0])/3600:.2f} saat)")

        # Kısa darbe bloklarını sıkıştırmadan ilk 30 segmenti (veya |I|>0.2A olan tüm önemli segmentleri) göster
        shown = 0
        for k in range(len(bounds) - 1):
            s, e = int(bounds[k]), int(bounds[k + 1] - 1)
            dur_s = pt[e] - pt[s]
            i_seg = curr[s:e + 1]
            i_max_abs = float(np.max(np.abs(i_seg)))
            if shown < 22 or (dur_s >= 600 and i_max_abs > 0.5) or i_max_abs > 4.0:
                if shown < 40:
                    print(
                        f"  Seg {k:03d} | Step={int(step[s]):2d} | t={pt[s]:8.1f}->{pt[e]:8.1f}s ({dur_s/60:5.1f} dk) | "
                        f"I=[{i_seg.min():6.2f}, {i_seg.max():6.2f}] avg={i_seg.mean():6.2f} A | "
                        f"V={volt[s]:.3f}->{volt[e]:.3f} V | Cap={cap[e]:.3f} Ah"
                    )
                    shown += 1

        # 2. TimeTemp formatı ve VP010, VP011, VP012 için RPT[01]..RPT[09] özet tablosu
        print("\n=== 2. ENSTRÜMANLI 3 HÜCRE (VP010, VP011, VP012) RPT[01..09] ZAMAN & TERMAL KONTROL ===")
        for row_idx, cname in [(3, "VP010"), (4, "VP011"), (5, "VP012")]:
            print(f"\n--- {cname} (Satır {row_idx}) ---")
            for rpt_i in range(1, 10):
                pt_r = get_rpt_arr(f, col_map["ProgTime"], row_idx, rpt_i)
                i_r = get_rpt_arr(f, col_map["Current_A_"], row_idx, rpt_i)
                cap_r = get_rpt_arr(f, col_map["Capacity_Ah_"], row_idx, rpt_i)
                tt_r = get_rpt_arr(f, col_map["TimeTemp"], row_idx, rpt_i)
                s_r = get_rpt_arr(f, col_map["SurfTemp_C_"], row_idx, rpt_i)
                c_r = get_rpt_arr(f, col_map["CoreTemp_C_"], row_idx, rpt_i)

                # TimeTemp açıklaması
                if isinstance(tt_r, h5py.Dataset):
                    t0_s = to_str(f[tt_r[0, 0]]) if tt_r.shape[0] == 1 else to_str(f[tt_r[0]])
                    t1_s = to_str(f[tt_r[0, 1]]) if tt_r.shape[0] == 1 else to_str(f[tt_r[1]])
                    tt_info = f"str N={tt_r.size:,} ['{t0_s}','{t1_s}']"
                elif tt_r is not None and np.issubdtype(tt_r.dtype, np.number):
                    dt_t = np.diff(tt_r)
                    dt_pos = dt_t[dt_t > 0]
                    dt_m = float(np.median(dt_pos)) if len(dt_pos) > 0 else 0.0
                    tt_info = f"num N={len(tt_r):,} [{tt_r[0]:.1f}->{tt_r[-1]:.1f}s, dt={dt_m:.2f}s]"
                else:
                    tt_info = "YOK"

                # En büyük deşarj piki (ör. 1C veya 2C) ile çekirdek sıcaklığı piki zaman eşleşmesi
                t_i_peak = float(pt_r[int(np.argmin(i_r))])
                s_fin = np.isfinite(s_r) & np.isfinite(c_r)
                corr = float(np.corrcoef(s_r[s_fin], c_r[s_fin])[0, 1]) if np.sum(s_fin) > 100 else float("nan")
                idx_c_max = int(np.nanargmax(c_r))
                t_c_peak = float(tt_r[idx_c_max]) if (tt_r is not None and not isinstance(tt_r, h5py.Dataset) and idx_c_max < len(tt_r)) else float(idx_c_max)
                dT_max = float(np.nanmax(c_r - s_r))

                print(
                    f"  RPT[{rpt_i:02d}] | N_e={len(pt_r):6,} ({pt_r[-1]:.0f}s) | {tt_info} | "
                    f"CapMax={np.nanmax(cap_r):.3f}Ah | I_min={np.nanmin(i_r):6.2f}A @ {t_i_peak:6.0f}s | "
                    f"CoreMax={np.nanmax(c_r):5.2f}C @ {t_c_peak:6.0f}s | dT_max={dT_max:4.2f}K | r={corr:+.4f}"
                )


if __name__ == "__main__":
    main()