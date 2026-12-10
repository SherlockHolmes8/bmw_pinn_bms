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


def desc_obj(f, obj) -> str:
    if obj is None:
        return "None"
    if isinstance(obj, h5py.Group):
        return f"Group(keys={list(obj.keys())[:5]})"
    c = mcls(obj)
    if c == "char" and obj.size <= 80:
        return f"char('{to_str(obj)}')"
    if is_ref_ds(obj):
        first = get_elem(f, obj, 0) if obj.size > 0 else None
        f_desc = desc_obj(f, first) if first is not None else "NULL"
        return f"cell{obj.shape}[0->{f_desc}]"
    if np.issubdtype(obj.dtype, np.number):
        flat = obj[()].flatten() if obj.size <= 16 else obj[0, :3] if obj.ndim == 2 else obj[:3]
        return f"{c}{obj.shape}({obj.dtype}) sample={np.asarray(flat).flatten()[:3].tolist()}"
    return f"{c}{obj.shape}({obj.dtype})"


def summarize_numeric(obj):
    if obj is None or not isinstance(obj, h5py.Dataset) or not np.issubdtype(obj.dtype, np.number):
        return None
    arr = obj[()].flatten()
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return None
    return arr, fin


def main():
    with h5py.File(RPT_PATH, "r") as f:
        mcos = f["#subsystem#"]["MCOS"][()].flatten()
        print(f"Toplam MCOS öğesi: {len(mcos)}")

        # 1. Tüm küçük char-cell etiketlerini listele (CellName, Condition, Sensor vb.)
        print("\n=== METADATA ETİKETLERİ ===")
        for i, ref in enumerate(mcos):
            if not ref:
                continue
            obj = f[ref]
            if not is_ref_ds(obj) or not (1 <= obj.size <= 20):
                continue
            vals = []
            ok = True
            for sr in obj[()].T.flatten():
                if sr and isinstance(f[sr], h5py.Dataset) and mcls(f[sr]) == "char" and f[sr].size <= 80:
                    vals.append(to_str(f[sr]))
                else:
                    ok = False
                    break
            if ok and vals:
                print(f"  MCOS[{i:02d}] ({len(vals)}): {vals}")

        # 2. Sütun adları (MCOS[60]) ve veri konteyneri (MCOS[55])
        col_names = [to_str(f[r]) for r in f[mcos[60]][()].T.flatten()]
        col_refs = f[mcos[55]][()].T.flatten()
        col_map = {name: f[col_refs[i]] for i, name in enumerate(col_names)}

        print("\n=== SATIR 0 SÜTUN TİPLERİ (ŞEMA KONTROLÜ) ===")
        for name in col_names:
            c_obj = col_map[name]
            r0 = get_elem(f, c_obj, 0) if is_ref_ds(c_obj) else c_obj
            print(f"  {name:18s} | col={mcls(c_obj):8s}{str(c_obj.shape):10s} | row0={desc_obj(f, r0)}")

        # 3. 6 satırın her biri için hızlı elektrik + termal özet (1-level veya 2-level nested cell destekli)
        n_rows = int(col_map["Voltage_V_"].size)
        print(f"\n=== 6 HÜCRE / KAYIT ÖZETİ (N={n_rows}) ===")
        for ri in range(n_rows):
            print(f"\n--- Satır [{ri}] ---")
            v_r = get_elem(f, col_map["Voltage_V_"], ri)
            i_r = get_elem(f, col_map["Current_A_"], ri)
            pt_r = get_elem(f, col_map["ProgTime"], ri)
            cap_r = get_elem(f, col_map["Capacity_Ah_"], ri)
            cyc_r = get_elem(f, col_map["CycleNo"], ri)
            s_r = get_elem(f, col_map["SurfTemp_C_"], ri)
            c_r = get_elem(f, col_map["CoreTemp_C_"], ri)

            # İç içe RPT listesi mi (cell of arrays), yoksa tek düz dizi mi?
            if is_ref_ds(v_r):
                n_sub = int(v_r.size)
                print(f"  İç içe RPT sayısı: {n_sub}")
                # İlk 3, orta ve son 2 RPT'yi özetle (kısa çıktı için)
                idxs = sorted(set(list(range(min(3, n_sub))) + [n_sub // 2, max(0, n_sub - 2), n_sub - 1]))
                for k in idxs:
                    vk = summarize_numeric(get_elem(f, v_r, k))
                    ik = summarize_numeric(get_elem(f, i_r, k))
                    ck = summarize_numeric(get_elem(f, cap_r, k))
                    sk = summarize_numeric(get_elem(f, s_r, k)) if is_ref_ds(s_r) else None
                    crk = summarize_numeric(get_elem(f, c_r, k)) if is_ref_ds(c_r) else None
                    v_s = f"V=[{vk[1].min():.2f},{vk[1].max():.2f}] N={len(vk[1]):,}" if vk else "V=YOK"
                    i_s = f"I=[{ik[1].min():.1f},{ik[1].max():.1f}]" if ik else "I=YOK"
                    cap_s = f"CapMax={ck[1].max():.2f}" if ck else "Cap=YOK"
                    th_s = (
                        f"Surf=[{sk[1].min():.1f},{sk[1].max():.1f}]C" if sk else "Surf=YOK"
                    ) + " | " + (
                        f"Core=[{crk[1].min():.1f},{crk[1].max():.1f}]C" if crk else "Core=YOK"
                    )
                    print(f"    RPT[{k:02d}] | {v_s} | {i_s} | {cap_s} | {th_s}")
            else:
                vs = summarize_numeric(v_r)
                is_ = summarize_numeric(i_r)
                pts = summarize_numeric(pt_r)
                caps = summarize_numeric(cap_r)
                cycs = summarize_numeric(cyc_r)
                ss = summarize_numeric(s_r)
                cs = summarize_numeric(c_r)

                if vs and is_:
                    pt_txt = (
                        f"ProgT=[{pts[1][0]:.1f}->{pts[1][-1]:.1f}s]"
                        if pts else f"ProgT={desc_obj(f, pt_r)}"
                    )
                    cyc_txt = f"Cyc={np.unique(cycs[1])[:10].tolist()}" if cycs else "Cyc=YOK"
                    cap_txt = f"Cap=[{caps[1].min():.2f},{caps[1].max():.2f}]" if caps else "Cap=YOK"
                    print(
                        f"  [ELEKTRİK] N={len(vs[1]):,} | {pt_txt} | "
                        f"V=[{vs[1].min():.3f},{vs[1].max():.3f}] | "
                        f"I=[{is_[1].min():.2f},{is_[1].max():.2f}] | {cap_txt} | {cyc_txt}"
                    )
                else:
                    print(f"  [ELEKTRİK] V={desc_obj(f, v_r)} | I={desc_obj(f, i_r)}")

                s_txt = f"Surf N={len(ss[1]):,} [{ss[1].min():.2f},{ss[1].max():.2f}]C" if ss else f"Surf={desc_obj(f, s_r)}"
                c_txt = f"Core N={len(cs[1]):,} [{cs[1].min():.2f},{cs[1].max():.2f}]C" if cs else f"Core={desc_obj(f, c_r)}"
                corr_txt = ""
                if ss and cs and len(ss[0]) == len(cs[0]):
                    both = np.isfinite(ss[0]) & np.isfinite(cs[0])
                    if np.sum(both) > 100:
                        r = float(np.corrcoef(ss[0][both], cs[0][both])[0, 1])
                        dmax = float(np.max(cs[0][both] - ss[0][both]))
                        corr_txt = f" | dT_max={dmax:.2f}C | corr={r:+.4f}"
                print(f"  [TERMAL]   {s_txt} | {c_txt}{corr_txt}")


if __name__ == "__main__":
    main()