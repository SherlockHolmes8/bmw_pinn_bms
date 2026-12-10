import os
import h5py
import numpy as np

MAT_PATH = os.path.join(
    "data", "external", "warwick_m50", "CoreTemperature_AgeingStudy",
    "LoadProfileTesting", "LoadProfile_dataTable.mat"
)


def mcls(obj) -> str:
    v = obj.attrs.get("MATLAB_class", b"")
    return v.decode("ascii", "ignore") if isinstance(v, (bytes, np.bytes_)) else str(v)


def to_str(obj) -> str:
    arr = obj[()]
    if arr.size == 0:
        return ""
    return "".join(chr(int(c)) for c in arr.T.flatten() if int(c) > 0)


def read_ref_str(f, ds, idx: int) -> str:
    ref = ds[0, idx] if ds.shape[0] == 1 else ds[idx, 0]
    if not ref:
        return "<NULL>"
    obj = f[ref]
    if isinstance(obj, h5py.Dataset) and mcls(obj) == "char":
        return to_str(obj)
    return f"<{mcls(obj)} {obj.shape}>"


with h5py.File(MAT_PATH, "r") as f:
    mcos = f["#subsystem#"]["MCOS"][()].flatten()

    # 1. Hücre metadata etiketlerini (MCOS 1..11 arası küçük char cell'ler) göster
    print("=== HÜCRE METADATA (MCOS 1..11) ===")
    for i in range(1, 12):
        obj = f[mcos[i]]
        if isinstance(obj, h5py.Dataset) and h5py.check_ref_dtype(obj.dtype) is not None and obj.size <= 10:
            vals = [to_str(f[r]) if (r and mcls(f[r]) == "char") else str(mcls(f[r])) for r in obj[()].T.flatten()]
            print(f"  MCOS[{i:02d}]: {vals}")

    cols = f[mcos[12]][()].T.flatten()
    names = [to_str(f[r]) for r in f[mcos[17]][()].T.flatten()]
    cells = [to_str(f[r]) for r in f[mcos[2]][()].T.flatten()]

    def get_cell_ds(col_idx: int, cell_idx: int):
        col_cell = f[cols[col_idx]]
        ref = col_cell[0, cell_idx] if col_cell.shape[0] == 1 else col_cell[cell_idx, 0]
        return f[ref]

    # 2. Her hücre için elektrik & termal eksen teşhisi
    for ci, cname in enumerate(cells):
        print(f"\n================ HÜCRE {ci}: {cname} ================")

        prog_t = get_cell_ds(8, ci)[()].flatten()
        volt = get_cell_ds(10, ci)[()].flatten()
        curr = get_cell_ds(11, ci)[()].flatten()
        cap = get_cell_ds(12, ci)[()].flatten()
        step = get_cell_ds(5, ci)[()].flatten()
        status = get_cell_ds(6, ci)[()].flatten()

        valid_e = np.where(np.isfinite(prog_t) & np.isfinite(volt) & np.isfinite(curr))[0]
        e0, e1 = int(valid_e[0]), int(valid_e[-1])
        dt_e = np.diff(prog_t[valid_e])
        dt_pos = dt_e[dt_e > 0]

        print(f"  [ELEKTRİK] Ham={len(prog_t):,} | Geçerli={len(valid_e):,} (idx {e0}..{e1})")
        print(f"             ProgTime: {prog_t[e0]:.2f}s -> {prog_t[e1]:.2f}s (Süre={(prog_t[e1]-prog_t[e0])/60:.1f} dk)")
        print(f"             dt_e medyan={np.median(dt_pos):.4f}s | min={dt_pos.min():.4f}s | max={dt_pos.max():.4f}s")
        print(f"             V: [{volt[valid_e].min():.3f}, {volt[valid_e].max():.3f}] V | V[0]={volt[e0]:.3f} V")
        print(f"             I: [{curr[valid_e].min():.3f}, {curr[valid_e].max():.3f}] A | |I|>0.1 oranı={(np.abs(curr[valid_e])>0.1).mean()*100:.1f}%")
        print(f"             Cap: [{np.nanmin(cap[valid_e]):.3f}, {np.nanmax(cap[valid_e]):.3f}] Ah")
        print(f"             Step uniq={np.unique(step[valid_e])[:10]} | Status uniq={np.unique(status[valid_e])[:10]}")

        # Termal eksen
        time_ds = get_cell_ds(13, ci)
        surf = get_cell_ds(14, ci)[()].flatten()
        core = get_cell_ds(15, ci)[()].flatten()

        valid_t = np.where(np.isfinite(surf) | np.isfinite(core))[0]
        t0, t1 = int(valid_t[0]), int(valid_t[-1])

        print(f"  [TERMAL]   Ham={len(surf):,} | Geçerli={len(valid_t):,} (idx {t0}..{t1})")
        print(f"             SurfTemp: [{np.nanmin(surf[valid_t]):.2f}, {np.nanmax(surf[valid_t]):.2f}] C | ilk={surf[t0]:.2f} C")
        print(f"             CoreTemp: [{np.nanmin(core[valid_t]):.2f}, {np.nanmax(core[valid_t]):.2f}] C | ilk={core[t0]:.2f} C")
        print(f"             Delta(Core-Surf) max={np.nanmax(core[valid_t]-surf[valid_t]):.2f} C")
        print(
            f"             Time str -> [{t0}]='{read_ref_str(f, time_ds, t0)}', "
            f"[{t0+1}]='{read_ref_str(f, time_ds, t0+1)}', "
            f"[{t0+2}]='{read_ref_str(f, time_ds, t0+2)}', "
            f"[{t1}]='{read_ref_str(f, time_ds, t1)}'"
        )