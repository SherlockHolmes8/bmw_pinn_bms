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
    return "".join(chr(int(c)) for c in obj[()].T.flatten() if int(c) > 0)


def preview_num(obj):
    if obj.size == 0:
        return "EMPTY"
    if obj.ndim == 1:
        s = obj[:3]
    else:
        s = obj[:3, 0] if obj.shape[0] >= obj.shape[1] else obj[0, :3]
    s = np.asarray(s).flatten()
    return np.round(s, 4).tolist() if np.issubdtype(s.dtype, np.floating) else s.tolist()


with h5py.File(MAT_PATH, "r") as f:
    refs = f["#subsystem#"]["MCOS"][()].flatten()
    print(f"Toplam MCOS öğesi: {len(refs)}")
    shown = 0

    for i, ref in enumerate(refs):
        if not ref:
            continue
        obj = f[ref]
        if not isinstance(obj, h5py.Dataset):
            continue
        is_ref = h5py.check_ref_dtype(obj.dtype) is not None

        # Sütun adları veya sütun konteynerleri (2..25 elemanlı referanslar)
        if is_ref and 2 <= obj.size <= 25:
            print(f"\n[MCOS {i}] CELL shape={obj.shape}")
            for j, sr in enumerate(obj[()].T.flatten()):
                if not sr:
                    continue
                so = f[sr]
                if not isinstance(so, h5py.Dataset):
                    print(f"  [{j:02d}] Group")
                    continue
                c = mcls(so)
                if c == "char" and so.size <= 80:
                    print(f"  [{j:02d}] char -> '{to_str(so)}'")
                elif h5py.check_ref_dtype(so.dtype) is not None:
                    peek = ""
                    if so.size > 0:
                        fr = so[0] if so.ndim == 1 else so[0, 0]
                        if fr and isinstance(f[fr], h5py.Dataset):
                            fo = f[fr]
                            peek = f" | ilk='{to_str(fo)}'" if (mcls(fo) == "char" and fo.size <= 80) else f" | ilk={mcls(fo)} {fo.shape}"
                    print(f"  [{j:02d}] cell/ref shape={so.shape}{peek}")
                else:
                    print(f"  [{j:02d}] {c:10s} shape={str(so.shape):14s} sample={preview_num(so)}")
            shown += 1

        # Doğrudan büyük sayısal sütunlar
        elif not is_ref and obj.size > 500:
            print(f"[MCOS {i}] DATA {mcls(obj):10s} shape={str(obj.shape):14s} dtype={obj.dtype} sample={preview_num(obj)}")
            shown += 1

        if shown >= 25:
            print("\n... (ilk 25 kritik öğe gösterildi)")
            break