# -*- coding: utf-8 -*-
"""
================================================================================
BÀI TẬP LỚN - HỌC MÁY (MACHINE LEARNING) — NHÓM 20
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Giai đoạn 1 (Mục 2.1): Kiểm toán dữ liệu, xác minh mã nhãn, làm sạch & khóa tập chia
Người thực hiện : Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.dont_write_bytecode = True
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(
        os.environ.get("TEMP", os.path.expanduser("~")), "matplotlib_cache"
    )

import matplotlib
if matplotlib.get_backend().lower() != "agg" and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from PhamNgocHuan_20_data_loader_unified import (
    BINARY_COLS,
    COL_UNITS,
    DROP_REASONS_VN,
    DROPPED_COLS,
    NUMERIC_COLS,
    RANDOM_STATE,
    RETAINED_COLS,
    SHORT_VN_NAMES,
    SKEWED_BLOOD_COLS,
    SPLIT_CONFIGS,
    TARGET_COL,
    TBW_ANOMALY_INDICES,
    TBW_GROUP_COLS,
    build_preprocessor,
    find_raw_data_file,
    load_raw_dataframe,
    log_environment_info,
    resolve_project_dirs,
    round_hu,
)

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

plt.rcParams["font.sans-serif"] = ["Arial", "Segoe UI", "Tahoma", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300

PALETTE_2 = {0: "#0f766e", 1: "#b91c1c"}
NAVY = "#0f2744"
BLUE = "#1d4ed8"
AMBER = "#b45309"


def get_paths():
    _, code_root, work_dir = resolve_project_dirs()
    dir_raw = os.path.join(work_dir, "data_raw")
    dir_splits = os.path.join(work_dir, "data_processed", "stage1_splits")
    dir_out = os.path.join(work_dir, "outputs_tables_figures", "muc_2_1_tien_xu_ly")
    for d in (dir_raw, dir_splits, dir_out):
        os.makedirs(d, exist_ok=True)
    return code_root, work_dir, dir_raw, dir_splits, dir_out


def step1_audit_and_extract(df, meta, dir_raw, dir_out):
    """Kiểm toán đủ 39 cột, xuất CSV trích xuất sạch và bảng kiểm toán chi tiết."""
    print("=" * 84)
    print("BƯỚC 1: KIỂM TOÁN DỮ LIỆU GỐC (STRICT OOXML) & QUYẾT ĐỊNH LỌC 32 THUỘC TÍNH")
    print("=" * 84)
    print(f"[+] Tệp nguồn   : {meta['source_path']}")
    print(f"[+] SHA-256 xlsx: {meta['xlsx_sha256']}")
    print(f"[+] Kích thước  : {meta['raw_shape'][0]} dòng x {meta['raw_shape'][1]} cột | "
          f"Công thức={meta['n_formulas']} | Missing={meta['missing_total']} | Dup={meta['duplicates_total']}")

    # Xuất bản CSV trích xuất sạch (đặt trong kho nội bộ, KHÔNG gửi kèm gói nộp)
    raw_csv = os.path.join(dir_raw, "gallstone_raw_319x39.csv")
    df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    df_retained = df[[TARGET_COL] + RETAINED_COLS].copy()
    retained_csv = os.path.join(dir_raw, "gallstone_32cols_retained.csv")
    df_retained.to_csv(retained_csv, index=False, encoding="utf-8-sig")

    y = df[TARGET_COL].astype(int)
    records = []
    for col in df.columns:
        s = df[col]
        if col == TARGET_COL:
            role, decision, reason = "Nhãn mục tiêu", "Tách làm y", "Nhãn nhị phân giữ nguyên mã thô: Mã 1 (Có sỏi theo Methods, 158) vs. Mã 0 (Đối chứng, 161); xem bang_02"
        elif col in DROPPED_COLS:
            role, decision, reason = "Loại bỏ", "LOẠI", DROP_REASONS_VN[col]
        elif col in BINARY_COLS:
            role, decision, reason = "Phân loại nhị phân", "GIỮ", "Giữ nguyên thang đo 0/1 ở cấu hình chính"
        else:
            role, decision, reason = "Biến số", "GIỮ", "Chuẩn hóa Z-score (chỉ fit trên tập Train)"

        p_val = np.nan
        raw_auc = np.nan
        sym_auc = np.nan
        test_name = ""
        if col != TARGET_COL:
            raw_auc = roc_auc_score(y, s)
            sym_auc = max(raw_auc, 1.0 - raw_auc)
            if col in BINARY_COLS or col == "Hepatic Fat Accumulation (HFA)" or col == "Comorbidity":
                ct = pd.crosstab(s, y)
                if ct.shape == (2, 2):
                    _, _, _, exp = chi2_contingency(ct)
                    if exp.min() < 5.0:
                        _, p_val = fisher_exact(ct)
                        test_name = "Fisher exact"
                    else:
                        _, p_val, _, _ = chi2_contingency(ct)
                        test_name = "Chi2"
                else:
                    _, p_val, _, _ = chi2_contingency(ct)
                    test_name = "Chi2"
            else:
                _, p_val = mannwhitneyu(s[y == 0], s[y == 1])
                test_name = "Mann-Whitney U"

        records.append({
            "Ten_Cot_Goc": col,
            "Ten_Tieng_Viet": SHORT_VN_NAMES.get(col, col),
            "Vai_Tro": role,
            "Quyet_Dinh": decision,
            "Kieu_Du_Lieu": str(s.dtype),
            "Don_Vi_Ma": COL_UNITS.get(col, ""),
            "N_Unique": int(s.nunique()),
            "Missing": int(s.isnull().sum()),
            "Min": round(float(s.min()), 2),
            "Q1": round(float(s.quantile(0.25)), 2),
            "Median": round(float(s.median()), 2),
            "Mean": round(float(s.mean()), 2),
            "Std": round(float(s.std()), 2),
            "Q3": round(float(s.quantile(0.75)), 2),
            "Max": round(float(s.max()), 2),
            "Skewness": round(float(s.skew()), 3),
            "Kiem_Dinh_Su_Dung": test_name,
            "p_value_vs_y": float(p_val) if pd.notna(p_val) else np.nan,
            "Raw_AUC_Class1": round_hu(raw_auc, 4) if pd.notna(raw_auc) else np.nan,
            "Sym_ROC_AUC_DonBien": round_hu(sym_auc, 4) if pd.notna(sym_auc) else np.nan,
            "Ghi_Chu_Ly_Do": reason,
        })

    df_audit = pd.DataFrame(records)
    audit_path = os.path.join(dir_out, "bang_01_kiem_toan_39_cot_va_quyet_dinh_loc.csv")
    df_audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    print(f"[+] Đã xuất bảng kiểm toán 39 cột: {audit_path}")
    print(f"[+] Top 5 cột theo ROC-AUC đơn biến (xác nhận không có biến rò rỉ ~1.0):")
    top5 = df_audit[df_audit["Quyet_Dinh"] == "GIỮ"].sort_values("Sym_ROC_AUC_DonBien", ascending=False).head(5)
    for _, r in top5.iterrows():
        print(f"    - {r['Ten_Cot_Goc']:38s}: AUC={r['Sym_ROC_AUC_DonBien']:.4f} | p={r['p_value_vs_y']:.3e}")
    return df_audit


def step2_verify_labels_and_anomalies(df, dir_out):
    """Lập bảng đối chiếu mã nhãn 0/1 theo nguồn gốc và kiểm toán các dòng bất nhất TBW / biến hiếm."""
    print("\n" + "=" * 84)
    print("BƯỚC 2: ĐỐI CHIẾU MÃ NHÃN 0/1 VỚI NGUỒN & KIỂM TOÁN BẤT NHẤT TBW / BIẾN HIẾM")
    print("=" * 84)

    y = df[TARGET_COL].astype(int)
    label_rows = []
    for cls_id, label_vn in [(0, "Mã 0 (Đối chứng theo Methods)"), (1, "Mã 1 (Có sỏi theo Methods)")]:
        sub = df[y == cls_id]
        label_rows.append({
            "Ma_Nhan": cls_id,
            "Quy_Uoc_Lam_Viec": label_vn,
            "So_Mau": int(len(sub)),
            "Ty_Le_Phan_Tram": round_hu(len(sub) / len(df) * 100, 2),
            "Nu_Gender_1": int((sub["Gender"] == 1).sum()),
            "Nam_Gender_0": int((sub["Gender"] == 0).sum()),
            "CRP_Mean": round(float(sub["C-Reactive Protein (CRP)"].mean()), 2),
            "CRP_Median": round(float(sub["C-Reactive Protein (CRP)"].median()), 2),
            "VitaminD_Mean": round(float(sub["Vitamin D"].mean()), 2),
            "VitaminD_Median": round(float(sub["Vitamin D"].median()), 2),
            "TBFR_Mean": round(float(sub["Total Body Fat Ratio (TBFR) (%)"].mean()), 2),
            "AST_Mean": round(float(sub["Aspartat Aminotransferaz (AST)"].mean()), 2),
            "Ghi_Chu_Doi_Chieu": (
                "Khớp phần Methods Esen et al. (2024, Medicine 103(8), e37258): 67 nữ + 94 nam mã 0 (Abstract/UCI ghi 0=có sỏi; UCI web ghi 320 dòng do tính cả tiêu đề)"
                if cls_id == 0
                else "Khớp phần Methods Esen et al. (2024): 90/157 nữ + 68/162 nam mã 1 = 158 (cùng đoạn Methods lại viết tổng 161; Abstract/UCI ghi 1=đối chứng)"
            ),
        })
    df_label = pd.DataFrame(label_rows)
    label_path = os.path.join(dir_out, "bang_02_doi_chieu_ma_nhan_va_nguon.csv")
    df_label.to_csv(label_path, index=False, encoding="utf-8-sig")
    print(df_label[["Ma_Nhan", "So_Mau", "Nu_Gender_1", "Nam_Gender_0", "CRP_Mean", "VitaminD_Mean"]].to_string(index=False))

    # Kiểm toán TBW bất nhất lớn (|diff| > 1.0) và dòng biên (+1.0)
    diff_tbw = df["Total Body Water (TBW)"] - (df["Extracellular Water (ECW)"] + df["Intracellular Water (ICW)"])
    anom_indices = sorted(df.index[diff_tbw.abs() >= 1.0].tolist())
    bmi_calc = df["Weight"] / ((df["Height"] / 100.0) ** 2)
    bmi_mismatch = int((df["Body Mass Index (BMI)"] - bmi_calc).abs().gt(0.5).sum())
    comorb_sum = df[["Coronary Artery Disease (CAD)", "Hypothyroidism", "Hyperlipidemia", "Diabetes Mellitus (DM)"]].sum(axis=1)
    comorb_mismatch = int((df["Comorbidity"] != comorb_sum).sum())

    tbw_rows = []
    for idx in anom_indices:
        row = df.loc[idx]
        d = float(diff_tbw.loc[idx])
        tbw_rows.append({
            "Loai_Kiem_Toan": "TBW bất nhất lớn (>1.0 L)" if abs(d) > 1.0 else "TBW biên (=1.0 L)",
            "Chi_So_Python_0based": int(idx),
            "Dong_Excel_Thuc_Te": int(idx + 2),
            "Gallstone_Status": int(row[TARGET_COL]),
            "Gender": int(row["Gender"]),
            "TBW": float(row["Total Body Water (TBW)"]),
            "ECW": float(row["Extracellular Water (ECW)"]),
            "ICW": float(row["Intracellular Water (ICW)"]),
            "Chenh_Lech_TBW_tru_ECW_ICW": round(d, 2),
            "Xu_Ly_Chinh": "Giữ nguyên giá trị đo gốc (gắn cờ kiểm toán)",
            "Xu_Ly_Do_Nhay": (
                "Gán NaN 4 cột nước & điền median trong từng fold Train"
                if idx in TBW_ANOMALY_INDICES
                else "Giữ nguyên (lệch nhỏ mức làm tròn 1.0 L)"
            ),
        })
    # Bổ sung dòng ghi nhận Obesity 1954.0, BMI lệch, Comorbidity lệch
    tbw_rows.append({
        "Loai_Kiem_Toan": "Obesity (%) lỗi nhập liệu",
        "Chi_So_Python_0based": 239,
        "Dong_Excel_Thuc_Te": 241,
        "Gallstone_Status": int(df.loc[239, TARGET_COL]),
        "Gender": int(df.loc[239, "Gender"]),
        "TBW": np.nan, "ECW": np.nan, "ICW": np.nan,
        "Chenh_Lech_TBW_tru_ECW_ICW": float(df.loc[239, "Obesity (%)"]),
        "Xu_Ly_Chinh": "Đã loại toàn bộ cột Obesity (%) khỏi 32 biến",
        "Xu_Ly_Do_Nhay": "Đã loại",
    })
    tbw_rows.append({
        "Loai_Kiem_Toan": f"BMI lệch >0.5 ({bmi_mismatch} dòng) | Comorbidity lệch ({comorb_mismatch}/{len(df)} dòng)",
        "Chi_So_Python_0based": -1,
        "Dong_Excel_Thuc_Te": -1,
        "Gallstone_Status": -1,
        "Gender": -1,
        "TBW": np.nan, "ECW": np.nan, "ICW": np.nan,
        "Chenh_Lech_TBW_tru_ECW_ICW": np.nan,
        "Xu_Ly_Chinh": "Đã loại cả BMI và Comorbidity khỏi 32 biến",
        "Xu_Ly_Do_Nhay": "Đã loại",
    })
    # Bổ sung các cờ kiểm toán bổ sung (KHÔNG xóa/sửa dữ liệu gốc)
    lm_tbfr_corr = float(df["Total Body Fat Ratio (TBFR) (%)"].corr(df["Lean Mass (LM) (%)"]))
    lm_diff = (df["Total Body Fat Ratio (TBFR) (%)"] + df["Lean Mass (LM) (%)"] - 100.0).abs()
    lm_n_gt05 = int((lm_diff > 0.5).sum())
    lm_max_idx = int(lm_diff.idxmax())
    lm_max_val = float(lm_diff.loc[lm_max_idx])
    crp0_c0 = int((df.loc[y == 0, "C-Reactive Protein (CRP)"] == 0).sum())
    crp0_c1 = int((df.loc[y == 1, "C-Reactive Protein (CRP)"] == 0).sum())
    for label_a, idx_a, val_a, note_a in [
        ("MM thấp đáng kiểm tra nguồn", int(df["Muscle Mass (MM)"].idxmin()), float(df["Muscle Mass (MM)"].min()), "Giữ nguyên; gắn cờ kiểm tra đơn vị/nhập liệu"),
        ("Triglyceride thấp đáng kiểm tra nguồn", int(df["Triglyceride"].idxmin()), float(df["Triglyceride"].min()), "Giữ nguyên; gắn cờ kiểm tra đơn vị/nhập liệu"),
        ("HDL cao cực trị đáng kiểm tra nguồn", int(df["High Density Lipoprotein (HDL)"].idxmax()), float(df["High Density Lipoprotein (HDL)"].max()), "Giữ nguyên; gắn cờ kiểm tra đơn vị/nhập liệu"),
        (f"CRP = 0 ({crp0_c0}/161 mã 0; {crp0_c1}/158 mã 1)", -1, 0.0, "Giữ nguyên; kiểm tra quy ước ghi nhận 0, không quy là thiếu"),
        (f"LM + TBFR lệch 100% ({lm_n_gt05} dòng > 0.5, r = {lm_tbfr_corr:.4f})", lm_max_idx, round(lm_max_val, 2), "Đã loại LM (gần cộng tuyến với TBFR)"),
    ]:
        tbw_rows.append({
            "Loai_Kiem_Toan": label_a,
            "Chi_So_Python_0based": idx_a,
            "Dong_Excel_Thuc_Te": (idx_a + 2) if idx_a >= 0 else -1,
            "Gallstone_Status": int(df.loc[idx_a, TARGET_COL]) if idx_a >= 0 else -1,
            "Gender": int(df.loc[idx_a, "Gender"]) if idx_a >= 0 else -1,
            "TBW": np.nan, "ECW": np.nan, "ICW": np.nan,
            "Chenh_Lech_TBW_tru_ECW_ICW": val_a,
            "Xu_Ly_Chinh": note_a,
            "Xu_Ly_Do_Nhay": "Giữ nguyên" if idx_a >= 0 and "LM" not in label_a else "—",
        })

    df_anom = pd.DataFrame(tbw_rows)
    anom_path = os.path.join(dir_out, "bang_03_kiem_toan_bat_nhat_TBW_va_bien_hiem.csv")
    df_anom.to_csv(anom_path, index=False, encoding="utf-8-sig")
    print(f"[+] Đã ghi nhận {len(anom_indices)} dòng lệch TBW >= 1.0 L + cờ kiểm tra MM/Trig/HDL/CRP=0/LM-TBFR")
    print(f"[+] BMI lệch >0.5: {bmi_mismatch} dòng | Comorbidity lệch 4 bệnh nền: {comorb_mismatch}/{len(df)} ({comorb_mismatch/len(df)*100:.1f}%)")
    print(f"[+] LM vs TBFR: r = {lm_tbfr_corr:.6f} | {lm_n_gt05} dòng lệch tổng 100 > 0.5 điểm % (max {lm_max_val:.2f} ở idx={lm_max_idx})")

    return df_label, df_anom


def export_eda_before_after(df, locked, dir_out):
    """Bảng 05: Thống kê mô tả trước / sau chuẩn hóa (Train 4:1) cho 10 biến tiêu biểu."""
    y = df[TARGET_COL].astype(int)
    eda_cols = [
        "Age", "Gender", "Hyperlipidemia", "C-Reactive Protein (CRP)", "Vitamin D",
        "Total Body Fat Ratio (TBFR) (%)", "Total Body Water (TBW)",
        "Aspartat Aminotransferaz (AST)", "Glucose", "High Density Lipoprotein (HDL)",
    ]
    X_tr4 = locked["splits"]["4_1"]["X_train_raw"]
    pre4 = build_preprocessor(scale_binary=False)
    Ztr4 = pre4.fit_transform(X_tr4)
    fnames4 = [c.split("__")[-1] for c in pre4.get_feature_names_out()]
    eda_rows = []
    for col in eda_cols:
        s_all = df[col]
        s0, s1 = df.loc[y == 0, col], df.loc[y == 1, col]
        j = fnames4.index(col)
        if col in BINARY_COLS:
            desc0 = f"{int((s0==1).sum())}/{len(s0)} ({(s0==1).mean()*100:.1f}%)"
            desc1 = f"{int((s1==1).sum())}/{len(s1)} ({(s1==1).mean()*100:.1f}%)"
            mm_str = "0 / 1 (nhị phân)"
            scale_note = "Giữ nguyên 0/1"
        else:
            desc0 = f"{s0.median():.2f} [{s0.quantile(0.25):.2f}; {s0.quantile(0.75):.2f}]"
            desc1 = f"{s1.median():.2f} [{s1.quantile(0.25):.2f}; {s1.quantile(0.75):.2f}]"
            mm_str = f"[{s_all.min():.2f}, {s_all.max():.2f}]"
            scale_note = f"TB={Ztr4[:, j].mean():.1e}, ĐLC={Ztr4[:, j].std():.2f}"
        eda_rows.append({
            "Bien": SHORT_VN_NAMES.get(col, col),
            "Loai": "Nhị phân" if col in BINARY_COLS else "Số",
            "Goc_MinMax": mm_str,
            "Ma0_TV_IQR_hoac_TanSuat": desc0,
            "Ma1_TV_IQR_hoac_TanSuat": desc1,
            "Sau_ChuanHoa_Train41": scale_note,
        })
    pd.DataFrame(eda_rows).to_csv(os.path.join(dir_out, "bang_05_thong_ke_mo_ta_truoc_sau_xu_ly.csv"), index=False, encoding="utf-8-sig")


def step3_lock_splits_and_verify_scaling(df, meta, dir_splits, dir_out):
    """Chia phân tầng 3 tỷ lệ với random_state=2006 và kiểm chứng chuẩn hóa chống rò rỉ."""
    print("\n" + "=" * 84)
    print("BƯỚC 3: KHÓA 3 TỶ LỆ CHIA PHÂN TẦNG (SEED = 2006) & KIỂM CHỨNG CHUẨN HÓA")
    print("=" * 84)

    X_all = df[RETAINED_COLS].copy()
    y_all = df[TARGET_COL].astype(int).copy()

    locked = {
        "metadata": {
            **meta,
            "project_title": "Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone",
            "random_state": RANDOM_STATE,
            "target_col": TARGET_COL,
            "class_labels_vn": {0: "Mã 0 (Đối chứng theo Methods)", 1: "Mã 1 (Có sỏi theo Methods)"},
            "dropped_cols": DROPPED_COLS,
            "binary_cols": BINARY_COLS,
            "numeric_cols": NUMERIC_COLS,
            "retained_cols": RETAINED_COLS,
            "skewed_blood_cols": SKEWED_BLOOD_COLS,
            "tbw_anomaly_indices": TBW_ANOMALY_INDICES,
            "tbw_group_cols": TBW_GROUP_COLS,
            "note_scaling": (
                "Cấu hình chính: StandardScaler chỉ fit trên 27 cột số của X_train, "
                "giữ nguyên 5 cột nhị phân 0/1 để tránh phóng đại trọng số biến hiếm Hyperlipidemia (8/319 -> ~6.40 SD)."
            ),
        },
        "splits": {},
    }

    split_ver_rows = []
    rare_rows = []

    for key, cfg in SPLIT_CONFIGS.items():
        X_tr_raw, X_va_raw, y_tr, y_va = train_test_split(
            X_all,
            y_all,
            test_size=cfg["test_size"],
            random_state=RANDOM_STATE,
            stratify=y_all,
        )
        # Xác nhận không giao nhau & đủ 319 mẫu
        assert len(set(X_tr_raw.index).intersection(set(X_va_raw.index))) == 0
        assert len(X_tr_raw) + len(X_va_raw) == len(df)

        # Kiểm chứng bộ tiền xử lý chuẩn (chỉ fit trên Train)
        pre = build_preprocessor(scale_binary=False)
        Xtr_s = pre.fit_transform(X_tr_raw)
        Xva_s = pre.transform(X_va_raw)
        # 5 cột đầu là nhị phân 0/1, 27 cột sau là số chuẩn hóa Z-score
        tr_num = Xtr_s[:, len(BINARY_COLS):]
        va_num = Xva_s[:, len(BINARY_COLS):]
        tr_max_abs_mean = float(np.abs(tr_num.mean(axis=0)).max())
        tr_mean_std = float(tr_num.std(axis=0, ddof=0).mean())
        va_mean_abs_mean = float(np.abs(va_num.mean(axis=0)).mean())

        # Ghi nhận số ca dương tính của các biến nhị phân hiếm
        rare_info = {}
        for bc in BINARY_COLS:
            tr_pos = int(X_tr_raw[bc].sum())
            va_pos = int(X_va_raw[bc].sum())
            tr_pos_y1 = int(((X_tr_raw[bc] == 1) & (y_tr == 1)).sum())
            tr_pos_y0 = int(((X_tr_raw[bc] == 1) & (y_tr == 0)).sum())
            rare_info[bc] = (tr_pos, va_pos)
            rare_rows.append({
                "Ty_Le": cfg["ratio_str"],
                "Vai_Tro": cfg["role"],
                "Bien_Nhi_Phan": bc,
                "Train_Pos": tr_pos,
                "Val_Pos": va_pos,
                "Train_Pos_Lop0": tr_pos_y0,
                "Train_Pos_Lop1": tr_pos_y1,
            })

        # Xuất CSV raw (chưa scale) cho từng tỷ lệ — Stage 2/3 luôn fit scaler trong Pipeline!
        sp_dir = os.path.join(dir_splits, cfg["folder"])
        os.makedirs(sp_dir, exist_ok=True)
        X_tr_raw.to_csv(os.path.join(sp_dir, "X_train_raw_32.csv"), index=True)
        X_va_raw.to_csv(os.path.join(sp_dir, "X_val_raw_32.csv"), index=True)
        y_tr.to_frame(name=TARGET_COL).to_csv(os.path.join(sp_dir, "y_train.csv"), index=True)
        y_va.to_frame(name=TARGET_COL).to_csv(os.path.join(sp_dir, "y_val.csv"), index=True)

        # Xuất kèm bản đã chuẩn hóa 27 cột số để tiện kiểm tra trực quan
        cols_out = BINARY_COLS + NUMERIC_COLS
        pd.DataFrame(Xtr_s, index=X_tr_raw.index, columns=cols_out).to_csv(
            os.path.join(sp_dir, "X_train_scaled_27num.csv"), index=True
        )
        pd.DataFrame(Xva_s, index=X_va_raw.index, columns=cols_out).to_csv(
            os.path.join(sp_dir, "X_val_scaled_27num.csv"), index=True
        )

        locked["splits"][key] = {
            "ratio_str": cfg["ratio_str"],
            "role": cfg["role"],
            "X_train_raw": X_tr_raw,
            "X_val_raw": X_va_raw,
            "y_train": y_tr,
            "y_val": y_va,
            "train_indices": X_tr_raw.index.tolist(),
            "val_indices": X_va_raw.index.tolist(),
            "train_class_counts": {int(k): int(v) for k, v in y_tr.value_counts().sort_index().items()},
            "val_class_counts": {int(k): int(v) for k, v in y_va.value_counts().sort_index().items()},
            "rare_counts": rare_info,
        }

        split_ver_rows.append({
            "Ty_Le": cfg["ratio_str"],
            "Vai_Tro": cfg["role"],
            "Train_N": int(len(X_tr_raw)),
            "Train_Lop0": int((y_tr == 0).sum()),
            "Train_Lop1": int((y_tr == 1).sum()),
            "Val_N": int(len(X_va_raw)),
            "Val_Lop0": int((y_va == 0).sum()),
            "Val_Lop1": int((y_va == 1).sum()),
            "Train_MaxAbsMean_27num": f"{tr_max_abs_mean:.2e}",
            "Train_MeanStd_27num": round(tr_mean_std, 4),
            "Val_MeanAbsMean_27num": round(va_mean_abs_mean, 4),
            "Hyperlipidemia_Train_Val": f"{rare_info['Hyperlipidemia'][0]}/{rare_info['Hyperlipidemia'][1]}",
        })

        print(f"  - {cfg['ratio_str']} ({cfg['role']:7s}): Train={len(X_tr_raw)} ({(y_tr==0).sum()}/{(y_tr==1).sum()}) | "
              f"Val={len(X_va_raw)} ({(y_va==0).sum()}/{(y_va==1).sum()}) | "
              f"Max|Mean|_Tr={tr_max_abs_mean:.1e} | Mean|Mean|_Va={va_mean_abs_mean:.4f} | "
              f"Hyperlipidemia={rare_info['Hyperlipidemia'][0]}/{rare_info['Hyperlipidemia'][1]}")

    pkl_path = os.path.join(dir_splits, "data_locked.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(locked, f)

    df_ver = pd.DataFrame(split_ver_rows)
    df_ver.to_csv(os.path.join(dir_out, "bang_04_kiem_chung_chuan_hoa_3_ty_le.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(rare_rows).to_csv(
        os.path.join(dir_out, "bang_05_phan_bo_bien_nhi_phan_qua_3_ty_le.csv"), index=False, encoding="utf-8-sig"
    )
    print(f"[+] Đã khóa bộ chia chuẩn tại: {pkl_path}")
    return locked, df_ver


def step4_visualizations(df, df_audit, locked, dir_out):
    """Xuất 3 biểu đồ 300 DPI chuẩn học thuật tiếng Việt cho Mục 2.1."""
    print("\n" + "=" * 84)
    print("BƯỚC 4: XUẤT 3 BIỂU ĐỒ TRỰC QUAN MỤC 2.1 (300 DPI)")
    print("=" * 84)

    y = df[TARGET_COL].astype(int)

    # ------------------------------------------------------------------
    # Biểu đồ 1: Phân bố 2 lớp nhãn & 3 dấu hiệu sinh học đặc trưng
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 5.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 1.1, 1.1, 1.1], wspace=0.30)

    ax0 = fig.add_subplot(gs[0])
    counts = y.value_counts().sort_index()
    bars = ax0.bar(
        ["Mã 0\n(Đối chứng)", "Mã 1\n(Có sỏi)"],
        counts.values,
        color=[PALETTE_2[0], PALETTE_2[1]],
        edgecolor="white",
        linewidth=1.2,
        width=0.58,
    )
    for b in bars:
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 4, f"{int(h)} mẫu\n({h/len(df)*100:.1f}%)",
                 ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=NAVY)
    ax0.set_ylim(0, 200)
    ax0.axhline(len(df) / 2, color="#64748b", linestyle="--", linewidth=1.1, label="Mức cân bằng (159.5)")
    ax0.set_title("Phân bố 2 lớp nhãn (N = 319)", fontsize=11.5, fontweight="bold", pad=10, color=NAVY)
    ax0.set_ylabel("Số lượng bệnh nhân", fontsize=10, fontweight="bold")
    ax0.legend(loc="lower center", fontsize=8.5, frameon=True)
    ax0.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=ax0)

    bio_specs = [
        ("C-Reactive Protein (CRP)", "Chỉ số viêm CRP (mg/L)", True),
        ("Vitamin D", "Vitamin D (ng/mL)", False),
        ("Total Body Fat Ratio (TBFR) (%)", "Tỷ lệ mỡ cơ thể TBFR (%)", False),
    ]
    for i, (col, title, use_log1p) in enumerate(bio_specs, start=1):
        ax = fig.add_subplot(gs[i])
        vals = np.log1p(df[col]) if use_log1p else df[col]
        plot_df = pd.DataFrame({"val": vals, "Nhãn": y.map({0: "Mã 0 (Đối chứng)", 1: "Mã 1 (Có sỏi)"})})
        sns.boxplot(
            data=plot_df, x="Nhãn", y="val", hue="Nhãn", legend=False,
            palette={"Mã 0 (Đối chứng)": PALETTE_2[0], "Mã 1 (Có sỏi)": PALETTE_2[1]},
            width=0.5, linewidth=1.1, fliersize=3, ax=ax,
        )
        m0 = df.loc[y == 0, col].mean()
        m1 = df.loc[y == 1, col].mean()
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color=NAVY)
        ax.set_xlabel(f"TB: {m0:.2f} vs. {m1:.2f}", fontsize=9.2, color="#334155")
        ax.set_ylabel("log(1 + CRP)" if use_log1p else "Giá trị đo", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        sns.despine(ax=ax)

    fig.suptitle(
        "CÂN BẰNG 2 LỚP NHÃN VÀ ĐỐI CHIẾU ĐẶC TRƯNG SINH HỌC (BỘ GALLSTONE — UCI #1150)",
        fontsize=13, fontweight="bold", y=1.03, color=NAVY,
    )
    p1 = os.path.join(dir_out, "01_phan_bo_nhan_va_dac_trung_sinh_hoc.png")
    fig.savefig(p1, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất: {p1}")

    # ------------------------------------------------------------------
    # Biểu đồ 2: Ma trận tương quan nhóm biến chính & Top 15 AUC đơn biến
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(17.0, 6.8), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.62})

    top_feats = (
        df_audit[df_audit["Quyet_Dinh"] == "GIỮ"]
        .sort_values("Sym_ROC_AUC_DonBien", ascending=False)
        .head(12)["Ten_Cot_Goc"]
        .tolist()
    )
    corr_mat = df[top_feats].rename(columns=SHORT_VN_NAMES).corr()
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    sns.heatmap(
        corr_mat, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        vmin=-1, vmax=1, center=0, square=True, linewidths=0.6,
        annot_kws={"size": 7.5}, cbar_kws={"shrink": 0.76, "pad": 0.03, "label": "Tương quan Pearson (r)"},
        ax=axL,
    )
    axL.set_title("Tương quan cặp giữa 12 thuộc tính\nphân tách mạnh nhất (gồm chỉ số BIA & máu)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    axL.set_xticklabels(axL.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor", fontsize=8.3)
    axL.tick_params(axis="y", rotation=0, labelsize=8.3)

    top15 = (
        df_audit[df_audit["Quyet_Dinh"] == "GIỮ"]
        .sort_values("Sym_ROC_AUC_DonBien", ascending=False)
        .head(15)
        .iloc[::-1]
    )
    colors_bar = [PALETTE_2[1] if v >= 0.65 else ("#0f766e" if v >= 0.60 else "#64748b") for v in top15["Sym_ROC_AUC_DonBien"]]
    bars = axR.barh(top15["Ten_Tieng_Viet"], top15["Sym_ROC_AUC_DonBien"], color=colors_bar, edgecolor="white", height=0.68)
    for b in bars:
        w = b.get_width()
        axR.text(w + 0.006, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.7, fontweight="bold", color=NAVY)
    axR.axvline(0.5, color="#475569", linestyle="--", linewidth=1.0, label="Ngẫu nhiên (0.50)")
    axR.set_xlim(0.45, 0.89)
    axR.set_xlabel("ROC-AUC đơn biến đối xứng max(AUC, 1 − AUC)", fontsize=10, fontweight="bold")
    axR.set_title("Top 15 thuộc tính phân tách đơn biến\n(Cao nhất 0.791 → không có biến rò rỉ nhãn)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    axR.legend(loc="lower right", fontsize=8.8)
    axR.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    p2 = os.path.join(dir_out, "02_ma_tran_tuong_quan_va_phan_tich_don_bien.png")
    fig.savefig(p2, bbox_inches="tight", pad_inches=0.25, dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất: {p2}")

    # ------------------------------------------------------------------
    # Biểu đồ 3: Kiểm chứng 3 tỷ lệ chia phân tầng & Độ lệch phải 6 xét nghiệm máu
    # ------------------------------------------------------------------
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(16.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.52})

    labels_sp = []
    tr0, tr1, va0, va1 = [], [], [], []
    for k in ("4_1", "7_3", "6_4"):
        sp = locked["splits"][k]
        labels_sp.append(f"{sp['ratio_str']}\n({sp['role']})")
        tr0.append(sp["train_class_counts"][0])
        tr1.append(sp["train_class_counts"][1])
        va0.append(sp["val_class_counts"][0])
        va1.append(sp["val_class_counts"][1])

    x = np.arange(3)
    w = 0.34
    axL.bar(x - w / 2, tr0, w, color=PALETTE_2[0], label="Train — Mã 0 (Đối chứng)")
    axL.bar(x - w / 2, tr1, w, bottom=tr0, color="#14b8a6", label="Train — Mã 1 (Có sỏi)")
    axL.bar(x + w / 2, va0, w, color="#991b1b", label="Val — Mã 0 (Đối chứng)")
    axL.bar(x + w / 2, va1, w, bottom=va0, color="#f87171", label="Val — Mã 1 (Có sỏi)")
    for i in range(3):
        axL.text(x[i] - w / 2, tr0[i] / 2, f"{tr0[i]}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        axL.text(x[i] - w / 2, tr0[i] + tr1[i] / 2, f"{tr1[i]}", ha="center", va="center", color="white", fontsize=8.8, fontweight="bold")
        axL.text(x[i] + w / 2, va0[i] / 2, f"{va0[i]}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        axL.text(x[i] + w / 2, va0[i] + va1[i] / 2, f"{va1[i]}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        axL.text(x[i] - w / 2, tr0[i] + tr1[i] + 5, f"Tr={tr0[i]+tr1[i]}", ha="center", fontsize=8.2, color=NAVY, fontweight="bold")
        axL.text(x[i] + w / 2, va0[i] + va1[i] + 5, f"Va={va0[i]+va1[i]}", ha="center", fontsize=8.2, color="#991b1b", fontweight="bold")
    axL.set_xticks(x)
    axL.set_xticklabels(labels_sp, fontsize=9.8, fontweight="bold")
    axL.set_ylim(0, 310)
    axL.set_ylabel("Số lượng mẫu (stratify = y, seed = 2006)", fontsize=9.8, fontweight="bold")
    axL.set_title("Kiểm chứng chia phân tầng 3 tỷ lệ\n(4:1 là kịch bản chính; 7:3, 6:4 là độ nhạy)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    axL.legend(loc="upper right", fontsize=8.2, ncol=1, frameon=True)
    axL.grid(axis="y", linestyle=":", alpha=0.5)
    sns.despine(ax=axL)

    skew_df = df_audit[df_audit["Ten_Cot_Goc"].isin(NUMERIC_COLS)].sort_values("Skewness", ascending=False).head(10).iloc[::-1]
    bar_cols = [AMBER if c in SKEWED_BLOOD_COLS else "#64748b" for c in skew_df["Ten_Cot_Goc"]]
    bars = axR.barh(skew_df["Ten_Tieng_Viet"], skew_df["Skewness"], color=bar_cols, edgecolor="white", height=0.66)
    for b in bars:
        val = b.get_width()
        axR.text(val + 0.12, b.get_y() + b.get_height() / 2, f"{val:+.2f}", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    axR.axvline(2.0, color=AMBER, linestyle="--", linewidth=1.1, label="Ngưỡng lệch phải mạnh (2.0)")
    axR.set_xlim(0, 8.6)
    axR.set_xlabel("Hệ số bất đối xứng (Skewness)", fontsize=10, fontweight="bold")
    axR.set_title("Top 10 biến số lệch phải mạnh nhất\n(6 xét nghiệm màu hổ phách → khảo sát Yeo–Johnson cho NB)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    axR.legend(loc="lower right", fontsize=8.5)
    axR.grid(axis="x", linestyle=":", alpha=0.5)
    sns.despine(ax=axR)

    p3 = os.path.join(dir_out, "03_kiem_chung_3_ty_le_chia_tap_va_bien_lech.png")
    fig.savefig(p3, bbox_inches="tight", pad_inches=0.22, dpi=300)
    plt.close(fig)
    print(f"[+] Đã xuất: {p3}")


def main():
    log_environment_info()
    code_root, work_dir, dir_raw, dir_splits, dir_out = get_paths()
    raw_file = find_raw_data_file(code_root, work_dir)
    df, meta = load_raw_dataframe(raw_file)
    df_audit = step1_audit_and_extract(df, meta, dir_raw, dir_out)
    step2_verify_labels_and_anomalies(df, dir_out)
    locked, _ = step3_lock_splits_and_verify_scaling(df, meta, dir_splits, dir_out)
    export_eda_before_after(df, locked, dir_out)
    step4_visualizations(df, df_audit, locked, dir_out)
    print("\n" + "=" * 84)
    print("HOÀN TẤT GIAI ĐOẠN 1 (MỤC 2.1) — DỮ LIỆU ĐÃ KHÓA SẠCH VỚI RANDOM_STATE = 2006")
    print("=" * 84)


if __name__ == "__main__":
    main()
