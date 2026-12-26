# -*- coding: utf-8 -*-
"""
================================================================================
BỘ 10 KIỂM ĐỊNH KỸ THUẬT BẮT BUỘC — BÀI TẬP LỚN (MỤC 2.1 – 2.4c)
Dự án: Nhóm 20 — Gallstone Dataset (UCI #1150)
================================================================================
"""

import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB_DIR = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom")
SRC_DIR = os.path.join(SUB_DIR, "04_Tep_Nguon_Source_Code", "src")
VAULT_DIR = os.path.join(ROOT, "02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu")
sys.path.insert(0, SRC_DIR)

from PhamNgocHuan_20_data_loader_unified import (
    BINARY_COLS,
    EXPECTED_RAW_SHAPE,
    EXPECTED_XLSX_SHA256,
    NUMERIC_COLS,
    PCA_REG_COMPONENTS,
    RANDOM_STATE,
    RETAINED_COLS,
    SPLIT_CONFIGS,
    TARGET_COL,
    build_preprocessor,
    find_raw_data_file,
    load_raw_dataframe,
    load_raw_split,
)
from PhamNgocHuan_20_stage4_1_oof_target_Khoi import generate_oof_and_test_targets

warnings.filterwarnings("ignore")


def check_1_schema_and_sha256():
    raw_path = find_raw_data_file(os.path.dirname(SRC_DIR), VAULT_DIR)
    df, meta = load_raw_dataframe(raw_path)
    assert tuple(meta["raw_shape"]) == EXPECTED_RAW_SHAPE
    assert meta["missing_total"] == 0 and meta["duplicates_total"] == 0 and meta["n_formulas"] == 0
    assert meta["xlsx_sha256"] == EXPECTED_XLSX_SHA256
    assert len(BINARY_COLS) == 5 and len(NUMERIC_COLS) == 27 and len(RETAINED_COLS) == 32
    y = df[TARGET_COL].astype(int)
    assert int((y == 0).sum()) == 161 and int((y == 1).sum()) == 158
    print("[PASS 01/10] Schema 319x39, 32 biến giữ lại, 0 missing/dup/formula, SHA-256 & nhãn 161/158 khớp 100%.")


def check_2_disjoint_splits():
    for _, cfg in SPLIT_CONFIGS.items():
        Xtr, Xva, ytr, yva, tr_i, va_i = load_raw_split(cfg["ratio_str"], work_dir=VAULT_DIR)
        assert len(set(tr_i).intersection(set(va_i))) == 0
        assert len(tr_i) + len(va_i) == 319
        assert len(tr_i) == cfg["train_n"] and len(va_i) == cfg["val_n"]
        assert Xtr.shape[1] == 32 and Xva.shape[1] == 32
    print("[PASS 02/10] Cả 3 tỷ lệ chia (4:1, 7:3, 6:4) không giao nhau, đủ đúng 319 mẫu & 32 cột.")


def check_3_empirical_anti_leakage():
    Xtr, Xva, ytr, _, _, _ = load_raw_split("4:1", work_dir=VAULT_DIR)
    pre = build_preprocessor(scale_binary=False)
    Ztr = pre.fit_transform(Xtr)
    Zva = pre.transform(Xva)
    assert np.abs(Ztr[:, 5:].mean(axis=0)).max() < 1e-12
    assert np.abs(Zva[:, 5:].mean(axis=0)).mean() > 0.01
    print("[PASS 03/10] Chống rò rỉ Scaler: Mean|Train| < 1e-12, Mean|Val| > 0.01.")


def check_4_finite_cls():
    res_dir = os.path.join(VAULT_DIR, "data_processed", "stage3_results")
    for fn in ("knn_results.pkl", "nb_logistic_results.pkl", "svm_baselines_results.pkl"):
        with open(os.path.join(res_dir, fn), "rb") as f:
            pkg = pickle.load(f)
        for k, v in pkg.items():
            if k.startswith("predictions"):
                for item in v.values():
                    if "y_score" in item:
                        assert np.all(np.isfinite(item["y_score"]))
                    if "y_pred" in item:
                        assert np.all(np.isin(item["y_pred"], [0, 1]))
    print("[PASS 04/10] Mọi dự đoán (0/1) và điểm score/probability phân loại đều hữu hạn.")


def check_5_pca_and_kpca():
    with open(os.path.join(VAULT_DIR, "data_processed", "stage2_dimred", "pca_sparsepca_results.pkl"), "rb") as f:
        pca_pkg = pickle.load(f)
    for k, item in pca_pkg["pca"].items():
        assert float(np.sum(item["evr_85"])) >= 0.85
        assert item["Z_val_85"].shape[1] == item["n_pc_85"]

    with open(os.path.join(VAULT_DIR, "data_processed", "stage2_dimred", "kpca_results.pkl"), "rb") as f:
        kpca_pkg = pickle.load(f)
    assert kpca_pkg["n_components"] == 10
    for k, item in kpca_pkg["splits"].items():
        assert item["k85_cosine"] == 10 and float(item["evr10_cosine"]) >= 85.0
        for km in ("cosine", "rbf", "poly"):
            assert item[f"Z_train_{km}"].shape[1] == 10 and item[f"Z_val_{km}"].shape[1] == 10
            assert np.all(np.isfinite(item[f"Z_train_{km}"])) and np.all(np.isfinite(item[f"Z_val_{km}"]))
    print("[PASS 05/10] PCA >= 85% (10D); Kernel PCA (Cosine/RBF/Poly) 10D hữu hạn, Cosine EVR10 >= 85%.")


def check_6_confusion_matrix_sums():
    df_45 = pd.read_csv(os.path.join(VAULT_DIR, "outputs_tables_figures", "muc_2_4d_tong_hop_4_mo_hinh", "bang_01_tong_hop_45_cau_hinh_day_du.csv"))
    assert len(df_45) == 45
    exp = {"4:1": (64, 32, 32), "7:3": (96, 48, 48), "6:4": (128, 65, 63)}
    for _, r in df_45.iterrows():
        n_tot, n0, n1 = exp[r["Ty_Le"]]
        assert int(r["TP"] + r["FP"] + r["TN"] + r["FN"]) == n_tot
        assert int(r["TN"] + r["FP"]) == n0 and int(r["TP"] + r["FN"]) == n1
        assert abs(r["Acc"] - (r["TP"] + r["TN"]) / n_tot) < 1e-4
    print("[PASS 06/10] Đủ 45 cấu hình phân loại; mọi ma trận nhầm lẫn cộng khớp 100%.")


def check_7_reproducibility_seed():
    Xtr1, Xva1, ytr1, _, idx_tr1, idx_va1 = load_raw_split("4:1", work_dir=VAULT_DIR)
    df, _ = load_raw_dataframe(find_raw_data_file(os.path.dirname(SRC_DIR), VAULT_DIR))
    from sklearn.model_selection import train_test_split
    Xtr2, Xva2, ytr2, _ = train_test_split(df[RETAINED_COLS], df[TARGET_COL].astype(int), test_size=0.20, random_state=RANDOM_STATE, stratify=df[TARGET_COL].astype(int))
    assert list(idx_tr1) == list(Xtr2.index) and list(idx_va1) == list(Xva2.index)
    p1 = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression(C=5.0, max_iter=2000))]).fit(Xtr1, ytr1)
    p2 = Pipeline([("pre", build_preprocessor()), ("clf", LogisticRegression(C=5.0, max_iter=2000))]).fit(Xtr2, ytr2)
    assert np.allclose(p1.predict_proba(Xva1), p2.predict_proba(Xva2))
    print("[PASS 07/10] Tái lập tất định 100% với random_state = 2006.")


def check_8_submission_cleanliness(strict_final=False):
    forbidden_ext = (".csv", ".xlsx", ".xls", ".zip", ".pkl", ".parquet")
    data_leaks = [
        os.path.join(dp, fn)
        for dp, _, fns in os.walk(SUB_DIR)
        for fn in fns
        if fn.lower().endswith(forbidden_ext)
    ]
    assert not data_leaks, f"Phát hiện tệp dữ liệu cấm: {data_leaks}"

    src_root = os.path.join(SUB_DIR, "04_Tep_Nguon_Source_Code")
    bad_files = [
        os.path.join(dp, fn)
        for dp, _, fns in os.walk(src_root)
        for fn in fns
        if "lda" in fn.lower()
    ]
    assert not bad_files, f"Còn tệp LDA cũ: {bad_files}"
    pycache_dirs = [dp for dp, dns, _ in os.walk(src_root) if "__pycache__" in dns]
    assert not pycache_dirs, f"Còn __pycache__: {pycache_dirs}"

    for req in ("requirements.txt",):
        assert os.path.isfile(os.path.join(src_root, req)), f"Thiếu {req} trong 04_Tep_Nguon_Source_Code/"
    with open(os.path.join(src_root, "requirements.txt"), "r", encoding="utf-8") as rf:
        req_txt = rf.read()
    assert "jupyter==5.9.1" not in req_txt, "requirements.txt còn lỗi jupyter==5.9.1"
    assert "jupyter==1.1.1" in req_txt, "requirements.txt thiếu jupyter==1.1.1"
    assert "jupyter-core==5.9.1" in req_txt, "requirements.txt thiếu jupyter-core==5.9.1"
    assert "Python >= 3.12" in req_txt, "requirements.txt chưa ghi Python >= 3.12"
    total_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(src_root)
        for fn in fns
    )
    mb = total_bytes / (1024 * 1024)
    assert mb < 5.0, f"04_Tep_Nguon_Source_Code vượt 5 MiB: {mb:.2f} MiB"
    if strict_final:
        for req in [
            r"01_Ban_Bao_Cao_Report\PhamNgocHuan_20_report.pdf",
            r"02_Ban_Trinh_Chieu_Slide\PhamNgocHuan_20_presentation.pptx",
            r"02_Ban_Trinh_Chieu_Slide\PhamNgocHuan_20_presentation.pdf",
            r"03_File_Van_Ban_Readme\PhamNgocHuan_20_readme.txt",
            r"03_File_Van_Ban_Readme\PhamNgocHuan_20_readme.md",
        ]:
            fp = os.path.join(SUB_DIR, req)
            assert os.path.isfile(fp) and os.path.getsize(fp) > 1000, f"Thiếu hoặc rỗng: {fp}"
    print(f"[PASS 08/10] Gói nộp sạch 0 dữ liệu cấm, 0 LDA, 0 __pycache__ | Mã nguồn = {mb:.2f} MiB (< 5 MiB).")


def check_9_oof_anti_leakage():
    with open(os.path.join(VAULT_DIR, "data_processed", "stage4_regression", "oof_targets.pkl"), "rb") as f:
        tpkg = pickle.load(f)
    for rt in ("4:1", "7:3", "6:4"):
        item = tpkg[rt]
        assert np.all(np.isfinite(item["y_prob_tr"])) and np.all(np.isfinite(item["y_prob_te"]))
        assert np.all((item["y_prob_tr"] >= 0.0) & (item["y_prob_tr"] <= 1.0))
        assert np.all((item["y_prob_te"] >= 0.0) & (item["y_prob_te"] <= 1.0))
    # Kiểm chứng thực nghiệm: generate_oof_and_test_targets không nhận y_te => bất biến 100% với y_te
    Xtr, Xte, ytr, _, _, _ = load_raw_split("4:1", work_dir=VAULT_DIR)
    re_t = generate_oof_and_test_targets(Xtr, ytr, Xte, seed=RANDOM_STATE)
    assert np.allclose(re_t["y_prob_te"], tpkg["4:1"]["y_prob_te"])
    assert np.allclose(re_t["y_prob_tr"], tpkg["4:1"]["y_prob_tr"])
    print("[PASS 09/10] Mục 2.4(c) OOF target hữu hạn trong [0, 1], không chạm nhãn Test, tái lập tuyệt đối.")


def check_10_regression_outputs():
    base = os.path.join(VAULT_DIR, "outputs_tables_figures")
    df18 = pd.read_csv(os.path.join(base, "muc_2_4c_tong_hop_hoi_quy", "bang_01_tong_hop_18_cau_hinh_hoi_quy.csv"))
    dfdum = pd.read_csv(os.path.join(base, "muc_2_4c_hoi_quy_svr", "bang_02_doi_chung_Dummy_Regressor.csv"))
    dfncv = pd.read_csv(os.path.join(base, "muc_2_4c_tong_hop_hoi_quy", "bang_03_nested_cv_5x5_hoi_quy.csv"))
    assert len(df18) == 18, f"Số cấu hình hồi quy chính != 18 ({len(df18)})"
    assert len(dfdum[dfdum["Thang_Muc_Tieu"] == "prob"]) == 3
    assert len(dfncv) == 6
    df_conv = pd.read_csv(os.path.join(base, "muc_2_4c_hoi_quy_svr", "bang_04_kiem_toan_hoi_tu_SVR.csv"))
    df_s278 = pd.read_csv(os.path.join(base, "muc_2_4c_tong_hop_hoi_quy", "bang_08_do_nhay_bo_dong_278_4_1.csv"))
    df_foldb = pd.read_csv(os.path.join(base, "muc_2_4c_tong_hop_hoi_quy", "bang_09_nhat_ky_outer_fold_nested_cv_hoi_quy_goiB.csv"))
    df_swap = pd.read_csv(os.path.join(base, "muc_2_4d_tong_hop_4_mo_hinh", "bang_09_hoan_doi_lop_duong_0_vs_1_4_1.csv"))
    assert len(df_conv) == 1 and len(df_s278) == 6 and len(df_foldb) == 30 and len(df_swap) == 2
    df_ext = pd.read_csv(os.path.join(base, "muc_2_4c_tong_hop_hoi_quy", "bang_05_doi_chieu_thang_prob_vs_logit_va_kpca11.csv"))
    logit_oob = df_ext[df_ext["Thang_Muc_Tieu"] == "logit"]["OOB_Count"].astype(str)
    assert (logit_oob == "N/A").all() or logit_oob.isna().all(), f"OOB logit phải là N/A, gặp: {logit_oob.unique()}"
    assert (df18[df18["Khong_Gian"] == "pca11"]["So_Chieu"] == PCA_REG_COMPONENTS).all()
    num_cols = ["Test_R2", "Test_RMSE", "Test_MAE", "Spearman_Rho", "RT_ROC_AUC"]
    assert np.all(np.isfinite(df18[num_cols].values))
    assert np.all(np.isfinite(dfncv[["NestedCV_R2_Mean", "NestedCV_RMSE_Mean", "NestedCV_RT_AUC_Mean"]].values))
    print("[PASS 10/10] Đủ 18 cấu hình hồi quy + 3 Dummy + 6 Nested CV 5×5 (Gói B, 30 outer-fold logs) + kiểm toán hội tụ SVR + độ nhạy dòng 278 + hoán đổi lớp 0/1; 0 NaN/Inf.")


if __name__ == "__main__":
    strict = "--final" in sys.argv
    print("=" * 84)
    print("CHẠY 10 KIỂM ĐỊNH KỸ THUẬT BẮT BUỘC — BÀI TẬP LỚN (MỤC 2.1 – 2.4c · GALLSTONE UCI #1150)")
    print("=" * 84)
    check_1_schema_and_sha256()
    check_2_disjoint_splits()
    check_3_empirical_anti_leakage()
    check_4_finite_cls()
    check_5_pca_and_kpca()
    check_6_confusion_matrix_sums()
    check_7_reproducibility_seed()
    check_8_submission_cleanliness(strict_final=strict)
    check_9_oof_anti_leakage()
    check_10_regression_outputs()
    print("=" * 84)
    print("TẤT CẢ 10/10 KIỂM ĐỊNH ĐỀU PASS!")
    print("=" * 84)
