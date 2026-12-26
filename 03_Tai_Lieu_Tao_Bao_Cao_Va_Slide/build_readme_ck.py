# -*- coding: utf-8 -*-
"""
================================================================================
SINH HAI TỆP README ĐỒNG BỘ CHO BÀI TẬP LỚN HỌC MÁY (MỤC 2.1 – 2.4c, NHÓM 20)
Đề tài: Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm
        trên bộ dữ liệu UCI Gallstone
  1. PhamNgocHuan_20_readme.txt : UTF-8 có dấu, mọi dòng <= 82 ký tự, bảng ASCII chuẩn
  2. PhamNgocHuan_20_readme.md  : Markdown rõ ràng, đồng bộ số liệu ROUND_HALF_UP
================================================================================
"""

from decimal import Decimal, ROUND_HALF_UP
import os
import sys
import unicodedata

import pandas as pd
import pymupdf

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_TAB = os.path.join(ROOT, "02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu", "outputs_tables_figures")
SUB_DIR = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom")
REPORT_PDF = os.path.join(SUB_DIR, "01_Ban_Bao_Cao_Report", "PhamNgocHuan_20_report.pdf")
SRC_ROOT = os.path.join(SUB_DIR, "04_Tep_Nguon_Source_Code")
OUT_DIR = os.path.join(SUB_DIR, "03_File_Van_Ban_Readme")
os.makedirs(OUT_DIR, exist_ok=True)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", str(s))


def fnum(val, d: int = 4, signed: bool = False) -> str:
    q = Decimal("1") if d == 0 else Decimal("1." + "0" * d)
    dv = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if dv == 0:
        dv = abs(dv)
    if signed:
        return f"+{dv}" if dv >= 0 else f"{dv}"
    return f"{dv}"


def get_src_mib() -> float:
    total = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(SRC_ROOT)
        for fn in fns
        if "__pycache__" not in dp and not fn.endswith(".pyc")
    )
    return total / (1024 * 1024)


def get_report_pages() -> int:
    with pymupdf.open(REPORT_PDF) as doc:
        return len(doc)


def make_ascii_table(headers, rows, aligns=None, indent="  ") -> str:
    headers = [nfc(h) for h in headers]
    rows = [[nfc(c) for c in r] for r in rows]
    ncols = len(headers)
    if aligns is None:
        aligns = ["<"] * ncols
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(ncols)]

    border = indent + "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def fmt_row(cells):
        parts = []
        for i, c in enumerate(cells):
            al = aligns[i]
            w = widths[i]
            if al == ">":
                parts.append(f" {c:>{w}} ")
            elif al == "^":
                parts.append(f" {c:^{w}} ")
            else:
                parts.append(f" {c:<{w}} ")
        return indent + "|" + "|".join(parts) + "|"

    out_lines = [border, fmt_row(headers), border]
    for r in rows:
        out_lines.append(fmt_row(r))
    out_lines.append(border)

    expected = len(border)
    for ln in out_lines:
        assert len(ln) == expected, f"ASCII table misaligned: {len(ln)} != {expected}: {ln!r}"
        assert len(ln) <= 82, f"ASCII table exceeds 82 chars ({len(ln)}): {ln!r}"
    return "\n".join(out_lines)


def main():
    pca_s = pd.read_csv(os.path.join(OUT_TAB, "muc_2_2_giam_chieu_pca_kpca/bang_01_tong_hop_pca_va_do_nhay_32scale.csv"))
    kp_s = pd.read_csv(os.path.join(OUT_TAB, "muc_2_2_giam_chieu_pca_kpca/bang_05_so_sanh_nhan_kernel_pca.csv"))
    sig_df = pd.read_csv(os.path.join(OUT_TAB, "muc_2_2_giam_chieu_pca_kpca/bang_07_kiem_chung_pho_kernel_sigmoid.csv"))
    km_ev = pd.read_csv(os.path.join(OUT_TAB, "muc_2_3_phan_cum_kmeans/bang_02_danh_gia_kmeans_k2_doi_chieu_nhan.csv"))
    d45 = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4d_tong_hop_4_mo_hinh/bang_01_tong_hop_45_cau_hinh_day_du.csv"))
    cls_ncv = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4d_tong_hop_4_mo_hinh/bang_03_nested_cv_5x5.csv"))
    cls_stat = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4d_tong_hop_4_mo_hinh/bang_04_kiem_dinh_bootstrap_va_mcnemar.csv"))
    cls_swap = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4d_tong_hop_4_mo_hinh/bang_09_hoan_doi_lop_duong_0_vs_1_4_1.csv"))
    reg_18 = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tong_hop_hoi_quy/bang_01_tong_hop_18_cau_hinh_hoi_quy.csv"))
    reg_ncv = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tong_hop_hoi_quy/bang_03_nested_cv_5x5_hoi_quy.csv"))
    reg_boot = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tong_hop_hoi_quy/bang_04_kiem_dinh_bootstrap_6_cap_hoi_quy.csv"))
    reg_ext = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tong_hop_hoi_quy/bang_05_doi_chieu_thang_prob_vs_logit_va_kpca11.csv"))
    reg_278 = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tong_hop_hoi_quy/bang_08_do_nhay_bo_dong_278_4_1.csv"))
    reg_folds = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tong_hop_hoi_quy/bang_09_nhat_ky_outer_fold_nested_cv_hoi_quy_goiB.csv"))
    oof_a = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_tao_dau_ra_oof/bang_01_kiem_toan_dau_ra_oof_logistic_3_ty_le.csv"))
    dummy_df = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_hoi_quy_svr/bang_02_doi_chung_Dummy_Regressor.csv"))
    svr_conv = pd.read_csv(os.path.join(OUT_TAB, "muc_2_4c_hoi_quy_svr/bang_04_kiem_toan_hoi_tu_SVR.csv")).iloc[0]

    p41 = pca_s[pca_s["Ty_Le"] == "4:1"].iloc[0]
    p11_col = "PC_11_Cum_HoiQuy (%)"
    kp41_cos = kp_s[(kp_s["Ty_Le"] == "4:1") & (kp_s["Ma_Nhan"] == "cosine")].iloc[0]
    km_a, km_c = km_ev.iloc[0], km_ev.iloc[2]
    o41, o73, o64 = oof_a.iloc[0], oof_a.iloc[1], oof_a.iloc[2]
    gnb_kp41 = d45[(d45["Mo_Hinh"] == "GaussianNB") & (d45["Ty_Le"] == "4:1") & (d45["Khong_Gian"] == "kpca")].iloc[0]
    svl_pca41 = d45[(d45["Mo_Hinh"] == "SVM Linear") & (d45["Ty_Le"] == "4:1") & (d45["Khong_Gian"] == "pca")].iloc[0]
    n_mc_sig = int((cls_stat["McNemar_p_Holm"] < 0.05).sum())
    n_out_conv = int((reg_folds["Outer_Fit_Status"] == 0).sum())
    n_out_tot = len(reg_folds)

    def gdum(rt):
        return dummy_df[(dummy_df["Ty_Le"] == rt) & (dummy_df["Thang_Muc_Tieu"] == "prob")].iloc[0]

    def g18(m, sp, rt):
        return reg_18[(reg_18["Mo_Hinh"] == m) & (reg_18["Khong_Gian"] == sp) & (reg_18["Ty_Le"] == rt)].iloc[0]

    src_mib = get_src_mib()
    rep_pages = get_report_pages()

    rows_a = []
    for m in ["SVM Linear", "Logistic", "SVM RBF", "K-NN", "GaussianNB"]:
        rr = cls_ncv[(cls_ncv["Mo_Hinh"] == m) & (cls_ncv["Khong_Gian"] == "raw")].iloc[0]
        rp = cls_ncv[(cls_ncv["Mo_Hinh"] == m) & (cls_ncv["Khong_Gian"] == "pca")].iloc[0]
        rk = cls_ncv[(cls_ncv["Mo_Hinh"] == m) & (cls_ncv["Khong_Gian"] == "kpca")].iloc[0]
        rows_a.append([
            m,
            f"{fnum(rr['NestedCV_AUC_Mean'], 4)} +/- {fnum(rr['NestedCV_AUC_Std'], 3)}",
            f"{fnum(rp['NestedCV_AUC_Mean'], 4)}",
            f"{fnum(rk['NestedCV_AUC_Mean'], 4)} +/- {fnum(rk['NestedCV_AUC_Std'], 3)}",
            f"{fnum(rr['NestedCV_Acc_Mean (%)'], 2)}%",
        ])
    tbl_a = make_ascii_table(
        ["Mô hình", "Gốc 32D AUC", "PCA10", "KPCA 10D AUC", "Acc32D"],
        rows_a,
        aligns=["<", "^", "^", "^", ">"],
    )

    rows_b = []
    for m in ["K-NN Reg", "SVR Linear", "SVR RBF"]:
        for sp in ["raw", "pca11"]:
            c41, c73, c64 = g18(m, sp, "4:1"), g18(m, sp, "7:3"), g18(m, sp, "6:4")
            sp_lbl = "32D" if sp == "raw" else "PCA11"
            rows_b.append([
                m,
                sp_lbl,
                f"{fnum(c41['Test_R2'], 3, True)} ({fnum(c41['Test_RMSE'], 3)})",
                f"{fnum(c73['Test_R2'], 3, True)} ({fnum(c73['Test_RMSE'], 3)})",
                f"{fnum(c64['Test_R2'], 3, True)} ({fnum(c64['Test_RMSE'], 3)})",
            ])
    tbl_b = make_ascii_table(
        ["Mô hình", "KG", "4:1 (64 mẫu)", "7:3 (96 mẫu)", "6:4 (128 mẫu)"],
        rows_b,
        aligns=["<", "<", "^", "^", "^"],
    )

    rows_c = []
    for _, r in reg_ncv.iterrows():
        sp_lbl = "32D" if r["Khong_Gian"] == "raw" else "PCA11"
        rows_c.append([
            r["Mo_Hinh"],
            sp_lbl,
            f"{fnum(r['NestedCV_R2_Mean'], 4, True)} +/- {fnum(r['NestedCV_R2_Std'], 3)}",
            f"{fnum(r['NestedCV_RMSE_Mean'], 4)} +/- {fnum(r['NestedCV_RMSE_Std'], 3)}",
            f"{fnum(r['NestedCV_RT_AUC_Mean'], 4)}",
        ])
    tbl_c = make_ascii_table(
        ["Mô hình", "KG", "Nested CV R2", "Nested CV RMSE", "RT-AUC"],
        rows_c,
        aligns=["<", "<", "^", "^", ">"],
    )

    sl_lg = reg_ext[(reg_ext["Mo_Hinh"] == "SVR Linear") & (reg_ext["Khong_Gian"] == "raw") & (reg_ext["Thang_Muc_Tieu"] == "logit") & (reg_ext["Ty_Le"] == "4:1")].iloc[0]
    sr_lg = reg_ext[(reg_ext["Mo_Hinh"] == "SVR RBF") & (reg_ext["Khong_Gian"] == "raw") & (reg_ext["Thang_Muc_Tieu"] == "logit") & (reg_ext["Ty_Le"] == "4:1")].iloc[0]
    sl_41 = g18("SVR Linear", "raw", "4:1")
    sr_41 = g18("SVR RBF", "raw", "4:1")
    b100 = reg_boot.iloc[2]["B100k_Delta_R2_CI95"]
    s64_lr = reg_278[(reg_278["N"] == 64) & (reg_278["Mo_Hinh"].str.contains("Logistic"))].iloc[0]["RT_ROC_AUC"]
    s63_lr = reg_278[(reg_278["N"] == 63) & (reg_278["Mo_Hinh"].str.contains("Logistic"))].iloc[0]["RT_ROC_AUC"]
    s63_sl = reg_278[(reg_278["N"] == 63) & (reg_278["Mo_Hinh"].str.contains("SVR Linear"))].iloc[0]["RT_ROC_AUC"]
    s63_sr = reg_278[(reg_278["N"] == 63) & (reg_278["Mo_Hinh"].str.contains("SVR RBF"))].iloc[0]["RT_ROC_AUC"]
    sig0, sig1 = sig_df.iloc[0], sig_df.iloc[1]
    sw1, sw0 = cls_swap.iloc[0], cls_swap.iloc[1]

    txt = nfc(f"""================================================================================
TÀI LIỆU HƯỚNG DẪN CHI TIẾT - BÀI TẬP LỚN MÔN HỌC MÁY (MACHINE LEARNING)
(Phạm vi Mục 2.1 - 2.4c | Nhóm số 20 | Trường ĐH Khoa học Tự nhiên, ĐHQGHN)
================================================================================
Học phần       : Học máy (Machine Learning) - VNU-HUS
Đề tài         : Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm
                 trên bộ dữ liệu UCI Gallstone
Nhóm đăng ký   : Nhóm số 20
Trưởng nhóm    : Phạm Ngọc Huân (MSV: 24002015) - Đại diện nộp bài duy nhất
Hạt giống gốc  : random_state = 2006 (chia phân tầng stratify = y toàn dự án)
Quy ước số     : Dấu chấm thập phân, thống nhất làm tròn ROUND_HALF_UP

LƯU Ý QUAN TRỌNG VỀ ĐÓNG GÓI NỘP BÀI:
  CHỈ NỘP thư mục 01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/ (KHÔNG gửi kèm dữ liệu
  gốc hay thư mục 02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/).

--------------------------------------------------------------------------------
CẤU TRÚC THƯ MỤC NỘP BÀI (TIỀN TỐ: PhamNgocHuan_20_*)
--------------------------------------------------------------------------------
  01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/
  ├── 01_Ban_Bao_Cao_Report/
  │   └── PhamNgocHuan_20_report.pdf
  │       (Báo cáo A4, {rep_pages} trang PDF gồm Phụ lục A cặp 5 thành phần)
  ├── 02_Ban_Trinh_Chieu_Slide/
  │   ├── PhamNgocHuan_20_presentation.pptx
  │   └── PhamNgocHuan_20_presentation.pdf
  │       (Bộ 26 slide 16:9: 23 trình bày + 3 phụ lục kỹ thuật)
  ├── 03_File_Van_Ban_Readme/
  │   ├── PhamNgocHuan_20_readme.txt   (Bản văn bản thuần UTF-8 này)
  │   └── PhamNgocHuan_20_readme.md    (Bản Markdown đồng bộ bảng biểu)
  └── 04_Tep_Nguon_Source_Code/        ({src_mib:.2f} MiB < 5.00 MiB, 0 dữ liệu cấm)
      ├── requirements.txt             (Phiên bản thư viện đã kiểm thử)
      ├── src/        (13 tệp Python .py độc lập)
      └── notebooks/  (12 Jupyter Notebook .ipynb đã thực thi sạch)

================================================================================
MỤC 1. THÀNH VIÊN NHÓM 20 VÀ PHÂN CÔNG THEO 4 GIAI ĐOẠN
================================================================================

1) PHẠM NGỌC HUÂN (MSV: 24002015) - Trưởng nhóm & Đại diện nộp bài duy nhất
   - Giai đoạn 1 (Mục 2.1): Kiểm toán Strict OOXML, khóa SHA-256 khi nạp, lọc
     39 -> 32 thuộc tính sạch (5 nhị phân + 27 số), kiểm định Fisher, khóa 3
     tỷ lệ chia 4:1, 7:3, 6:4 và xây dựng bộ nạp thống nhất.
   - Giai đoạn 3 (Mục 2.4a): Mô hình phân loại K-NN (9 kịch bản).
   - Giai đoạn 4 (Mục 2.4c & Đóng gói): K-NN Regression (32D vs PCA 11D),
     Báo cáo PDF/XeLaTeX, bộ 26 Slide, README và đóng gói phần 01 nộp bài.

2) NGUYỄN TUẤN KHÔI (MSV: 24002031) - Thành viên
   - Giai đoạn 2 (Mục 2.2 & 2.3): PCA/SparsePCA (10D/11D) và phân cụm ẩn nhãn
     K-Means (k = 1..8 cho Elbow, nhánh 32D/PCA 2D/31D bỏ Gender).
   - Giai đoạn 3 (Mục 2.4a-b): Gaussian Naive Bayes, Hồi quy Logistic L2, tổng
     hợp 45 cấu hình phân loại, đối chiếu 3 tỷ lệ lồng nhau, McNemar + Holm.
   - Giai đoạn 4 (Mục 2.4c): Đầu ra điểm phân loại OOF Logistic (Gói B lồng 2
     cấp), tổng hợp 18 cấu hình hồi quy, Bootstrap, phần dư & độ nhạy dòng 278.

3) LÊ PHÚ BÌNH (MSV: 24001978) - Thành viên
   - Giai đoạn 2 (Mục 2.2): Kernel PCA 10D (4 cấu hình / 3 họ nhân PSD, kiểm
     chứng phổ kernel sigmoid) và so sánh định lượng PCA/SparsePCA/KPCA.
   - Giai đoạn 3 (Mục 2.4a): SVM Tuyến tính & RBF, minh họa 2D & Dummy.
   - Giai đoạn 4 (Mục 2.4c): SVR Tuyến tính & RBF (32D vs PCA 11D, ống eps,
     số SV, kiểm toán hội tụ 100000 lặp, phép chiếu [0,1]) + DummyRegressor.

================================================================================
MỤC 2. NGUỒN DỮ LIỆU, MÂU THUẪN NHÃN GỐC & ĐÍCH HỒI QUY GÓI B
================================================================================
  - Bài báo gốc : Esen et al. (2024), Medicine 103(8), e37258
                  DOI: 10.1097/MD.0000000000037258
  - Kho UCI     : https://archive.ics.uci.edu/dataset/1150/gallstone-1
                  (Phát hành 2025; dữ liệu cắt ngang thu thập 06/2022-06/2023)
  - Tệp gốc     : dataset-uci.xlsx (78,082 bytes, Strict OOXML, 319 bản ghi;
                  trang UCI hiển thị 320 do tính cả dòng tiêu đề)
  - SHA-256     : FF197F8C7BB458DB49DA2BB8A3EF006C
                  5CD97EE34A4776C79B286C81FF748897
  - Quy ước nhãn: Giữ nguyên dữ liệu thô, gắn nhãn trung tính theo Methods:
                  Mã 1 = Có sỏi theo Methods (158: 90 nữ + 68 nam);
                  Mã 0 = Đối chứng theo Methods (161: 67 nữ + 94 nam).
                  Lưu ý mâu thuẫn: cùng đoạn Methods ghi tổng 161, còn
                  Abstract, từ điển UCI và PLOS ONE (doi:10.1371/journal.pone.
                  0342945) ghi 0 = có sỏi (161). Hoán đổi lớp dương (SVM RBF
                  32D 4:1, đổi dấu điểm): Acc {fnum(sw1['Acc (%)'],2)}% & AUC {fnum(sw1['ROC_AUC'],4)} bất biến;
                  Recall {fnum(sw1['Recall_Lop_Duong (%)'],2)}% <-> Spec {fnum(sw0['Recall_Lop_Duong (%)'],2)}%.
  - Đích 2.4(c) : Điểm phân loại (xác suất ước lượng Logistic L2) theo Gói B:
                  chọn C kín trong từng fold tạo OOF và tái tạo OOF trong cả
                  25 fold inner của Nested CV 5x5 (cách ly inner-val/outer-test).

================================================================================
MỤC 3. MÔI TRƯỜNG CÀI ĐẶT & HƯỚNG DẪN CHẠY SẠCH
================================================================================
  Yêu cầu: Python >= 3.12 (kiểm thử Python 3.12.10; scikit-learn 1.9.1,
           numpy 2.5.4, scipy 1.18.1). Python 3.10-3.11: bỏ dấu '==' khi cài.
  Cài đặt theo đúng phiên bản đã khóa:
    cd 04_Tep_Nguon_Source_Code
    pip install -r requirements.txt

  Chạy sạch từ đầu (không dùng kết quả cache cũ):
  Đặt dataset-uci.xlsx (hoặc gallstone-1.zip) cạnh thư mục src/, rồi chạy:
    cd src
    python -B PhamNgocHuan_20_stage1_preprocessing_Huan.py
    python -B PhamNgocHuan_20_stage2_1_pca_sparsepca_Khoi.py
    python -B PhamNgocHuan_20_stage2_2_kpca_Binh.py
    python -B PhamNgocHuan_20_stage2_3_kmeans_Khoi.py
    python -B PhamNgocHuan_20_stage3_1_knn_Huan.py
    python -B PhamNgocHuan_20_stage3_2_nb_logistic_Khoi.py
    python -B PhamNgocHuan_20_stage3_3_svm_Binh.py
    python -B PhamNgocHuan_20_stage3_4_tonghop_2_4b_Khoi.py
    python -B PhamNgocHuan_20_stage4_1_oof_target_Khoi.py
    python -B PhamNgocHuan_20_stage4_2_knn_reg_Huan.py
    python -B PhamNgocHuan_20_stage4_3_svr_Binh.py
    python -B PhamNgocHuan_20_stage4_4_tonghop_2_4c_Khoi.py

  Lưu ý Notebook: Khi RUN_FROM_SCRATCH = False, notebook nạp nhanh CSV/ảnh đã
  tạo nếu tồn tại. Để chạy sạch trong Jupyter, đổi RUN_FROM_SCRATCH = True
  và chạy tuần tự 01 -> 05d (hoặc chạy 12 file src/*.py trước).

================================================================================
MỤC 4. TÓM TẮT KẾT QUẢ THỰC NGHIỆM CHÍNH (ROUND_HALF_UP)
================================================================================

  A) Phân loại Nested Stratified 5x5 CV (Mục 2.4a-b, 319 bản ghi)
{tbl_a}
  Ghi chú: PCA 10D giữ {fnum(p41['Phuong_Sai_85pct_Train (%)'], 2)}%; PCA 11D giữ {fnum(p41[p11_col], 2)}%; KPCA Cosine 10D giữ {fnum(kp41_cos['EVR_10D (%)'], 2)}%
           (trong không gian nhân). Sigmoid bị loại (trị âm {fnum(sig0['Ty_Le_Am_Tren_Duong (%)'], 2)}% / {fnum(sig1['Ty_Le_Am_Tren_Duong (%)'], 2)}%).
           Thống nhất ROUND_HALF_UP mọi CSV/bảng: SVM Linear PCA 4:1 = {fnum(svl_pca41['Val_Acc (%)'], 2)}%.
           Exact McNemar + Holm (4:1): {n_mc_sig}/6 cặp p_Holm < 0.05.
           GaussianNB KPCA 10D (4:1): AUC = {fnum(gnb_kp41['ROC_AUC'], 4)} (Acc {fnum(gnb_kp41['Val_Acc (%)'], 2)}%).
           K-Means k=2 ẩn nhãn: 32D ARI giới = {fnum(km_a['ARI_vs_Gender'], 4)}, ARI mã sỏi = {fnum(km_a['ARI_vs_NhanThat'], 4)};
           31D bỏ Gender: ARI giới = {fnum(km_c['ARI_vs_Gender'], 4)}, ARI mã sỏi = {fnum(km_c['ARI_vs_NhanThat'], 4)}.

  B) 18 cấu hình hồi quy chính Gói B (Mục 2.4c): Test R2 (RMSE)
{tbl_b}
  Mốc Dummy (mean): R2 = {fnum(gdum('4:1')['Test_R2'], 4, True)} (4:1), {fnum(gdum('7:3')['Test_R2'], 4, True)} (7:3), {fnum(gdum('6:4')['Test_R2'], 4, True)} (6:4).

  C) Nested Stratified 5x5 CV hồi quy - Gói B (319 bản ghi, 25 tập OOF kín)
{tbl_c}

  D) Điểm kiểm toán & chẩn đoán chính (Mục 2.4c - Gói B)
  - Chọn C theo 5 fold OOF (4:1): {str(o41['C_Theo_5Fold_OOF']).replace('.0','')}.
  - Kiểm định KS (mô tả): 4:1 p={fnum(o41['KS_p_value'],3)}, 7:3 p={fnum(o73['KS_p_value'],3)}, 6:4 p={fnum(o64['KS_p_value'],3)}
    (ở mức 5%, chưa đủ bằng chứng bác bỏ giả thuyết cùng phân phối).
  - Hội tụ SVR (max_iter={int(svr_conv['Max_Iter'])}): {int(svr_conv['Selected_12_Total'])-int(svr_conv['Selected_12_NonConv'])}/12 cấu hình chọn đạt mã 0;
    {int(svr_conv['Full_Configs_NonConv'])}/{int(svr_conv['Full_Configs_Total'])} cấu hình lưới & {int(svr_conv['CV_Fits_NonConv'])}/{int(svr_conv['CV_Fits_Total'])} lượt CV chạm trần lặp;
    outer refit Gói B: {n_out_conv}/{n_out_tot} đạt mã 0.
  - Log-odds (4:1, 32D, OOB=N/A): SVR RBF R2={fnum(sr_lg['Test_R2'],4)}, SVR-L R2={fnum(sl_lg['Test_R2'],4)}.
  - Chiếu biên [0,1] (4:1, 32D): SVR-L {fnum(sl_41['Test_R2'],4)}->{fnum(sl_41['Clipped_R2'],4)}, RBF {fnum(sr_41['Test_R2'],4)}->{fnum(sr_41['Clipped_R2'],4)}.
  - Bootstrap B=100000 (SVR-L vs RBF 32D): dR2 CI {b100} (chứa 0).
  - Độ nhạy bỏ dòng 278 (64->63): AUC Logistic {fnum(s64_lr,4)}->{fnum(s63_lr,4)},
    SVR-L {fnum(s63_sl,4)}, SVR RBF {fnum(s63_sr,4)}.
================================================================================
""")

    md_cls = "\n".join(
        f"| {m} | `{fnum(cls_ncv[(cls_ncv['Mo_Hinh']==m) & (cls_ncv['Khong_Gian']=='raw')].iloc[0]['NestedCV_AUC_Mean'], 4)} ± {fnum(cls_ncv[(cls_ncv['Mo_Hinh']==m) & (cls_ncv['Khong_Gian']=='raw')].iloc[0]['NestedCV_AUC_Std'], 3)}` | "
        f"`{fnum(cls_ncv[(cls_ncv['Mo_Hinh']==m) & (cls_ncv['Khong_Gian']=='pca')].iloc[0]['NestedCV_AUC_Mean'], 4)}` | "
        f"`{fnum(cls_ncv[(cls_ncv['Mo_Hinh']==m) & (cls_ncv['Khong_Gian']=='kpca')].iloc[0]['NestedCV_AUC_Mean'], 4)} ± {fnum(cls_ncv[(cls_ncv['Mo_Hinh']==m) & (cls_ncv['Khong_Gian']=='kpca')].iloc[0]['NestedCV_AUC_Std'], 3)}` | "
        f"{fnum(cls_ncv[(cls_ncv['Mo_Hinh']==m) & (cls_ncv['Khong_Gian']=='raw')].iloc[0]['NestedCV_Acc_Mean (%)'], 2)}% |"
        for m in ["SVM Linear", "Logistic", "SVM RBF", "K-NN", "GaussianNB"]
    )
    md_r18 = "\n".join(
        f"| {m} | {'Gốc 32D' if sp=='raw' else 'PCA 11D'} | "
        f"`{fnum(g18(m,sp,'4:1')['Test_R2'], 4, True)}` ({fnum(g18(m,sp,'4:1')['Test_RMSE'], 4)}) | "
        f"`{fnum(g18(m,sp,'7:3')['Test_R2'], 4, True)}` ({fnum(g18(m,sp,'7:3')['Test_RMSE'], 4)}) | "
        f"`{fnum(g18(m,sp,'6:4')['Test_R2'], 4, True)}` ({fnum(g18(m,sp,'6:4')['Test_RMSE'], 4)}) | "
        f"{fnum(g18(m,sp,'4:1')['RT_ROC_AUC'], 4)} |"
        for m in ["K-NN Reg", "SVR Linear", "SVR RBF"] for sp in ["raw", "pca11"]
    )
    md_rncv = "\n".join(
        f"| {r['Mo_Hinh']} | {'Gốc 32D' if r['Khong_Gian']=='raw' else 'PCA 11D'} | "
        f"`{fnum(r['NestedCV_R2_Mean'], 4, True)} ± {fnum(r['NestedCV_R2_Std'], 4)}` | "
        f"`{fnum(r['NestedCV_RMSE_Mean'], 4)} ± {fnum(r['NestedCV_RMSE_Std'], 4)}` | "
        f"{fnum(r['NestedCV_Spearman_Mean'], 4)} | {fnum(r['NestedCV_RT_AUC_Mean'], 4)} |"
        for _, r in reg_ncv.iterrows()
    )

    md = nfc(f"""# BÀI TẬP LỚN HỌC MÁY (MỤC 2.1 – 2.4c) — NHÓM 20, VNU-HUS

- **Đề tài:** **Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone**
- **Học phần:** Học máy (*Machine Learning*) — Trường ĐH Khoa học Tự nhiên, ĐHQGHN
- **Trưởng nhóm & Đại diện nộp bài duy nhất:** **Phạm Ngọc Huân** (MSV: `24002015`)
- **Hạt giống toàn cục:** `random_state = 2006` | **Quy ước số:** Dấu chấm thập phân, thống nhất `ROUND_HALF_UP`

> **Lưu ý đóng gói nộp bài:** **CHỈ NỘP** thư mục `01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/`. Không gửi kèm dữ liệu gốc hay thư mục tham chiếu `02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/`.

## Cấu trúc thư mục nộp bài (`PhamNgocHuan_20_*`)

```text
01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/
├── 01_Ban_Bao_Cao_Report/
│   └── PhamNgocHuan_20_report.pdf
├── 02_Ban_Trinh_Chieu_Slide/
│   ├── PhamNgocHuan_20_presentation.pptx
│   └── PhamNgocHuan_20_presentation.pdf
├── 03_File_Van_Ban_Readme/
│   ├── PhamNgocHuan_20_readme.txt
│   └── PhamNgocHuan_20_readme.md
└── 04_Tep_Nguon_Source_Code/          ({src_mib:.2f} MiB < 5.00 MiB, 0 dữ liệu cấm)
    ├── requirements.txt
    ├── src/        (13 tệp Python .py độc lập)
    └── notebooks/  (12 Jupyter Notebook .ipynb đã thực thi sạch)
```

| Hạng mục | Thư mục nộp | Tệp chuẩn | Quy cách |
| :---: | :--- | :--- | :--- |
| **1** | `01_Ban_Bao_Cao_Report/` | `PhamNgocHuan_20_report.pdf` | Đầy đủ Mục 2.1–2.4(c), khổ A4, {rep_pages} trang PDF (gồm Phụ lục A: cặp 5 thành phần) |
| **2** | `02_Ban_Trinh_Chieu_Slide/` | `PhamNgocHuan_20_presentation.pptx` / `.pdf` | 26 slide 16:9 (23 trình bày + 3 phụ lục kỹ thuật) |
| **3** | `03_File_Van_Ban_Readme/` | `PhamNgocHuan_20_readme.txt` & `.md` | Hướng dẫn cài đặt, lưu ý nhãn gốc & chạy sạch |
| **4** | `04_Tep_Nguon_Source_Code/` | `13` `.py` + `12` `.ipynb` + `requirements.txt` | `{src_mib:.2f} MiB` (`< 5.00 MiB`), `0` dữ liệu cấm |

## 1. Thành viên Nhóm 20 & Phân công theo 4 giai đoạn

| Họ và tên | Mã SV | Vai trò | Phần việc kỹ thuật chung & Mô hình cá nhân |
| :--- | :---: | :---: | :--- |
| **Phạm Ngọc Huân** | `24002015` | Trưởng nhóm *(Nộp bài)* | **GĐ 1 (Mục 2.1):** Kiểm toán Strict OOXML, khóa SHA-256 khi nạp, lọc 32 biến ngoài siêu âm, Fisher exact, khóa 3 tỷ lệ chia. **GĐ 3 (Mục 2.4a):** Phân loại **K-NN**. **GĐ 4 (Mục 2.4c):** **K-NN Regression** (`32D` vs `PCA 11D`), Báo cáo PDF/XeLaTeX, 26 Slide, README & nộp phần `01`. |
| **Nguyễn Tuấn Khôi** | `24002031` | Thành viên | **GĐ 2 (Mục 2.2 & 2.3):** **PCA & SparsePCA** (`10D`/`11D`), **K-Means** ẩn nhãn (`k = 1..8`, thêm nhánh `31D` bỏ `Gender`). **GĐ 3 (Mục 2.4a–b):** **Gaussian Naïve Bayes**, **Hồi quy Logistic L2**, tổng hợp 45 cấu hình & McNemar/Holm. **GĐ 4 (Mục 2.4c):** Điểm **OOF Logistic (Gói B)**, tổng hợp 18 cấu hình hồi quy, Bootstrap & độ nhạy dòng `278`. |
| **Lê Phú Bình** | `24001978` | Thành viên | **GĐ 2 (Mục 2.2):** **Kernel PCA 10D** (4 cấu hình / 3 họ nhân PSD, kiểm chứng phổ sigmoid). **GĐ 3 (Mục 2.4a):** **SVM Tuyến tính & RBF**, minh họa 2D, `DummyClassifier`. **GĐ 4 (Mục 2.4c):** **SVR Tuyến tính & RBF** (`32D` vs `PCA 11D`, ống `ε`, `SV`, kiểm toán hội tụ `100000` lặp, chiếu `[0, 1]`), `DummyRegressor`. |

## 2. Nguồn dữ liệu, Công khai mâu thuẫn nhãn gốc & Đích hồi quy Gói B
- **Bài báo gốc:** Esen, İ., Arslan, H., Aktürk Esen, S., Gülşen, M., Kültekin, N., & Özdemir, O. (2024). *Medicine*, **103(8), e37258**. DOI: `10.1097/MD.0000000000037258`.
- **Liên kết UCI (phát hành 2025; thu thập cắt ngang 06/2022–06/2023):** https://archive.ics.uci.edu/dataset/1150/gallstone-1
- **Tệp gốc:** `dataset-uci.xlsx` (`78,082` bytes, Strict OOXML, **319 bản ghi**; trang UCI ghi `320` do tính cả tiêu đề), SHA-256 `FF197F8C7BB458DB49DA2BB8A3EF006C5CD97EE34A4776C79B286C81FF748897`.
- **Công khai quy ước nhãn & mâu thuẫn gốc:** Giữ nguyên dữ liệu thô, gắn nhãn trung tính theo phần *Methods*: **`Mã 1 (Có sỏi theo Methods)` = `158`** (`90` nữ + `68` nam), **`Mã 0 (Đối chứng theo Methods)` = `161`** (`67` nữ + `94` nam). Cùng đoạn *Methods* lại ghi tổng `161`, trong khi *Abstract*, từ điển UCI và bài PLOS ONE (`10.1371/journal.pone.0342945`) ghi `0 = có sỏi`. Hoán đổi lớp dương (`SVM RBF 32D 4:1`, đảo đồng thời dấu điểm): `Acc = {fnum(sw1['Acc (%)'], 2)}%` và `ROC-AUC = {fnum(sw1['ROC_AUC'], 4)}` bất biến; `Recall {fnum(sw1['Recall_Lop_Duong (%)'], 2)}% ↔ Specificity {fnum(sw0['Recall_Lop_Duong (%)'], 2)}%`.
- **Đích hồi quy Mục 2.4(c) — Gói B (lồng kín 2 cấp):** Là **điểm phân loại (xác suất ước lượng của Logistic L2)**, không phải thang đo lâm sàng. Hệ số `C` được chọn kín trong từng fold tạo OOF, và toàn bộ điểm OOF được tái tạo bên trong cả **25 fold inner** (`5 outer × 5 inner`) của Nested CV `5×5`.

## 3. Tóm tắt kết quả chính (`ROUND_HALF_UP`)

### A. Phân loại — Nested Stratified `5×5` CV (Mục 2.4a–b, `319` bản ghi)
| Mô hình | Gốc 32D AUC | PCA 10D AUC | KPCA 10D AUC | Acc (32D) |
| :--- | :---: | :---: | :---: | :---: |
{md_cls}

- **Điểm nhấn:** `PCA 10D` giữ **`{fnum(p41['Phuong_Sai_85pct_Train (%)'], 2)}%`**; `PCA 11D` giữ **`{fnum(p41[p11_col], 2)}%`**; `KPCA Cosine 10D` giữ **`{fnum(kp41_cos['EVR_10D (%)'], 2)}%`** (trong không gian nhân); `sigmoid` bị loại vì trị riêng âm (`{fnum(sig0['Ty_Le_Am_Tren_Duong (%)'], 2)}%` tại `γ=0.01, coef0=0`; `{fnum(sig1['Ty_Le_Am_Tren_Duong (%)'], 2)}%` mặc định). Toàn bộ CSV và báo cáo thống nhất `ROUND_HALF_UP` (`SVM Linear PCA 4:1 = {fnum(svl_pca41['Val_Acc (%)'], 2)}%`). Exact McNemar + Holm (`4:1`): **`{n_mc_sig}/6`** cặp `p_Holm < 0.05`. `GaussianNB KPCA 10D (4:1)` đạt `AUC = {fnum(gnb_kp41['ROC_AUC'], 4)}`. `K-Means k = 2`: `32D ARI giới = {fnum(km_a['ARI_vs_Gender'], 4)}` vs `mã sỏi = {fnum(km_a['ARI_vs_NhanThat'], 4)}` (`31D` bỏ `Gender`: `{fnum(km_c['ARI_vs_Gender'], 4)}` vs `{fnum(km_c['ARI_vs_NhanThat'], 4)}`).

### B. Hồi quy Mục 2.4(c) — 18 cấu hình chính Gói B: `Test R² (RMSE)`
| Mô hình | Không gian | 4:1 (64 mẫu) | 7:3 (96 mẫu) | 6:4 (128 mẫu) | RT-AUC (4:1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
{md_r18}

- **Mốc `Dummy (mean)`:** `R² = {fnum(gdum('4:1')['Test_R2'], 4, True)}` (`4:1`), `{fnum(gdum('7:3')['Test_R2'], 4, True)}` (`7:3`), `{fnum(gdum('6:4')['Test_R2'], 4, True)}` (`6:4`).

### C. Hồi quy Mục 2.4(c) — Nested Stratified `5×5` CV (Gói B, 25 tập OOF kín)
| Mô hình | Không gian | Nested CV `R²` | Nested CV `RMSE` | Spearman `ρ` | `RT-AUC` |
| :--- | :---: | :---: | :---: | :---: | :---: |
{md_rncv}

- **Chọn `C` theo 5 fold OOF (`4:1`):** `{str(o41['C_Theo_5Fold_OOF']).replace('.0','')}`. **Kiểm định KS (mô tả):** `4:1 p = {fnum(o41['KS_p_value'], 3)}`, `7:3 p = {fnum(o73['KS_p_value'], 3)}`, `6:4 p = {fnum(o64['KS_p_value'], 3)}` (chưa đủ bằng chứng bác bỏ cùng phân phối ở mức `5%`).
- **Hội tụ SVR (`max_iter = {int(svr_conv['Max_Iter'])}`):** `{int(svr_conv['Selected_12_Total'])-int(svr_conv['Selected_12_NonConv'])}/12` cấu hình chọn đạt mã `0`; `{int(svr_conv['Full_Configs_NonConv'])}/{int(svr_conv['Full_Configs_Total'])}` cấu hình toàn lưới & `{int(svr_conv['CV_Fits_NonConv'])}/{int(svr_conv['CV_Fits_Total'])}` lượt CV chạm trần lặp; outer refit Gói B: **`{n_out_conv}/{n_out_tot}`** đạt mã `0`.
- **Log-odds (`4:1, 32D`, `OOB = N/A`):** `SVR RBF R² = {fnum(sr_lg['Test_R2'], 4)}`, `SVR Linear R² = {fnum(sl_lg['Test_R2'], 4)}`.
- **Phép chiếu `[0, 1]` (`4:1, 32D`):** `SVR Linear`: `{fnum(sl_41['Test_R2'], 4)} → {fnum(sl_41['Clipped_R2'], 4)}`; `SVR RBF`: `{fnum(sr_41['Test_R2'], 4)} → {fnum(sr_41['Clipped_R2'], 4)}`.
- **Bootstrap `B = 100000` (`SVR Linear vs RBF 32D`):** `ΔR² CI = {b100}` (chứa `0`). **Độ nhạy bỏ dòng `278` (`64 → 63`):** AUC `Logistic` `{fnum(s64_lr, 4)} → {fnum(s63_lr, 4)}`, `SVR Linear = {fnum(s63_sl, 4)}`, `SVR RBF = {fnum(s63_sr, 4)}`.

## 4. Môi trường cài đặt & Hướng dẫn chạy sạch

- **Yêu cầu:** `Python >= 3.12` (kiểm thử trên `Python 3.12.10`, `scikit-learn 1.9.1`, `pandas 3.0.6`, `numpy 2.5.4`, `scipy 1.18.1`). *(Nếu dùng `Python 3.10–3.11`, bỏ dấu `==` khi cài đặt từ `requirements.txt`.)*
```powershell
cd 04_Tep_Nguon_Source_Code
pip install -r requirements.txt
```

Đặt `dataset-uci.xlsx` (hoặc `gallstone-1.zip`) cạnh thư mục `src/`, rồi chạy tuần tự 12 script từ môi trường sạch:
```powershell
cd src
python -B PhamNgocHuan_20_stage1_preprocessing_Huan.py
python -B PhamNgocHuan_20_stage2_1_pca_sparsepca_Khoi.py
python -B PhamNgocHuan_20_stage2_2_kpca_Binh.py
python -B PhamNgocHuan_20_stage2_3_kmeans_Khoi.py
python -B PhamNgocHuan_20_stage3_1_knn_Huan.py
python -B PhamNgocHuan_20_stage3_2_nb_logistic_Khoi.py
python -B PhamNgocHuan_20_stage3_3_svm_Binh.py
python -B PhamNgocHuan_20_stage3_4_tonghop_2_4b_Khoi.py
python -B PhamNgocHuan_20_stage4_1_oof_target_Khoi.py
python -B PhamNgocHuan_20_stage4_2_knn_reg_Huan.py
python -B PhamNgocHuan_20_stage4_3_svr_Binh.py
python -B PhamNgocHuan_20_stage4_4_tonghop_2_4c_Khoi.py
```
- **Lưu ý Notebook:** Mặc định `RUN_FROM_SCRATCH = False` nạp lại CSV/ảnh đã tạo sẵn nếu tồn tại. Để chạy sạch trong Jupyter, đổi `RUN_FROM_SCRATCH = True` và chạy tuần tự `01` → `05d` (hoặc chạy 12 file `src/*.py` trước).
""")

    p_txt = os.path.join(OUT_DIR, "PhamNgocHuan_20_readme.txt")
    p_md = os.path.join(OUT_DIR, "PhamNgocHuan_20_readme.md")
    with open(p_txt, "w", encoding="utf-8") as f:
        f.write(txt)
    with open(p_md, "w", encoding="utf-8") as f:
        f.write(md)

    max_len = max(len(l) for l in txt.splitlines())
    print(f"[OK] TXT: {p_txt} ({os.path.getsize(p_txt):,} B, max_line={max_len} chars)")
    print(f"[OK] MD : {p_md} ({os.path.getsize(p_md):,} B)")
    print(f"[INFO] rep_pages={rep_pages}, src_mib={src_mib:.2f} MiB")
    assert max_len <= 82, f"TXT line exceeds 82 chars: {max_len}"


if __name__ == "__main__":
    main()
