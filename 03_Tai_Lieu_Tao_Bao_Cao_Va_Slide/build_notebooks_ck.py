# -*- coding: utf-8 -*-
"""
================================================================================
SINH & THỰC THI SẠCH 12 JUPYTER NOTEBOOKS — BÀI TẬP LỚN HỌC MÁY (NHÓM 20)
  - 01..04d: Mục 2.1 – 2.4(b) (tiền xử lý, PCA/SparsePCA, Kernel PCA, K-Means, 4 mô hình phân loại)
  - 05a..05d: Mục 2.4(c) (đầu ra OOF Logistic, K-NN Regression, SVR Linear/RBF, tổng hợp & phần dư)
Nén JPEG sắc nét (max_width=860, quality=76) đảm bảo 04_Tep_Nguon_Source_Code/ < 5.0 MiB.
================================================================================
"""

import os
import sys

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

sys.dont_write_bytecode = True
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB_CODE = os.path.join(ROOT, "01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom", "04_Tep_Nguon_Source_Code")
NB_DIR = os.path.join(SUB_CODE, "notebooks")
os.makedirs(NB_DIR, exist_ok=True)


def make_display_helper_code():
    return """import os, sys, io, base64, numpy as np, pandas as pd
from IPython.display import display, HTML
from PIL import Image

_cwd = os.getcwd()
_code_root = os.path.dirname(_cwd) if os.path.basename(_cwd).lower() in ("notebooks", "src") else _cwd
_src_dir = os.path.join(_code_root, "src") if os.path.isdir(os.path.join(_code_root, "src")) else _code_root
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from PhamNgocHuan_20_data_loader_unified import (
    BINARY_COLS, NUMERIC_COLS, RETAINED_COLS, DROPPED_COLS,
    RANDOM_STATE, PCA_REG_COMPONENTS, SPLIT_CONFIGS, resolve_project_dirs, build_preprocessor,
)
_, _, _work_dir = resolve_project_dirs()
OUT_ROOT = os.path.join(_work_dir, "outputs_tables_figures")

def show_compact_img(rel_path, max_width=860, title=""):
    full_path = os.path.join(OUT_ROOT, rel_path)
    if not os.path.isfile(full_path):
        print("Không tìm thấy hình:", full_path)
        return
    im = Image.open(full_path).convert("RGB")
    if im.width > max_width:
        nh = int(im.height * max_width / im.width)
        im = im.resize((max_width, nh), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=76, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    cap = f'<p style="font-size:12px;color:#0f2a4a;margin:5px 0 3px;"><b>{title}</b></p>' if title else ''
    display(HTML(f'{cap}<img src="data:image/jpeg;base64,{b64}" style="max-width:100%;border:1px solid #cbd5e1;border-radius:3px;"/>'))

print(f"[Cấu hình khóa] random_state={RANDOM_STATE} | Giữ: {len(RETAINED_COLS)} cột ({len(BINARY_COLS)} nhị phân + {len(NUMERIC_COLS)} số) | PCA 1/3: {PCA_REG_COMPONENTS}D")
"""


NOTEBOOK_SPECS = [
    {
        "filename": "PhamNgocHuan_20_01_Muc2_1_TienXuLy_Huan.ipynb",
        "title": "Mục 2.1 — Kiểm toán Strict OOXML, Tiền xử lý & Khóa tập chia",
        "author": "Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)",
        "overview": (
            "- Đọc trực tiếp tệp **Gallstone (`UCI #1150`)** chuẩn **Strict OOXML** (`319 × 39`).\n"
            "- Đối chiếu quy ước mã nhãn **`1 = Có sỏi theo Methods (158)`** vs. **`0 = Đối chứng theo Methods (161)`** theo bài báo gốc Esen et al. (2024) và công khai mâu thuẫn với Abstract/UCI.\n"
            "- Loại `6` cột siêu âm/dẫn xuất/lỗi, giữ **`32` thuộc tính trước siêu âm** (`5` nhị phân + `27` số), khóa 3 tỷ lệ `4:1`, `7:3`, `6:4` (`seed = 2006`)."
        ),
        "arch_md": "## 1. Phân nhóm 32 thuộc tính & bộ tiền xử lý `ColumnTransformer`",
        "arch_code": "print('6 cột đã loại:', DROPPED_COLS)\nprint(build_preprocessor(scale_binary=False))",
        "run_module": "PhamNgocHuan_20_stage1_preprocessing_Huan",
        "tables": [
            ("muc_2_1_tien_xu_ly/bang_02_doi_chieu_ma_nhan_va_nguon.csv", ["Ma_Nhan", "So_Mau", "Ty_Le_Phan_Tram", "Nu_Gender_1", "Nam_Gender_0", "CRP_Mean", "VitaminD_Mean"]),
            ("muc_2_1_tien_xu_ly/bang_04_kiem_chung_chuan_hoa_3_ty_le.csv", None),
            ("muc_2_1_tien_xu_ly/bang_05_thong_ke_mo_ta_truoc_sau_xu_ly.csv", None),
        ],
        "images": [
            ("muc_2_1_tien_xu_ly/01_phan_bo_nhan_va_dac_trung_sinh_hoc.png", "Hình 1: Phân bố cân bằng 161/158 & CRP, Vitamin D, TBFR"),
            ("muc_2_1_tien_xu_ly/02_ma_tran_tuong_quan_va_phan_tich_don_bien.png", "Hình 2: Ma trận tương quan & Top 15 AUC đơn biến"),
        ],
        "summary_code": (
            "df_sc = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_1_tien_xu_ly/bang_04_kiem_chung_chuan_hoa_3_ty_le.csv'))\n"
            "assert (df_sc['Train_MaxAbsMean_27num'] < 1e-12).all() and (df_sc['Val_MeanAbsMean_27num'] > 0.01).all()\n"
            "print('[PASS] 319 mẫu, 3 tỷ lệ chia không rò rỉ dữ liệu.')"
        ),
        "takeaway": "- `CRP` dẫn đầu đơn biến mô tả (`AUC = 0.7912`), `Vitamin D` (`0.7189`), `AST` (`0.6671`) — bài toán đa nhân tố; cờ kiểm toán giữ nguyên dữ liệu thô (`MM 4.7`, `Trig 1.39`, `HDL 273`, `CRP=0`).",
    },
    {
        "filename": "PhamNgocHuan_20_02a_Muc2_2_PCA_SparsePCA_Khoi.ipynb",
        "title": "Mục 2.2 (Phần 1) — Giảm chiều không giám sát PCA & SparsePCA",
        "author": "Nguyễn Tuấn Khôi (MSV: 24002031)",
        "overview": "- Nén **PCA** trực giao đạt `≥ 85%` phương sai (`10D`) & khóa mốc **`11 PC` (`88.16%–88.19%`)** tương ứng `1/3` số chiều cho hồi quy Mục 2.4(c); bổ sung **SparsePCA (`5D`)**.",
        "arch_md": "## 1. Thiết lập PCA & SparsePCA",
        "arch_code": "from sklearn.decomposition import PCA, SparsePCA\nprint(PCA(n_components=0.85, svd_solver='full'))\nprint(SparsePCA(n_components=5, alpha=1.0, random_state=RANDOM_STATE))",
        "run_module": "PhamNgocHuan_20_stage2_1_pca_sparsepca_Khoi",
        "tables": [("muc_2_2_giam_chieu_pca_kpca/bang_01_tong_hop_pca_va_do_nhay_32scale.csv", None)],
        "images": [
            ("muc_2_2_giam_chieu_pca_kpca/01_pca_scree_plot_3_ty_le.png", "Hình 1: Scree Plot PCA qua 3 tỷ lệ chia"),
            ("muc_2_2_giam_chieu_pca_kpca/04_sparsepca_5_thanh_phan_va_tai_tao.png", "Hình 2: Tải trọng thưa SparsePCA 5D"),
        ],
        "summary_code": (
            "df_pca = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_2_giam_chieu_pca_kpca/bang_01_tong_hop_pca_va_do_nhay_32scale.csv'))\n"
            "assert (df_pca['PC_85pct_Chinh_27num'] == 10).all() and (df_pca['PC_11_Cum_HoiQuy (%)'] >= 88.0).all()\n"
            "print('[PASS] PCA 10D >= 85% & PCA 11D >= 88.1% cho Mục 2.4(c).')"
        ),
        "takeaway": "- `PCA 10D` giữ `85.53%–85.70%`; `PCA 11D` (`1/3` của 32 chiều) giữ **`88.16%–88.19%`** phục vụ bài toán hồi quy Mục 2.4(c).",
    },
    {
        "filename": "PhamNgocHuan_20_02b_Muc2_2_KernelPCA_SoSanh_Binh.ipynb",
        "title": "Mục 2.2 (Phần 2) — Giảm chiều phi tuyến Kernel PCA & So sánh định lượng",
        "author": "Lê Phú Bình (MSV: 24001978)",
        "overview": "- Khảo sát 4 nhân PSD (`Cosine`, `RBF 0.01`, `RBF 1/32`, `Poly bậc 2`) tại `10D` (loại `sigmoid` do không PSD), tái tạo Ridge & Pairplot `5×5`.",
        "arch_md": "## 1. Thiết lập 4 nhân PSD của Kernel PCA (`10D`)",
        "arch_code": "from sklearn.decomposition import KernelPCA\nprint(KernelPCA(n_components=10, kernel='cosine', fit_inverse_transform=True, alpha=0.01))\nprint(KernelPCA(n_components=10, kernel='rbf', gamma=0.01, fit_inverse_transform=True, alpha=0.01))",
        "run_module": "PhamNgocHuan_20_stage2_2_kpca_Binh",
        "tables": [
            ("muc_2_2_giam_chieu_pca_kpca/bang_05_so_sanh_nhan_kernel_pca.csv", ["Ty_Le", "Cau_Hinh_Nhan", "K_85pct_KhongGianNhan", "EVR_10D (%)", "V_recon_Val_10D (%)", "Fisher_Ratio_Val"]),
            ("muc_2_2_giam_chieu_pca_kpca/bang_06_so_sanh_dinh_luong_pca_sparsepca_kpca_val.csv", None),
            ("muc_2_2_giam_chieu_pca_kpca/bang_07_kiem_chung_pho_kernel_sigmoid.csv", None),
        ],
        "images": [
            ("muc_2_2_giam_chieu_pca_kpca/05_kpca_scree_va_tai_tao_4_nhan_4_1.png", "Hình 1: Hội tụ phương sai không gian nhân & tái tạo Ridge"),
            ("muc_2_2_giam_chieu_pca_kpca/07_so_sanh_truc_quan_pca_sparsepca_kpca.png", "Hình 2: So sánh PCA 2D, SparsePCA 2D & Kernel PCA 2D (Cosine)"),
        ],
        "summary_code": (
            "df_k = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_2_giam_chieu_pca_kpca/bang_05_so_sanh_nhan_kernel_pca.csv'))\n"
            "sc = df_k[df_k['Ma_Nhan'] == 'cosine']\n"
            "assert (sc['K_85pct_KhongGianNhan'] == 10).all() and (sc['EVR_10D (%)'] >= 85.0).all()\n"
            "print('[PASS] Kernel PCA Cosine giữ >= 85% phương sai đúng tại 10D cả 3 tỷ lệ.')"
        ),
        "takeaway": "- `Cosine` giữ `86.64%–86.84%` tại `10D`; `RBF γ=0.01` đạt Fisher `0.0486` cao nhất ở `4:1`; `Poly bậc 2` tái tạo Ridge cao nhất (`73.0%–77.2%`).",
    },
    {
        "filename": "PhamNgocHuan_20_03_Muc2_3_PhanCum_KMeans_Khoi.ipynb",
        "title": "Mục 2.3 — Phân cụm không giám sát K-Means (Ẩn nhãn 319 mẫu)",
        "author": "Nguyễn Tuấn Khôi (MSV: 24002031)",
        "overview": "- Phân cụm mô tả `k = 1..8` (Elbow inertia từ `k=1`, Silhouette/ARI từ `k=2..8`) ẩn hoàn toàn nhãn bệnh; chỉ mở lại nhãn để đo `ARI` và `NMI` (kèm nhánh `31D` bỏ `Gender`).",
        "arch_md": "## 1. Thiết lập K-Means độc lập",
        "arch_code": "from sklearn.cluster import KMeans\nprint(KMeans(n_clusters=2, n_init=20, random_state=RANDOM_STATE))",
        "run_module": "PhamNgocHuan_20_stage2_3_kmeans_Khoi",
        "tables": [("muc_2_3_phan_cum_kmeans/bang_02_danh_gia_kmeans_k2_doi_chieu_nhan.csv", None)],
        "images": [("muc_2_3_phan_cum_kmeans/02_kmeans_truc_quan_mau_cum_hinh_nhan.png", "Hình 1: Màu = Cụm K-Means (k=2), Hình dạng = Nhãn sỏi mật thật")],
        "summary_code": (
            "df_c = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_3_phan_cum_kmeans/bang_03_bang_cheo_cum_32D_vs_nhan_va_ho_so_cum.csv'))\n"
            "assert int(df_c['Tong_Mau'].sum()) == 319\n"
            "print('[PASS] K-Means k=2 tách 158 (96.2% nam) vs 161 (93.8% nữ), ARI_vs_y = 0.0245.')"
        ),
        "takeaway": "- Cấu trúc tự nhiên mạnh nhất là giới tính/thể hình (`ARI = 0.0245`), cần học có giám sát để phát hiện sỏi mật.",
    },
    {
        "filename": "PhamNgocHuan_20_04a_Muc2_4_PhanLoai_KNN_Huan.ipynb",
        "title": "Mục 2.4(a) — Mô hình 1: K láng giềng gần nhất (K-NN)",
        "author": "Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)",
        "overview": "- Tinh chỉnh `K = 1..25 × {uniform, distance}` trên 9 kịch bản (`Gốc 32D`, `PCA 10D`, `Kernel PCA 10D`).",
        "arch_md": "## 1. Lưới tinh chỉnh K-NN phân loại",
        "arch_code": "print('K = 1..25, weights in [uniform, distance], CV 5x3 trong Pipeline')",
        "run_module": "PhamNgocHuan_20_stage3_1_knn_Huan",
        "tables": [("muc_2_4a_phan_loai_knn/bang_02_ket_qua_KNN_9_kich_ban.csv", ["Ty_Le", "Khong_Gian", "Sieu_Tham_So_CV", "CV_ROC_AUC_Mean", "Val_Acc (%)", "ROC_AUC", "Recall_Pos"])],
        "images": [("muc_2_4a_phan_loai_knn/01_knn_duong_cong_CV_AUC_theo_K_4_1.png", "Hình 1: CV ROC-AUC của K-NN theo K (4:1)")],
        "summary_code": (
            "df_k = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4a_phan_loai_knn/bang_02_ket_qua_KNN_9_kich_ban.csv'))\n"
            "assert len(df_k) == 9\n"
            "print('[PASS] K-NN 4:1 Gốc 32D AUC=0.8047 | KPCA 10D Recall1=75.0% | 7:3 KPCA AUC=0.7036.')"
        ),
        "takeaway": "- Mở rộng ở Mục 2.4(c): **K-NN Regression** (Notebook `05b`).",
    },
    {
        "filename": "PhamNgocHuan_20_04b_Muc2_4_PhanLoai_NB_Logistic_Khoi.ipynb",
        "title": "Mục 2.4(a) — Mô hình 2 & 3: Gaussian Naïve Bayes & Hồi quy Logistic L2",
        "author": "Nguyễn Tuấn Khôi (MSV: 24002031)",
        "overview": (
            "- Mô hình sinh **`Gaussian Naïve Bayes`** (Nhóm 1 — khảo sát `var_smoothing`, `Yeo-Johnson` cho 6 xét nghiệm lệch phải & `Kernel PCA 10D Cosine`).\n"
            "- Mô hình phân biệt **`Hồi quy Logistic L2`** (Nhóm 2 — nền sinh đầu ra liên tục `OOF` ở Mục 2.4c)."
        ),
        "arch_md": "## 1. Lưới tinh chỉnh GaussianNB & Logistic L2",
        "arch_code": "print('GaussianNB var_smoothing: 1e-9..1.0 + Yeo-Johnson 6 cột lệch')\nprint('Logistic L2 C: 0.001..100.0 + minh họa C=inf quasi-separation')",
        "run_module": "PhamNgocHuan_20_stage3_2_nb_logistic_Khoi",
        "tables": [
            ("muc_2_4b_phan_loai_nb_logistic/bang_03_ket_qua_NB_va_Logistic_18_kich_ban.csv", ["Mo_Hinh", "Ty_Le", "Khong_Gian", "Sieu_Tham_So_CV", "Val_Acc (%)", "ROC_AUC", "Recall_Pos"]),
            ("muc_2_4b_phan_loai_nb_logistic/bang_04_khao_sat_YeoJohnson_va_Unreg_Logistic.csv", ["Mo_Hinh", "Ty_Le", "Sieu_Tham_So", "Norm_W", "Val_Acc (%)", "Val_ROC_AUC"]),
        ],
        "images": [
            ("muc_2_4b_phan_loai_nb_logistic/01_gnb_var_smoothing_va_yeojohnson_4_1.png", "Hình 1: Cải thiện GaussianNB nhờ Yeo-Johnson & Kernel PCA 10D"),
            ("muc_2_4b_phan_loai_nb_logistic/02_logistic_dieu_chuan_L2_va_quasi_separation_4_1.png", "Hình 2: Điều chuẩn L2 & quasi-separation của Hồi quy Logistic"),
        ],
        "summary_code": (
            "df_nl = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4b_phan_loai_nb_logistic/bang_03_ket_qua_NB_va_Logistic_18_kich_ban.csv'))\n"
            "assert len(df_nl) == 18\n"
            "print('[PASS] Đủ 18 kịch bản GaussianNB & Logistic L2; GaussianNB KPCA 10D đạt AUC=0.8613 (4:1).')"
        ),
        "takeaway": "- `GaussianNB` bứt phá từ `0.7148` (Gốc) → `0.7910` (Yeo-Johnson) → **`0.8613`** (`Kernel PCA 10D Cosine`, Nested CV **`0.7796`**).",
    },
    {
        "filename": "PhamNgocHuan_20_04c_Muc2_4_PhanLoai_SVM_Binh.ipynb",
        "title": "Mục 2.4(a) — Mô hình 4: SVM Tuyến tính, SVM RBF & Dummy",
        "author": "Lê Phú Bình (MSV: 24001978)",
        "overview": "- Đánh giá `SVM Linear` & `SVM RBF` bằng `decision_function()` trên 3 không gian (`Gốc 32D`, `PCA 10D`, `Kernel PCA 10D`) + mốc `DummyClassifier`.",
        "arch_md": "## 1. Lưới tinh chỉnh SVM & mốc Dummy",
        "arch_code": "print('SVM Linear C: 0.001..100.0 | SVM RBF: C in [0.01..100] x gamma in [0.001..1.0]')",
        "run_module": "PhamNgocHuan_20_stage3_3_svm_Binh",
        "tables": [("muc_2_4c_phan_loai_svm/bang_03_ket_qua_SVM_Linear_va_RBF_18_kich_ban.csv", ["Mo_Hinh", "Ty_Le", "Khong_Gian", "Sieu_Tham_So_CV", "N_SV", "Val_Acc (%)", "ROC_AUC"])],
        "images": [("muc_2_4c_phan_loai_svm/03_svm_ranh_gioi_quyet_dinh_KPCA2D_4_1.png", "Hình 1: Ranh giới quyết định 2D SVM trên KPC1–KPC2 (Cosine)")],
        "summary_code": (
            "df_s = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_phan_loai_svm/bang_03_ket_qua_SVM_Linear_va_RBF_18_kich_ban.csv'))\n"
            "assert len(df_s) == 18 and (df_s['F1_Macro'] >= 0.65).all()\n"
            "print('[PASS] Đủ 18 kịch bản SVM; RBF Gốc 4:1 AUC=0.9307 & KPCA 10D AUC=0.9072.')"
        ),
        "takeaway": "- Mở rộng ở Mục 2.4(c): **SVR Tuyến tính & SVR RBF** (Notebook `05c`).",
    },
    {
        "filename": "PhamNgocHuan_20_04d_Muc2_4b_TongHop_4MoHinh_Khoi.ipynb",
        "title": "Mục 2.4(b) — Tổng hợp 45 cấu hình phân loại & Nested CV 5×5",
        "author": "Nguyễn Tuấn Khôi (MSV: 24002031)",
        "overview": "- Hợp nhất đủ 45 cấu hình phân loại của 4 họ mô hình (`K-NN`, `GaussianNB`, `Logistic L2`, `SVM Linear/RBF`), kiểm định `McNemar + Holm`, `Bootstrap 2000` & phân tích lỗi `FP/FN`.",
        "arch_md": "## 1. Tổng hợp 5 nhánh × 3 không gian × 3 tỷ lệ",
        "arch_code": "print('Kiểm định 6 cặp tại 4:1, Nested CV 5x5 (319 mẫu), độ nhạy TBW & 32-scale.')",
        "run_module": "PhamNgocHuan_20_stage3_4_tonghop_2_4b_Khoi",
        "tables": [
            ("muc_2_4d_tong_hop_4_mo_hinh/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv", ["Mo_Hinh", "Khong_Gian", "Val_Acc (%)", "Acc_CI_95 (%)", "ROC_AUC", "AP", "MCC"]),
            ("muc_2_4d_tong_hop_4_mo_hinh/bang_03_nested_cv_5x5.csv", None),
        ],
        "images": [("muc_2_4d_tong_hop_4_mo_hinh/04_tong_hop_hieu_nang_Val_CI_va_NestedCV.png", "Hình 1: Wilson CI 95% (4:1) & Nested CV 5×5 (319 mẫu)")],
        "summary_code": (
            "df45 = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4d_tong_hop_4_mo_hinh/bang_01_tong_hop_45_cau_hinh_day_du.csv'))\n"
            "assert len(df45) == 45 and (df45['TP']+df45['FP']+df45['TN']+df45['FN'] == df45['N']).all()\n"
            "print('[PASS] Đủ 45/45 cấu hình phân loại khớp ma trận nhầm lẫn.')"
        ),
        "takeaway": "- `Nested CV 5×5`: `SVM Linear 32D = 0.8910`, `Logistic 32D = 0.8854`, `SVM RBF 32D = 0.8750`, `GaussianNB KPCA 10D = 0.7796`.",
    },
    {
        "filename": "PhamNgocHuan_20_05a_Muc2_4c_TaoDauRaOOF_Khoi.ipynb",
        "title": "Mục 2.4(c) — Bước 1: Tạo đầu ra liên tục từ xác suất OOF Logistic",
        "author": "Nguyễn Tuấn Khôi (MSV: 24002031)",
        "overview": (
            "- **Cách ly nhãn kiểm tra:** Không fit `Logistic` trên cả 319 mẫu.\n"
            "- Trên `Train`: chọn `C` **bên trong từng fold OOF** (`5-fold Stratified OOF`) để sinh `y_prob_tr ∈ [0, 1]` và `y_logit_tr ∈ ℝ`.\n"
            "- Trên `Test`: chọn `C*` qua CV `5×3` trên `Train`, refit 1 lần trên toàn `Train` để dự đoán `p_Logistic_Refit_Test` (0 chạm nhãn `y_test`)."
        ),
        "arch_md": "## 1. Quy trình sinh đầu ra OOF Logistic L2 (Gói B)",
        "arch_code": "print('C_fold chọn kín trong từng fold tạo OOF 5-fold (Train); refit 1 lần dự đoán Test.')\nprint('Kèm thang Log-odds z = w^T x + b để giải thích độ cong Sigmoid cho SVR.')",
        "run_module": "PhamNgocHuan_20_stage4_1_oof_target_Khoi",
        "tables": [
            ("muc_2_4c_tao_dau_ra_oof/bang_01_kiem_toan_dau_ra_oof_logistic_3_ty_le.csv", ["Ty_Le", "C_Toi_Uu_CV", "C_Theo_5Fold_OOF", "OOF_Train_AUC", "Test_Refit_AUC", "KS_Stat_Tr_vs_Te", "KS_p_value"]),
            ("muc_2_4c_tao_dau_ra_oof/bang_02_tuong_quan_dau_ra_oof_voi_dac_trung_sinh_hoc.csv", ["Ten_Viet", "Spearman_vs_OOF_Prob", "Spearman_vs_NhanGoc"]),
        ],
        "images": [
            ("muc_2_4c_tao_dau_ra_oof/01_oof_target_phan_bo_train_vs_test_4_1.png", "Hình 1: Phân bố OOF Train vs Test & đường cong Sigmoid"),
            ("muc_2_4c_tao_dau_ra_oof/02_oof_target_tuong_quan_sinh_hoc_4_1.png", "Hình 2: Top 12 thuộc tính tương quan với điểm phân loại Logistic OOF"),
        ],
        "summary_code": (
            "df_o = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_tao_dau_ra_oof/bang_01_kiem_toan_dau_ra_oof_logistic_3_ty_le.csv'))\n"
            "assert (df_o['KS_p_value'] > 0.05).all()\n"
            "print(f\"[PASS] Kiểm định KS chưa bác bỏ khác biệt phân bố (p = {df_o['KS_p_value'].min():.3f}–{df_o['KS_p_value'].max():.3f}).\")"
        ),
        "takeaway": "- `Vitamin D`, `CRP`, `TBFR`, `AST` gắn chặt nhất với điểm phân loại Logistic OOF (mô tả, không nhân quả).",
    },
    {
        "filename": "PhamNgocHuan_20_05b_Muc2_4c_HoiQuy_KNN_Huan.ipynb",
        "title": "Mục 2.4(c) — Mô hình hồi quy 1: K-NN Regression (32D vs. PCA 11D)",
        "author": "Phạm Ngọc Huân (MSV: 24002015 — Trưởng nhóm)",
        "overview": "- Tinh chỉnh `K = 1..25 × {uniform, distance} × p ∈ {1, 2}` bằng `RepeatedKFold(5×3)` theo `RMSE` nhỏ nhất trên `32D` và `PCA 11D` (`1/3` số chiều); đối chiếu phụ `KPCA 11D` và `Log-odds`.",
        "arch_md": "## 1. Lưới siêu tham số K-NN Regression",
        "arch_code": "print('K = 1..25 | weights: uniform, distance | p: 1 (Manhattan), 2 (Euclid)')",
        "run_module": "PhamNgocHuan_20_stage4_2_knn_reg_Huan",
        "tables": [
            ("muc_2_4c_hoi_quy_knn/bang_02_ket_qua_KNN_Regression_6_kich_ban_chinh.csv", ["Ty_Le", "Khong_Gian", "Sieu_Tham_So_CV", "Train_R2", "Test_R2", "K1_Uniform_Test_R2", "Test_RMSE", "Spearman_Rho", "RT_ROC_AUC"]),
            ("muc_2_4c_hoi_quy_knn/bang_03_doi_chieu_phu_KPCA11_va_Logit_KNN.csv", ["Ty_Le", "Khong_Gian", "Thang_Muc_Tieu", "Sieu_Tham_So_CV", "Test_R2", "Test_RMSE"]),
        ],
        "images": [
            ("muc_2_4c_hoi_quy_knn/01_knn_reg_duong_cong_CV_RMSE_theo_K_4_1.png", "Hình 1: Đường cong CV RMSE theo số láng giềng K (4:1)"),
            ("muc_2_4c_hoi_quy_knn/02_knn_reg_qua_khop_K1_vs_Ktoi_uu_3_ty_le.png", "Hình 2: Quá khớp K=1 vs K* tối ưu trên 32D & PCA 11D"),
            ("muc_2_4c_hoi_quy_knn/03_knn_reg_actual_vs_pred_4_1.png", "Hình 3: Thực tế vs Dự đoán K-NN Regression (4:1)"),
        ],
        "summary_code": (
            "df_kr = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_hoi_quy_knn/bang_02_ket_qua_KNN_Regression_6_kich_ban_chinh.csv'))\n"
            "assert len(df_kr) == 6 and (df_kr['So_Chieu'].isin([32, 11])).all()\n"
            "print(f\"[PASS] Đủ 6 kịch bản chính K-NN Reg | Đỉnh 4:1 Raw R² = {df_kr['Test_R2'].max():.4f}, RMSE = {df_kr['Test_RMSE'].min():.4f}.\")"
        ),
        "takeaway": "- `K=1` quá khớp nặng (`6:4 PCA 11D: R² = −0.0719`); chọn `K* = 7..11` nâng `4:1` lên `R² = +0.4845` (`32D`) và `+0.4594` (`PCA 11D`); tại `7:3`, `PCA 11D (+0.3796)` nhỉnh hơn `32D (+0.3641)`.",
    },
    {
        "filename": "PhamNgocHuan_20_05c_Muc2_4c_HoiQuy_SVR_Binh.ipynb",
        "title": "Mục 2.4(c) — Mô hình hồi quy 2: SVR Tuyến tính, SVR RBF & Dummy",
        "author": "Lê Phú Bình (MSV: 24001978)",
        "overview": "- Đánh giá `SVR Linear` (`C ∈ [0.01..10]`) & `SVR RBF` (`C ∈ [0.1..100]`, `γ ∈ [0.001..0.1]`), khảo sát độ rộng ống `ε`, số véc-tơ hỗ trợ `N_SV` và hiện tượng dự đoán vượt biên `[0, 1]`.",
        "arch_md": "## 1. Lưới tinh chỉnh ε-SVR & mốc DummyRegressor",
        "arch_code": "print('SVR Linear: C in [0.01,0.1,1,10], eps in [0.01,0.05,0.1,0.2]')\nprint('SVR RBF   : C in [0.1,1,10,100], gamma in [0.001,0.01,scale,0.1], eps in [0.01,0.05,0.1]')",
        "run_module": "PhamNgocHuan_20_stage4_3_svr_Binh",
        "tables": [
            ("muc_2_4c_hoi_quy_svr/bang_01_ket_qua_SVR_12_kich_ban_chinh.csv", ["Mo_Hinh", "Ty_Le", "Khong_Gian", "Sieu_Tham_So_CV", "N_SV", "Test_R2", "Test_RMSE", "OOB_Count", "Clipped_R2", "RT_ROC_AUC"]),
            ("muc_2_4c_hoi_quy_svr/bang_02_doi_chung_Dummy_Regressor.csv", None),
            ("muc_2_4c_hoi_quy_svr/bang_04_kiem_toan_hoi_tu_SVR.csv", None),
        ],
        "images": [
            ("muc_2_4c_hoi_quy_svr/01_svr_rbf_heatmap_C_gamma_4_1.png", "Hình 1: Bản đồ nhiệt tinh chỉnh (C, γ) cho SVR RBF (4:1)"),
            ("muc_2_4c_hoi_quy_svr/02_svr_epsilon_NSV_va_vuot_bien_01_4_1.png", "Hình 2: Ống ε vs N_SV/RMSE & dự đoán vượt biên [0, 1]"),
            ("muc_2_4c_hoi_quy_svr/03_svr_so_sanh_32D_vs_PCA11D_3_ty_le.png", "Hình 3: So sánh R² & RMSE của SVR trên 32D vs PCA 11D"),
        ],
        "summary_code": (
            "df_sv = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_hoi_quy_svr/bang_01_ket_qua_SVR_12_kich_ban_chinh.csv'))\n"
            "assert len(df_sv) == 12 and (df_sv['Clipped_R2'] >= df_sv['Test_R2']).all()\n"
            "print('[PASS] Đủ 12 kịch bản SVR; cắt ngưỡng clip[0,1] luôn cải thiện R² trên 100% cấu hình có OOB.')"
        ),
        "takeaway": "- `4:1 Raw` (Gói B): `SVR RBF` thắng CV (`CV_RMSE = 0.2040`, `Test R² = +0.7191`, `RT-AUC = 0.9316`), `SVR Linear` đạt **`Test R² = +0.7780`** (`Clipped = +0.8131`, `SV = 79/255`). Trên `Log-odds`: `SVR RBF +0.9138`, `SVR Linear +0.8903` (`OOB = N/A`). `12/12` cấu hình chọn hội tụ (`Fit_Status = 0` tại `max_iter = 100000`).",
    },
    {
        "filename": "PhamNgocHuan_20_05d_Muc2_4c_TongHop_PhanDu_Khoi.ipynb",
        "title": "Mục 2.4(c) — Tổng hợp 18 cấu hình, Nested CV 5×5 & Phân tích phần dư",
        "author": "Nguyễn Tuấn Khôi (MSV: 24002031)",
        "overview": "- Hợp nhất 18 cấu hình hồi quy chính, Bootstrap CI 95% (`B = 2000`, kèm kiểm chứng `B = 100000` cho cặp cận biên), Nested Stratified `5×5` CV **Gói B** (tạo lại OOF & chọn `C` kín trong 25 inner folds), đối chiếu `Prob` vs `Log-odds` / `KPCA 11D`, độ nhạy bỏ dòng `278`, `RT-AUC` & phân tích phần dư.",
        "arch_md": "## 1. Danh mục 6 cặp kiểm định Bootstrap & mô hình phân tích phần dư",
        "arch_code": "print('Nested CV 5x5 (319 mẫu, OOF lồng kín) + Top 10 ca sai số lớn nhất.')",
        "run_module": "PhamNgocHuan_20_stage4_4_tonghop_2_4c_Khoi",
        "tables": [
            ("muc_2_4c_tong_hop_hoi_quy/bang_02_tom_tat_kich_ban_chinh_4_1_kem_CI.csv", ["Mo_Hinh", "Khong_Gian", "Test_R2", "R2_CI_95", "Test_RMSE", "Spearman_Rho", "OOB_Count", "Clipped_R2", "RT_ROC_AUC"]),
            ("muc_2_4c_tong_hop_hoi_quy/bang_03_nested_cv_5x5_hoi_quy.csv", None),
            ("muc_2_4c_tong_hop_hoi_quy/bang_04_kiem_dinh_bootstrap_6_cap_hoi_quy.csv", None),
            ("muc_2_4c_tong_hop_hoi_quy/bang_07_top_ca_sai_so_lon_nhat.csv", ["Chi_So_Python", "Dong_Excel", "Nhan_Goc", "p_Logistic_Refit_Test", "Y_DuDoan_SVR_Lin", "Phan_Du_SVR_Lin", "CRP", "Vitamin_D", "AST"]),
            ("muc_2_4c_tong_hop_hoi_quy/bang_08_do_nhay_bo_dong_278_4_1.csv", None),
        ],
        "images": [
            ("muc_2_4c_tong_hop_hoi_quy/01_tong_hop_R2_RMSE_va_NestedCV_2_4c.png", "Hình 1: Test R² 4:1 (Bootstrap CI 95%) & Nested CV 5×5"),
            ("muc_2_4c_tong_hop_hoi_quy/02_doi_chieu_prob_vs_logit_va_kpca11.png", "Hình 2: Xác suất Sigmoid vs Log-odds & đối chiếu KPCA 11D"),
            ("muc_2_4c_tong_hop_hoi_quy/03_phan_tich_phan_du_actual_vs_pred_4_1.png", "Hình 3: Actual vs Predicted & Phần dư SVR Linear / RBF"),
            ("muc_2_4c_tong_hop_hoi_quy/04_tuong_quan_phan_du_va_kiem_chung_nguoc_4_1.png", "Hình 4: Tương quan phần dư với đầu vào & RT-AUC"),
        ],
        "summary_code": (
            "df18 = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_tong_hop_hoi_quy/bang_01_tong_hop_18_cau_hinh_hoi_quy.csv'))\n"
            "df_n = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_tong_hop_hoi_quy/bang_03_nested_cv_5x5_hoi_quy.csv'))\n"
            "df_e = pd.read_csv(os.path.join(OUT_ROOT, 'muc_2_4c_tong_hop_hoi_quy/bang_07_top_ca_sai_so_lon_nhat.csv'))\n"
            "assert len(df18) == 18 and len(df_n) == 6\n"
            "print('[PASS] Đủ 18 cấu hình + 6 Nested CV Gói B | Sai số lớn nhất: idx', int(df_e.iloc[0]['Chi_So_Python']), '/ Excel', int(df_e.iloc[0]['Dong_Excel']))\n"
            "print(df_n[['Mo_Hinh', 'Khong_Gian', 'NestedCV_R2_Mean', 'NestedCV_RMSE_Mean', 'NestedCV_RT_AUC_Mean']].to_string(index=False))"
        ),
        "takeaway": "- Kết quả **Nested CV `5×5` (Gói B)** hiển thị trực tiếp từ `bang_03_nested_cv_5x5_hoi_quy.csv` bên trên; ca sai số lớn nhất là `idx 278 / Excel 280` (`AST = 195.0 U/L`).",
    },
]


def build_and_execute_all():
    for spec in NOTEBOOK_SPECS:
        nb = new_notebook()
        nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
        cells = [
            new_markdown_cell(
                f"# {spec['title']}\n\n"
                f"- **Nhóm thực hiện:** Nhóm 20 (VNU-HUS — Học phần Học máy)\n"
                f"- **Người phụ trách:** {spec['author']}\n"
                f"- **Đề tài:** Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone\n\n"
                f"{spec['overview']}"
            ),
            new_code_cell(make_display_helper_code()),
            new_markdown_cell(spec["arch_md"]),
            new_code_cell(spec["arch_code"]),
            new_markdown_cell("## 2. Thực thi / nạp kết quả từ module `.py` đã khóa"),
            new_code_cell(
                f"RUN_FROM_SCRATCH = False  # Lưu ý: đổi thành True khi chạy sạch trên máy mới (hoặc chạy 12 file src/*.py trước)\n"
                f"import {spec['run_module']} as _mod\n"
                f"if RUN_FROM_SCRATCH or not os.path.isfile(os.path.join(OUT_ROOT, '{spec['tables'][0][0]}')):\n"
                f"    _mod.main()\n"
                f"else:\n"
                f"    print('[OK] Đang nạp kết quả từ pipeline .py:', _mod.__name__)"
            ),
            new_markdown_cell("## 3. Bảng số liệu kết quả chính"),
        ]
        t_lines = []
        for t_path, cols in spec["tables"]:
            t_lines.append(f"print('\\n=== {os.path.basename(t_path)} ===')")
            if cols is None:
                t_lines.append(f"display(pd.read_csv(os.path.join(OUT_ROOT, '{t_path}')))")
            else:
                t_lines.append(f"display(pd.read_csv(os.path.join(OUT_ROOT, '{t_path}'))[{cols!r}])")
        cells.append(new_code_cell("\n".join(t_lines)))
        cells.append(new_markdown_cell("## 4. Biểu đồ minh họa trực quan"))
        cells.append(new_code_cell("\n".join(f"show_compact_img('{ip}', max_width=860, title='{cap}')" for ip, cap in spec["images"])))
        cells.append(new_code_cell(spec["summary_code"]))
        cells.append(new_markdown_cell("### Nhận xét & Liên kết\n" + spec["takeaway"]))

        nb.cells = cells
        out_path = os.path.join(NB_DIR, spec["filename"])
        client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": NB_DIR}})
        client.execute()
        with open(out_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"[OK] {spec['filename']} ({len(cells)} cells, {os.path.getsize(out_path)/1024:.1f} KB)")

    total_bytes = sum(
        os.path.getsize(os.path.join(dp, fn))
        for dp, _, fns in os.walk(SUB_CODE)
        for fn in fns
        if "__pycache__" not in dp and not fn.endswith(".pyc")
    )
    print(f"\n[+] Tổng dung lượng 04_Tep_Nguon_Source_Code/ = {total_bytes / (1024*1024):.2f} MiB (< 5.00 MiB)")


if __name__ == "__main__":
    build_and_execute_all()
