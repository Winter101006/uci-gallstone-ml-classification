# BÀI TẬP LỚN HỌC MÁY (MỤC 2.1 – 2.4c) — NHÓM 20, VNU-HUS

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
└── 04_Tep_Nguon_Source_Code/          (1.83 MiB < 5.00 MiB, 0 dữ liệu cấm)
    ├── requirements.txt
    ├── src/        (13 tệp Python .py độc lập)
    └── notebooks/  (12 Jupyter Notebook .ipynb đã thực thi sạch)
```

| Hạng mục | Thư mục nộp | Tệp chuẩn | Quy cách |
| :---: | :--- | :--- | :--- |
| **1** | `01_Ban_Bao_Cao_Report/` | `PhamNgocHuan_20_report.pdf` | Đầy đủ Mục 2.1–2.4(c), khổ A4, 25 trang PDF (gồm Phụ lục A: cặp 5 thành phần) |
| **2** | `02_Ban_Trinh_Chieu_Slide/` | `PhamNgocHuan_20_presentation.pptx` / `.pdf` | 26 slide 16:9 (23 trình bày + 3 phụ lục kỹ thuật) |
| **3** | `03_File_Van_Ban_Readme/` | `PhamNgocHuan_20_readme.txt` & `.md` | Hướng dẫn cài đặt, lưu ý nhãn gốc & chạy sạch |
| **4** | `04_Tep_Nguon_Source_Code/` | `13` `.py` + `12` `.ipynb` + `requirements.txt` | `1.83 MiB` (`< 5.00 MiB`), `0` dữ liệu cấm |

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
- **Công khai quy ước nhãn & mâu thuẫn gốc:** Giữ nguyên dữ liệu thô, gắn nhãn trung tính theo phần *Methods*: **`Mã 1 (Có sỏi theo Methods)` = `158`** (`90` nữ + `68` nam), **`Mã 0 (Đối chứng theo Methods)` = `161`** (`67` nữ + `94` nam). Cùng đoạn *Methods* lại ghi tổng `161`, trong khi *Abstract*, từ điển UCI và bài PLOS ONE (`10.1371/journal.pone.0342945`) ghi `0 = có sỏi`. Hoán đổi lớp dương (`SVM RBF 32D 4:1`, đảo đồng thời dấu điểm): `Acc = 89.06%` và `ROC-AUC = 0.9307` bất biến; `Recall 84.38% ↔ Specificity 93.75%`.
- **Đích hồi quy Mục 2.4(c) — Gói B (lồng kín 2 cấp):** Là **điểm phân loại (xác suất ước lượng của Logistic L2)**, không phải thang đo lâm sàng. Hệ số `C` được chọn kín trong từng fold tạo OOF, và toàn bộ điểm OOF được tái tạo bên trong cả **25 fold inner** (`5 outer × 5 inner`) của Nested CV `5×5`.

## 3. Tóm tắt kết quả chính (`ROUND_HALF_UP`)

### A. Phân loại — Nested Stratified `5×5` CV (Mục 2.4a–b, `319` bản ghi)
| Mô hình | Gốc 32D AUC | PCA 10D AUC | KPCA 10D AUC | Acc (32D) |
| :--- | :---: | :---: | :---: | :---: |
| SVM Linear | `0.8910 ± 0.037` | `0.8230` | `0.7899 ± 0.085` | 80.88% |
| Logistic | `0.8854 ± 0.032` | `0.8192` | `0.7936 ± 0.089` | 79.33% |
| SVM RBF | `0.8750 ± 0.043` | `0.8013` | `0.8048 ± 0.080` | 79.00% |
| K-NN | `0.7294 ± 0.089` | `0.7181` | `0.6932 ± 0.073` | 62.69% |
| GaussianNB | `0.7236 ± 0.064` | `0.7653` | `0.7796 ± 0.083` | 64.90% |

- **Điểm nhấn:** `PCA 10D` giữ **`85.70%`**; `PCA 11D` giữ **`88.16%`**; `KPCA Cosine 10D` giữ **`86.64%`** (trong không gian nhân); `sigmoid` bị loại vì trị riêng âm (`1.80%` tại `γ=0.01, coef0=0`; `20.77%` mặc định). Toàn bộ CSV và báo cáo thống nhất `ROUND_HALF_UP` (`SVM Linear PCA 4:1 = 78.13%`). Exact McNemar + Holm (`4:1`): **`0/6`** cặp `p_Holm < 0.05`. `GaussianNB KPCA 10D (4:1)` đạt `AUC = 0.8613`. `K-Means k = 2`: `32D ARI giới = 0.8088` vs `mã sỏi = 0.0245` (`31D` bỏ `Gender`: `0.7102` vs `0.0267`).

### B. Hồi quy Mục 2.4(c) — 18 cấu hình chính Gói B: `Test R² (RMSE)`
| Mô hình | Không gian | 4:1 (64 mẫu) | 7:3 (96 mẫu) | 6:4 (128 mẫu) | RT-AUC (4:1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| K-NN Reg | Gốc 32D | `+0.4845` (0.2522) | `+0.3641` (0.3101) | `+0.3626` (0.3033) | 0.7939 |
| K-NN Reg | PCA 11D | `+0.4594` (0.2583) | `+0.3796` (0.3063) | `+0.3490` (0.3065) | 0.7803 |
| SVR Linear | Gốc 32D | `+0.7780` (0.1655) | `+0.6382` (0.2339) | `+0.5881` (0.2438) | 0.9219 |
| SVR Linear | PCA 11D | `+0.5261` (0.2419) | `+0.4830` (0.2796) | `+0.4910` (0.2710) | 0.8311 |
| SVR RBF | Gốc 32D | `+0.7191` (0.1862) | `+0.7177` (0.2066) | `+0.7170` (0.2021) | 0.9316 |
| SVR RBF | PCA 11D | `+0.5747` (0.2291) | `+0.5397` (0.2638) | `+0.5213` (0.2629) | 0.8672 |

- **Mốc `Dummy (mean)`:** `R² = -0.0031` (`4:1`), `-0.0234` (`7:3`), `-0.0044` (`6:4`).

### C. Hồi quy Mục 2.4(c) — Nested Stratified `5×5` CV (Gói B, 25 tập OOF kín)
| Mô hình | Không gian | Nested CV `R²` | Nested CV `RMSE` | Spearman `ρ` | `RT-AUC` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| K-NN Reg | Gốc 32D | `+0.3832 ± 0.1262` | `0.2769 ± 0.0354` | 0.6514 | 0.7438 |
| K-NN Reg | PCA 11D | `+0.3241 ± 0.0991` | `0.2906 ± 0.0297` | 0.5630 | 0.7089 |
| SVR Linear | Gốc 32D | `+0.6591 ± 0.1732` | `0.2025 ± 0.0546` | 0.8905 | 0.8377 |
| SVR Linear | PCA 11D | `+0.4988 ± 0.1054` | `0.2496 ± 0.0333` | 0.7257 | 0.7876 |
| SVR RBF | Gốc 32D | `+0.6796 ± 0.1480` | `0.1967 ± 0.0498` | 0.8530 | 0.8401 |
| SVR RBF | PCA 11D | `+0.5201 ± 0.0812` | `0.2447 ± 0.0272` | 0.7317 | 0.7840 |

- **Chọn `C` theo 5 fold OOF (`4:1`):** `[100, 5, 1, 5, 10]`. **Kiểm định KS (mô tả):** `4:1 p = 0.830`, `7:3 p = 0.113`, `6:4 p = 0.299` (chưa đủ bằng chứng bác bỏ cùng phân phối ở mức `5%`).
- **Hội tụ SVR (`max_iter = 100000`):** `12/12` cấu hình chọn đạt mã `0`; `26/384` cấu hình toàn lưới & `365/5760` lượt CV chạm trần lặp; outer refit Gói B: **`29/30`** đạt mã `0`.
- **Log-odds (`4:1, 32D`, `OOB = N/A`):** `SVR RBF R² = 0.9138`, `SVR Linear R² = 0.8903`.
- **Phép chiếu `[0, 1]` (`4:1, 32D`):** `SVR Linear`: `0.7780 → 0.8131`; `SVR RBF`: `0.7191 → 0.7731`.
- **Bootstrap `B = 100000` (`SVR Linear vs RBF 32D`):** `ΔR² CI = [-0.019190, +0.160037]` (chứa `0`). **Độ nhạy bỏ dòng `278` (`64 → 63`):** AUC `Logistic` `0.8818 → 0.9103`, `SVR Linear = 0.9214`, `SVR RBF = 0.9294`.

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
