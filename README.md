# Phân loại tình trạng sỏi túi mật từ 32 đặc trưng ngoài siêu âm trên bộ dữ liệu UCI Gallstone

Bài tập lớn môn **Học máy (*Machine Learning*)** — **Nhóm số 20**, Trường Đại học Khoa học Tự nhiên, ĐHQGHN (VNU-HUS).  
Phạm vi hoàn thiện: **Mục 2.1 – 2.4(c)** | Hạt giống tái lập: `random_state = 2006` | Quy ước số: dấu chấm thập phân, thống nhất làm tròn `ROUND_HALF_UP`.

> **Lưu ý quan trọng khi nộp bài:** **CHỈ NỘP** thư mục [`01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/`](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/). Thư mục `02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/` chứa dữ liệu gốc & bảng đối chiếu nội bộ để tái lập và rà soát trên GitHub; thư mục `03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/` chứa script sinh báo cáo, slide, README và kiểm định.

## Liên kết nhanh sản phẩm chính

- **Báo cáo PDF (A4, 25 trang):** [PhamNgocHuan_20_report.pdf](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/01_Ban_Bao_Cao_Report/PhamNgocHuan_20_report.pdf)
- **Slide trình chiếu (26 slide 16:9):** [PPTX](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/02_Ban_Trinh_Chieu_Slide/PhamNgocHuan_20_presentation.pptx) | [PDF](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/02_Ban_Trinh_Chieu_Slide/PhamNgocHuan_20_presentation.pdf)
- **Hướng dẫn chi tiết gói nộp:** [PhamNgocHuan_20_readme.md](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/03_File_Van_Ban_Readme/PhamNgocHuan_20_readme.md) | [TXT](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/03_File_Van_Ban_Readme/PhamNgocHuan_20_readme.txt)
- **Mã nguồn nộp (1.83 MiB, 0 dữ liệu cấm):** [04_Tep_Nguon_Source_Code/](01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/04_Tep_Nguon_Source_Code/) (`13 .py`, `12 .ipynb`, `requirements.txt`)

## Thành viên Nhóm 20 & Phân công theo 4 giai đoạn

| Họ và tên | Mã SV | Vai trò | Nhiệm vụ chính (Mục 2.1 – 2.4c) |
| :--- | :---: | :---: | :--- |
| **Phạm Ngọc Huân** | `24002015` | Trưởng nhóm *(đại diện nộp bài)* | **GĐ 1 (2.1):** Kiểm toán Strict OOXML, khóa SHA-256, lọc `39 → 32` biến sạch, Fisher exact, khóa 3 tỷ lệ chia `4:1 / 7:3 / 6:4`. **GĐ 3 (2.4a):** Phân loại **K-NN**. **GĐ 4 (2.4c):** **K-NN Regression** (`32D` vs `PCA 11D`), Báo cáo PDF/XeLaTeX, 26 Slide, README & đóng gói mục `01_`. |
| **Nguyễn Tuấn Khôi** | `24002031` | Thành viên | **GĐ 2 (2.2 & 2.3):** **PCA & SparsePCA** (`10D`/`11D`), **K-Means** ẩn nhãn (`k = 1..8`, thêm nhánh `31D` bỏ `Gender`). **GĐ 3 (2.4a–b):** **Gaussian Naïve Bayes**, **Hồi quy Logistic L2**, tổng hợp 45 cấu hình & McNemar/Holm. **GĐ 4 (2.4c):** Điểm **OOF Logistic (Gói B)**, tổng hợp 18 cấu hình hồi quy, Bootstrap & độ nhạy dòng `278`. |
| **Lê Phú Bình** | `24001978` | Thành viên | **GĐ 2 (2.2):** **Kernel PCA 10D** (4 cấu hình / 3 họ nhân PSD, kiểm chứng phổ sigmoid). **GĐ 3 (2.4a):** **SVM Tuyến tính & RBF**, minh họa 2D & `DummyClassifier`. **GĐ 4 (2.4c):** **SVR Tuyến tính & RBF** (`32D` vs `PCA 11D`, ống `ε`, `SV`, kiểm toán hội tụ `100000` lặp, chiếu `[0, 1]`) & `DummyRegressor`. |

## Cấu trúc kho lưu trữ

```text
uci-gallstone-ml-classification/
├── 01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom/   # Gói NỘP CHÍNH THỨC (duy nhất mục này nộp GV)
│   ├── 01_Ban_Bao_Cao_Report/              # PhamNgocHuan_20_report.pdf (25 trang A4)
│   ├── 02_Ban_Trinh_Chieu_Slide/           # PPTX + PDF (26 slide 16:9)
│   ├── 03_File_Van_Ban_Readme/             # README TXT (<= 82 ký tự/dòng) + MD
│   └── 04_Tep_Nguon_Source_Code/           # 13 .py, 12 .ipynb, requirements.txt (1.83 MiB)
├── 02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/   # Dữ liệu gốc UCI, PKL chia tập & CSV/biểu đồ tham chiếu
└── 03_Tai_Lieu_Tao_Bao_Cao_Va_Slide/       # Script dựng báo cáo, slide, notebook, README & kiểm định
```

## Nguồn dữ liệu & Công khai mâu thuẫn nhãn gốc

- **Bài báo gốc:** Esen, İ., Arslan, H., Aktürk Esen, S., Gülşen, M., Kültekin, N., & Özdemir, O. (2024). *Medicine*, **103(8), e37258**. DOI: `10.1097/MD.0000000000037258`.
- **UCI Machine Learning Repository (#1150):** https://archive.ics.uci.edu/dataset/1150/gallstone-1
- **Tệp gốc:** `dataset-uci.xlsx` (`78,082` bytes, Strict OOXML, **319 bản ghi**; trang UCI ghi `320` do tính cả tiêu đề), SHA-256 `FF197F8C7BB458DB49DA2BB8A3EF006C5CD97EE34A4776C79B286C81FF748897`.
- **Quy ước nhãn & mâu thuẫn nguồn:** Dự án giữ nguyên dữ liệu thô và gắn nhãn trung tính theo phần *Methods*: **`Mã 0 (Đối chứng theo Methods)` = `161`**, **`Mã 1 (Có sỏi theo Methods)` = `158`**. Cùng đoạn *Methods* lại ghi tổng `161`, trong khi *Abstract*, từ điển UCI và bài PLOS ONE (`10.1371/journal.pone.0342945`) ghi `0 = có sỏi`. Bảng đối chiếu hoán đổi lớp dương (`bang_09`, `SVM RBF 32D 4:1`): `Acc = 89.06%`, `F1-Macro = 0.8904`, `ROC-AUC = 0.9307`, `MCC = 0.7847` bất biến; `Recall 84.38% ↔ Specificity 93.75%`.
- **Đích hồi quy Mục 2.4(c) — Gói B (lồng kín 2 cấp):** Là **điểm phân loại (xác suất ước lượng của Logistic L2)**, không phải thang đo lâm sàng. `C` được chọn kín trong từng fold tạo OOF và tái tạo OOF bên trong cả **25 fold inner** của Nested CV `5×5`.

## Tóm tắt kết quả Nested Stratified `5×5` CV (`ROUND_HALF_UP`)

### Phân loại (Mục 2.4a–b, `319` bản ghi)

| Mô hình | Gốc `32D` AUC | `PCA 10D` AUC | `KPCA 10D` AUC | Acc (`32D`) |
| :--- | :---: | :---: | :---: | :---: |
| SVM Linear | `0.8910 ± 0.0371` | `0.8230` | `0.7899 ± 0.0853` | `80.88%` |
| Logistic L2 | `0.8854 ± 0.0320` | `0.8192` | `0.7936 ± 0.0885` | `79.33%` |
| SVM RBF | `0.8750 ± 0.0434` | `0.8013` | `0.8048 ± 0.0795` | `79.00%` |
| K-NN | `0.7294 ± 0.0892` | `0.7181` | `0.6932 ± 0.0732` | `62.69%` |
| GaussianNB | `0.7236 ± 0.0644` | `0.7653` | `0.7796 ± 0.0832` | `64.90%` |

### Hồi quy chuyển tiếp Gói B (Mục 2.4c, `319` bản ghi, 25 tập OOF kín)

| Mô hình | Không gian | Nested CV `R²` | Nested CV `RMSE` | Spearman `ρ` | `RT-AUC` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SVR RBF | Gốc `32D` | `+0.6796 ± 0.1480` | `0.1967 ± 0.0498` | `0.8530` | `0.8401` |
| SVR Linear | Gốc `32D` | `+0.6591 ± 0.1732` | `0.2025 ± 0.0546` | `0.8905` | `0.8377` |
| SVR RBF | `PCA 11D` | `+0.5201 ± 0.0812` | `0.2447 ± 0.0272` | `0.7317` | `0.7840` |
| SVR Linear | `PCA 11D` | `+0.4988 ± 0.1054` | `0.2496 ± 0.0333` | `0.7257` | `0.7876` |
| K-NN Reg | Gốc `32D` | `+0.3832 ± 0.1262` | `0.2769 ± 0.0354` | `0.6514` | `0.7438` |
| K-NN Reg | `PCA 11D` | `+0.3241 ± 0.0991` | `0.2906 ± 0.0297` | `0.5630` | `0.7089` |

## Cài đặt & Chạy lại từ đầu

- **Yêu cầu môi trường:** **`Python >= 3.12`** (đã kiểm thử trên `Python 3.12.10`, `numpy 2.5.4`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `pandas 3.0.6`). *(Nếu dùng `Python 3.10–3.11`, bỏ dấu ghim phiên bản `==` trong `requirements.txt` trước khi cài đặt.)*

```powershell
cd 01_Bai_Lam_Chinh_Thuc_Nop_GV_Va_Nhom\04_Tep_Nguon_Source_Code
pip install -r requirements.txt
```

Chạy sạch toàn bộ 12 giai đoạn (đọc dữ liệu tự động từ `02_Kho_Du_Lieu_Va_Ket_Qua_Tham_Chieu/data_raw/dataset-uci.xlsx`):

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

Kiểm định tự động 10 tiêu chí bắt buộc:

```powershell
python -B ..\..\..\03_Tai_Lieu_Tao_Bao_Cao_Va_Slide\verify_all_checks_ck.py --final
```
