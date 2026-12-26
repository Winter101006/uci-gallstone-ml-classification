================================================================================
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
  │       (Báo cáo A4, 25 trang PDF gồm Phụ lục A cặp 5 thành phần)
  ├── 02_Ban_Trinh_Chieu_Slide/
  │   ├── PhamNgocHuan_20_presentation.pptx
  │   └── PhamNgocHuan_20_presentation.pdf
  │       (Bộ 26 slide 16:9: 23 trình bày + 3 phụ lục kỹ thuật)
  ├── 03_File_Van_Ban_Readme/
  │   ├── PhamNgocHuan_20_readme.txt   (Bản văn bản thuần UTF-8 này)
  │   └── PhamNgocHuan_20_readme.md    (Bản Markdown đồng bộ bảng biểu)
  └── 04_Tep_Nguon_Source_Code/        (1.83 MiB < 5.00 MiB, 0 dữ liệu cấm)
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
                  32D 4:1, đổi dấu điểm): Acc 89.06% & AUC 0.9307 bất biến;
                  Recall 84.38% <-> Spec 93.75%.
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
  +------------+------------------+--------+------------------+--------+
  | Mô hình    |   Gốc 32D AUC    | PCA10  |   KPCA 10D AUC   | Acc32D |
  +------------+------------------+--------+------------------+--------+
  | SVM Linear | 0.8910 +/- 0.037 | 0.8230 | 0.7899 +/- 0.085 | 80.88% |
  | Logistic   | 0.8854 +/- 0.032 | 0.8192 | 0.7936 +/- 0.089 | 79.33% |
  | SVM RBF    | 0.8750 +/- 0.043 | 0.8013 | 0.8048 +/- 0.080 | 79.00% |
  | K-NN       | 0.7294 +/- 0.089 | 0.7181 | 0.6932 +/- 0.073 | 62.69% |
  | GaussianNB | 0.7236 +/- 0.064 | 0.7653 | 0.7796 +/- 0.083 | 64.90% |
  +------------+------------------+--------+------------------+--------+
  Ghi chú: PCA 10D giữ 85.70%; PCA 11D giữ 88.16%; KPCA Cosine 10D giữ 86.64%
           (trong không gian nhân). Sigmoid bị loại (trị âm 1.80% / 20.77%).
           Thống nhất ROUND_HALF_UP mọi CSV/bảng: SVM Linear PCA 4:1 = 78.13%.
           Exact McNemar + Holm (4:1): 0/6 cặp p_Holm < 0.05.
           GaussianNB KPCA 10D (4:1): AUC = 0.8613 (Acc 76.56%).
           K-Means k=2 ẩn nhãn: 32D ARI giới = 0.8088, ARI mã sỏi = 0.0245;
           31D bỏ Gender: ARI giới = 0.7102, ARI mã sỏi = 0.0267.

  B) 18 cấu hình hồi quy chính Gói B (Mục 2.4c): Test R2 (RMSE)
  +------------+-------+----------------+----------------+----------------+
  | Mô hình    | KG    |  4:1 (64 mẫu)  |  7:3 (96 mẫu)  | 6:4 (128 mẫu)  |
  +------------+-------+----------------+----------------+----------------+
  | K-NN Reg   | 32D   | +0.485 (0.252) | +0.364 (0.310) | +0.363 (0.303) |
  | K-NN Reg   | PCA11 | +0.459 (0.258) | +0.380 (0.306) | +0.349 (0.307) |
  | SVR Linear | 32D   | +0.778 (0.166) | +0.638 (0.234) | +0.588 (0.244) |
  | SVR Linear | PCA11 | +0.526 (0.242) | +0.483 (0.280) | +0.491 (0.271) |
  | SVR RBF    | 32D   | +0.719 (0.186) | +0.718 (0.207) | +0.717 (0.202) |
  | SVR RBF    | PCA11 | +0.575 (0.229) | +0.540 (0.264) | +0.521 (0.263) |
  +------------+-------+----------------+----------------+----------------+
  Mốc Dummy (mean): R2 = -0.0031 (4:1), -0.0234 (7:3), -0.0044 (6:4).

  C) Nested Stratified 5x5 CV hồi quy - Gói B (319 bản ghi, 25 tập OOF kín)
  +------------+-------+-------------------+------------------+--------+
  | Mô hình    | KG    |   Nested CV R2    |  Nested CV RMSE  | RT-AUC |
  +------------+-------+-------------------+------------------+--------+
  | K-NN Reg   | 32D   | +0.3832 +/- 0.126 | 0.2769 +/- 0.035 | 0.7438 |
  | K-NN Reg   | PCA11 | +0.3241 +/- 0.099 | 0.2906 +/- 0.030 | 0.7089 |
  | SVR Linear | 32D   | +0.6591 +/- 0.173 | 0.2025 +/- 0.055 | 0.8377 |
  | SVR Linear | PCA11 | +0.4988 +/- 0.105 | 0.2496 +/- 0.033 | 0.7876 |
  | SVR RBF    | 32D   | +0.6796 +/- 0.148 | 0.1967 +/- 0.050 | 0.8401 |
  | SVR RBF    | PCA11 | +0.5201 +/- 0.081 | 0.2447 +/- 0.027 | 0.7840 |
  +------------+-------+-------------------+------------------+--------+

  D) Điểm kiểm toán & chẩn đoán chính (Mục 2.4c - Gói B)
  - Chọn C theo 5 fold OOF (4:1): [100, 5, 1, 5, 10].
  - Kiểm định KS (mô tả): 4:1 p=0.830, 7:3 p=0.113, 6:4 p=0.299
    (ở mức 5%, chưa đủ bằng chứng bác bỏ giả thuyết cùng phân phối).
  - Hội tụ SVR (max_iter=100000): 12/12 cấu hình chọn đạt mã 0;
    26/384 cấu hình lưới & 365/5760 lượt CV chạm trần lặp;
    outer refit Gói B: 29/30 đạt mã 0.
  - Log-odds (4:1, 32D, OOB=N/A): SVR RBF R2=0.9138, SVR-L R2=0.8903.
  - Chiếu biên [0,1] (4:1, 32D): SVR-L 0.7780->0.8131, RBF 0.7191->0.7731.
  - Bootstrap B=100000 (SVR-L vs RBF 32D): dR2 CI [-0.019190, +0.160037] (chứa 0).
  - Độ nhạy bỏ dòng 278 (64->63): AUC Logistic 0.8818->0.9103,
    SVR-L 0.9214, SVR RBF 0.9294.
================================================================================
