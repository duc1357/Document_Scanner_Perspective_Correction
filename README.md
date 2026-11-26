# DocuScan — Ứng dụng Quét & Hiệu chỉnh Phối cảnh Tài liệu trên Nền Lộn Xộn (`121036`)

Dự án Bài tập lớn kết thúc học phần **Xử lý ảnh và Thị giác máy tính (`121036`)** — Trường Đại học Giao thông Vận tải TP.HCM (UT-HCMC), Giảng viên hướng dẫn: **TS. Võ Thượng Anh**.

Dự án tuân thủ đầy đủ khung đánh giá 3 trục của học phần:
1. **Thách thức thực tế $C$:** Định vị tứ giác biên trang tài liệu trên **nền lộn xộn và suy giảm tương phản biên** (vân bàn gỗ, vật dụng văn phòng chạm biên, bóng đổ) đánh giá trên **26 ảnh chụp thực tế** phân thành 3 tầng cường độ (`Nhẹ / Trung bình / Nặng`, tách độc lập tập `dev` = 6 ảnh và tập `eval` = 20 ảnh).
2. **Giải pháp lý thuyết $P$ (Mức 3 trên Thang tính mới):** Kết hợp ứng viên bề mặt **HSV–Otsu** với hàm mục tiêu **Độ tương phản vành đai biên $\Delta_{\text{ring}}(Q)$**, kèm dự đoán định lượng trước điểm gãy ($\Delta I_{\text{biên}} < 15$ trên nền đồng màu trắng).
3. **Thực nghiệm chặt chẽ `E1 – E4` & Ứng dụng hoàn chỉnh:** Đầy đủ mã nguồn `Baseline` đối chiếu, script tái tạo tự động 4 thí nghiệm bắt buộc `E1 – E4`, giao diện Desktop **DocuScan** (`CustomTkinter`) và tiện ích xuất **Multi-page Searchable PDF chuẩn A4 (300 DPI + OCR Tiếng Việt/Anh)**.

---

## 1. Cấu trúc Sản phẩm Nộp

```text
Document_Scanner_Perspective_Correction/
├── modules/                                  # Các module thuật toán CV cổ điển & Baseline tham chiếu
│   ├── __init__.py
│   ├── baseline_scanner.py                   # Baseline chuẩn: Canny(75,200) + Max-Area RDP 4 đỉnh + Global Otsu
│   ├── edge_detector.py                      # Module 1 (TV1): Grayscale, Gaussian Blur, Canny, Otsu Edge
│   ├── perspective_warp.py                   # Module 2 (TV2): Đề xuất HSV-Otsu + Ring Contrast Scoring + Homography
│   ├── orientation_corrector.py              # Module 3 (TV3): ORB + Hamming + Lowe Ratio + RANSAC & Deskew
│   └── image_enhancer.py                     # Module 4 (TV4): Khử bóng đổ Gaussian, Laplacian Sharpen, Adaptive Threshold
├── desktop_app.py                            # Module 5 (TV5): Giao diện Desktop DocuScan & Multi-page Searchable PDF
├── main_app.py                               # CLI & GUI Launcher tích hợp toàn trình
├── tools/
│   └── run_experiments_e1_e4.py              # Script tái tạo trọn bộ Phân tầng + 4 Thí nghiệm E1, E2, E3, E4
├── assets/
│   ├── templates/                            # Tập ảnh mẫu chuẩn 0° cho đối sánh đặc trưng ORB + RANSAC
│   └── tessdata/                             # Dữ liệu nhận dạng chữ ẩn (vie + eng) cho tiện ích Searchable PDF
├── dataset/
│   ├── raw/                                  # 26 ảnh chụp tài liệu thực tế (hóa đơn, bài tập, bìa sách, A4, công văn)
│   ├── ground_truth_stratified.json          # Nhãn Ground Truth 4 đỉnh & chỉ số phân tầng S_C của 26 ảnh thực tế
│   ├── STRATIFICATION_GUIDE.md               # Tài liệu mô tả nguồn gốc dữ liệu, tách tập Dev/Eval & tiêu chí 3 tầng C
│   └── output/experiments/                   # Bảng CSV, JSON & hình ảnh kết quả của E1, E2, E3, E4
├── docs/
│   └── BAO_CAO_KY_THUAT_TONG_HOP.md          # Báo cáo chính thức đủ 12 mục + trích dẫn chuẩn IEEE
└── requirements.txt                          # Danh sách thư viện Python tiêu chuẩn
```

---

## 2. Tóm tắt Kết quả Thực nghiệm Phân tầng (`Eval = 20` ảnh độc lập)

| Tầng thách thức $C$ | Số ảnh | Baseline Mean IoU | Proposed $P$ Mean IoU | Baseline Acc@0.75 | Proposed $P$ Acc@0.75 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tầng 1 (Nhẹ)** | 6 | `0.464` | **`0.910`** | `50.0%` | **`100.0%`** |
| **Tầng 2 (Trung bình)** | 7 | `0.183` | **`0.659`** | `0.0%` | **`42.9%`** |
| **Tầng 3 (Nặng)** | 7 | `0.000` | **`0.669`** | `0.0%` | **`42.9%`** |
| **Toàn tập `eval`** | **20** | **`0.203`** | **`0.738`** | **`15.0%`** | **`60.0%`** |

---

## 3. Hướng dẫn Cài đặt & Tái tạo Thực nghiệm

### 3.1. Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### 3.2. Tái tạo toàn bộ Phân tầng Dữ liệu & 4 Thí nghiệm Bắt buộc `E1 – E4`
```powershell
python tools/run_experiments_e1_e4.py
```
*(Kết quả CSV, JSON và ảnh chẩn đoán của E1, E2, E3, E4 được xuất tự động vào `dataset/output/experiments/`)*

### 3.3. Khởi chạy Giao diện Desktop `DocuScan`
```powershell
python desktop_app.py
```

### 3.4. Chạy Pipeline qua CLI cho 1 ảnh mẫu
```powershell
python main_app.py -i dataset/raw/TaiLieuA4_01.jpg
```
