# DocuScan — Ứng dụng Quét & Làm phẳng Tài liệu (`CustomTkinter & OpenCV`)

Dự án Bài tập lớn môn **Xử lý ảnh và Thị giác máy tính (`121036`)** — Trường Đại học Giao thông Vận tải TP.HCM (UT-HCMC), Giảng viên hướng dẫn: **TS. Võ Thượng Anh**.

Hệ thống tự động phát hiện 4 góc tờ giấy chụp nghiêng, nắn phẳng phối cảnh 3D (Homography Inverse Warping), tự động xoay chiều văn bản (ORB + Hamming + RANSAC & Deskew), khử bóng đổ, làm nét chữ bằng toán tử Laplacian và xuất file **Multi-page Searchable PDF chuẩn A4 (300 DPI + Lớp văn bản OCR Tiếng Việt/Anh ẩn)**.

---

## 1. Cấu trúc Dự án & Phân công 5 Thành viên

```text
Document_Scanner_Perspective_Correction/
├── modules/                                  # 4 Module thuật toán lõi (Tách biệt 100% khỏi UI)
│   ├── __init__.py
│   ├── edge_detector.py                      # Module 1 (TV1 - Trưởng nhóm): Grayscale, Gaussian, Canny, Otsu
│   ├── perspective_warp.py                   # Module 2 (TV2 - nTrường): Contour 4 đỉnh, Homography, Inverse Warp
│   ├── orientation_corrector.py              # Module 3 (TV3 - Pháp): ORB + Hamming + Lowe Ratio + RANSAC & Deskew
│   └── image_enhancer.py                     # Module 4 (TV4 - dPhúc): Khử bóng đổ, Laplacian Sharpen, Adaptive Threshold
├── desktop_app.py                            # Module 5 (TV5 - Khánh): Giao diện DocuScan & Multi-page Searchable PDF
├── main_app.py                               # CLI & GUI Launcher tích hợp toàn trình
├── build_exe.py                              # Script đóng gói ứng dụng thành file .exe độc lập (PyInstaller)
├── DocuScan.spec                             # Cấu hình đóng gói PyInstaller (nhúng kèm tessdata & templates)
├── assets/
│   ├── templates/                            # Bộ 5 ảnh mẫu chuẩn 0° cho đối sánh ORB + RANSAC (Module 3)
│   └── tessdata/                             # Mô hình nhận dạng OCR Tiếng Việt (vie) & Tiếng Anh (eng)
├── dataset/
│   ├── raw/                                  # 27 ảnh thực nghiệm (Bài tập, Bìa sách, Hóa đơn, Tài liệu A4, Công văn)
│   └── output/
│       └── benchmark_week6.csv               # Bảng số liệu đo thời gian thực thi (ms/FPS) trên 27 ảnh
├── tools/
│   ├── week6_benchmark.py                    # Script đánh giá hiệu năng toàn diện Tuần 6 & tạo ảnh mẫu 0°
│   ├── test_pipeline_week2.py                # Script kiểm thử ghép nối Module 1 & 2
│   ├── test_module3_orientation.py           # Script kiểm thử xoay chiều ORB + RANSAC Module 3
│   ├── week2_experiments.py                  # Thực nghiệm so sánh Otsu, CLAHE, Adaptive Gaussian (Module 4)
│   └── week3_sharpening.py                   # Thực nghiệm làm nét Laplacian (Module 4)
└── docs/
    ├── BAO_CAO_KY_THUAT_TONG_HOP.md          # Báo cáo kỹ thuật tổng hợp cuối kỳ (Toán học + Sơ đồ + Thực nghiệm)
    ├── BO_CAU_HOI_VAN_DAP_5_THANH_VIEN.md    # Bộ câu hỏi & trả lời phản biện vấn đáp chia cho 5 thành viên
    ├── BENCHMARK_REPORT_WEEK6.md             # Báo cáo đánh giá hiệu năng định lượng Tuần 6 (27/27 ảnh - 100%)
    ├── theory_module1_canny.md               # Lý thuyết chuyên sâu Module 1 (Canny & Đạo hàm ảnh)
    ├── theory_module2_warp.md                # Lý thuyết chuyên sâu Module 2 (Homography & Inverse Warping)
    ├── theory_module3_orientation.md         # Lý thuyết chuyên sâu Module 3 (ORB, Hamming & RANSAC)
    └── theory_module4_enhancer.md            # Lý thuyết chuyên sâu Module 4 (Khử bóng, Laplacian & Adaptive Threshold)
```

---

## 2. Kết quả Thực nghiệm Định lượng (Benchmark 27 ảnh Dataset)

Kết quả chạy thực nghiệm tự động qua `python tools/week6_benchmark.py` (chi tiết tại [`docs/BENCHMARK_REPORT_WEEK6.md`](docs/BENCHMARK_REPORT_WEEK6.md)):

- **Tỷ lệ bắt tự động 4 góc tài liệu thành công:** **`27/27` ảnh (`100.0%`)**
- **Thời gian xử lý trung bình toàn Pipeline (Module 1 $\rightarrow$ 4):** **`139.29 ms/ảnh`** (~**`8.90 FPS`**)
  - **Module 1 (Canny + Otsu Edge):** `6.88 ms` (`4.9%`)
  - **Module 2 (Contour + Homography Inverse Warp):** `26.86 ms` (`19.3%`)
  - **Module 3 (Orientation ORB/Deskew):** `25.49 ms` (`18.3%`)
  - **Module 4 (Illumination + Laplacian + Adaptive Threshold):** `80.06 ms` (`57.5%`)

---

## 3. Hướng dẫn Cài đặt & Sử dụng

### 3.1. Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### 3.2. Khởi chạy Giao diện Desktop `DocuScan`
```powershell
python desktop_app.py
```
- **Quét 1 trang & Xuất Searchable PDF A4:** Nhấn **`Chọn ảnh`** $\rightarrow$ **`Quét tự động`** $\rightarrow$ chọn chế độ lọc bên thanh phải (`Màu gốc`, `Khử bóng`, `Làm nét`, `Đen trắng`) $\rightarrow$ nhấn **`Xuất PDF`**.
- **Ghép nhiều trang thành 1 file PDF (Multi-page Searchable PDF):** Sau khi quét xong từng trang, nhấn **`+ Ghép trang (N)`** trên thanh điều hướng trên cùng, tiếp tục quét trang mới rồi nhấn **`Xuất PDF (N trang)`**.

### 3.3. Chạy Kiểm thử Hiệu năng (Benchmark Tuần 6)
```powershell
python tools/week6_benchmark.py
```

### 3.4. Đóng gói thành File chạy độc lập `.exe` (Tuần 7)
```powershell
python build_exe.py
```
Sau khi đóng gói, file thực thi độc lập nằm tại `dist/DocuScan/DocuScan.exe`.
