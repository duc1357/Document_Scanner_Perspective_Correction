# BÁO CÁO ĐÁNH GIÁ HIỆU NĂNG & KIỂM THỬ THỰC NGHIỆM (TUẦN 6)

**Dự án:** Ứng dụng Quét và Căn chỉnh Góc nhìn Tài liệu (`DocuScan - CustomTkinter & OpenCV`)  
**Môn học:** Xử lý ảnh và Thị giác máy tính (`121036`) — Giảng viên: **TS. Võ Thượng Anh**  
**Số lượng mẫu kiểm thử:** `27` ảnh thực tế trong `dataset/raw/`  
**Tỷ lệ tự động bắt đúng 4 góc tài liệu:** **`27/27` (`100.0%`)**  
**Thời gian xử lý trung bình toàn Pipeline (M1 → M4):** **`139.29 ms/ảnh`** (~**`8.90 FPS`**)

---

## 1. Thống kê Thời gian Xử lý Trung bình theo từng Module

| Module | Thành viên phụ trách | Thuật toán cốt lõi | Thời gian TB (ms) | Tỷ trọng (%) |
| :--- | :--- | :--- | :---: | :---: |
| **Module 1** | TV1 (Trưởng nhóm) | Resize chuẩn hóa 600px + Gaussian Blur + Canny + Otsu + Morphology | `6.89 ms` | `4.9%` |
| **Module 2** | TV2 (nTrường) | Contour + Ramer-Douglas-Peucker + HSV Quad Scoring + Homography Inverse Warp | `26.58 ms` | `19.1%` |
| **Module 3** | TV3 (Pháp) | Deskew hình học + Projection Profile (Đối sánh ORB + RANSAC: `83.14 ms`) | `25.48 ms` | `18.3%` |
| **Module 4** | TV4 (dPhúc) | Khử bóng đổ Gaussian + Làm nét Laplacian (`1+4α`) + Adaptive Gaussian Threshold | `80.33 ms` | `57.7%` |
| **Tổng Pipeline** | **Cả nhóm (TV1–TV5)** | **Chuỗi xử lý hoàn chỉnh từ ảnh gốc đến ảnh scan sạch** | **`139.29 ms`** | **`100.0%`** |

---

## 2. Thống kê Hiệu năng theo Nhóm Tài liệu

| Nhóm tài liệu | Số ảnh | Tỷ lệ bắt 4 góc | M1 (ms) | M2 (ms) | M3 (ms) | M4 (ms) | Tổng TB (ms) | Tốc độ (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bài tập (BaiTap)** | 5 | **5/5 (100%)** | 7.5 | 30.0 | 26.7 | 82.4 | **146.6 ms** | 7.2 FPS |
| **Bìa sách (BiaSach)** | 5 | **5/5 (100%)** | 5.7 | 20.2 | 14.1 | 64.0 | **103.9 ms** | 11.0 FPS |
| **Hóa đơn (HoaDon)** | 5 | **5/5 (100%)** | 9.1 | 31.6 | 48.5 | 124.7 | **213.9 ms** | 7.4 FPS |
| **Mẫu thực tế (Sample)** | 2 | **2/2 (100%)** | 5.1 | 17.7 | 5.6 | 42.6 | **71.0 ms** | 14.1 FPS |
| **Tài liệu A4 (TaiLieuA4)** | 10 | **10/10 (100%)** | 6.5 | 27.4 | 23.0 | 72.8 | **129.7 ms** | 8.4 FPS |

---

## 3. Bảng Kết quả Chi tiết trên từng Ảnh Kiểm thử (`27/27` ảnh)

| STT | Tên file ảnh | Nhóm | Độ phân giải gốc | Kích thước sau Warp | M1 (ms) | M2 (ms) | M3 (ms) | M4 (ms) | Tổng (ms) | FPS | Trạng thái 4 góc |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | `BaiTap_01.jpg` | Bài tập (BaiTap) | `2048x1365` | `1838x1374` | 7.7 | 33.2 | 52.8 | 113.1 | **206.8** | 4.8 | Thành công |
| 02 | `BaiTap_02.jpg` | Bài tập (BaiTap) | `800x912` | `799x910` | 4.9 | 19.9 | 14.4 | 82.5 | **121.7** | 8.2 | Thành công |
| 03 | `BaiTap_03.jpg` | Bài tập (BaiTap) | `1500x1000` | `1012x998` | 6.2 | 33.2 | 13.9 | 76.8 | **130.1** | 7.7 | Thành công |
| 04 | `BaiTap_04.jpg` | Bài tập (BaiTap) | `2048x1352` | `1176x1350` | 11.0 | 29.9 | 35.6 | 94.0 | **170.5** | 5.9 | Thành công |
| 05 | `BaiTap_05.jpg` | Bài tập (BaiTap) | `800x642` | `616x798` | 7.5 | 33.8 | 16.6 | 45.9 | **103.7** | 9.6 | Thành công |
| 06 | `BiaSach_01.jpg` | Bìa sách (BiaSach) | `1448x1086` | `692x886` | 6.5 | 27.4 | 13.5 | 53.6 | **101.1** | 9.9 | Thành công |
| 07 | `BiaSach_02.jpg` | Bìa sách (BiaSach) | `1448x1086` | `1084x1456` | 5.2 | 22.1 | 31.8 | 107.5 | **166.7** | 6.0 | Thành công |
| 08 | `BiaSach_03.jpg` | Bìa sách (BiaSach) | `870x550` | `564x585` | 4.8 | 17.8 | 5.8 | 46.1 | **74.4** | 13.4 | Thành công |
| 09 | `BiaSach_04.jpg` | Bìa sách (BiaSach) | `800x1000` | `635x476` | 3.8 | 9.2 | 4.3 | 40.0 | **57.2** | 17.5 | Thành công |
| 10 | `BiaSach_05.jpg` | Bìa sách (BiaSach) | `2048x1365` | `1004x831` | 8.0 | 24.2 | 15.0 | 73.0 | **120.2** | 8.3 | Thành công |
| 11 | `HoaDon_01.jpg` | Hóa đơn (HoaDon) | `2048x1365` | `496x1650` | 8.2 | 35.1 | 14.3 | 81.3 | **139.0** | 7.2 | Thành công |
| 12 | `HoaDon_02.jpg` | Hóa đơn (HoaDon) | `1000x664` | `790x998` | 7.1 | 27.1 | 21.3 | 61.9 | **117.5** | 8.5 | Thành công |
| 13 | `HoaDon_03.jpg` | Hóa đơn (HoaDon) | `3024x4032` | `2394x3866` | 17.0 | 31.5 | 174.9 | 377.1 | **600.6** | 1.7 | Thành công |
| 14 | `HoaDon_04.jpg` | Hóa đơn (HoaDon) | `900x675` | `649x874` | 7.0 | 40.0 | 18.8 | 62.2 | **128.0** | 7.8 | Thành công |
| 15 | `HoaDon_05.jpg` | Hóa đơn (HoaDon) | `1020x763` | `730x791` | 6.0 | 24.2 | 13.3 | 40.7 | **84.2** | 11.9 | Thành công |
| 16 | `TaiLieuA4_01.jpg` | Tài liệu A4 (TaiLieuA4) | `2000x1500` | `1026x1379` | 6.2 | 27.9 | 24.5 | 74.4 | **133.1** | 7.5 | Thành công |
| 17 | `TaiLieuA4_02.jpg` | Tài liệu A4 (TaiLieuA4) | `1024x640` | `640x1023` | 4.8 | 21.8 | 10.4 | 54.1 | **91.1** | 11.0 | Thành công |
| 18 | `TaiLieuA4_03.jpg` | Tài liệu A4 (TaiLieuA4) | `2048x1367` | `1169x1139` | 9.0 | 28.6 | 26.7 | 61.4 | **125.8** | 8.0 | Thành công |
| 19 | `TaiLieuA4_04.jpg` | Tài liệu A4 (TaiLieuA4) | `2048x1316` | `676x896` | 6.9 | 30.6 | 8.2 | 58.6 | **104.2** | 9.6 | Thành công |
| 20 | `TaiLieuA4_05.jpg` | Tài liệu A4 (TaiLieuA4) | `1024x1024` | `1066x841` | 6.5 | 26.4 | 25.0 | 65.2 | **123.0** | 8.1 | Thành công |
| 21 | `TaiLieuA4_06.jpg` | Tài liệu A4 (TaiLieuA4) | `2048x1536` | `1866x1213` | 8.4 | 30.7 | 47.8 | 109.9 | **196.8** | 5.1 | Thành công |
| 22 | `TaiLieuA4_07.jpg` | Tài liệu A4 (TaiLieuA4) | `1200x800` | `1199x748` | 5.3 | 30.2 | 14.6 | 54.7 | **104.7** | 9.6 | Thành công |
| 23 | `TaiLieuA4_08.jpg` | Tài liệu A4 (TaiLieuA4) | `980x551` | `598x510` | 5.7 | 29.0 | 5.4 | 38.6 | **78.7** | 12.7 | Thành công |
| 24 | `TaiLieuA4_09.jpg` | Tài liệu A4 (TaiLieuA4) | `2029x1930` | `1215x1713` | 6.6 | 18.7 | 33.0 | 140.0 | **198.3** | 5.0 | Thành công |
| 25 | `TaiLieuA4_10.jpg` | Tài liệu A4 (TaiLieuA4) | `1536x1024` | `1435x1033` | 5.6 | 29.7 | 35.0 | 71.0 | **141.3** | 7.1 | Thành công |
| 26 | `real_doc_sample.png` | Mẫu thực tế (Sample) | `471x800` | `469x761` | 4.5 | 11.7 | 7.2 | 45.8 | **69.1** | 14.5 | Thành công |
| 27 | `sample_doc_skewed.png` | Mẫu thực tế (Sample) | `900x700` | `552x456` | 5.6 | 23.7 | 4.1 | 39.5 | **72.9** | 13.7 | Thành công |

---

## 4. Phân tích các Trường hợp Khó & Giải pháp Kỹ thuật đã Áp dụng (Tuần 6)

1. **Trường hợp nền bàn có vân gỗ sáng màu và phản xạ ánh sáng (`TaiLieuA4_01.jpg`..`TaiLieuA4_10.jpg`):**
   - **Vấn đề:** Vân gỗ tạo ra nhiều biên Canny giả; khi góc tờ giấy chạm mép khung hình, đường bao tờ giấy trở thành đa giác 5 đỉnh khiến `approxPolyDP` dễ bỏ sót góc thực.
   - **Giải pháp:** Kết hợp mặt nạ biên Canny + Otsu với phân vùng bề mặt giấy trên không gian màu **HSV** (độ bão hòa `S <= 45`, độ sáng `V >= 135`) và bổ sung hộp chữ nhật xoay diện tích cực tiểu `cv2.minAreaRect(convexHull)` cùng hàm chấm điểm độ tinh khiết mặt giấy (`purity = inside_paper²`).
2. **Trường hợp tài liệu xoay nghiêng góc gắt $35^\circ - 50^\circ$ (`TaiLieuA4_01.jpg`, `sample_doc_skewed.png`):**
   - **Vấn đề:** Quy tắc sắp xếp đỉnh cổ điển $\min(x+y)$ gán nhầm đỉnh Dưới-Trái (`BL`) thành Trên-Trái (`TL`), làm ảnh sau khi warp bị xoay ngang $90^\circ$.
   - **Giải pháp:** Sắp xếp 4 đỉnh theo góc cực $\text{atan2}(y - c_y, x - c_x)$ quanh trọng tâm tứ giác, sau đó chọn cạnh đỉnh trên có $\Delta x > 0$ và trung điểm $y$ nhỏ nhất, kết hợp `rotate_fallback` dựa trên phương sai chiếu ngang/dọc (Projection Profile Variance).
3. **Trường hợp bóng đổ tay / ánh sáng đèn chiếu không đều (`real_doc_sample.png`, `BaiTap_01..05.jpg`):**
   - **Vấn đề:** Ngưỡng toàn cục Otsu làm đen đặc toàn bộ vùng giấy bị bóng râm che khuất.
   - **Giải pháp:** Ước lượng trường chiếu sáng nền tần số thấp bằng lọc thông thấp Gaussian kích thước lớn ($B = G_\sigma * I$), chuẩn hóa phép chia điểm ảnh $I_{\text{norm}} = \text{clip}((I/B)\cdot \bar{B}, 0, 255)$ trước khi làm nét bằng toán tử Laplacian và nhị phân hóa thích nghi cục bộ (`cv2.ADAPTIVE_THRESH_GAUSSIAN_C`).
