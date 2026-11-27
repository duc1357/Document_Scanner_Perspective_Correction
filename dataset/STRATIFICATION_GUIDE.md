# TỆP MÔ TẢ NGUỒN GỐC DỮ LIỆU, NHÃN GROUND TRUTH & TIÊU CHÍ PHÂN TẦNG TẬP ĐÁNH GIÁ

## 1. Nguồn gốc, Quy mô và Quy tắc Tách Tập Dữ liệu Thực tế (Đủ 5 mục theo Mục 4 Hướng dẫn BTL)
- **Nguồn thu thập (Ở đâu, Khi nào, Thiết bị gì):** Toàn bộ `26` ảnh chụp tài liệu thật được các thành viên trong nhóm trực tiếp chụp tại bàn học cá nhân, phòng học và bàn làm việc tại TP. Hồ Chí Minh trong giai đoạn Tháng 10–11/2026 bằng camera chính điện thoại thông minh cầm tay tự do (không dùng chân máy cố định, độ phân giải gốc từ `471x800` đến `3024x4032` px), bao gồm 5 loại tài liệu: bài tập viết tay trên vở ô ly, bìa sách, hóa đơn bán lẻ, tài liệu in A4 và công văn hành chính.
- **Chỉ dùng ảnh thực tế:** Không sử dụng bất kỳ ảnh vẽ giả lập/tổng hợp nào trong tập phát triển và tập đánh giá, theo đúng quy định tại Mục 3 tài liệu hướng dẫn.
- **Quy mô & Tách biệt Tập phát triển (`dev`) và Tập đánh giá (`eval`):**
  - **Tập `dev` (`6` ảnh — 2 ảnh/tầng):** Chỉ dùng để khảo sát và cố định tham số ở Thí nghiệm E2.
  - **Tập `eval` (`20` ảnh — phân thành 3 tầng: 6 Nhẹ, 7 Trung bình, 7 Nặng):** Giữ độc lập hoàn toàn để đo E1, E3, E4.
- **Nhãn tham chiếu (Ground Truth — Ai gán, Bằng cách nào, Quy ước thế nào):** Do thành viên TV5 gán nhãn thủ công tọa độ 4 đỉnh vật lý của trang tài liệu theo thứ tự chiều kim đồng hồ `[TL, TR, BR, BL]` trên ảnh gốc (nếu 1 góc bị che khuất nhẹ bởi ngón tay hoặc mép khung thì xác định bằng giao điểm kéo dài hai mép thẳng liền kề của tờ giấy), sau đó được TV1 và TV2 kiểm tra chéo độc lập bằng bản vẽ đa giác chồng lớp.

## 2. Định nghĩa Cường độ Thách thức $C$ và Công thức Phân tầng
Thách thức chính $C$ là **Nền lộn xộn và suy giảm tương phản biên (Background Clutter & Boundary Contrast Degradation)**. Cường độ $S_C \in [0, 1]$ trên mỗi ảnh được đo định lượng từ 3 đại lượng vật lý:
$$S_C = 0.45 \cdot \min\left(1, \frac{\rho_{\text{bg}}}{0.065}\right) + 0.40 \cdot (1 - \Delta_{\text{ring}}) + 0.15 \cdot r_{\text{clip}}$$
- $\rho_{\text{bg}}$: Mật độ pixel biên Canny nhiễu nằm ở vùng nền bên ngoài tài liệu.
- $\Delta_{\text{ring}}$: Độ tương phản độ sáng và độ bão hòa màu dọc theo vành đai trong/ngoài biên tài liệu.
- $r_{\text{clip}}$: Tỷ lệ đỉnh tài liệu chạm sát mép khung hình.

## 3. Danh sách Phân tầng Chi tiết (`26` ảnh thực tế)

| STT | Tên tệp | Tập (`Split`) | Tầng thách thức $C$ | Chỉ số $S_C$ | $\rho_{\text{bg}}$ | $\Delta_{\text{ring}}$ | Độ phân giải |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| 01 | `TaiLieuA4_04.jpg` | **EVAL** | Tầng 1 (Nhẹ) | `0.165` | `0.0015` | `0.613` | `2048x1316` |
| 02 | `BiaSach_01.jpg` | **DEV** | Tầng 1 (Nhẹ) | `0.230` | `0.0119` | `0.632` | `1448x1086` |
| 03 | `HoaDon_01.jpg` | **EVAL** | Tầng 1 (Nhẹ) | `0.264` | `0.0200` | `0.781` | `2048x1365` |
| 04 | `BiaSach_04.jpg` | **EVAL** | Tầng 1 (Nhẹ) | `0.304` | `0.0058` | `0.340` | `800x1000` |
| 05 | `real_doc_sample.png` | **DEV** | Tầng 1 (Nhẹ) | `0.315` | `0.0012` | `0.609` | `471x800` |
| 06 | `TaiLieuA4_09.jpg` | **EVAL** | Tầng 1 (Nhẹ) | `0.353` | `0.0052` | `0.584` | `2029x1930` |
| 07 | `TaiLieuA4_03.jpg` | **EVAL** | Tầng 1 (Nhẹ) | `0.358` | `0.0035` | `0.165` | `2048x1367` |
| 08 | `TaiLieuA4_08.jpg` | **EVAL** | Tầng 1 (Nhẹ) | `0.363` | `0.0153` | `0.452` | `980x551` |
| 09 | `BiaSach_05.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.365` | `0.0137` | `0.324` | `2048x1365` |
| 10 | `TaiLieuA4_01.jpg` | **DEV** | Tầng 2 (Trung bình) | `0.407` | `0.0055` | `0.265` | `2000x1500` |
| 11 | `HoaDon_05.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.413` | `0.0069` | `0.087` | `1020x763` |
| 12 | `HoaDon_03.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.474` | `0.0302` | `0.337` | `3024x4032` |
| 13 | `TaiLieuA4_02.jpg` | **DEV** | Tầng 2 (Trung bình) | `0.487` | `0.0153` | `0.048` | `1024x640` |
| 14 | `BaiTap_02.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.498` | `0.0106` | `0.034` | `800x912` |
| 15 | `TaiLieuA4_05.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.517` | `0.0265` | `0.166` | `1024x1024` |
| 16 | `BaiTap_03.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.521` | `0.0094` | `0.141` | `1500x1000` |
| 17 | `HoaDon_02.jpg` | **EVAL** | Tầng 2 (Trung bình) | `0.523` | `0.0107` | `0.065` | `1000x664` |
| 18 | `TaiLieuA4_06.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.539` | `0.0228` | `0.235` | `2048x1536` |
| 19 | `BiaSach_02.jpg` | **DEV** | Tầng 3 (Nặng) | `0.542` | `0.0208` | `0.005` | `1448x1086` |
| 20 | `TaiLieuA4_07.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.546` | `0.0126` | `0.134` | `1200x800` |
| 21 | `BaiTap_05.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.559` | `0.0150` | `0.050` | `800x642` |
| 22 | `BaiTap_01.jpg` | **DEV** | Tầng 3 (Nặng) | `0.582` | `0.0068` | `0.037` | `2048x1365` |
| 23 | `TaiLieuA4_10.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.653` | `0.0351` | `0.070` | `1536x1024` |
| 24 | `BiaSach_03.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.721` | `0.0530` | `0.113` | `870x550` |
| 25 | `HoaDon_04.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.795` | `0.0593` | `0.038` | `900x675` |
| 26 | `BaiTap_04.jpg` | **EVAL** | Tầng 3 (Nặng) | `0.867` | `0.0651` | `0.050` | `2048x1352` |
