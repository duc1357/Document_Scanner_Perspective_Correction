# BÁO CÁO KỸ THUẬT TỔNG HỢP DỰ ÁN CUỐI KỲ
## ỨNG DỤNG QUÉT VÀ CĂN CHỈNH GÓC NHÌN TÀI LIỆU (`DocuScan`)

- **Môn học:** Xử lý ảnh và Thị giác máy tính (Mã học phần: `121036`)
- **Giảng viên hướng dẫn:** TS. Võ Thượng Anh — Trường Đại học Giao thông Vận tải TP.HCM (UT-HCMC)
- **Thời gian thực hiện:** 07/10/2026 – 02/12/2026 (8 tuần)
- **Công nghệ sử dụng:** Python 3.11, OpenCV (`cv2`), NumPy, CustomTkinter, Pillow, PyMuPDF (`Tesseract LSTM OCR`)

---

## I. MỤC TIÊU DỰ ÁN & BÀI TOÁN THỰC TẾ

### 1.1. Đặt vấn đề và 4 Thách thức Cốt lõi của Thị giác Máy tính
Khi người dùng sử dụng điện thoại chụp lại tài liệu giấy (hóa đơn, bài tập viết tay, bìa sách, công văn A4), ảnh thu được luôn chịu tác động đồng thời của **4 thách thức cốt lõi trong Thị giác Máy tính** (*Bài giảng Buổi 1 – Slide 14–17*):
1. **Biến đổi Hình học (Geometric Variations):** Góc chụp xiên tạo biến dạng phối cảnh hình thang (perspective distortion) và tài liệu bị xoay nghiêng ở góc bất kỳ ($15^\circ - 60^\circ$).
2. **Biến đổi Ánh sáng (Illumination Variations):** Bóng đổ của tay người chụp hoặc ánh sáng đèn bàn chiếu lệch làm độ sáng nền giấy thay đổi đột ngột.
3. **Che khuất & Nền phức tạp (Cluttered Background):** Mặt bàn có vân gỗ, nền gạch hoặc đồ vật xung quanh gây nhiễu quá trình tách biên tờ giấy.
4. **Nhiễu & Mờ (Noise & Blur):** Nhiễu cảm biến (sensor noise) và rung tay làm nét chữ bị nhòe, giảm khả năng đọc của người dùng và hệ thống OCR.

### 1.2. Mục tiêu Sản phẩm & Học thuật
- **Sản phẩm phần mềm:** Xây dựng ứng dụng Desktop **DocuScan** bằng `CustomTkinter` & `OpenCV` có khả năng tự động phát hiện 4 góc trang giấy, nắn phẳng phối cảnh 3D về mặt phẳng 2D chuẩn, tự động xoay chiều văn bản thẳng đứng, khử bóng đổ, tăng độ sắc nét và xuất file **Multi-page Searchable PDF chuẩn A4 (300 DPI + lớp văn bản OCR Tiếng Việt/Anh ẩn)**.
- **Mục tiêu học thuật:** Hiện thực hóa trọn vẹn chuỗi thuật toán xử lý ảnh cổ điển xuyên suốt **Chương 2 (Xử lý điểm, Lọc không gian, Biến đổi hình học) $\rightarrow$ Chương 3 (Trích xuất đặc trưng Canny, Contour, ORB, RANSAC) $\rightarrow$ Chương 4 (Phân vùng Otsu, HSV) $\rightarrow$ Chương 5 (Nhận dạng ký tự OCR)**.

---

## II. KIẾN TRÚC HỆ THỐNG & PHÂN CÔNG 5 THÀNH VIÊN

### 2.1. Sơ đồ khối Pipeline Tổng thể

```mermaid
flowchart TD
    A["Ảnh chụp tài liệu gốc I(x,y) - BGR uint8"] --> B["Module 1: Tiền xử lý & Dò biên (TV1)\nResize 600px -> Grayscale -> Gaussian Blur -> Robust Canny + Otsu + Morphology"]
    B --> C["Module 2: Trích xuất 4 Đỉnh & Nắn Phẳng (TV2)\nfindContours + approxPolyDP + HSV Mask -> order_points -> Homography 3x3 + Inverse Warping"]
    C --> D["Module 3: Định hướng & Xoay chiều (TV3)\nORB (oFAST + rBRIEF) + Hamming KNN Ratio Test + RANSAC Affine / Deskew"]
    D --> E["Module 4: Tăng cường Chất lượng Bản Scan (TV4)\nKhử bóng đổ Gaussian -> Làm nét Laplacian (1+4α) -> Nhị phân hóa Adaptive Gaussian"]
    E --> F["Module 5: Giao diện DocuScan & Xuất Searchable PDF A4 (TV5)\nCustomTkinter Real-time UI + Multi-page PDF 300 DPI + Invisible OCR Text Layer"]
```

### 2.2. Bảng Phân chia Trách nhiệm 5 Thành viên

| Thành viên | Phụ trách | File Mã nguồn & Tài liệu | Đầu ra công việc đã hoàn thành |
| :--- | :--- | :--- | :--- |
| **TV1 (Trưởng nhóm)** | **Module 1:** Tiền xử lý & Dò biên Canny | `modules/edge_detector.py`<br>`docs/theory_module1_canny.md` | Chuyển đổi ảnh xám chuẩn ITU-R BT.601, lọc thông thấp Gaussian khả tách, dò biên Canny 4 bước, Auto-Canny (Median) và Robust Edge (Otsu + CLAHE + Morphology). |
| **TV2 (nTrường)** | **Module 2:** Trích xuất 4 góc & Nắn phẳng phối cảnh | `modules/perspective_warp.py`<br>`docs/theory_module2_warp.md` | Tìm contour lớn nhất, xấp xỉ tứ giác Ramer-Douglas-Peucker kết hợp phân vùng HSV, sắp xếp 4 đỉnh theo góc cực, giải ma trận Homography $3\times 3$ và Warping ngược + Nội suy song tuyến. |
| **TV3 (Pháp)** | **Module 3:** Định hướng & Tự động xoay chiều | `modules/orientation_corrector.py`<br>`docs/theory_module3_orientation.md`<br>`assets/templates/*_0deg.*` | Bộ ảnh mẫu chuẩn $0^\circ$, trích xuất đặc trưng ORB (`ORB_HARRIS_SCORE`, kim tự tháp 8 tầng `scaleFactor=1.2`), đối sánh Hamming + Lowe's Ratio Test ($0.75$), lọc ngoại lai RANSAC và Deskew dự phòng. |
| **TV4 (dPhúc)** | **Module 4:** Tăng cường chất lượng & Bộ lọc quét | `modules/image_enhancer.py`<br>`docs/theory_module4_enhancer.md` | Chuẩn hóa ánh sáng khử bóng đổ (Low-pass Gaussian Background Division), làm sắc nét chữ bằng toán tử đạo hàm bậc hai Laplacian và nhị phân hóa thích nghi cục bộ (`ADAPTIVE_THRESH_GAUSSIAN_C`). |
| **TV5 (Khánh)** | **Module 5:** Giao diện Desktop, Xuất PDF & Kiểm thử | `desktop_app.py`, `main_app.py`<br>`DocuScan.spec`, `build_exe.py`<br>`dataset/raw/` (27 ảnh) | Giao diện Desktop **DocuScan** hiện đại, điều chỉnh tham số thời gian thực, ghép và xuất **Multi-page Searchable PDF chuẩn A4 (300 DPI + OCR)**, đóng gói `.exe` và báo cáo thực nghiệm. |

---

## III. CƠ SỞ TOÁN HỌC CHI TIẾT CỦA TỪNG MODULE

### 3.1. Module 1: Tiền xử lý & Dò biên Canny (`modules/edge_detector.py`)
1. **Biểu diễn ảnh số và Chuyển đổi Không gian màu (`to_grayscale`):**
   - Ảnh màu kỹ thuật số được biểu diễn dưới dạng mảng 3 chiều $I \in \{0, 1, \dots, 255\}^{H \times W \times 3}$ (`uint8`) theo thứ tự kênh **BGR** trong OpenCV (*Buổi 1 – Slide 33–34*).
   - Cường độ sáng (Luminance) được tính bằng tổ hợp tuyến tính theo độ nhạy mắt người:
     $$Y = 0.299R + 0.587G + 0.114B$$
2. **Lọc thông thấp Gaussian khử nhiễu (`apply_gaussian_blur`):**
   - Vì phép lấy đạo hàm bậc nhất khuếch đại mạnh nhiễu tần số cao, ảnh xám được làm mượt bằng tích chập rời rạc 2D với hàm mật độ chuẩn Gauss (*Buổi 1 – Slide 46–50*):
     $$G(u, v) = \frac{1}{2\pi\sigma^2}\exp\left(-\frac{u^2 + v^2}{2\sigma^2}\right)$$
   - Nhờ tính khả tách $G(u,v) = g(u)\cdot g(v)$, tích chập 2D kích thước $k\times k$ được tách thành 2 lần tích chập 1D (ngang và dọc), giảm độ phức tạp từ $\mathcal{O}(k^2)$ xuống $\mathcal{O}(2k)$ mỗi điểm ảnh.
3. **Thuật toán Dò biên Canny 4 Bước (`detect_canny_edges`, `auto_canny`, `robust_edge_detection`):**
   - **Bước 1 & 2 (Gradient Sobel):** Tính đạo hàm riêng $G_x = K_x * I_s$ và $G_y = K_y * I_s$ bằng mặt nạ Sobel $3\times 3$. Biên độ và hướng gradient vuông góc với cạnh biên (*Tuần 7 – Slide 4–10*):
     $$M(x,y) = \sqrt{G_x^2 + G_y^2}, \qquad \theta(x,y) = \text{atan2}(G_y, G_x)$$
   - **Bước 3 (Non-Maximum Suppression – NMS):** Lượng hóa góc $\theta$ về 4 hướng chuẩn ($0^\circ, 45^\circ, 90^\circ, 135^\circ$). Điểm ảnh chỉ được giữ lại nếu $M(x,y)$ đạt cực đại địa phương so với 2 lân cận dọc theo phương gradient, giúp làm mỏng biên dày 3–5px về đúng 1px (*Tuần 7 – Slide 11–18*).
   - **Bước 4 (Hysteresis Thresholding & Tự động chọn ngưỡng Otsu/Median):** Sử dụng ngưỡng kép $(\tau_{\text{low}}, \tau_{\text{high}})$. Trong `robust_edge_detection`, ngưỡng $\tau_{\text{high}}$ được xác định tự động bằng thuật toán **Otsu** cực đại hóa phương sai giữa hai lớp $\tau^* = \arg\max \omega_0(\tau)\omega_1(\tau)[\mu_0(\tau)-\mu_1(\tau)]^2$ và $\tau_{\text{low}} = 0.5\tau^*$ (*Tuần 7 – Slide 28–32*).

---

### 3.2. Module 2: Trích xuất 4 Đỉnh & Biến đổi Phối cảnh (`modules/perspective_warp.py`)
1. **Liên kết Cạnh thành Đường viền & Xấp xỉ Đa giác (`get_paper_contour`, `_find_best_document_quad_small`):**
   - Các điểm biên rời rạc được liên kết thành danh sách tọa độ contour bằng `cv2.findContours` (*Tuần 7 – Slide 24–26*).
   - Đường bao lồi (`cv2.convexHull`) của các ứng viên diện tích lớn nhất được rút gọn đỉnh bằng thuật toán đệ quy **Ramer-Douglas-Peucker** (`cv2.approxPolyDP`) với dung sai $\varepsilon = \alpha \cdot P$ ($P$ là chu vi). Để xử lý trường hợp tờ giấy chạm mép khung hình trên nền vân gỗ, hệ thống kết hợp thêm phân vùng không gian màu **HSV** ($S \le 45, V \ge 135$) và hộp chữ nhật xoay diện tích tối thiểu `cv2.minAreaRect`.
2. **Sắp xếp 4 Đỉnh theo Góc cực (`order_points`):**
   - Bốn đỉnh được sắp xếp theo chiều kim đồng hồ quanh trọng tâm $(c_x, c_y)$ thông qua góc cực $\phi_i = \text{atan2}(y_i - c_y, x_i - c_x)$, sau đó dịch vòng (`np.roll`) chọn đỉnh bắt đầu sao cho cạnh trên $\text{TL} \to \text{TR}$ có $\Delta x > 0$ và trung điểm $y$ nhỏ nhất.
3. **Ma trận Homography $3\times 3$ trên Tọa độ Thuần nhất (`four_point_transform`):**
   - Trong hệ tọa độ thuần nhất (Homogeneous Coordinates, *Buổi 1 – Slide 63–65*), phép chiếu phối cảnh giữa mặt phẳng tài liệu nghiêng $(x, y, 1)^T$ và mặt phẳng đích chuẩn $(x', y', 1)^T$ được mô tả bởi ma trận $H \in \mathbb{R}^{3\times 3}$ (8 bậc tự do, $h_{33}=1$):
     $$s \begin{bmatrix} x' \\ y' \\ 1 \end{bmatrix} = \begin{bmatrix} h_{11} & h_{12} & h_{13} \\ h_{21} & h_{22} & h_{23} \\ h_{31} & h_{32} & 1 \end{bmatrix} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}$$
   - Bốn cặp điểm tương ứng tạo thành hệ 8 phương trình tuyến tính giải trực tiếp bằng `cv2.getPerspectiveTransform`.
4. **Warping Ngược (Inverse Warping) & Nội suy Song tuyến (Bilinear Interpolation):**
   - Để tránh hiện tượng "lỗ trống" (holes) của Forward Warping (*Buổi 1 – Slide 66*), `cv2.warpPerspective` quét qua từng tọa độ nguyên $(x', y')$ trên ảnh đích, ánh xạ ngược về tọa độ thực $(x, y) = H^{-1}(x', y')$ trên ảnh gốc và tính giá trị mức xám bằng nội suy song tuyến 4 điểm lân cận:
     $$I_{\text{dst}}(x', y') = (1-a)(1-b)I(x_0, y_0) + a(1-b)I(x_0+1, y_0) + (1-a)bI(x_0, y_0+1) + abI(x_0+1, y_0+1)$$

---

### 3.3. Module 3: Định hướng & Tự động Xoay chiều (`modules/orientation_corrector.py`)
1. **Trích xuất Đặc trưng Cục bộ ORB (`extract_features`):**
   - **oFAST Keypoint Detector:** Dò điểm góc trên vòng tròn Bresenham 16 pixel bán kính 3 trên kim tự tháp đa tỉ lệ 8 tầng (`scaleFactor = 1.2`), xếp hạng điểm góc bằng **Harris Corner Response** $R = \det(M) - k\cdot\text{trace}(M)^2$ (`ORB_HARRIS_SCORE`) và gán hướng bất biến xoay bằng **Intensity Centroid** $\theta = \text{atan2}(m_{01}, m_{10})$ (*Tuần 6 – Slide 103–109*).
   - **rBRIEF Descriptor:** Mã hóa vùng lân cận thành chuỗi nhị phân 256-bit (32 bytes) đã xoay theo góc $\theta$.
2. **Đối sánh Khoảng cách Hamming & Lowe's Ratio Test (`filter_matches_knn`):**
   - Khoảng cách giữa hai vector nhị phân 256-bit được đo bằng phép XOR bit-level $d_H(a, b) = \text{popcount}(a \oplus b)$ thực thi trong $\mathcal{O}(1)$ bằng lệnh phần cứng `POPCNT` (*Tuần 6 – Slide 115*).
   - Lọc các cặp khớp nhập nhằng bằng kiểm định tỷ số Lowe (*Tuần 6 – Slide 98–99*): giữ lại cặp khớp tốt nhất $m_1$ nếu $d(m_1) < 0.75 \cdot d(m_2)$.
3. **Ước lượng Góc Xoay Kháng Ngoại lai bằng RANSAC (`estimate_rotation_angle`):**
   - Thay vì dùng bình phương tối thiểu (Least Squares) dễ bị lệch bởi điểm khớp sai (outliers), thuật toán **RANSAC** (*Tuần 7 – Slide 61–70*) lấy mẫu ngẫu nhiên cặp điểm tối thiểu, giải ma trận biến đổi tương tự 4 bậc tự do (`cv2.estimateAffinePartial2D`), đếm tập đồng thuận (inliers có sai số chiếu lại $< \varepsilon = 3.0\text{ px}$) với độ tin cậy $p = 0.99$ và trích xuất góc xoay $\theta = \text{atan2}(M_{10}, M_{00})$.

---

### 3.4. Module 4: Tăng cường Chất lượng Bản Scan (`modules/image_enhancer.py`)
1. **Cân bằng Ánh sáng & Khử bóng đổ (`correct_illumination`):**
   - Dựa trên mô hình phản xạ – chiếu sáng $I(x,y) = R(x,y)\cdot L(x,y)$, trường ánh sáng nền tần số thấp được ước lượng bằng bộ lọc thông thấp Gaussian kích thước lớn $B(x,y) = G_\sigma * I(x,y)$ (*Tuần 3 – Slide 10, 14–15*).
   - Ảnh chuẩn hóa khử bóng đổ được tính bằng phép biến đổi điểm (*Buổi 1 – Slide 37–38*):
     $$I_{\text{norm}}(x,y) = \text{clip}\left(\frac{I(x,y)}{\max(B(x,y), 1)} \cdot \bar{B}, \; 0, \; 255\right)$$
2. **Làm sắc nét Văn bản bằng Toán tử Đạo hàm Bậc hai Laplacian (`sharpen_text`):**
   - Áp dụng trực tiếp công thức cộng Laplacian vào ảnh gốc từ khai triển Taylor (*Buổi 1 – Slide 45, 53–54*):
     $$I_{\text{sharp}} = I - \alpha \nabla^2 I = \begin{bmatrix} 0 & -\alpha & 0 \\ -\alpha & 1 + 4\alpha & -\alpha \\ 0 & -\alpha & 0 \end{bmatrix} * I$$
   - Tổng các phần tử trong mặt nạ luôn bằng $1 + 4\alpha - 4\alpha = 1$, giúp tăng độ dốc biên chữ mà vẫn bảo toàn nguyên vẹn độ sáng trung bình của trang giấy.
3. **Nhị phân hóa Thích nghi Cục bộ (`adaptive_threshold`):**
   - Tính ngưỡng riêng cho từng pixel dựa trên trung bình có trọng số Gaussian trong cửa sổ $B\times B$ (`block_size = 31`, hằng số $C = 10$):
     $$T(x,y) = \left(\sum_{(u,v)\in W} G(u,v) I(x-u, y-v)\right) - C$$

---

### 3.5. Module 5: Giao diện Desktop `DocuScan` & Multi-page Searchable PDF (`desktop_app.py`)
- **Giao diện Desktop `DocuScan`:** Thiết kế theo chuẩn Light Mode hiện đại, tích hợp thanh tiến trình 3 bước, khung so sánh song song (`Ảnh gốc` và `Bản scan` với 2 tab `Kết quả` / `Biên Canny`), thanh trượt tùy chỉnh [`SleekSlider`](file:///c:/laragon/www/Document_Scanner_Perspective_Correction/desktop_app.py#L219-L294) và bộ icon vector 4x chống răng cưa.
- **Cơ chế Multi-page Searchable PDF 2 Lớp (300 DPI + OCR):**
  - Cho phép ghép nhiều trang tài liệu đã quét (`+ Ghép trang`) và xuất ra file PDF chuẩn khổ A4 (`595.28 x 841.89 pt`).
  - Mỗi trang PDF chứa **Lớp 1 (Hình ảnh 300 DPI)** giữ nguyên con dấu, chữ ký, bảng biểu và **Lớp 2 (Invisible Unicode Text Layer – `render_mode=3`)** từ nhân Tesseract LSTM OCR (`vie+eng`), cho phép bôi đen chuột, sao chép (`Ctrl+C`) và tìm kiếm từ khóa (`Ctrl+F`) trực tiếp.

---

## IV. KẾT QUẢ THỰC NGHIỆM ĐỊNH LƯỢNG TRÊN BỘ DỮ LIỆU (27 ẢNH)

Toàn bộ **27 ảnh thực nghiệm** trong `dataset/raw/` đã được đánh giá tự động bằng script [`tools/week6_benchmark.py`](file:///c:/laragon/www/Document_Scanner_Perspective_Correction/tools/week6_benchmark.py) (chi tiết tại [`docs/BENCHMARK_REPORT_WEEK6.md`](file:///c:/laragon/www/Document_Scanner_Perspective_Correction/docs/BENCHMARK_REPORT_WEEK6.md) và [`dataset/output/benchmark_week6.csv`](file:///c:/laragon/www/Document_Scanner_Perspective_Correction/dataset/output/benchmark_week6.csv)):

### 4.1. Bảng Tổng hợp Thời gian Thực thi theo từng Module

| Module | Thành viên | Thuật toán thực thi | Thời gian TB (ms) | Tỷ trọng (%) |
| :--- | :--- | :--- | :---: | :---: |
| **Module 1** | TV1 (Trưởng nhóm) | Resize 600px + Gaussian Blur + Robust Canny + Otsu | `6.88 ms` | `4.9%` |
| **Module 2** | TV2 (nTrường) | Contour + RDP + HSV Quad Scoring + Homography Warp | `26.86 ms` | `19.3%` |
| **Module 3** | TV3 (Pháp) | Deskew hình học + Projection Profile (ORB+RANSAC: `62.73 ms`) | `25.49 ms` | `18.3%` |
| **Module 4** | TV4 (dPhúc) | Khử bóng đổ Gaussian + Làm nét Laplacian + Adaptive Threshold | `80.06 ms` | `57.5%` |
| **Toàn Pipeline** | **Cả nhóm** | **Tổng thời gian xử lý trung bình 1 trang tài liệu** | **`139.29 ms`** | **`100.0%` (~`8.90 FPS`)** |

### 4.2. Bảng Tỷ lệ Thành công theo Nhóm Tài liệu

| Nhóm tài liệu | Số lượng ảnh | Tỷ lệ bắt tự động 4 góc | Thời gian TB (ms) | Tốc độ trung bình (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| **Bài tập viết tay (`BaiTap_01..05`)** | 5 ảnh | **5/5 (`100%`)** | `146.6 ms` | `7.3 FPS` |
| **Bìa sách (`BiaSach_01..05`)** | 5 ảnh | **5/5 (`100%`)** | `103.9 ms` | `11.0 FPS` |
| **Hóa đơn (`HoaDon_01..05`)** | 5 ảnh | **5/5 (`100%`)** | `213.8 ms` | `7.4 FPS` |
| **Tài liệu A4 (`TaiLieuA4_01..10`)** | 10 ảnh | **10/10 (`100%`)** | `129.7 ms` | `8.4 FPS` |
| **Mẫu công văn & Góc nghiêng (`Samples`)** | 2 ảnh | **2/2 (`100%`)** | `71.0 ms` | `14.1 FPS` |
| **TỔNG CỘNG** | **27 ảnh** | **27/27 (`100.0%`)** | **`139.29 ms`** | **`8.90 FPS`** |

---

## V. HƯỚNG DẪN CHẠY VÀ ĐÓNG GÓI PHẦN MỀM (`.EXE`)

1. **Khởi chạy giao diện Desktop trực tiếp từ mã nguồn:**
   ```powershell
   python desktop_app.py
   ```
2. **Chạy kiểm thử định lượng toàn bộ 27 ảnh Dataset (Benchmark Tuần 6):**
   ```powershell
   python tools/week6_benchmark.py
   ```
3. **Đóng gói thành file thực thi độc lập `DocuScan.exe` (Tuần 7):**
   ```powershell
   python build_exe.py
   ```
   File chạy độc lập sau khi đóng gói nằm tại `dist/DocuScan/DocuScan.exe` (đã nhúng sẵn toàn bộ 4 Module thuật toán, bộ ảnh mẫu $0^\circ$ và dữ liệu OCR Tiếng Việt/Anh).
