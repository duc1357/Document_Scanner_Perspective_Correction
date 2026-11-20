# CẨM NANG CÂU HỎI & TRẢ LỜI PHẢN BIỆN VẤN ĐÁP (5 THÀNH VIÊN)
**Môn học:** Xử lý ảnh và Thị giác máy tính (`121036`) — **Giảng viên:** TS. Võ Thượng Anh  
**Tiêu chí chấm điểm Vấn đáp (50% tổng điểm môn học – theo `Computer_Vision 18.pdf`, Slide 3):**
1. **Mục tiêu và Mục đích** (Objective & Purpose)
2. **Logic Thuật toán** (Algorithmic Logic)
3. **Tư duy Máy tính** (Computational Thinking: độ phức tạp, tối ưu tốc độ, xử lý ngoại lệ)
4. **Nhận xét về kết quả, liên kết với bài học trên lớp**

---

## PHẦN 1: TV1 (TRƯỞNG NHÓM) — MODULE 1: TIỀN XỬ LÝ & DÒ BIÊN CANNY
**File phụ trách:** `modules/edge_detector.py` & `docs/theory_module1_canny.md`  
**Slide đối chiếu:** `Computer_Vision 18.pdf` (Slide 33–34, 44, 46–52) & `Computer_Vision 23.pdf` (Slide 1–34)

### Câu 1.1: Tại sao phải làm mượt bằng bộ lọc Gaussian trước khi dò biên Canny? Kích thước kernel và $\sigma$ ảnh hưởng thế nào?
- **Trả lời:**
  - Về bản chất toán học, dò biên là phép lấy **đạo hàm rời rạc bậc nhất** ($G_x = \frac{\partial I}{\partial x}, G_y = \frac{\partial I}{\partial y}$). Trong miền tần số, phép đạo hàm nhân phổ biên độ với tần số $\omega$, nên **nhiễu tần số cao** (nhiễu hạt cảm biến, bụi trên mặt bàn) sẽ bị khuếch đại cực mạnh, tạo ra hàng loạt biên giả.
  - Bộ lọc Gaussian là bộ lọc thông thấp lý tưởng vì biến đổi Fourier của hàm Gauss vẫn là một hàm Gauss (`Computer_Vision 20.pdf` – Slide 14–15), nên **không gây hiện tượng rung Gibbs (ringing artifacts)** như bộ lọc thông thấp lý tưởng.
  - **Ảnh hưởng của $\sigma$ và kích thước kernel $k$ (`Computer_Vision 23.pdf` – Slide 9):**
    - $\sigma$ nhỏ ($k=3\times 3$): Giữ được biên mảnh và vị trí biên chính xác (good localization), nhưng dễ sót nhiễu.
    - $\sigma$ lớn ($k=9\times 9$): Triệt tiêu nhiễu mạnh nhưng làm nhòe biên, khiến vị trí biên bị lệch và làm bo tròn 4 góc nhọn của tờ giấy. Trong dự án, nhóm chọn $k=5\times 5$ trên ảnh đã chuẩn hóa chiều cao `600px` để cân bằng tối ưu giữa khử nhiễu và bảo toàn 4 đỉnh góc giấy.

### Câu 1.2: Giải thích bản chất bước Non-Maximum Suppression (NMS) và Hysteresis Thresholding trong Canny?
- **Trả lời:**
  - **Bản chất NMS (`Computer_Vision 23.pdf` – Slide 11–18):** Mặt nạ đạo hàm Sobel tạo ra các dải biên dày 3–5 pixel. NMS lượng hóa góc hướng gradient $\theta = \text{atan2}(G_y, G_x)$ (vuông góc với cạnh biên) về 4 phương chuẩn ($0^\circ, 45^\circ, 90^\circ, 135^\circ$). Tại mỗi pixel $(x,y)$, thuật toán so sánh biên độ $M(x,y)$ với 2 điểm lân cận dọc theo phương $\theta$. Nếu $M(x,y)$ không phải cực đại địa phương thì gán bằng $0$. Kết quả là làm mỏng biên về đúng **1 pixel** (thin edges).
  - **Bản chất Hysteresis Thresholding (`Computer_Vision 23.pdf` – Slide 19–23):** Nếu chỉ dùng 1 ngưỡng đơn, ngưỡng cao sẽ làm đứt nét biên tờ giấy ở chỗ bóng râm, còn ngưỡng thấp sẽ giữ lại quá nhiều biên nhiễu. Hysteresis dùng 2 ngưỡng $\tau_{\text{low}}$ và $\tau_{\text{high}}$:
    - $M \ge \tau_{\text{high}}$: Biên mạnh (Strong edge) — giữ lại chắc chắn.
    - $M < \tau_{\text{low}}$: Nhiễu — loại bỏ hoàn toàn.
    - $\tau_{\text{low}} \le M < \tau_{\text{high}}$: Biên yếu (Weak edge) — chỉ giữ lại nếu **liên thông 8 hướng** với một điểm biên mạnh.

### Câu 1.3: Nhóm đã làm gì để chọn ngưỡng Canny tự động khi ánh sáng mỗi bức ảnh khác nhau?
- **Trả lời:** Nhóm cài đặt 2 cơ chế tự động trong `edge_detector.py`:
  1. **Hàm `auto_canny`:** Dùng **trung vị mức xám (Median $v$)** thay vì trung bình cộng (vì Median gắn với chuẩn $L_1$ kháng ngoại lai tốt khi ảnh có vùng cháy sáng hoặc tối đen, theo `Computer_Vision 18.pdf` – Slide 59), đặt $\tau_{\text{low}} = 0.67v$ và $\tau_{\text{high}} = 1.33v$.
  2. **Hàm `robust_edge_detection`:** Kết hợp trực tiếp thuật toán **Otsu Thresholding** ($\tau^* = \arg\max \omega_0\omega_1[\mu_0 - \mu_1]^2$, theo `Computer_Vision 23.pdf` – Slide 28 & 32) để lấy $\tau_{\text{high}} = \tau^*_{\text{Otsu}}$ và $\tau_{\text{low}} = 0.5\tau^*_{\text{Otsu}}$, kết hợp trên cả kênh độ sáng Gray và kênh độ bão hòa màu Saturation (không gian HSV).

---

## PHẦN 2: TV2 (nTRƯỜNG) — MODULE 2: TRÍCH XUẤT 4 GÓC & BIẾN ĐỔI PHỐI CẢNH
**File phụ trách:** `modules/perspective_warp.py` & `docs/theory_module2_warp.md`  
**Slide đối chiếu:** `Computer_Vision 18.pdf` (Slide 48, 62–66) & `Computer_Vision 23.pdf` (Slide 24–26, 33–34)

### Câu 2.1: Tại sao phải dùng Tọa độ Thuần nhất (Homogeneous Coordinates) và ma trận Homography $3\times 3$ có bao nhiêu bậc tự do?
- **Trả lời:**
  - Trong tọa độ Descartes $(x, y)$, phép tịnh tiến là phép cộng vector còn phép xoay/co giãn là phép nhân ma trận $2\times 2$, không thể gộp chung và không biểu diễn được phép chia phối cảnh (khi vật ở xa camera nhìn nhỏ lại).
  - Khi mở rộng sang **Tọa độ thuần nhất** $(x, y) \mapsto (x, y, 1)^T$ (`Computer_Vision 18.pdf` – Slide 63–65), phép biến đổi phối cảnh (Projective Transform / Homography) được biểu diễn thống nhất bằng phép nhân ma trận $H$ kích thước $3\times 3$:
    $$x' = \frac{h_{11}x + h_{12}y + h_{13}}{h_{31}x + h_{32}y + h_{33}}, \qquad y' = \frac{h_{21}x + h_{22}y + h_{23}}{h_{31}x + h_{32}y + h_{33}}$$
  - Ma trận $H$ có 9 phần tử nhưng bất biến theo một hằng số tỉ lệ $s \neq 0$ (thường chuẩn hóa $h_{33} = 1$), nên có đúng **8 bậc tự do (8 DOF)**. Mỗi cặp điểm tương ứng $(x_i, y_i) \leftrightarrow (x'_i, y'_i)$ cung cấp 2 phương trình, do đó cần tối thiểu **4 đỉnh góc tờ giấy** không thẳng hàng để giải duy nhất ma trận $H$.

### Câu 2.2: Tại sao phải dùng Warping Ngược (Inverse Warping) kết hợp Nội suy Song tuyến (Bilinear Interpolation) thay vì Warping Xuôi (Forward Warping)?
- **Trả lời:** (Khớp 100% với **Slide 66 của `Computer_Vision 18.pdf`**)
  - **Hạn chế của Warping Xuôi (Forward Warping):** Duyệt từng pixel $(x, y)$ ở ảnh gốc rồi tính $(x', y') = H(x, y)$ trên ảnh đích. Khi phóng giãn vùng giấy ở xa camera về kích thước chuẩn, nhiều pixel trên ảnh đích **không được điểm nào từ ảnh gốc bắn tới**, tạo ra các **"lỗ trống" (holes / vệt lưới đen)** và hiện tượng chồng lấn (overlaps).
  - **Ưu điểm của Warping Ngược (Inverse Warping):** Duyệt qua **mọi tọa độ nguyên $(x', y')$** của ảnh đích và nhân với ma trận nghịch đảo $(x, y) = H^{-1}(x', y')$ để tra ngược về ảnh gốc. Nhờ đó **100% pixel trên ảnh bản scan đều có giá trị**, không bao giờ bị lỗ trống.
  - **Nội suy Song tuyến (`cv2.INTER_LINEAR`):** Vì tọa độ tra ngược $(x, y)$ là số thực (rơi vào giữa 4 pixel nguyên lân cận), ta nội suy tuyến tính 2 chiều theo phần lẻ $(a, b)$ để ảnh bản scan mượt mà, nét chữ không bị răng cưa bậc thang như Nearest-Neighbor.

### Câu 2.3: Làm thế nào thuật toán phân biệt được 4 góc tờ giấy với các dòng chữ bên trong hoặc vân bàn gỗ?
- **Trả lời:**
  1. **Tư duy đa tỉ lệ:** Thu nhỏ ảnh về chiều cao chuẩn `600px` (`resize_image_with_ratio`) trước khi tìm contour giúp làm mờ các chữ nhỏ bên trong tờ giấy và tăng tốc độ xử lý gấp ~10 lần (chỉ tốn `~26.86 ms`).
  2. **Lọc hình học & Ramer-Douglas-Peucker (`approxPolyDP`):** Chỉ xét các contour có diện tích $\ge 4\%$ diện tích ảnh, lấy bao lồi (`convexHull`) và rút gọn về đúng 4 đỉnh lồi.
  3. **Hàm chấm điểm đa ứng viên (`_find_best_document_quad_small`):** Kết hợp ứng viên từ biên Canny/Otsu và mặt nạ bề mặt giấy sáng trong không gian **HSV** ($S \le 45, V \ge 135$), chấm điểm dựa trên bình phương độ tinh khiết mặt giấy (`inside_paper²`) và độ tương phản trong/ngoài viền tờ giấy, đạt tỷ lệ bắt góc đúng **27/27 ảnh (`100%`)**.

---

## PHẦN 3: TV3 (PHÁP) — MODULE 3: ĐỊNH HƯỚNG & TỰ ĐỘNG XOAY CHIỀU (ORB + RANSAC)
**File phụ trách:** `modules/orientation_corrector.py` & `docs/theory_module3_orientation.md`  
**Slide đối chiếu:** `Computer_Vision 20.pdf` (Slide 58–62, 98–99, 103–119) & `Computer_Vision 23.pdf` (Slide 61–70)

### Câu 3.1: Tại sao nhóm chọn đặc trưng ORB thay vì SIFT? ORB làm thế nào để bất biến với phép xoay và tỉ lệ?
- **Trả lời:** (Dựa theo **Slide 104–117 của `Computer_Vision 20.pdf`**)
  - **Tốc độ & Bộ nhớ:** SIFT dùng vector thực 128 chiều (`float32` = 512 bytes/điểm) và khoảng cách Euclid $L_2$, mất ~150 ms/ảnh. Trong khi đó **ORB (oFAST + rBRIEF)** dùng chuỗi nhị phân 256-bit (32 bytes/điểm — nhẹ hơn 16 lần) và so khớp bằng **Khoảng cách Hamming** $d_H(a,b) = \text{popcount}(a \oplus b)$ thực thi bằng lệnh phần cứng `POPCNT`, nhanh hơn SIFT gấp **10–30 lần** mà hoàn toàn miễn phí bản quyền.
  - **Bất biến tỉ lệ (Scale Invariance):** Xây dựng kim tự tháp ảnh 8 tầng với hệ số thu nhỏ `scaleFactor = 1.2` (khớp Slide 107) và lọc điểm góc tốt nhất bằng **Harris Response** (`scoreType = cv2.ORB_HARRIS_SCORE`).
  - **Bất biến xoay (Rotation Invariance):** Tính trọng tâm cường độ sáng (**Intensity Centroid**, Slide 108–109) $C = (m_{10}/m_{00}, m_{01}/m_{00})$ để xác định hướng chính $\theta = \text{atan2}(m_{01}, m_{10})$, sau đó xoay mẫu lấy cặp điểm nhị phân BRIEF theo góc $\theta$ tạo thành **rBRIEF**.

### Câu 3.2: Tại sao phải dùng Lowe's Ratio Test và RANSAC thay vì lấy trung bình cộng (Least Squares) toàn bộ các cặp điểm khớp?
- **Trả lời:**
  - **Lowe's Ratio Test (`Computer_Vision 20.pdf` – Slide 98–99):** Tài liệu văn bản có rất nhiều chữ cái và góc ký tự lặp lại giống nhau. Bằng cách tìm 2 láng giềng gần nhất $(m_1, m_2)$ qua KNN ($k=2$) và chỉ giữ cặp khớp khi $\frac{d_H(m_1)}{d_H(m_2)} < 0.75$, ta loại bỏ ngay các điểm khớp nhập nhằng (ambiguous matches).
  - **Tại sao dùng RANSAC thay vì Least Squares (`Computer_Vision 23.pdf` – Slide 61–70):** Phương pháp bình phương tối thiểu (Least Squares) tối ưu hàm $\sum e_i^2$. Vì sai số bị **bình phương**, chỉ cần vài cặp điểm khớp sai (outliers) có khoảng cách lệch lớn cũng sẽ kéo lệch hoàn toàn ma trận xoay. Ngược lại, **RANSAC** lặp ngẫu nhiên việc chọn tập điểm tối thiểu (2 cặp điểm cho phép biến đổi Affine rút gọn 4 DOF), đếm số lượng điểm đồng thuận **Inliers** có sai số chiếu lại $< \varepsilon = 3.0\text{ px}$, nhờ đó loại bỏ 100% ảnh hưởng của outliers (chịu được tới $>50\%$ nhiễu ngoại lai).

### Câu 3.3: Khi người dùng quét một tờ tài liệu mới hoàn toàn (không nạp ảnh mẫu `ref_img`), Module 3 xử lý thế nào?
- **Trả lời:** Hệ thống tự động chuyển sang cơ chế **Deskew độc lập + Projection Profile Fallback**:
  1. Dùng phép đóng hình thái học theo phương ngang để nối các ký tự trên cùng một dòng thành các dải băng chữ (text strips), tìm hộp bao `minAreaRect` và lấy **góc nghiêng trung vị (Median angle)** để xoay tinh chỉnh góc lệch nhỏ.
  2. Tính phương sai hồ sơ chiếu ngang/dọc (**Projection Profile Variance** $\text{Var}_{\text{rows}}$ và $\text{Var}_{\text{cols}}$): nếu dòng chữ đang nằm ngang chuẩn thì các hàng trắng và hàng có chữ xen kẽ nhau tạo ra $\text{Var}_{\text{rows}} \gg \text{Var}_{\text{cols}}$; nếu tài liệu bị xoay dọc $90^\circ$ thì $\text{Var}_{\text{cols}} > 1.35\,\text{Var}_{\text{rows}}$ và hệ thống tự động xoay $90^\circ$ đưa về phương đọc chuẩn.

---

## PHẦN 4: TV4 (dPHÚC) — MODULE 4: TĂNG CƯỜNG CHẤT LƯỢNG & BỘ LỌC QUÉT
**File phụ trách:** `modules/image_enhancer.py` & `docs/theory_module4_enhancer.md`  
**Slide đối chiếu:** `Computer_Vision 18.pdf` (Slide 37–38, 45, 53–54), `Computer_Vision 20.pdf` (Slide 10, 14–15) & `Computer_Vision 27.pdf` (Slide 58)

### Câu 4.1: Giải thích bản chất toán học của hàm khử bóng đổ `correct_illumination`?
- **Trả lời:**
  - Theo mô hình quang học, bức ảnh thu được là tích của hai thành phần: $I(x,y) = R(x,y) \cdot L(x,y)$, trong đó $R(x,y)$ là hệ số phản xạ bề mặt (chữ đen / giấy trắng — biến thiên **tần số cao**), còn $L(x,y)$ là trường chiếu sáng và bóng đổ (biến thiên chậm — **tần số thấp**, đúng theo `Computer_Vision 20.pdf` – Slide 10).
  - Ta dùng bộ lọc thông thấp Gaussian với $\sigma = 25$ (kernel lớn $151\times 151$) để xóa toàn bộ nét chữ tần số cao, giữ lại nền ánh sáng $B(x,y) = G_\sigma * I(x,y) \approx L(x,y)$.
  - Sau đó thực hiện phép chia chuẩn hóa điểm ảnh: $I_{\text{norm}}(x,y) = \text{clip}\left(\frac{I(x,y)}{B(x,y)}\cdot \bar{B}, 0, 255\right)$. Tại vùng có bóng râm ($B$ nhỏ), phép chia sẽ tự động khuếch đại độ sáng lên bằng đúng vùng không có bóng, làm nền giấy trắng đều trên toàn trang.

### Câu 4.2: Tại sao ma trận làm sắc nét văn bản `sharpen_text` lại có dạng `[[0, -α, 0], [-α, 1+4α, -α], [0, -α, 0]]`?
- **Trả lời:** (Khớp 100% với **Slide 45 & 53–54 của `Computer_Vision 18.pdf`**)
  - Từ khai triển Taylor bậc 2, toán tử đạo hàm bậc hai **Laplacian rời rạc 2D** có dạng:
    $$\nabla^2 I = \frac{\partial^2 I}{\partial x^2} + \frac{\partial^2 I}{\partial y^2} \implies K_{\nabla^2} = \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}$$
  - Tại rìa nét chữ, $\nabla^2 I$ đổi dấu tạo thành một cặp đỉnh âm – dương. Khi ta **trừ đi $\alpha$ lần Laplacian khỏi ảnh gốc**, độ dốc sườn biên chữ sẽ dựng đứng lên (undershoot/overshoot nhẹ tạo cảm giác sắc nét cao):
    $$I_{\text{sharp}} = I - \alpha \nabla^2 I = \left(\begin{bmatrix} 0 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 0 \end{bmatrix} - \alpha \begin{bmatrix} 0 & 1 & 0 \\ 1 & -4 & 1 \\ 0 & 1 & 0 \end{bmatrix}\right) * I = \begin{bmatrix} 0 & -\alpha & 0 \\ -\alpha & 1+4\alpha & -\alpha \\ 0 & -\alpha & 0 \end{bmatrix} * I$$
  - Khi $\alpha = 1$, nhân chính là $\begin{bmatrix} 0 & -1 & 0 \\ -1 & 5 & -1 \\ 0 & -1 & 0 \end{bmatrix}$. Đặc biệt, tổng các trọng số luôn bằng $1 + 4\alpha - 4\alpha = 1$, nên ở các vùng nền giấy phẳng ($\nabla^2 I = 0$), độ sáng trung bình của ảnh được bảo toàn tuyệt đối!

### Câu 4.3: Tại sao phải dùng Adaptive Gaussian Thresholding thay vì dùng ngưỡng toàn cục Otsu để tạo bản scan đen trắng?
- **Trả lời:**
  - Như đã phân tích ở **Slide 58 của `Computer_Vision 27.pdf`**, thuật toán Otsu chỉ tìm **1 ngưỡng cố định duy nhất $\tau^*$** cho toàn bộ bức ảnh. Nếu tờ giấy vẫn còn chênh lệch sáng tối nhẹ giữa các góc, ngưỡng toàn cục sẽ làm mất nét chữ mờ ở vùng sáng hoặc làm đen đặc vùng tối.
  - **Adaptive Gaussian Thresholding** (`cv2.ADAPTIVE_THRESH_GAUSSIAN_C`) tính ngưỡng cục bộ $T(x,y) = \mu_{\text{Gaussian}}(x,y) - C$ trong cửa sổ lân cận $31\times 31$ quanh từng pixel. Hằng số $C = 10$ đóng vai trò biên an toàn: ở vùng giấy trắng không có chữ, $I(x,y) \approx \mu_{\text{Gaussian}} > \mu_{\text{Gaussian}} - C$, nên nền giấy luôn được phân loại chính xác là màu trắng (`255`), không bị nhiễu hạt muối tiêu!

---

## PHẦN 5: TV5 (KHÁNH) — MODULE 5: GIAO DIỆN DESKTOP, DATASET & SEARCHABLE PDF (OCR)
**File phụ trách:** `desktop_app.py`, `main_app.py`, `DocuScan.spec`, `build_exe.py`  
**Slide đối chiếu:** `Computer_Vision 18.pdf` (Slide 3, 14–17) & `Computer_Vision 27.pdf` (Chương 5 – Nhận dạng ảnh)

### Câu 5.1: Làm thế nào ứng dụng giữ được giao diện mượt mà (không bị đơ/treo cửa sổ) khi người dùng kéo các thanh trượt thông số thời gian thực?
- **Trả lời:**
  1. **Cơ chế Debounce bất đồng bộ (`self.after` / ` self.after_cancel`):** Khi người dùng kéo thanh trượt `Độ nét`, `Kích thước block`, `Ngưỡng C` hoặc chỉnh ngưỡng `Canny`, ứng dụng không tính toán lại trên mỗi sự kiện di chuột từng miligiây mà hủy job cũ và đợi `65–80 ms` khi tay người dùng dừng nhẹ mới kích hoạt hàm xử lý.
  2. **Lưu đệm kết quả trung gian (`self.warped_base_image`):** Quá trình tốn thời gian của Module 1, 2, 3 được lưu đệm vào `self.warped_base_image`. Khi người dùng chuyển đổi giữa 4 chế độ scan (`Màu gốc`, `Khử bóng`, `Làm nét`, `Đen trắng`) hoặc kéo thanh trượt Module 4, hệ thống chỉ chạy lại riêng Module 4 (`~80 ms`), giúp phản hồi tức thì dưới `0.1 giây`.

### Câu 5.2: Giải thích cơ chế xuất file "Multi-page Searchable PDF chuẩn A4" — làm sao vừa giữ nguyên hình ảnh con dấu/chữ ký vừa bôi đen copy chữ được?
- **Trả lời:**
  - Nếu chỉ dán ảnh bitmap lên trang PDF thì file PDF chỉ là một bức ảnh tĩnh, không thể bôi đen hay `Ctrl+F` tìm kiếm. Ngược lại, nếu chỉ xuất văn bản thuần từ OCR thì sẽ làm mất hoàn toàn con dấu đỏ, chữ ký tay và bố cục bảng biểu của tài liệu gốc.
  - Nhóm đã xây dựng kiến trúc **Searchable PDF 2 lớp (Dual-Layer PDF theo chuẩn ISO 32000)** bằng `PyMuPDF`:
    1. **Lớp 1 (Visual Image Layer – 300 DPI):** Chuẩn hóa ảnh bản scan vào trang A4 (`595.28 x 841.89 pt`, tương ứng `2480 x 3508 px` ở 300 DPI) để hiển thị sắc nét như bản chụp thật.
    2. **Lớp 2 (Invisible OCR Text Layer – `render_mode = 3`):** Ảnh tài liệu sau khi được khử bóng đổ bằng Module 4 (`correct_illumination`) được đưa vào mạng **Tesseract LSTM OCR (`vie+eng`)** để trích xuất từ tiếng Việt có dấu / tiếng Anh kèm tọa độ hộp giới hạn `(x0, y0, x1, y1)`. Hệ thống ánh xạ tọa độ từng từ lên trang A4, đồng bộ cùng đường cơ sở dòng (`shared_baseline_y`), co giãn cỡ chữ khớp độ rộng từ và nhúng bằng font Unicode với `render_mode=3` (chữ trong suốt). Nhờ đó người dùng nhìn thấy ảnh scan gốc nhưng kéo chuột bôi đen, `Ctrl+C` và `Ctrl+F` được ngay lập tức, đồng thời hỗ trợ ghép nhiều trang (`+ Ghép trang`) vào cùng một file PDF.
