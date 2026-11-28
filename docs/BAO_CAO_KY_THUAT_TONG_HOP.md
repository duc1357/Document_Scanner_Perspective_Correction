# BÁO CÁO BÀI TẬP LỚN HỌC PHẦN XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH (121036)
## ĐỊNH VỊ TỨ GIÁC TÀI LIỆU & HIỆU CHỈNH PHỐI CẢNH TRÊN NỀN LỘN XỘN BẰNG KẾT HỢP ĐA KÊNH HSV–OTSU VÀ CHẤM ĐIỂM TƯƠNG PHẢN VÀNH ĐAI BIÊN

- **Trường:** Đại học Giao thông Vận tải TP. Hồ Chí Minh (UT-HCMC)
- **Học phần:** Xử lý ảnh và Thị giác máy tính (`121036`) — Số tín chỉ: `3`
- **Giảng viên hướng dẫn:** TS. Võ Thượng Anh

| Mã số sinh viên (MSSV) | Họ và Tên | Đóng góp |
| :---: | :--- | :---: |
| `045205004105` | **Lê Minh Đức** *(Trưởng nhóm)* | **100%** |
| `080206005713` | **Phan Nhật Trường** | **100%** |
| `087205005126` | **Lê Quang Pháp** | **100%** |
| `060206005522` | **Nguyễn Duy Phúc** | **100%** |
| `044205005486` | **Hoàng Quốc Khánh** | **100%** |

---

## 1. Đặt Vấn Đề

### 1.1. Tác vụ và Động lực Thực tế
Trong môi trường học tập và hành chính văn phòng, nhu cầu số hóa nhanh tài liệu giấy (hóa đơn bán lẻ, trang vở bài tập viết tay, công văn có dấu đỏ, tài liệu A4, bìa sách) bằng camera điện thoại di động là rất phổ biến. Để biến một bức ảnh chụp nghiêng cầm tay thành bản scan phẳng đạt chuẩn lưu trữ và in ấn A4, bước quyết định toàn bộ chất lượng hệ thống là **định vị chính xác tọa độ 4 đỉnh tứ giác bao quanh trang tài liệu** (*Document Quadrilateral Localization*) trước khi thực hiện biến đổi phối cảnh Homography và khử bóng đổ. Chỉ cần một trong bốn đỉnh bị bắt nhầm sang cạnh bàn hoặc vật dụng xung quanh, phép chiếu Homography 8 bậc tự do sẽ làm méo hoàn toàn văn bản phía sau.

### 1.2. Tuyên Bố Thách Thức (Theo cấu trúc bắt buộc A – B – C)

#### A. Bối cảnh và Thách thức
- **Tác vụ:** Định vị tứ giác biên trang tài liệu (4 đỉnh có thứ tự `[TL, TR, BR, BL]`) và hiệu chỉnh phối cảnh thành ảnh tài liệu phẳng chất lượng cao trên ảnh chụp cầm tay thực tế.
- **Dữ liệu:** Tập gồm **26 ảnh chụp thực tế** do nhóm thu thập thực địa tại TP.HCM bằng điện thoại di động (không sử dụng bất kỳ ảnh vẽ tổng hợp nào), bao gồm trang vở ô ly viết tay, hóa đơn siêu thị/nhà hàng, bìa sách, tài liệu A4 và công văn hành chính chụp trên nhiều mặt bàn thực tế.
- **Thách thức chính $C$ (Thuộc chiều khó *Nền lộn xộn & Suy giảm tương phản biên*):** Tài liệu thực tế thường được đặt trên mặt bàn có vân gỗ sọc mạnh, nền đá hoa cương, vải quần áo, khay kim loại hoặc nằm sát các vật dụng gây nhiễu (bàn phím laptop, máy tính bỏ túi, bút bi, chậu cây, bàn tay người cầm/viết), đồng thời một phần góc giấy có thể chạm mép khung hình.
- **Kiểu hạn chế $F$ của cách làm thông thường:** Quy trình quét tài liệu cổ điển phổ biến [2] dựa trên chuỗi `Grayscale -> Gaussian Blur -> Canny ngưỡng cố định -> findContours -> Chọn contour diện tích lớn nhất xấp xỉ được 4 đỉnh bằng Ramer-Douglas-Peucker (RDP)` gặp hai kiểu gãy quan sát được trực tiếp:
  1. **Đứt gãy hoặc rò rỉ liên thông biên:** Khi vân gỗ, lưới ô ly hoặc vật thể (bút, bàn tay) chạm sát mép giấy, cạnh Canny của trang giấy hoặc bị đứt đoạn tại vùng bóng mờ, hoặc nối thông sang cạnh của vật thể nền, khiến đa giác xấp xỉ có số đỉnh $\neq 4$ hoặc không lồi $\implies$ thuật toán trả về `None` ($\text{IoU} = 0$).
  2. **Sập bẫy diện tích cực đại:** Khi hạ ngưỡng Canny hoặc đóng hình thái học lớn để nối biên đứt, toàn bộ đường viền khung ảnh hoặc mặt bàn tạo thành một chu vi khép kín có diện tích lớn hơn tờ giấy, nuốt trọn cả nền lẫn tài liệu.
- **Giả định thu hẹp hợp lý:**
  1. Trang tài liệu là bề mặt phẳng (hoặc xấp xỉ phẳng), chiếm tối thiểu $5\%$ diện tích khung hình và chụp ở cự ly đọc chữ bình thường (không bị mờ chuyển động nặng) để cô lập chiều góc nhìn cực đoan và nhiễu mờ cảm biến.
  2. Bề mặt tài liệu có đặc trưng độ sáng cao hơn hoặc độ bão hòa màu thấp hơn tương đối so với nền xung quanh (giấy trắng/ngà phổ biến trong thực tế), và có ít nhất 3 cạnh nằm trong khung hình để xác định hình học tứ giác.

#### B. Lý thuyết của Giải pháp
- **Kỹ thuật đề xuất $P$ (*Multi-Cue HSV–Otsu Proposal & Boundary-Ring Contrast Scoring*):** Thay vì chỉ dựa vào đạo hàm bậc nhất cục bộ trên kênh xám và quy tắc chọn contour diện tích lớn nhất, nhóm đề xuất kết hợp hai cơ chế truyền thống:
  1. **Sinh tập ứng viên tứ giác đa kênh (Edge + Otsu + HSV Surface Proposals):** Làm mờ hình thái học xóa nét chữ tần số cao nội vùng, đồng thời trích xuất ứng viên tứ giác từ cả bản đồ biên liên kết và mặt nạ phân vùng bề mặt giấy trong không gian màu **HSV** ($S \le S_{\max}, V \ge V_{\min}$) kết hợp hộp chữ nhật xoay diện tích cực tiểu `minAreaRect` trên bao lồi (`convexHull`) để khôi phục đỉnh khi góc giấy bị cắt nhẹ ở mép ảnh.
  2. **Hàm mục tiêu Độ tinh khiết Nội vùng & Tương phản Vành đai Biên ($\Delta_{\text{ring}}$):** Đánh giá từng ứng viên tứ giác $Q$ dựa trên độ đồng nhất mặt giấy bên trong $P_{\text{in}}(Q)^2$ và bước nhảy cường độ sáng – độ bão hòa giữa **dải vành đai trong** ($R_{\text{in}}$) và **dải vành đai ngoài** ($R_{\text{out}}$) dọc theo đúng 4 cạnh của $Q$, kết hợp trọng số diện tích dưới tuyến tính $\sqrt{\min(A_Q/A_{\text{img}}, 0.65)}$.
- **Cơ chế khắc phục $C$:** Vân gỗ và các vật thể rời rạc trên bàn tạo ra mật độ đạo hàm bậc nhất $|\nabla I|$ rất lớn (làm gãy Canny), nhưng chúng có độ bão hòa màu $S$ cao hơn giấy trắng và không tạo thành một vùng đồng nhất có bước nhảy tương phản khép kín dọc theo chu vi. Hàm $\Delta_{\text{ring}}(Q)$ đo trực tiếp tích phân bước nhảy $(I_{\text{in}} - I_{\text{out}})$ và $(S_{\text{out}} - S_{\text{in}})$ quanh 4 cạnh: một khung giả bao trùm cả mặt bàn sẽ có cả $R_{\text{in}}$ và $R_{\text{out}}$ cùng nằm trên nền bàn nên $\Delta_{\text{ring}} \approx 0$ và bị loại bỏ, trong khi tứ giác bám sát mép giấy thật đạt cực đại đồng thời cả $P_{\text{in}}$ lẫn $\Delta_{\text{ring}}$.
- **Dự đoán điểm thất bại (Viết trước thí nghiệm dựa trên phương trình cơ chế):** Vì hàm mục tiêu của $P$ phụ thuộc trực tiếp vào tổng bước nhảy độ sáng $\Delta L = \mu_I(R_{\text{in}}) - \mu_I(R_{\text{out}})$ và bước nhảy độ bão hòa $\Delta S = \mu_S(R_{\text{out}}) - \mu_S(R_{\text{in}})$, phương pháp $P$ được dự đoán sẽ **ngừng hoạt động (gãy)** trong trường hợp **ngụy trang đồng màu (White-on-White Camouflage)** — cụ thể khi tài liệu giấy trắng được đặt trên mặt bàn màu trắng sáng ($\Delta L < 15$ mức xám trên thang $[0, 255]$ và $\Delta S < 10$). Khi đó cả đạo hàm biên Canny lẫn phân tách không gian HSV đều suy biến, khiến $\Delta_{\text{ring}}(Q) \to 0$ và thuật toán rơi về khung bao nhiễu.

#### C. Tiêu chí Kiểm chứng
- **Thước đo định lượng:**
  1. **Intersection over Union đa giác ($\text{IoU} \in [0, 1]$)** giữa tứ giác dự đoán $Q_{\text{pred}}$ và nhãn tham chiếu $Q_{\text{GT}}$.
  2. **Tỷ lệ định vị đạt chuẩn $\text{Acc@0.75}$ (%)**: Phần trăm số ảnh đạt $\text{IoU} \ge 0.75$.
  3. **Sai số đỉnh chuẩn hóa $\text{NCE}$ (%)**: Khoảng cách Euclid trung bình của 4 đỉnh chia cho đường chéo ảnh $D = \sqrt{W^2 + H^2}$ (nếu thuật toán không tìm được tứ giác, phạt $\text{NCE} = 100\%$).
- **Baseline:** Quy trình quét tài liệu chuẩn Canny cố định `(75, 200)` + giãn nhẹ `3x3` + `findContours` + chọn contour lớn nhất xấp xỉ 4 đỉnh lồi với `approxPolyDP` ($\varepsilon = 0.02 P$) [2], được cài đặt độc lập tại [`modules/baseline_scanner.py`](../modules/baseline_scanner.py).

---

## 2. Nguồn Gốc Dữ Liệu Thực Tế và Phân Tầng Thách Thức

### 2.1. Nguồn gốc, Thời gian, Thiết bị và Quy mô Tập dữ liệu
1. **Nguồn thu thập (Ở đâu, Khi nào, Bằng thiết bị gì):** Toàn bộ **26 bức ảnh tài liệu thực tế** tại thư mục [`dataset/raw/`](../dataset/raw) được các thành viên trong nhóm trực tiếp chụp tại bàn học cá nhân, phòng học và bàn làm việc tại TP. Hồ Chí Minh trong khoảng thời gian **Tháng 10 – Tháng 11/2026** bằng camera chính điện thoại thông minh cầm tay tự do (không dùng chân máy cố định, ánh sáng đèn huỳnh quang/LED trong nhà và ánh sáng cửa sổ tự nhiên, độ phân giải gốc từ `471x800` đến `3024x4032` px). Bộ ảnh gồm 5 chủng loại: Bài tập vở ô ly (`BaiTap_01..05`), Bìa sách (`BiaSach_01..05`), Hóa đơn (`HoaDon_01..05`), Tài liệu A4 (`TaiLieuA4_01..10`) và Công văn hành chính (`real_doc_sample.png`). Tuyệt đối không dùng ảnh tổng hợp hay ảnh cắt sẵn nền sạch.
2. **Quy mô và Tách biệt Tập phát triển (`dev`) / Tập đánh giá (`eval`):**
   - **Tập phát triển `dev` (`6` ảnh — lấy 2 ảnh đại diện mỗi tầng):** Dùng duy nhất cho việc khảo sát và chốt siêu tham số ở Thí nghiệm E2.
   - **Tập đánh giá `eval` (`20` ảnh còn lại):** Giữ độc lập hoàn toàn để đo kiểm khách quan E1, E3 và E4.

### 2.2. Đo Cường độ Thách thức $C$, Phân tầng 3 Mức và Quy trình Gán Nhãn Ground Truth
3. **Cách thách thức $C$ xuất hiện và công thức đo cường độ $S_C \in [0, 1]$:** Trong bộ ảnh, $C$ biểu hiện qua vân bàn gỗ sọc đậm, các vật dụng nằm sát/đè lên mép giấy và vùng bóng lóa làm mờ ranh giới giấy–nền. Với mỗi ảnh, cường độ $S_C$ được tính khách quan từ ba đại lượng đo trực tiếp:
   $$S_C = 0.45 \cdot \min\left(1, \frac{\rho_{\text{bg}}}{0.065}\right) + 0.40 \cdot (1 - \Delta_{\text{ring,GT}}) + 0.15 \cdot r_{\text{clip}}$$
   trong đó $\rho_{\text{bg}}$ là mật độ điểm biên Canny nhiễu ở vùng nền ngoài mặt nạ Ground Truth, $\Delta_{\text{ring,GT}}$ là độ tương phản sáng–màu dọc ranh giới thật của tài liệu, và $r_{\text{clip}} \in [0, 1]$ là tỷ lệ đỉnh tài liệu chạm sát mép ảnh.
4. **Ba tầng đánh giá theo ngưỡng $S_C$ (trên tập `eval` = 20 ảnh):**
   - **Tầng 1 – Nhẹ ($S_C < 0.364$, gồm 6 ảnh `eval` + 2 ảnh `dev`):** Nền tương đối đồng nhất, tương phản biên cao ($\bar{S}_C = 0.301$).
   - **Tầng 2 – Trung bình ($0.364 \le S_C < 0.530$, gồm 7 ảnh `eval` + 2 ảnh `dev`):** Nền bàn vân gỗ rõ, bóng lóa cục bộ hoặc có vật thể đặt cạnh tài liệu ($\bar{S}_C = 0.473$).
   - **Tầng 3 – Nặng ($S_C \ge 0.530$, gồm 7 ảnh `eval` + 2 ảnh `dev`):** Nền rất lộn xộn ($\rho_{\text{bg}}$ lên tới `0.065`), bàn tay/bút đè qua mép giấy hoặc nền bàn trắng đồng màu giấy ($\bar{S}_C = 0.669$).
5. **Nhãn tham chiếu (Ground Truth — Ai gán, Cách gán và Quy ước):** Thành viên TV5 trực tiếp xác định thủ công tọa độ pixel của 4 đỉnh vật lý trang tài liệu trên ảnh gốc theo quy ước thứ tự chiều kim đồng hồ `[TL, TR, BR, BL]` (với các ảnh có góc bị ngón tay hoặc mép ảnh cắt nhẹ, đỉnh tham chiếu được xác định bằng giao điểm kéo dài hai mép thẳng liền kề của tờ giấy). Sau đó TV1 và TV2 kiểm tra chéo độc lập bằng ảnh vẽ chồng đa giác. Toàn bộ nhãn và chỉ số phân tầng được lưu tại [`dataset/ground_truth_stratified.json`](../dataset/ground_truth_stratified.json) và [`dataset/STRATIFICATION_GUIDE.md`](../dataset/STRATIFICATION_GUIDE.md).

---

## 3. Công Trình Liên Quan

1. **Phát hiện biên tối ưu Canny và xấp xỉ đa giác cổ điển:** Canny [1] đặt nền tảng dò biên đạo hàm bậc nhất kết hợp triệt tiêu phi cực đại (NMS) và ngưỡng trễ kép (Hysteresis). Dựa trên [1], quy trình quét tài liệu kinh điển trong cộng đồng thị giác máy tính (điển hình là hệ thống OpenCV Document Scanner của Rosebrock [2]) tìm contour diện tích lớn nhất thỏa mãn xấp xỉ đa giác Ramer–Douglas–Peucker [3] với 4 đỉnh. **Điểm kế thừa và khác biệt:** Nhóm cài đặt quy trình của [2] làm `Baseline` chuẩn, đồng thời chỉ ra rằng giả định "biên Canny liên thông khép kín và có diện tích lớn nhất" của [2] sụp đổ hoàn toàn trên nền bàn vân gỗ hoặc khi có vật thể chạm biên; nhóm thay thế giả định này bằng cơ chế đề xuất ứng viên đa kênh và chấm điểm vành đai biên.
2. **Phân ngưỡng tự động Otsu và Phân vùng không gian màu HSV:** Otsu [4] đề xuất thuật toán chọn ngưỡng toàn cục cực đại hóa phương sai giữa hai lớp mức xám, trong khi Smith [5] xây dựng mô hình màu HSV tách biệt kênh cường độ sáng ($V$) khỏi độ bão hòa sắc thái ($S$). **Điểm kế thừa và khác biệt:** Thay vì dùng Otsu hoặc HSV riêng lẻ để nhị phân hóa văn bản, nhóm kết hợp ngưỡng Otsu làm mốc neo tự động cho Canny, đồng thời khai thác tính chất vật lý của giấy in/viết ($S$ thấp, $V$ cao trong [5]) sau khi đã đóng hình thái học xóa chữ để tạo nhánh ứng viên vùng bù đắp cho nhánh biên Canny khi biên bị đứt đoạn.
3. **Đối sánh đặc trưng cục bộ ORB + RANSAC và Nhị phân hóa thích nghi:** Rublee *et al.* [6] giới thiệu bộ mô tả nhị phân ORB bất biến xoay nhờ trọng tâm cường độ, kết hợp cùng thuật toán đồng thuận mẫu ngẫu nhiên RANSAC của Fischler và Bolles [7] để ước lượng biến đổi hình học kháng ngoại lai. Ở khâu hậu xử lý bản scan, Bradley và Roth [8] chứng minh ngưỡng cục bộ thích nghi vượt trội hơn Otsu toàn cục dưới bóng đổ. **Điểm kế thừa và khác biệt:** Nhóm kế thừa ORB+RANSAC [6], [7] ở Module 3 (bổ sung nhánh dự phòng phương sai hồ sơ chiếu khi không có ảnh mẫu) và kết hợp phép chia chuẩn hóa nền tần số thấp Gaussian trước khi làm nét Laplacian và phân ngưỡng thích nghi [8] ở Module 4.

---

## 4. Phân Tích Thách Thức — Kết Quả Thí Nghiệm E1

Để chứng minh thách thức $C$ là có thật và trực tiếp làm ngừng hoạt động cách làm thông thường, Thí nghiệm **E1** chạy `Baseline` ([`modules/baseline_scanner.py`](../modules/baseline_scanner.py)) trên tập đánh giá độc lập `eval` ($n = 20$ ảnh) đã phân tầng:

| Tầng thách thức $C$ (Tập `eval`) | Số ảnh ($n$) | Cường độ $\bar{S}_C$ | Tỷ lệ diện tích giấy $\bar{a}_{\text{GT}}$ | Độ nét $|\nabla^2 I|$ | Baseline Mean IoU | Baseline Acc@0.75 (%) | Baseline NCE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tầng 1 (Nhẹ)** | 6 | `0.301` | `0.32` | `20.7` | `0.464` | `50.0%` | `50.58%` |
| **Tầng 2 (Trung bình)** | 7 | `0.473` | `0.42` | `21.5` | `0.183` | `0.0%` | `72.76%` |
| **Tầng 3 (Nặng)** | 7 | `0.669` | `0.35` | `17.6` | **`0.000`** | **`0.0%`** | **`100.00%`** |
| **Toàn tập `eval`** | **20** | **`0.490`** | **`0.36`** | **`19.9`** | **`0.203`** | **`15.0%`** | **`75.64%`** |

### Lập luận nguyên nhân Baseline ngừng hoạt động chính là $C$ (loại trừ các yếu tố nhiễu khác)
1. **Kiểm soát các chiều khó ngoài $C$ giữa 3 tầng:** Bảng trên cho thấy tỷ lệ diện tích trang giấy trung bình $\bar{a}_{\text{GT}} \in [0.32, 0.42]$ và độ sắc nét Laplacian nội vùng $|\nabla^2 I| \in [17.6, 21.5]$ đều duy trì ổn định ở ngưỡng ảnh rõ nét, kích thước trang lớn giữa cả 3 tầng (thậm chí Tầng 3 còn có diện tích giấy trung bình lớn hơn Tầng 1: `0.35` so với `0.32`). Như vậy, sự sụp đổ của Baseline hoàn toàn **không phải** do ảnh bị mờ mất nét hay do tờ giấy quá nhỏ.
2. **Chứng cứ trực tiếp từ sự gia tăng của $C$:** Ở Tầng 1, khi nền sẫm đồng nhất (`TaiLieuA4_04.jpg`, $\rho_{\text{bg}}=0.0015$; `TaiLieuA4_09.jpg`, $\rho_{\text{bg}}=0.0052$), Baseline đạt IoU rất cao (`0.952` và `0.971`), chứng tỏ Baseline được cài đặt chuẩn xác. Ngược lại, ngay cả trên những mẫu có chỉ số $S_C$ toàn cục còn ở mức nhẹ hoặc sát ranh giới Tầng 2 (`HoaDon_01.jpg` với $S_C = 0.264$, `TaiLieuA4_08.jpg` với $S_C = 0.363$ sát ngưỡng $0.364$), chỉ cần nhiễu cục bộ hoặc vật thể chạm sát mép giấy là Baseline đã lập tức sụp đổ ($\text{IoU} = 0.000$); khi mật độ biên nền $\rho_{\text{bg}}$ tăng cao trên diện rộng ở Tầng 2–3, Baseline tụt thẳng về `0.183` rồi `0.000` (`Acc@0.75 = 0%`). Ba kiểu gãy đặc trưng quan sát trên ảnh chẩn đoán xuất tự động tại [`dataset/output/experiments/E1_challenge_evidence/`](../dataset/output/experiments/E1_challenge_evidence):
   - **Nhiễu vật thể cục bộ & vân bàn gỗ (`HoaDon_01.jpg`, $S_C = 0.264$):** Dù chỉ số $S_C$ trung bình toàn ảnh còn thấp nhờ vùng bàn trống phía xa, cụm máy tính bỏ túi, cây bút và vân gỗ nằm sát mép hóa đơn vẫn tạo hàng trăm cạnh Canny cục bộ làm rách contour 4 đỉnh ($\text{IoU} = 0.000$).
   - **Đứt mạch biên do dòng kẻ & bàn tay che khuất (`BaiTap_02.jpg`, `BaiTap_03.jpg`, Tầng 2–3):** Lưới ô ly và cánh tay người viết cắt ngang biên giấy khiến đa giác xấp xỉ không còn lồi 4 đỉnh.
   - **Vật thể đè ngang mép giấy (`TaiLieuA4_08.jpg`, $S_C = 0.363$ — cận Tầng 2):** Cây bút bi nằm vắt qua cạnh phải tờ giấy trên mặt bàn gỗ bóng làm hở chu vi contour Canny ($\text{IoU} = 0.000$).

![Chứng cứ E1 (HoaDon_01.jpg): Ngay cả khi chỉ số thách thức toàn cục ở mức nhẹ (0.26), cụm nhiễu cục bộ sát mép giấy vẫn đánh sập Baseline (IoU = 0.00), trong khi phương pháp đề xuất P định vị chuẩn xác (IoU = 0.97)](../dataset/output/experiments/E1_challenge_evidence/e1_baseline_failure_1_HoaDon_01.jpg)

![Chứng cứ E1 (TaiLieuA4_08.jpg): Ở mức cận Tầng 2 (0.36), cây bút bi vắt ngang cạnh phải làm đứt chu vi Canny của Baseline (IoU = 0.00), trong khi bao lồi HSV và Ring Scoring khôi phục đúng 4 đỉnh (IoU = 0.94)](../dataset/output/experiments/E1_challenge_evidence/e1_baseline_failure_3_TaiLieuA4_08.jpg)

---

## 5. Cơ Sở Lý Thuyết của Giải Pháp & Dự Đoán Điểm Gãy

### 5.1. Cơ chế Toán học và Kết nối Nền tảng Môn học
Phương pháp đề xuất $P$ giải quyết trực tiếp sự đứt gãy của đạo hàm cục bộ bằng cách kết hợp thông tin **miền biên (Chương 3)** và **miền vùng màu – độ sáng (Chương 2 & Chương 4)**:

1. **Triệt tiêu nhiễu chữ nội vùng bằng Phép đóng Hình thái học:** Với phần tử cấu trúc $B_{11\times 11}$, phép đóng $\phi_B(I_{\text{gray}}) = (I_{\text{gray}} \oplus B) \ominus B$ lấp đầy các nét chữ tối có bề rộng nhỏ hơn kích thước nhân nhưng vẫn giữ nguyên bước nhảy biên ngoài của trang giấy.
2. **Không gian Ứng viên Đa kênh & Khôi phục Đỉnh khuất bằng Bao lồi:** Bên cạnh ứng viên từ biên liên kết Canny–Otsu [1], [4], hệ thống trích xuất các vùng liên thông thỏa mãn điều kiện giấy sáng ít bão hòa màu trong không gian HSV [5]:
   $$M_{\text{HSV}}(x, y) = \mathbb{I}\big(S(x, y) \le S_{\max} \;\wedge\; V(x, y) \ge V_{\min}\big)$$
   Với mỗi vùng liên thông lớn $C_k$, bao lồi $\mathcal{H}(C_k)$ được xấp xỉ qua cả Ramer–Douglas–Peucker [3] lẫn hộp chữ nhật xoay diện tích tối thiểu `minAreaRect` $\mathcal{R}(\mathcal{H}(C_k))$. Khi bàn tay hoặc cây bút đè lên cạnh giấy (`TaiLieuA4_08`, `BaiTap_03`), bao lồi tự động bắc cầu qua vết lõm che khuất, khôi phục đúng hình học tứ giác.
3. **Hàm mục tiêu Tương phản Vành đai Biên ($\Delta_{\text{ring}}$) và Độ tinh khiết Mặt giấy ($P_{\text{in}}$):**
   Gọi $M_Q \in \{0, 1\}^{H\times W}$ là mặt nạ nhị phân bên trong ứng viên tứ giác lồi $Q$. Bằng phép co (erosion) và giãn (dilation) với nhân $K_{r\times r}$ ($r=15$), ta xác định hai dải băng hẹp ôm sát hai phía chu vi tứ giác:
   $$R_{\text{in}}(Q) = M_Q \setminus (M_Q \ominus K_r), \qquad R_{\text{out}}(Q) = (M_Q \oplus K_r) \setminus M_Q$$
   Độ tương phản vành đai biên kết hợp bước nhảy độ chói $\Delta L(Q)$ và bước nhảy độ bão hòa $\Delta S(Q)$:
   $$\Delta_{\text{ring}}(Q) = \min\left(1, \; \frac{2.6 \max(0, \mu_I(R_{\text{in}}) - \mu_I(R_{\text{out}})) + 1.8 \max(0, \mu_S(R_{\text{out}}) - \mu_S(R_{\text{in}}))}{255}\right)$$
   Điểm số tổng hợp của ứng viên $Q$ có diện tích tỷ đối $a_Q = |M_Q|/(HW)$ được định nghĩa là:
   $$J(Q) = \sqrt{\min(a_Q, 0.65)} \cdot \Big[0.45\, P_{\text{in}}(Q)^2 + 0.55\, \Delta_{\text{ring}}(Q)\Big] \cdot \gamma_{\text{border}}(Q)$$
   Hàm căn bậc hai $\sqrt{\min(a_Q, 0.65)}$ ngăn chặn triệt để hiện tượng một khung giả bao trùm toàn bộ mặt bàn ($a_Q \approx 0.90$) lấn át tờ giấy thật nằm ở trung tâm ($a_Q \approx 0.20$).

### 5.2. Vị trí trên Thang Tính Mới (Mục 5.1 Hướng dẫn BTL)
Giải pháp của nhóm nằm ở **Mức 3 trên Thang tính mới**:
- Ghép nối có cơ chế rõ ràng giữa phân vùng bề mặt HSV/Otsu và dò biên Canny–Otsu để bù đắp khuyết điểm đứt mạch contour của nhau.
- Thiết kế riêng hàm mục tiêu vành đai biên $J(Q)$ thay cho quy tắc diện tích lớn nhất truyền thống [2].
- Thiết lập **suy dẫn định lượng dự đoán trước điểm gãy**: Khi nền xung quanh tiến về cùng màu trắng với mặt giấy ($\Delta S \approx 0$) và độ chênh sáng dọc biên giảm xuống dưới ngưỡng $\Delta L < 15$ mức xám, đại lượng $2.6 \Delta L / 255 < 0.15$ trở nên nhỏ hơn nhiễu phương sai nội vùng, khiến thứ tự xếp hạng $J(Q)$ sụp đổ (kiểm chứng trực tiếp tại Thí nghiệm E4).

---

## 6. Phương Pháp — Pipeline Toàn Hệ Thống

Hệ thống hoàn chỉnh được chia thành 4 module xử lý ảnh cổ điển độc lập tại gói [`modules/`](../modules) và tầng giao diện/tiện ích đầu ra tại [`desktop_app.py`](../desktop_app.py):

1. **Module 1 – Tiền xử lý & Dò biên ([`modules/edge_detector.py`](../modules/edge_detector.py)):** Chuẩn hóa chiều cao ảnh về `600px` (giữ nguyên tỷ lệ `ratio`), chuyển ảnh xám ITU-R BT.601, lọc thông thấp Gaussian khả tách $5\times 5$, tính ngưỡng tự động Otsu [4] / Median và liên kết biên hình thái học.
2. **Module 2 – Đề xuất Đa kênh, Chấm điểm Vành đai & Nắn phẳng Homography ([`modules/perspective_warp.py`](../modules/perspective_warp.py)):** Sinh ứng viên tứ giác từ biên + HSV + Otsu, chọn $Q^* = \arg\max_Q J(Q)$, sắp xếp 4 đỉnh `[TL, TR, BR, BL]` theo góc cực $\text{atan2}(y-c_y, x-c_x)$ quanh trọng tâm, giải ma trận Homography $3\times 3$ (8 DOF) trên tọa độ thuần nhất và thực hiện **Warping ngược (Inverse Warping)** kèm nội suy song tuyến (`cv2.INTER_LINEAR`).
3. **Module 3 – Hiệu chỉnh Hướng Văn bản ([`modules/orientation_corrector.py`](../modules/orientation_corrector.py)):** Hỗ trợ đối sánh đặc trưng nhị phân ORB (`ORB_HARRIS_SCORE`, 8 tầng tỷ lệ `1.2`) bằng khoảng cách Hamming, kiểm định tỷ số Lowe ($0.75$) và lọc ngoại lai RANSAC [6], [7] khi có ảnh mẫu chuẩn $0^\circ$ ([`assets/templates/`](../assets/templates)), hoặc tự động chỉnh nghiêng Deskew kết hợp phương sai hồ sơ chiếu ngang/dọc khi chạy độc lập.
4. **Module 4 – Khử bóng đổ & Tăng cường Bản Scan ([`modules/image_enhancer.py`](../modules/image_enhancer.py)):** Ước lượng trường chiếu sáng tần số thấp bằng lọc Gaussian $\sigma=25$, chuẩn hóa phép chia điểm ảnh $I_{\text{norm}} = \text{clip}((I/B)\cdot\bar{B}, 0, 255)$, làm sắc nét chữ bằng toán tử đạo hàm bậc hai Laplacian $K = I_{\text{kern}} - \alpha K_{\nabla^2}$ (bảo toàn độ sáng trung bình $\sum K = 1$) và nhị phân hóa thích nghi Gaussian [8].
5. **Tiện ích Xuất Multi-page Searchable PDF & Giao diện `DocuScan` ([`desktop_app.py`](../desktop_app.py)):** Tuân thủ đúng quy định Mục 5.2 (Trang 6 hướng dẫn), nhân nhận dạng chữ Tesseract LSTM (`PyMuPDF`) chỉ được dùng như tiện ích đầu ra để nhúng lớp chữ ẩn `render_mode=3` sau khi toàn bộ bài toán thị giác máy tính (Module 1–4) đã hoàn tất; hoàn toàn không dùng mô hình dựng sẵn để giải quyết thách thức $C$.

---

## 7. Thiết Lập Thực Nghiệm

- **Phân tách dữ liệu nghiêm ngặt:**
  - Tập phát triển `dev` (`6` ảnh: `BiaSach_01`, `real_doc_sample`, `TaiLieuA4_01`, `TaiLieuA4_02`, `BiaSach_02`, `BaiTap_01`): Chỉ dùng để khảo sát tham số ở **E2**.
  - Tập đánh giá `eval` (`20` ảnh còn lại, chia 3 tầng: 6 Nhẹ, 7 Trung bình, 7 Nặng): Giữ cố định để đo **E1**, **E3** và **E4**.
- **Ba thước đo định lượng:** Đa giác $\text{IoU} \in [0, 1]$, tỷ lệ đạt chuẩn $\text{Acc@0.75}$ (%), và sai số góc chuẩn hóa $\text{NCE}$ (% đường chéo ảnh).
- **Khả năng tái tạo 100%:** Toàn bộ 4 thí nghiệm E1–E4, bảng CSV/JSON và hình ảnh trực quan được sinh tự động bằng lệnh duy nhất:
  ```powershell
  python tools/run_experiments_e1_e4.py
  ```

---

## 8. Kết Quả Thực Nghiệm (E1 – E4)

### 8.1. So sánh Định lượng Phương pháp Đề xuất $P$ và Baseline theo Từng Tầng (E1)

Bảng dưới đây báo cáo kết quả song song trên **tập đánh giá độc lập `eval` ($n = 20$ ảnh)** (chi tiết từng ảnh tại [`e1_per_image_metrics.csv`](../dataset/output/experiments/E1_challenge_evidence/e1_per_image_metrics.csv)):

| Tầng thách thức $C$ (`eval`) | Số ảnh | Baseline IoU | Proposed $P$ IoU | Baseline Acc@0.75 | Proposed $P$ Acc@0.75 | Baseline NCE (%) | Proposed $P$ NCE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tầng 1 (Nhẹ)** | 6 | `0.464` | **`0.910`** (`+0.446`) | `50.0%` | **`100.0%`** | `50.58%` | **`1.63%`** |
| **Tầng 2 (Trung bình)** | 7 | `0.183` | **`0.659`** (`+0.476`) | `0.0%` | **`42.9%`** | `72.76%` | **`7.91%`** |
| **Tầng 3 (Nặng)** | 7 | `0.000` | **`0.669`** (`+0.669`) | `0.0%` | **`42.9%`** | `100.00%` | **`7.71%`** |
| **Toàn tập `eval`** | **20** | **`0.203`** | **`0.738`** (**`+0.535`**) | **`15.0%`** | **`60.0%`** | **`75.64%`** | **`5.96%`** |

**Nhận xét:** Khi cường độ thách thức $C$ tăng từ Tầng 1 lên Tầng 3, `Baseline` sụp đổ hoàn toàn về `0.000`, trong khi phương pháp đề xuất $P$ giữ được Mean IoU ở mức `0.669` ngay cả ở Tầng Nặng và giảm sai số định vị góc NCE từ `75.64%` xuống chỉ còn **`5.96%` đường chéo ảnh** trên toàn tập đánh giá.

---

### 8.2. Thí nghiệm E2: Khảo sát Tham số trên Tập `dev` & Ảnh Trung gian Pipeline

Chuỗi 6 ảnh trung gian sau từng bước chính của pipeline ([`e2_intermediate_pipeline_steps.jpg`](../dataset/output/experiments/E2_parameter_study/e2_intermediate_pipeline_steps.jpg)) và lưới so sánh trực quan song song kết quả ảnh + chỉ số của 3 nhóm tham số chính ([`e2_parameter_sweep_visual.jpg`](../dataset/output/experiments/E2_parameter_study/e2_parameter_sweep_visual.jpg), số liệu đầy đủ tại [`e2_parameter_study.csv`](../dataset/output/experiments/E2_parameter_study/e2_parameter_study.csv)):

| Nhóm kỹ thuật | Giá trị tham số khảo sát | Dev Mean IoU | Dev Acc@0.75 | Giải thích cơ chế theo lý thuyết |
| :--- | :--- | :---: | :---: | :--- |
| **1. Ngưỡng biên Canny** | Thấp `(25, 75)` | `0.653` | `50.0%` | Giữ quá nhiều biên vân gỗ tần số cao, gây nhiễu contour. |
| | Trung bình `(75, 200)` | `0.705` | `66.7%` | Cân bằng tốt giữa lọc nhiễu nền và giữ cạnh rìa giấy rõ. |
| | Cao `(140, 240)` | `0.705` | `66.7%` | Biên Canny bị đứt ở vùng tối nhưng được nhánh HSV bù đắp. |
| | `Robust Otsu-Canny` | `0.652` | `50.0%` | Tự động thích nghi không cần chỉnh tay, hơi nhạy với bóng gỗ lóa. |
| **2. Ngưỡng bão hòa HSV $S_{\max}$** | $S_{\max} = 20$ | `0.672` | `50.0%` | Ngưỡng chặt giúp loại sạch nền gỗ màu ấm, hơi khuyết góc giấy ngà. |
| | $S_{\max} = 48$ *(Chọn)* | `0.652` | `50.0%` | Bao phủ ổn định cả giấy trắng lạnh và giấy hơi ngả vàng dưới đèn. |
| | $S_{\max} = 85$ | `0.634` | `33.3%` | Bắt đầu gộp các vùng gỗ sáng màu nhạt vào cùng mặt nạ giấy. |
| | $S_{\max} = 130$ | `0.606` | `33.3%` | Quá lỏng: mặt nạ HSV tràn ra toàn mặt bàn, làm giảm mạnh Acc@0.75. |
| **3. Bề rộng vành đai $k_{\text{ring}}$** | $k_{\text{ring}} = 5\text{ px}$ | `0.655` | `50.0%` | Dải đo quá hẹp, dễ bị ảnh hưởng bởi viền mờ mất nét (blur). |
| | $k_{\text{ring}} = 15\text{ px}$ *(Chọn)* | `0.652` | `50.0%` | Đủ rộng để ước lượng vững chắc trung bình độ sáng/bão hòa hai bên biên. |
| | $k_{\text{ring}} = 39\text{ px}$ | `0.652` | `50.0%` | Dải trong bắt đầu chạm vào vùng tiêu đề chữ đậm sát lề trang giấy. |

![E2 - Chuỗi 6 ảnh trung gian sau từng bước chính của Pipeline](../dataset/output/experiments/E2_parameter_study/e2_intermediate_pipeline_steps.jpg)

![E2 - So sánh trực quan song song kết quả ảnh và chỉ số khi thay đổi tham số](../dataset/output/experiments/E2_parameter_study/e2_parameter_sweep_visual.jpg)

---

### 8.3. Thí nghiệm E3: Nghiên cứu Loại bỏ Thành phần (Ablation Study trên Tập `eval`)

Bảng kết quả tắt từng thành phần cốt lõi trên tập đánh giá `eval` ($n = 20$, dữ liệu gốc tại [`e3_ablation_results.csv`](../dataset/output/experiments/E3_ablation/e3_ablation_results.csv)):

| Cấu hình Pipeline (Ablation E3) | Tầng 1 IoU | Tầng 2 IoU | Tầng 3 IoU | Toàn tập `eval` IoU | `eval` Acc@0.75 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A0: `Baseline` (Canny cố định + Max-Area RDP)** | `0.464` | `0.183` | `0.000` | `0.203` | `15.0%` |
| **A1: Bỏ ứng viên phân vùng HSV/Otsu** | `0.621` | `0.417` | `0.292` | `0.435 (-0.303)` | `25.0% (-35.0%)` |
| **A2: Bỏ chấm điểm vành đai biên** | `0.753` | `0.497` | `0.423` | `0.548 (-0.190)` | `25.0% (-35.0%)` |
| **A3: Bỏ dò biên thích nghi Otsu–CLAHE** | `0.920` | `0.698` | `0.669` | `0.754 (+0.016)` | `60.0% (0.0%)` |
| **Full $P$: Phương pháp đề xuất đầy đủ** | **`0.910`** | **`0.659`** | **`0.669`** | **`0.738`** | **`60.0%`** |

**Phân tích trung thực kết quả Ablation (Chứng minh thành phần "chịu lực"):**
1. **Khi gỡ bỏ nhánh ứng viên phân vùng HSV/Otsu (`A1`):** Mean IoU sụt giảm nghiêm trọng **`-0.303`** (từ `0.738` xuống `0.435`), đặc biệt ở Tầng 3 tụt từ `0.669` xuống `0.292`, và `Acc@0.75` rơi từ `60.0%` về `25.0%`. Điều này chứng minh nhánh đề xuất bề mặt HSV/Otsu là thành phần chịu lực số 1 giúp khôi phục tứ giác khi biên Canny bị đứt gãy.
2. **Khi gỡ bỏ hàm chấm điểm tương phản vành đai biên (`A2`, quay về chọn diện tích lớn nhất):** `Acc@0.75` lập tức rơi từ **`60.0%` xuống `25.0%`** (Mean IoU mất `-0.190`), do các ứng viên bao trùm cả mặt bàn có diện tích lớn hơn đã thắng tờ giấy thật. Điều này chứng minh hàm mục tiêu $J(Q)$ là thành phần chịu lực số 2 không thể thiếu.
3. **Phát hiện thú vị ở cấu hình `A3` (`w/o Robust Edge`):** Khi tắt bộ dò biên đa kênh `Robust Edge` (quay về biên Canny `(75, 200)` đơn giản nhưng vẫn giữ nguyên nhánh HSV + Ring Scoring), Mean IoU không những không giảm mà còn nhỉnh hơn nhẹ `0.016` (`0.754` so với `0.738`). Lý do cơ chế rất rõ ràng: phép cân bằng tương phản cục bộ CLAHE trong `Robust Edge` đôi khi làm nổi rõ các vân gỗ sẫm màu tạo thành một ứng viên cạnh giả có độ tương phản cục bộ cao cạnh tranh với ứng viên HSV chuẩn.

---

### 8.4. Thí nghiệm E4: Kiểm tra Điểm Gãy (Breaking Point Analysis)

#### Phần 1: Tăng cường độ thách thức $C$ có kiểm soát (Zero-Leakage Glare & Clutter Stress Test)
Trên nhóm ảnh chuẩn thuộc tập `eval`, ta tăng dần hệ số lóa sáng và vân nhiễu toàn cục $\alpha \in [0.00, 0.92]$ (tuyệt đối không dùng mặt nạ GT khi sinh nhiễu), làm độ chênh mức xám dọc biên $\Delta I_{\text{biên}}$ suy giảm đơn điệu từ `40.3` xuống `3.3` (dữ liệu gốc tại [`e4_breaking_point_curve.csv`](../dataset/output/experiments/E4_breaking_point/e4_breaking_point_curve.csv)):

| Mức suy giảm ($\alpha$) | Độ chênh sáng biên $\Delta I_{\text{biên}}$ | Baseline Mean IoU | Proposed $P$ Mean IoU | Proposed $P$ Acc@0.75 | Trạng thái hoạt động của $P$ & Đối chiếu |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.00 (Ảnh gốc)` | `40.3` | `0.508` | **`0.814`** | `75.0%` | Hoạt động chính xác, bám sát 4 góc |
| `0.25 (Nhẹ)` | `30.3` | `0.509` | **`0.855`** | `75.0%` | Chịu nhiễu tốt, IoU giữ vững $> 0.80$ |
| `0.50 (Vừa)` | `20.2` | `0.348` | **`0.742`** | `62.5%` | Định vị ổn định (Baseline suy giảm) |
| **`0.70 (Điểm gãy)`** | **`12.2`** | **`0.000`** | **`0.354`** | **`0.0%`** | **Gãy đột ngột khi $\Delta I_{\text{biên}} < 15$ (Baseline gãy hẳn)** |
| `0.82 (Rất nặng)` | `7.3` | `0.000` | `0.368` | `0.0%` | Mất hoàn toàn ranh giới giấy – nền |
| `0.92 (Cực đoan)` | `3.3` | `0.000` | `0.362` | `0.0%` | Hội tụ về khung bao toàn ảnh |

![E4 - Đường cong điểm gãy qua 6 mức suy giảm tương phản biên có kiểm soát](../dataset/output/experiments/E4_breaking_point/e4_controlled_breaking_point_curve.jpg)

#### Phần 2: Chẩn đoán ca thất bại tự nhiên trên dữ liệu thật
Hai ca thất bại tự nhiên điển hình được lưu tại tệp [`e4_natural_failure_TaiLieuA4_02.jpg`](../dataset/output/experiments/E4_breaking_point/e4_natural_failure_TaiLieuA4_02.jpg) ($\text{IoU} = 0.285$) và tệp [`e4_natural_failure_BiaSach_02.jpg`](../dataset/output/experiments/E4_breaking_point/e4_natural_failure_BiaSach_02.jpg) ($\text{IoU} = 0.308$). Trong cả hai bức ảnh thực tế này, tờ tài liệu A4 trắng và cuốn sách bìa trắng nằm trực tiếp trên **mặt bàn sơn trắng tinh** ($\Delta_{\text{ring,GT}} = 0.048$ và $0.005 \approx 0$). Mặt nạ HSV nhận toàn bộ mặt bàn trắng là giấy ($P_{\text{in}} \approx 0.96$), trong khi cạnh bóng đổ mỏng giữa mép giấy trắng và bàn trắng yếu hơn nhiều so với cạnh đen của chiếc bút và laptop nằm ở góc bàn, khiến thuật toán chọn khung bao toàn bộ mặt bàn trắng.

![E4 - Ca thất bại tự nhiên trên nền bàn trắng đồng màu (TaiLieuA4_02)](../dataset/output/experiments/E4_breaking_point/e4_natural_failure_TaiLieuA4_02.jpg)

---

## 9. Thảo Luận

1. **Đối chiếu kết quả thực nghiệm với dự đoán lý thuyết (Mục 1B & Mục 5):**
   - Trước khi chạy E4, nhóm đã dự đoán từ phương trình $\Delta_{\text{ring}}(Q)$ rằng phương pháp $P$ sẽ gãy khi bước nhảy độ sáng dọc biên giảm xuống dưới $\Delta L \approx 15$ mức xám trên nền không bão hòa màu ($\Delta S \approx 0$).
   - Thực nghiệm E4 xác nhận **chính xác điểm chuyển pha này**: ở $\alpha = 0.50$ ($\Delta I_{\text{biên}} = 20.2 > 15$), $P$ vẫn đạt $\text{IoU} = 0.742$ (`Acc@0.75 = 62.5%`); ngay khi tăng lên $\alpha = 0.70$ làm $\Delta I_{\text{biên}} = 12.2 < 15$, IoU rơi thẳng đứng xuống `0.354` và `Acc@0.75` về `0.0%`. Sự ăn khớp chặt chẽ giữa cả đường cong bán tổng hợp (E4-Phần 1) lẫn hai ca gãy tự nhiên trắng-trên-trắng (`TaiLieuA4_02`, `BiaSach_02` ở E4-Phần 2) chứng minh mô hình lý thuyết giải thích đúng bản chất vật lý của thuật toán.
2. **Đánh giá các giả định thu hẹp — Giả định nào giữ vững, giả định nào yếu nhất?**
   - **Giả định giữ vững:** Giả định "tài liệu phẳng có ít nhất 3 cạnh nằm trong khung hình" tỏ ra rất thực tế; ngay cả khi 1 góc bị khuất hoặc bàn tay đè qua cạnh (`BaiTap_03`, `TaiLieuA4_08`), bao lồi kết hợp `minAreaRect` vẫn nội suy chính xác hình chữ nhật phối cảnh.
   - **Giả định yếu nhất:** Giả định *"bề mặt tài liệu sáng hơn hoặc ít bão hòa màu hơn nền xung quanh"* là mắt xích dễ tổn thương nhất. Nếu nới lỏng giả định này (ví dụ: đặt giấy trắng trên mặt bàn trắng như `TaiLieuA4_02`, hoặc quét bìa tạp chí in màu rực rỡ có độ bão hòa $S > 120$ giống như `BiaSach_03`), nhánh phân vùng HSV cố định ngưỡng trên $S_{\max}=48$ không còn tách được đối tượng khỏi nền.

---

## 10. Kết Luận và Hướng Mở Rộng

- **Tóm tắt đóng góp chính:** Dự án đã xây dựng trọn vẹn cả cơ sở lý thuyết, hệ thống thực nghiệm phân tầng nghiêm ngặt (E1–E4) lẫn ứng dụng hoàn chỉnh **DocuScan**. Bằng cách kết hợp không gian ứng viên bề mặt HSV–Otsu với hàm mục tiêu tương phản vành đai biên $\Delta_{\text{ring}}(Q)$, phương pháp đề xuất đã nâng Mean IoU trên tập đánh giá thực tế độc lập từ **`0.203` (Baseline) lên `0.738`**, tăng tỷ lệ định vị chuẩn `Acc@0.75` gấp **4 lần (`15.0%` $\to$ `60.0%`)**, đồng thời giảm sai số góc từ `75.64%` xuống `5.96%`.
- **Hướng mở rộng để vượt qua điểm gãy nền trắng:** Để giải quyết ca gãy trắng-trên-trắng (`TaiLieuA4_02`, `BiaSach_02`) mà vẫn dùng kỹ thuật cổ điển, có thể kết hợp **Biến đổi Hough xác suất (`HoughLinesP`) trên gradient vi sai bậc nhỏ (Sobel không ngưỡng cứng)** để bắt các đường bóng đổ mảnh 2–3 mức xám tại mép độ dày tờ giấy, sau đó tìm giao điểm 4 đường thẳng trực giao thay vì dựa vào phân vùng màu HSV.

---

## 11. Phụ Lục

### 11.1. Bảng Phân công Nhiệm vụ & Đóng góp của các Thành viên

| STT | Họ và Tên | Mã số sinh viên (MSSV) | Nhiệm vụ thực hiện cụ thể | Tỷ lệ đóng góp |
| :-: | :--- | :---: | :--- | :---: |
| 01 | **Lê Minh Đức** *(Trưởng nhóm)* | `045205004105` | Phụ trách **Module 1** ([`modules/edge_detector.py`](../modules/edge_detector.py): Grayscale, Gaussian Blur, Canny, Otsu Edge); thiết kế Tuyên bố thách thức A–B–C; kiểm định Thí nghiệm E1 & E2; quản lý tích hợp mã nguồn GitHub. | **100%** |
| 02 | **Phan Nhật Trường** | `080206005713` | Phụ trách **Module 2** ([`modules/perspective_warp.py`](../modules/perspective_warp.py): đề xuất ứng viên đa kênh HSV–Otsu, hàm mục tiêu vành đai biên $J(Q)$, Homography Inverse Warping); cài đặt `Baseline` ([`modules/baseline_scanner.py`](../modules/baseline_scanner.py)) & Ablation Study E3. | **100%** |
| 03 | **Lê Quang Pháp** | `087205005126` | Phụ trách **Module 3** ([`modules/orientation_corrector.py`](../modules/orientation_corrector.py): trích xuất đặc trưng nhị phân ORB, đối sánh khoảng cách Hamming + Lowe Ratio + lọc ngoại lai RANSAC & Deskew); xây dựng tập ảnh mẫu chuẩn $0^\circ$ ([`assets/templates/`](../assets/templates)). | **100%** |
| 04 | **Nguyễn Duy Phúc** | `060206005522` | Phụ trách **Module 4** ([`modules/image_enhancer.py`](../modules/image_enhancer.py): khử bóng đổ chuẩn hóa sáng Gaussian, làm sắc nét văn bản bằng toán tử Laplacian & nhị phân hóa thích nghi cục bộ); thực nghiệm kiểm tra điểm gãy E4. | **100%** |
| 05 | **Hoàng Quốc Khánh** | `044205005486` | Phụ trách **Module 5** ([`desktop_app.py`](../desktop_app.py), [`main_app.py`](../main_app.py): giao diện Desktop `DocuScan` & tiện ích xuất Multi-page Searchable PDF chuẩn A4); thu thập và gán nhãn Ground Truth 26 ảnh thực tế; tổng hợp báo cáo & Live Demo. | **100%** |

### 11.2. Danh mục Tệp Kết quả & Hình ảnh Thực nghiệm E1 – E4
- Tệp nhãn Ground Truth & Phân tầng JSON: [`dataset/ground_truth_stratified.json`](../dataset/ground_truth_stratified.json)
- Hướng dẫn phân tầng chi tiết 26 ảnh: [`dataset/STRATIFICATION_GUIDE.md`](../dataset/STRATIFICATION_GUIDE.md)
- Bảng số liệu E1 toàn bộ 26 ảnh: [`dataset/output/experiments/E1_challenge_evidence/e1_per_image_metrics.csv`](../dataset/output/experiments/E1_challenge_evidence/e1_per_image_metrics.csv)
- Bảng & lưới ảnh khảo sát tham số E2: [`dataset/output/experiments/E2_parameter_study/e2_parameter_study.csv`](../dataset/output/experiments/E2_parameter_study/e2_parameter_study.csv), [`e2_parameter_sweep_visual.jpg`](../dataset/output/experiments/E2_parameter_study/e2_parameter_sweep_visual.jpg)
- Ảnh 6 bước trung gian Pipeline (E2): [`dataset/output/experiments/E2_parameter_study/e2_intermediate_pipeline_steps.jpg`](../dataset/output/experiments/E2_parameter_study/e2_intermediate_pipeline_steps.jpg)
- Bảng số liệu Ablation Study (E3): [`dataset/output/experiments/E3_ablation/e3_ablation_results.csv`](../dataset/output/experiments/E3_ablation/e3_ablation_results.csv)
- Đường cong & ảnh điểm gãy (E4): [`dataset/output/experiments/E4_breaking_point/e4_controlled_breaking_point_curve.jpg`](../dataset/output/experiments/E4_breaking_point/e4_controlled_breaking_point_curve.jpg)

---

## 12. Tài Liệu Tham Khảo (Định dạng Chuẩn IEEE)

[1] J. Canny, "A computational approach to edge detection," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.

[2] A. Rosebrock, "How to build a kick-ass mobile document scanner in just 5 minutes," *PyImageSearch*, Sep. 2014. [Online]. Available: https://pyimagesearch.com/2014/09/01/build-kick-ass-mobile-document-scanner-just-5-minutes/

[3] D. H. Douglas and T. K. Peucker, "Algorithms for the reduction of the number of points required to represent a digitized line or its caricature," *Cartographica: The International Journal for Geographic Information and Geovisualization*, vol. 10, no. 2, pp. 112–122, Dec. 1973.

[4] N. Otsu, "A threshold selection method from gray-level histograms," *IEEE Transactions on Systems, Man, and Cybernetics*, vol. 9, no. 1, pp. 62–66, Jan. 1979.

[5] A. R. Smith, "Color gamut transform pairs," *ACM SIGGRAPH Computer Graphics*, vol. 12, no. 3, pp. 12–19, Aug. 1978.

[6] E. Rublee, V. Rabaud, K. Konolige, and G. Bradski, "ORB: An efficient alternative to SIFT or SURF," in *Proc. IEEE International Conference on Computer Vision (ICCV)*, Barcelona, Spain, Nov. 2011, pp. 2564–2571.

[7] M. A. Fischler and R. C. Bolles, "Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography," *Communications of the ACM*, vol. 24, no. 6, pp. 381–395, Jun. 1981.

[8] D. Bradley and G. Roth, "Adaptive thresholding using the integral image," *Journal of Graphics Tools*, vol. 12, no. 2, pp. 13–21, Jan. 2007.
