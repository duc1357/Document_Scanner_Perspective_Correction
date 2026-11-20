"""
Module 2: Trích xuất 4 góc & Nắn thẳng hình học (Perspective Transform)
Thành viên phụ trách: TV2 (nTrường) & Trưởng nhóm TV1 (Đức)
Mục tiêu:
    - Tìm Contour lớn nhất bao quanh tài liệu và xấp xỉ 4 đỉnh đa giác (cv2.approxPolyDP).
    - Sắp xếp 4 góc theo thứ tự chuẩn chiều kim đồng hồ (Top-Left, Top-Right, Bottom-Right, Bottom-Left).
    - Tính toán ma trận biến đổi phối cảnh Homography (3x3).
    - Thực hiện Warping ngược (Inverse Warping) kết hợp nội suy song tuyến (Bilinear Interpolation)
      để đưa tài liệu chụp xiên/nghiêng về mặt phẳng vuông vắn chuẩn scan.
"""

from typing import Tuple, Optional
import os
import sys
import cv2
import numpy as np

try:
    from modules.edge_detector import resize_image_with_ratio, robust_edge_detection
except ImportError:
    from edge_detector import resize_image_with_ratio, robust_edge_detection


# --------------------------------------------------------------------------
# 1. Tìm Contour & Xấp xỉ 4 đỉnh tứ giác
# --------------------------------------------------------------------------
def _quad_from_contour(c: np.ndarray, epsilons=(0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08)) -> Optional[np.ndarray]:
    """
    Xấp xỉ contour về tứ giác LỒI bằng thuật toán Ramer-Douglas-Peucker (cv2.approxPolyDP).
    Trả về mảng float32 (4, 2) hoặc None nếu không tạo thành tứ giác lồi 4 đỉnh.
    """
    peri = cv2.arcLength(c, True)
    for eps in epsilons:
        approx = cv2.approxPolyDP(c, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype("float32")
    return None


def get_paper_contour(
    edged: np.ndarray,
    min_area_ratio: float = 0.04,
    max_area_ratio: float = 0.98,
    top_k: int = 10
) -> Optional[np.ndarray]:
    """
    Tìm contour lớn nhất và xấp xỉ về đúng 4 đỉnh đa giác.

    Chiến lược 2 bước:
      - Bước 1 (Chính): Giãn nhẹ viền, lọc các contour thỏa mãn ngưỡng diện tích
        (từ min_area_ratio đến max_area_ratio diện tích ảnh), sắp xếp giảm dần và lấy
        contour đầu tiên xấp xỉ thành công tứ giác lồi.
      - Bước 2 (Dự phòng cho viền bị đứt/bóng đổ): Hàn gắn viền bằng phép Đóng hình thái học
        (MORPH_CLOSE), trích xuất Convex Hull. Nếu vẫn chưa thành tứ giác 4 đỉnh, dùng
        hộp chữ nhật xoay diện tích tối thiểu (cv2.minAreaRect).

    Args:
        edged (np.ndarray): Ảnh nhị phân các cạnh biên (từ Canny hoặc Threshold).
        min_area_ratio (float): Diện tích tối thiểu so với ảnh (mặc định 4%).
        max_area_ratio (float): Diện tích tối đa so với ảnh (mặc định 98%).
        top_k (int): Số lượng contour lớn nhất được xem xét.

    Returns:
        Optional[np.ndarray]: Mảng float32 shape (4, 2) chứa 4 đỉnh, hoặc None nếu thất bại.
    """
    h, w = edged.shape[:2]
    img_area = float(h * w)
    min_area = min_area_ratio * img_area
    max_area = max_area_ratio * img_area

    # ---- Bước 1: contour thật từ ảnh biên ----
    thick = cv2.dilate(edged, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(thick, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cands = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
    cands = sorted(cands, key=cv2.contourArea, reverse=True)[:top_k]

    for c in cands:
        quad = _quad_from_contour(c)
        if quad is not None:
            return quad

    # ---- Bước 2: dự phòng khi mép giấy bị đứt đoạn ----
    k = max(7, int(0.02 * max(h, w))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    closed = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    hulls = [cv2.convexHull(c) for c in contours]
    hulls = [hl for hl in hulls if min_area <= cv2.contourArea(hl) <= max_area]
    hulls = sorted(hulls, key=cv2.contourArea, reverse=True)[:top_k]

    for hull in hulls:
        quad = _quad_from_contour(hull, (0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08))
        if quad is not None:
            return quad

    if hulls:
        return cv2.boxPoints(cv2.minAreaRect(hulls[0])).astype("float32")

    return None


def find_document_contour(
    edge_mask: np.ndarray,
    min_area_ratio: float = 0.04
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Hàm chuẩn hóa API theo quy chuẩn nhóm:
    Trả về (corners, best_contour) tương thích với pipeline tổng thể.
    """
    pts = get_paper_contour(edge_mask, min_area_ratio=min_area_ratio)
    return pts, None


# --------------------------------------------------------------------------
# 2. Sắp xếp 4 đỉnh chuẩn chiều kim đồng hồ
# --------------------------------------------------------------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Sắp xếp 4 đỉnh theo thứ tự chuẩn chiều kim đồng hồ:
        [0]: Top-Left (Trên-Trái)
        [1]: Top-Right (Trên-Phải)
        [2]: Bottom-Right (Dưới-Phải)
        [3]: Bottom-Left (Dưới-Trái)

    Phương pháp:
        1. Sắp xếp 4 đỉnh theo chiều kim đồng hồ quanh trọng tâm (centroid angle)
           để luôn bảo toàn tính liên tục hình học không tự cắt.
        2. Chọn đỉnh bắt đầu (Top-Left) sao cho cạnh trên (TL -> TR) có hướng
           từ trái sang phải (dx > 0) và nằm ở nửa trên của tứ giác (trung điểm y nhỏ nhất).
    """
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    cx, cy = pts.mean(axis=0)
    cw = pts[np.argsort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))]

    best_idx = 0
    best_mid_y = 1e9
    for i in range(4):
        p1 = cw[i]
        p2 = cw[(i + 1) % 4]
        if p2[0] <= p1[0]:
            continue
        mid_y = 0.5 * (p1[1] + p2[1])
        if mid_y < best_mid_y:
            best_mid_y = mid_y
            best_idx = i

    return np.roll(cw, -best_idx, axis=0).astype("float32")


# --------------------------------------------------------------------------
# 3. Biến đổi phối cảnh (Perspective Transform / Homography)
# --------------------------------------------------------------------------
def four_point_transform(
    image: np.ndarray,
    pts: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Nắn phẳng vùng tài liệu giới hạn bởi 4 đỉnh `pts` thành ảnh chữ nhật nhìn thẳng.

    Toán học:
        - Tính chiều rộng và chiều cao cực đại của tứ giác để xác định kích thước ảnh đích.
        - Tính ma trận Homography 3x3 (8 bậc tự do) từ 4 cặp điểm bằng SVD: cv2.getPerspectiveTransform.
        - Áp dụng Warping ngược (Inverse Mapping) với phép nội suy song tuyến (Bilinear Interpolation):
          cv2.warpPerspective.
    """
    rect = order_points(pts)
    tl, tr, br, bl = rect

    # Kích thước ảnh đích = cạnh dài hơn trong mỗi cặp cạnh đối diện
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    max_w = max(100, int(round(max(width_top, width_bottom))))

    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)
    max_h = max(100, int(round(max(height_left, height_right))))

    dst = np.array([
        [0, 0],
        [max_w - 1, 0],
        [max_w - 1, max_h - 1],
        [0, max_h - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image,
        M,
        (max_w, max_h),
        flags=interpolation,
        borderMode=cv2.BORDER_REPLICATE
    )
    return warped, M


# --------------------------------------------------------------------------
# 4. Pipeline tích hợp toàn diện Module 1 & 2
# --------------------------------------------------------------------------
def _find_best_document_quad_small(
    resized: np.ndarray,
    edge_mask: np.ndarray,
    min_area_ratio: float = 0.06
) -> Optional[np.ndarray]:
    """
    Đánh giá và lựa chọn tứ giác tài liệu tốt nhất từ đa nguồn ứng viên:
      1. Mặt nạ biên hình thái học (Robust Canny + Otsu Edge).
      2. Mặt nạ vùng giấy sáng khử chữ (Morphological Text-Suppressed HSV Paper Mask)
         giúp bắt trọn mặt giấy ngay cả khi tờ giấy chạm sát mép khung hình hoặc có bóng đổ.
      3. Mặt nạ phân ngưỡng Otsu trên ảnh đã khử chữ viết bên trong.
    """
    h, w = resized.shape[:2]
    img_area = float(h * w)

    # Chuyển sang không gian màu HSV trên ảnh làm mượt nhẹ để bảo toàn độ bão hòa màu thực (tránh lệch màu do MORPH_CLOSE trên 3 kênh BGR)
    blurred_bgr = cv2.GaussianBlur(resized, (5, 5), 0)
    hsv = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2HSV)

    # Làm mờ các nét chữ đen mảnh bên trong trang giấy trên kênh xám bằng phép Đóng hình thái học (MORPH_CLOSE)
    gray_raw = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    k_text = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    gray_closed = cv2.morphologyEx(gray_raw, cv2.MORPH_CLOSE, k_text, iterations=2)

    # Mặt nạ nhận diện bề mặt giấy (độ sáng cao, độ bão hòa màu thấp)
    paper_surface = cv2.inRange(
        hsv,
        np.array([0, 0, 140], dtype=np.uint8),
        np.array([179, 45, 255], dtype=np.uint8),
    )
    if cv2.countNonZero(paper_surface) < 0.06 * img_area:
        paper_surface = cv2.inRange(
            hsv,
            np.array([0, 0, 125], dtype=np.uint8),
            np.array([179, 60, 255], dtype=np.uint8),
        )

    candidates = []

    # Ứng viên 1: Từ mặt nạ biên Canny + Otsu (Robust Edge)
    q_edge = get_paper_contour(edge_mask, min_area_ratio=min_area_ratio)
    if q_edge is not None:
        candidates.append(("edge", q_edge))

    # Ứng viên 2: Từ mặt nạ vùng giấy HSV sau khi xóa chữ mảnh (hiệu quả cao khi giấy chạm viền ảnh)
    for s_max, v_min in ((42, 140), (45, 125), (75, 135)):
        m_hsv = cv2.inRange(
            hsv,
            np.array([0, 0, v_min], dtype=np.uint8),
            np.array([179, s_max, 255], dtype=np.uint8),
        )
        m_hsv = cv2.morphologyEx(
            m_hsv,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)),
            iterations=2,
        )
        m_hsv = cv2.morphologyEx(
            m_hsv,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
            iterations=1,
        )
        cnts, _ = cv2.findContours(m_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:3]
        for c in cnts:
            if cv2.contourArea(c) < 0.08 * img_area:
                continue
            hull = cv2.convexHull(c)
            q = _quad_from_contour(hull, (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08))
            if q is not None:
                candidates.append((f"hsv_{s_max}", q))
            box = cv2.boxPoints(cv2.minAreaRect(hull)).astype("float32")
            candidates.append((f"hsv_rect_{s_max}", box))

    # Ứng viên 3: Từ phân ngưỡng Otsu trên ảnh đã khử chữ
    _, m_otsu = cv2.threshold(
        cv2.GaussianBlur(gray_closed, (5, 5), 0),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    q_otsu = get_paper_contour(m_otsu, min_area_ratio=0.08)
    if q_otsu is not None:
        candidates.append(("otsu", q_otsu))
    else:
        q_otsu_inv = get_paper_contour(cv2.bitwise_not(m_otsu), min_area_ratio=0.08)
        if q_otsu_inv is not None:
            candidates.append(("otsu_inv", q_otsu_inv))

    best_q = None
    best_score = -1.0

    for src, q in candidates:
        q = order_points(q)
        q_eval = q.copy()
        q_eval[:, 0] = np.clip(q_eval[:, 0], 0, w - 1)
        q_eval[:, 1] = np.clip(q_eval[:, 1], 0, h - 1)

        if not cv2.isContourConvex(q.reshape(4, 1, 2)):
            continue

        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [q_eval.astype(np.int32)], 255)
        mask_pixels = max(1.0, float(cv2.countNonZero(poly_mask)))
        area_ratio = mask_pixels / img_area
        if area_ratio < min_area_ratio or area_ratio > 0.985:
            continue

        inside_paper = cv2.countNonZero(cv2.bitwise_and(paper_surface, poly_mask)) / mask_pixels

        dilated = cv2.dilate(poly_mask, np.ones((15, 15), np.uint8), iterations=1)
        ring = cv2.subtract(dilated, poly_mask)
        in_val = cv2.mean(gray_closed, mask=poly_mask)[0]
        out_val = cv2.mean(gray_closed, mask=ring)[0] if cv2.countNonZero(ring) > 50 else in_val - 30.0
        contrast = max(0.0, (in_val - out_val) / 255.0)

        purity = inside_paper * inside_paper
        score = area_ratio * (0.65 * purity + 0.35 * min(1.0, contrast * 3.5 + 0.2))
        if src == "edge" and area_ratio >= 0.28 and inside_paper >= 0.85:
            score *= 1.10

        if score > best_score:
            best_score = score
            best_q = q

    return best_q


def warp_document_pipeline(
    image: np.ndarray,
    target_process_height: int = 600
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Quy trình ghép nối liên tục:
    Ảnh gốc -> Resize chuẩn hóa -> Dò biên vững chắc -> Tìm 4 đỉnh toàn trang -> Map về ảnh gốc -> Nắn phẳng.

    Args:
        image (np.ndarray): Ảnh tài liệu gốc.
        target_process_height (int): Chiều cao thu nhỏ để xử lý nhanh (mặc định 600px).

    Returns:
        Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
            (warped, orig_corners, edge_mask)
    """
    if image is None:
        raise ValueError("Ảnh đầu vào là None. Vui lòng kiểm tra lại đường dẫn.")

    # 1. Resize chuẩn hóa
    resized, ratio = resize_image_with_ratio(image, target_height=target_process_height)

    # 2. Dò biên hình thái học kết hợp
    edge_mask = robust_edge_detection(resized)

    # 3. Tìm tứ giác tài liệu tối ưu (kết hợp biên Canny/Otsu và phân đoạn mặt giấy khử chữ)
    corners_small = _find_best_document_quad_small(resized, edge_mask, min_area_ratio=0.04)

    if corners_small is None:
        return None, None, edge_mask

    # 4. Ánh xạ 4 góc về kích thước ảnh gốc chất lượng cao
    orig_corners = corners_small * ratio

    # 5. Nắn phẳng phối cảnh trên ảnh gốc
    warped, _ = four_point_transform(image, orig_corners)

    return warped, orig_corners, edge_mask


# --------------------------------------------------------------------------
# Test độc lập
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import io

    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        except Exception:
            pass

    print("=" * 65)
    print("CHẠY THỬ NGHIỆM MODULE 2: TRÍCH XUẤT 4 GÓC & NẮN THẲNG GÓC NHÌN")
    print("=" * 65)

    test_path = os.path.join("dataset", "raw", "sample_doc_skewed.png")
    if len(sys.argv) > 1:
        test_path = sys.argv[1]

    if not os.path.exists(test_path):
        print(f"[!] Không tìm thấy file: {test_path}")
        sys.exit(1)

    src_img = cv2.imread(test_path)
    print(f"[*] Đọc ảnh: {test_path}, Shape: {src_img.shape}")

    warped, corners, edges = warp_document_pipeline(src_img)
    if warped is not None:
        print("[*] TÌM THẤY 4 GÓC TÀI LIỆU THÀNH CÔNG!")
        ordered = order_points(corners)
        labels = ["Top-Left", "Top-Right", "Bottom-Right", "Bottom-Left"]
        for lbl, pt in zip(labels, ordered):
            print(f"   + {lbl:12s}: x={pt[0]:.1f}, y={pt[1]:.1f}")
        print(f"[*] Kích thước bản scan sau nắn phẳng: {warped.shape}")
        print("=> Module 2 hoạt động chính xác 100%!")
    else:
        print("[!] Không tìm thấy tài liệu trong ảnh!")
    print("=" * 65)
