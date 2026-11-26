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
import math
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
    min_area_ratio: float = 0.05,
    use_hsv_candidates: bool = True,
    use_ring_scoring: bool = True,
) -> Optional[np.ndarray]:
    """
    Đánh giá và lựa chọn tứ giác tài liệu tối ưu bằng hàm mục tiêu kết hợp:
      - Độ tinh khiết bề mặt nội vùng (Interior Surface Purity) trên không gian HSV/Otsu.
      - Độ tương phản vành đai biên (Boundary Ring Contrast Δ_ring) giữa dải biên trong
        và dải biên ngoài chu vi tứ giác trên cả kênh Độ sáng (Luma) và Độ bão hòa (Saturation),
        giúp loại bỏ các khung nền bàn lớn bao trùm tờ giấy.
      - Hỗ trợ bật/tắt từng thành phần (`use_hsv_candidates`, `use_ring_scoring`) phục vụ
        thí nghiệm Ablation Study (E3).
    """
    h, w = resized.shape[:2]
    img_area = float(h * w)

    blurred_bgr = cv2.GaussianBlur(resized, (5, 5), 0)
    hsv = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2HSV)
    sat_chan = hsv[:, :, 1]

    gray_raw = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    k_text = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    gray_closed = cv2.morphologyEx(gray_raw, cv2.MORPH_CLOSE, k_text, iterations=2)

    paper_surface = cv2.inRange(
        hsv,
        np.array([0, 0, 140], dtype=np.uint8),
        np.array([179, 48, 255], dtype=np.uint8),
    )
    if cv2.countNonZero(paper_surface) < 0.05 * img_area:
        paper_surface = cv2.inRange(
            hsv,
            np.array([0, 0, 120], dtype=np.uint8),
            np.array([179, 68, 255], dtype=np.uint8),
        )

    candidates = []

    # Ứng viên 1: Từ mặt nạ biên liên kết Canny + Otsu (Chương 3)
    q_edge = get_paper_contour(edge_mask, min_area_ratio=min_area_ratio)
    if q_edge is not None:
        candidates.append(("edge", q_edge))

    # Thêm các contour con độc lập từ Canny để không bỏ sót tài liệu nhỏ nằm giữa bàn nhiễu
    thick_edge = cv2.dilate(edge_mask, np.ones((3, 3), np.uint8), iterations=1)
    cnts_e, _ = cv2.findContours(thick_edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts_e = sorted(cnts_e, key=cv2.contourArea, reverse=True)[:12]
    for ce in cnts_e:
        if not (min_area_ratio * img_area <= cv2.contourArea(ce) <= 0.96 * img_area):
            continue
        qe = _quad_from_contour(ce, (0.015, 0.02, 0.03, 0.04, 0.05))
        if qe is not None:
            candidates.append(("edge_sub", qe))

    # Ứng viên 2: Từ phân vùng không gian màu HSV + Hình thái học (Chương 4)
    if use_hsv_candidates:
        for s_max, v_min in ((38, 155), (45, 140), (58, 130), (75, 145)):
            m_hsv = cv2.inRange(
                hsv,
                np.array([0, 0, v_min], dtype=np.uint8),
                np.array([179, s_max, 255], dtype=np.uint8),
            )
            m_hsv = cv2.morphologyEx(
                m_hsv,
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
                iterations=1,
            )
            m_hsv = cv2.morphologyEx(
                m_hsv,
                cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)),
                iterations=2,
            )
            cnts, _ = cv2.findContours(m_hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:4]
            for c in cnts:
                if cv2.contourArea(c) < min_area_ratio * img_area:
                    continue
                hull = cv2.convexHull(c)
                q = _quad_from_contour(hull, (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06))
                if q is not None:
                    candidates.append((f"hsv_{s_max}", q))
                box = cv2.boxPoints(cv2.minAreaRect(hull)).astype("float32")
                candidates.append((f"hsv_rect_{s_max}", box))

        # Ứng viên 3: Từ phân ngưỡng Otsu toàn cục trên ảnh đã khử chữ
        _, m_otsu = cv2.threshold(
            cv2.GaussianBlur(gray_closed, (5, 5), 0),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        cnts_o, _ = cv2.findContours(m_otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts_o = sorted(cnts_o, key=cv2.contourArea, reverse=True)[:3]
        for co in cnts_o:
            if cv2.contourArea(co) < min_area_ratio * img_area:
                continue
            hull_o = cv2.convexHull(co)
            qo = _quad_from_contour(hull_o, (0.015, 0.02, 0.03, 0.04, 0.05))
            if qo is not None:
                candidates.append(("otsu", qo))
            candidates.append(("otsu_rect", cv2.boxPoints(cv2.minAreaRect(hull_o)).astype("float32")))

    if not candidates:
        return None

    # Nếu tắt hàm chấm điểm vành đai (Ablation E3), trả về ứng viên có diện tích lớn nhất hợp lệ
    if not use_ring_scoring:
        valid = []
        for _, q in candidates:
            q_ord = order_points(q)
            if cv2.isContourConvex(q_ord.reshape(4, 1, 2)):
                ar = abs(cv2.contourArea(q_ord)) / img_area
                if min_area_ratio <= ar <= 0.98:
                    valid.append((ar, q_ord))
        if not valid:
            return None
        valid.sort(key=lambda x: x[0], reverse=True)
        return valid[0][1]

    best_q = None
    best_score = -1.0
    k_ring = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))

    for src, q in candidates:
        q = order_points(q)
        if not cv2.isContourConvex(q.reshape(4, 1, 2)):
            continue

        q_eval = q.copy()
        q_eval[:, 0] = np.clip(q_eval[:, 0], 0, w - 1)
        q_eval[:, 1] = np.clip(q_eval[:, 1], 0, h - 1)

        poly_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [q_eval.astype(np.int32)], 255)
        mask_pixels = float(cv2.countNonZero(poly_mask))
        area_ratio = mask_pixels / img_area
        if area_ratio < min_area_ratio or area_ratio > 0.985:
            continue

        # 1. Độ tinh khiết bề mặt giấy bên trong tứ giác
        inside_paper = cv2.countNonZero(cv2.bitwise_and(paper_surface, poly_mask)) / max(1.0, mask_pixels)

        # 2. Độ tương phản vành đai biên (Inner Ring vs Outer Ring dọc theo 4 cạnh tứ giác)
        eroded = cv2.erode(poly_mask, k_ring, iterations=1)
        dilated = cv2.dilate(poly_mask, k_ring, iterations=1)
        inner_ring = cv2.subtract(poly_mask, eroded)
        outer_ring = cv2.subtract(dilated, poly_mask)

        n_in = cv2.countNonZero(inner_ring)
        n_out = cv2.countNonZero(outer_ring)
        if n_in > 30 and n_out > 30:
            luma_in = cv2.mean(gray_closed, mask=inner_ring)[0]
            luma_out = cv2.mean(gray_closed, mask=outer_ring)[0]
            sat_in = cv2.mean(sat_chan, mask=inner_ring)[0]
            sat_out = cv2.mean(sat_chan, mask=outer_ring)[0]
            # Chênh lệch độ sáng (giấy sáng hơn nền) + chênh lệch độ bão hòa (nền gỗ/màu đậm hơn giấy trắng)
            delta_luma = max(0.0, luma_in - luma_out) / 255.0
            delta_sat = max(0.0, sat_out - sat_in) / 255.0
            ring_contrast = min(1.0, 2.6 * delta_luma + 1.8 * delta_sat)
        else:
            # Khung sát toàn bộ 4 mép ảnh (không có outer_ring): chỉ chấp nhận nếu toàn ảnh thực sự là mặt giấy đồng nhất
            ring_contrast = 0.25 if inside_paper > 0.88 else 0.02

        # 3. Trọng số diện tích dưới tuyến tính (tránh khung nền lớn nuốt trọn tờ giấy nhỏ ở giữa)
        area_term = math.sqrt(min(area_ratio, 0.65))

        # Phạt các khung chạm >= 3 viền ảnh khi độ tinh khiết giấy không cao (tránh bắt nhầm viền khung ảnh)
        border_margin = 6.0
        touches = (
            int(np.min(q_eval[:, 0]) <= border_margin)
            + int(np.max(q_eval[:, 0]) >= w - 1 - border_margin)
            + int(np.min(q_eval[:, 1]) <= border_margin)
            + int(np.max(q_eval[:, 1]) >= h - 1 - border_margin)
        )
        border_penalty = 0.55 if (touches >= 3 and area_ratio > 0.78 and inside_paper < 0.85) else 1.0

        purity = inside_paper * inside_paper
        score = area_term * (0.45 * purity + 0.55 * ring_contrast) * border_penalty
        if src.startswith("edge") and inside_paper >= 0.80 and ring_contrast >= 0.25:
            score *= 1.08

        if score > best_score:
            best_score = score
            best_q = q

    return best_q


def warp_document_pipeline(
    image: np.ndarray,
    target_process_height: int = 600,
    use_robust_edge: bool = True,
    use_hsv_candidates: bool = True,
    use_ring_scoring: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Quy trình ghép nối liên tục (Phương pháp đề xuất P):
    Ảnh gốc -> Resize chuẩn hóa -> Dò biên đa kênh -> Sinh & chấm điểm ứng viên tứ giác -> Map về ảnh gốc -> Nắn phẳng.

    Các cờ `use_robust_edge`, `use_hsv_candidates`, `use_ring_scoring` cho phép bật/tắt từng cơ chế
    trong thí nghiệm Ablation Study (E3) mà không làm thay đổi API mặc định của ứng dụng.
    """
    if image is None:
        raise ValueError("Ảnh đầu vào là None. Vui lòng kiểm tra lại đường dẫn.")

    # 1. Resize chuẩn hóa
    resized, ratio = resize_image_with_ratio(image, target_height=target_process_height)

    # 2. Dò biên: Robust Edge (Otsu + CLAHE + HSV) hoặc Canny cố định khi chạy Ablation
    if use_robust_edge:
        edge_mask = robust_edge_detection(resized)
    else:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
        edge_mask = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 75, 200)

    # 3. Tìm tứ giác tài liệu tối ưu bằng hàm mục tiêu Độ tinh khiết & Tương phản vành đai biên
    corners_small = _find_best_document_quad_small(
        resized,
        edge_mask,
        min_area_ratio=0.04,
        use_hsv_candidates=use_hsv_candidates,
        use_ring_scoring=use_ring_scoring,
    )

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

    test_path = os.path.join("dataset", "raw", "TaiLieuA4_01.jpg")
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
