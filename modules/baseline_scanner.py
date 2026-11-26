"""
Baseline tham chiếu cho Bài toán Định vị & Quét Tài liệu (`modules/baseline_scanner.py`)
=======================================================================================
Cài đặt quy trình chuẩn (Classical Document Scanner Baseline) theo tài liệu hướng dẫn phổ biến:
    1. Chuẩn hóa kích thước ảnh (`target_height = 600`).
    2. Chuyển sang mức xám (`Grayscale`) & làm mượt `GaussianBlur(5x5)`.
    3. Dò biên `Canny` với ngưỡng cố định `(75, 200)` kèm giãn nhẹ `dilate(3x3)` nối điểm hở 1px.
    4. Trích xuất danh sách `findContours`, sắp xếp giảm dần theo diện tích (xét top-5 contour >= 4% diện tích).
    5. Xấp xỉ đa giác bằng thuật toán Ramer-Douglas-Peucker (`approxPolyDP` với `eps = 0.02 * peri`),
       chọn contour lớn nhất đầu tiên có đúng 4 đỉnh lồi.
    6. Nắn phẳng phối cảnh bằng `four_point_transform` và nhị phân hóa toàn cục `Otsu` (cho baseline tăng cường ảnh).

Vai trò kép của Baseline (theo Mục 6 tài liệu hướng dẫn học phần 121036):
    - Công cụ chẩn đoán (Thí nghiệm E1): Chỉ ra cách làm thông thường gãy ở đâu và vì sao dưới tác động của thách thức C.
    - Mốc so sánh định lượng: So sánh trực tiếp IoU, sai số định vị góc (NCE) và tốc độ xử lý trên cùng tập đánh giá phân tầng.
"""

from typing import Optional, Tuple
import cv2
import numpy as np

from .edge_detector import resize_image_with_ratio, to_grayscale, apply_gaussian_blur, detect_canny_edges
from .perspective_warp import order_points, four_point_transform


def baseline_detect_quad(
    image: np.ndarray,
    target_process_height: int = 600,
    blur_kernel: Tuple[int, int] = (5, 5),
    canny_low: int = 75,
    canny_high: int = 200,
    approx_eps: float = 0.02,
    min_area_ratio: float = 0.04,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    Pipeline Baseline chuẩn dựa thuần trên Canny ngưỡng cố định + Contour diện tích lớn nhất + RDP 4 đỉnh.

    Args:
        image (np.ndarray): Ảnh BGR đầu vào.
        target_process_height (int): Chiều cao thu nhỏ chuẩn hóa.
        blur_kernel (Tuple[int, int]): Kích thước nhân làm mượt Gaussian.
        canny_low (int): Ngưỡng dưới Canny cố định.
        canny_high (int): Ngưỡng trên Canny cố định.
        approx_eps (float): Hệ số xấp xỉ chu vi Ramer-Douglas-Peucker.
        min_area_ratio (float): Tỷ lệ diện tích tối thiểu của tài liệu.

    Returns:
        Tuple[Optional[np.ndarray], np.ndarray]:
            - `orig_corners`: Tọa độ 4 góc `(4, 2)` trên ảnh gốc (hoặc `None` nếu thất bại).
            - `edges`: Bản đồ cạnh Canny ở kích thước xử lý.
    """
    if image is None or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    resized, ratio = resize_image_with_ratio(image, target_height=target_process_height)
    gray = to_grayscale(resized)
    blurred = apply_gaussian_blur(gray, kernel_size=blur_kernel)
    edges = detect_canny_edges(blurred, low_threshold=canny_low, high_threshold=canny_high)

    # Giãn nhẹ 3x3 (chuẩn phổ biến trong các cài đặt mẫu để nối khe hở 1 pixel)
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    h, w = resized.shape[:2]
    min_area = min_area_ratio * float(h * w)
    max_area = 0.98 * float(h * w)

    contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, approx_eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad_small = order_points(approx.reshape(4, 2).astype("float32"))
            return quad_small * ratio, edges

    return None, edges


def baseline_warp_pipeline(
    image: np.ndarray,
    target_process_height: int = 600,
    canny_low: int = 75,
    canny_high: int = 200,
    approx_eps: float = 0.02,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """
    Thực thi trọn vẹn Baseline định vị & nắn phẳng tài liệu.
    Trả về `(warped, orig_corners, edge_mask)` đồng nhất giao diện với `warp_document_pipeline`.
    """
    orig_corners, edge_mask = baseline_detect_quad(
        image,
        target_process_height=target_process_height,
        canny_low=canny_low,
        canny_high=canny_high,
        approx_eps=approx_eps,
    )
    if orig_corners is None:
        return None, None, edge_mask

    warped, _ = four_point_transform(image, orig_corners)
    return warped, orig_corners, edge_mask


def baseline_otsu_binarize(image: np.ndarray) -> np.ndarray:
    """
    Baseline nhị phân hóa toàn cục bằng Otsu (không khử bóng đổ nền trước).
    """
    gray = to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary
