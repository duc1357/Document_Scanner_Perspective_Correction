"""
DOCUSCAN - QUÉT & LÀM PHẲNG TÀI LIỆU
========================================
Giao diện Desktop hiện đại (Light Mode SaaS UI) với CustomTkinter
Tích hợp toàn diện 4 Module thuật toán lõi & Xuất Searchable PDF chuẩn A4 (OCR):
- Module 1 (`modules.edge_detector`): Tiền xử lý Grayscale, Gaussian Blur, Canny / Auto-Canny, Morphology & Robust Edge.
- Module 2 (`modules.perspective_warp`): Trích xuất 4 góc tài liệu (`get_paper_contour`), sắp xếp đỉnh (`order_points`) & biến đổi phối cảnh Homography (`four_point_transform`, `warp_document_pipeline`).
- Module 3 (`modules.orientation_corrector`): Tự động xoay hướng văn bản bằng ORB + Hamming KNN + RANSAC (`OrientationCorrector`) kết hợp Deskew & Rotate Fallback.
- Module 4 (`modules.image_enhancer`): Khử bóng đổ (`correct_illumination`), làm nét chữ (`sharpen_text`) & nhị phân hóa thích nghi (`adaptive_threshold`, `enhance_document`).
- Xuất Searchable PDF chuẩn A4 (300 DPI + Lớp văn bản OCR Tiếng Việt/Tiếng Anh ẩn hỗ trợ bôi đen, Copy Ctrl+C & Tìm kiếm Ctrl+F).

Chạy chương trình:
python desktop_app.py
"""

import io
import math
import os
import tkinter as tk
import traceback
from tkinter import filedialog, messagebox

import cv2
import numpy as np
import pymupdf
import customtkinter as ctk
from PIL import Image, ImageTk, ImageOps, ImageDraw

# ============================================================
# NHÚNG 4 MODULE THUẬT TOÁN LÕI CỦA NHÓM
# ============================================================
from modules.edge_detector import (
    preprocess_and_detect_edges,
    resize_image_with_ratio,
)
from modules.perspective_warp import (
    order_points as module2_order_points,
    get_paper_contour,
    four_point_transform,
    warp_document_pipeline,
)
from modules.orientation_corrector import OrientationCorrector
from modules.image_enhancer import (
    correct_illumination,
    sharpen_text,
    enhance_document,
)


# ============================================================
# 1. CẤU HÌNH GIAO DIỆN DOCUSCAN (LIGHT THEME) & HẰNG SỐ A4
# ============================================================

ctk.set_appearance_mode("light")
ctk.set_default_color_theme("blue")

APP_TITLE = "DocuScan — Quét & làm phẳng tài liệu"
FONT_FAMILY = "Segoe UI"

# Bảng màu chuẩn theo thiết kế DocuScan
BG_MAIN = "#F8FAFC"          # Nền tổng thể
CARD_BG = "#FFFFFF"          # Nền thẻ trắng
CARD_SUB = "#F8FAFC"         # Nền vùng phụ trong thẻ
DROPZONE_BG = "#F8FAFF"      # Nền vùng kéo thả ảnh gốc hơi ánh xanh rất nhẹ
SURFACE_MUTED = "#F1F5F9"    # Nền nút phụ / tab chưa chọn
BORDER_COLOR = "#E2E8F0"     # Viền mảnh chuẩn
BORDER_STRONG = "#CBD5E1"    # Viền nút trắng có khung
DASH_COLOR = "#CBD5E1"       # Viền nét đứt vùng tải ảnh

TEXT_PRIMARY = "#0F172A"     # Chữ tiêu đề đậm
TEXT_SECONDARY = "#334155"   # Chữ nút / nhãn vừa
TEXT_MUTED = "#64748B"       # Chữ mô tả phụ
TEXT_DISABLED = "#94A3B8"    # Chữ trạng thái vô hiệu

PRIMARY = "#2563EB"          # Xanh dương chủ đạo
PRIMARY_HOVER = "#1D4ED8"    # Xanh dương khi di chuột
PRIMARY_LIGHT = "#EFF6FF"    # Nền xanh rất nhạt (thẻ đang chọn)
PRIMARY_BORDER = "#3B82F6"   # Viền xanh thẻ đang chọn
UPLOAD_ICON_BG = "#E8F0FE"   # Nền ô vuông icon tải ảnh

SUCCESS_GREEN = "#10B981"    # Chấm trạng thái sẵn sàng
SUCCESS_BG = "#ECFDF5"       # Nền badge đã xử lý
SUCCESS_TEXT = "#047857"     # Chữ badge đã xử lý
DANGER_RED = "#EF4444"       # Màu báo lỗi

MAX_PREVIEW = (1800, 1800)

# Kích thước trang A4 chuẩn in ấn ở 300 DPI (210mm x 297mm)
A4_DPI = 300.0
A4_WIDTH_PX = 2480
A4_HEIGHT_PX = 3508
A4_MARGIN_PX = 80


# ============================================================
# 1B. BỘ VẼ ICON VECTOR SẮC NÉT (SUPERSAMPLED 4X PIL -> CTkImage)
# ============================================================

def _hex_to_rgba(hex_color: str, alpha: int = 255):
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def make_vector_icon(name: str, size: int = 16, color: str = "#475569") -> ctk.CTkImage:
    """
    Vẽ icon vector chống răng cưa ở độ phân giải 4x bằng PIL ImageDraw
    và thu nhỏ bằng bộ lọc Lanczos để hiển thị sắc nét như SVG trên mọi màn hình.
    """
    scale = 4
    S = size * scale
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = _hex_to_rgba(color)
    lw = max(scale, int(round(S * 0.095)))

    if name == "logo_scan":
        # 4 góc khung ngắm + 2 vạch tài liệu ở giữa
        pad = int(S * 0.16)
        arm = int(S * 0.22)
        w_line = max(scale, int(round(S * 0.10)))
        # Top-left
        d.line([(pad, pad + arm), (pad, pad), (pad + arm, pad)], fill=c, width=w_line)
        # Top-right
        d.line([(S - pad - arm, pad), (S - pad, pad), (S - pad, pad + arm)], fill=c, width=w_line)
        # Bottom-left
        d.line([(pad, S - pad - arm), (pad, S - pad), (pad + arm, S - pad)], fill=c, width=w_line)
        # Bottom-right
        d.line([(S - pad - arm, S - pad), (S - pad, S - pad), (S - pad, S - pad - arm)], fill=c, width=w_line)
        # 2 dòng ngang ở giữa
        d.line([(int(S * 0.34), int(S * 0.43)), (int(S * 0.66), int(S * 0.43))], fill=c, width=w_line)
        d.line([(int(S * 0.34), int(S * 0.57)), (int(S * 0.60), int(S * 0.57))], fill=c, width=w_line)

    elif name == "save":
        pad = int(S * 0.16)
        d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=int(S * 0.12), outline=c, width=lw)
        d.rectangle([int(S * 0.32), pad, int(S * 0.68), int(S * 0.42)], outline=c, width=lw)
        d.rectangle([int(S * 0.28), int(S * 0.56), int(S * 0.72), S - pad], outline=c, width=lw)

    elif name == "download":
        cx = S // 2
        d.line([(cx, int(S * 0.16)), (cx, int(S * 0.64))], fill=c, width=lw)
        d.line([(int(S * 0.30), int(S * 0.46)), (cx, int(S * 0.66)), (int(S * 0.70), int(S * 0.46))], fill=c, width=lw)
        d.line([(int(S * 0.20), int(S * 0.70)), (int(S * 0.20), int(S * 0.82)), (int(S * 0.80), int(S * 0.82)), (int(S * 0.80), int(S * 0.70))], fill=c, width=lw)

    elif name == "upload":
        cx = S // 2
        d.line([(cx, int(S * 0.64)), (cx, int(S * 0.18))], fill=c, width=lw)
        d.line([(int(S * 0.30), int(S * 0.38)), (cx, int(S * 0.18)), (int(S * 0.70), int(S * 0.38))], fill=c, width=lw)
        d.line([(int(S * 0.20), int(S * 0.68)), (int(S * 0.20), int(S * 0.82)), (int(S * 0.80), int(S * 0.82)), (int(S * 0.80), int(S * 0.68))], fill=c, width=lw)

    elif name == "shield":
        pts = [
            (S * 0.50, S * 0.12),
            (S * 0.82, S * 0.24),
            (S * 0.82, S * 0.52),
            (S * 0.50, S * 0.88),
            (S * 0.18, S * 0.52),
            (S * 0.18, S * 0.24),
        ]
        d.polygon(pts, outline=c, width=lw)
        d.line([(S * 0.36, S * 0.50), (S * 0.46, S * 0.60), (S * 0.66, S * 0.40)], fill=c, width=lw)

    elif name == "sparkle":
        cx, cy = S * 0.5, S * 0.5
        r_out = S * 0.38
        r_in = S * 0.13
        pts = []
        for i in range(8):
            ang = i * math.pi / 4.0 - math.pi / 2.0
            r = r_out if i % 2 == 0 else r_in
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
        d.polygon(pts, outline=c, width=lw)

    elif name == "corners":
        pad = int(S * 0.16)
        arm = int(S * 0.22)
        d.line([(pad, pad + arm), (pad, pad), (pad + arm, pad)], fill=c, width=lw)
        d.line([(S - pad - arm, pad), (S - pad, pad), (S - pad, pad + arm)], fill=c, width=lw)
        d.line([(pad, S - pad - arm), (pad, S - pad), (pad + arm, S - pad)], fill=c, width=lw)
        d.line([(S - pad - arm, S - pad), (S - pad, S - pad), (S - pad, S - pad - arm)], fill=c, width=lw)
        r = int(S * 0.06)
        for px, py in [(pad, pad), (S - pad, pad), (pad, S - pad), (S - pad, S - pad)]:
            d.ellipse([px - r, py - r, px + r, py + r], fill=c)

    elif name == "rotate_left":
        bbox = [int(S * 0.18), int(S * 0.18), int(S * 0.82), int(S * 0.82)]
        d.arc(bbox, start=200, end=110, fill=c, width=lw)
        ax, ay = int(S * 0.22), int(S * 0.36)
        d.line([(ax, ay - int(S * 0.16)), (ax, ay), (ax + int(S * 0.16), ay)], fill=c, width=lw)

    elif name == "rotate_right":
        bbox = [int(S * 0.18), int(S * 0.18), int(S * 0.82), int(S * 0.82)]
        d.arc(bbox, start=70, end=340, fill=c, width=lw)
        ax, ay = int(S * 0.78), int(S * 0.36)
        d.line([(ax, ay - int(S * 0.16)), (ax, ay), (ax - int(S * 0.16), ay)], fill=c, width=lw)

    elif name == "image":
        pad = int(S * 0.15)
        d.rounded_rectangle([pad, pad, S - pad, S - pad], radius=int(S * 0.12), outline=c, width=lw)
        r = int(S * 0.08)
        cx, cy = int(S * 0.36), int(S * 0.36)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=c)
        d.line([(pad, int(S * 0.75)), (int(S * 0.45), int(S * 0.50)), (int(S * 0.65), int(S * 0.68)), (int(S * 0.75), int(S * 0.58)), (S - pad, int(S * 0.75))], fill=c, width=lw)

    elif name == "refresh":
        bbox = [int(S * 0.18), int(S * 0.18), int(S * 0.82), int(S * 0.82)]
        d.arc(bbox, start=35, end=315, fill=c, width=lw)
        ax, ay = int(S * 0.76), int(S * 0.28)
        d.line([(ax - int(S * 0.16), ay), (ax, ay), (ax, ay - int(S * 0.16))], fill=c, width=lw)

    elif name == "sliders":
        for idx, (y_frac, dot_x) in enumerate([(0.28, 0.38), (0.50, 0.66), (0.72, 0.45)]):
            y = int(S * y_frac)
            cx = int(S * dot_x)
            r = int(S * 0.09)
            d.line([(int(S * 0.16), y), (cx - r, y)], fill=c, width=lw)
            d.line([(cx + r, y), (int(S * 0.84), y)], fill=c, width=lw)
            d.ellipse([cx - r, y - r, cx + r, y + r], outline=c, width=lw)

    elif name == "doc":
        x0, y0, x1, y1 = int(S * 0.22), int(S * 0.12), int(S * 0.78), int(S * 0.88)
        fold = int(S * 0.20)
        pts = [(x0, y0), (x1 - fold, y0), (x1, y0 + fold), (x1, y1), (x0, y1)]
        d.polygon(pts, outline=c, width=lw)
        d.line([(x1 - fold, y0), (x1 - fold, y0 + fold), (x1, y0 + fold)], fill=c, width=lw)
        d.line([(int(S * 0.34), int(S * 0.48)), (int(S * 0.66), int(S * 0.48))], fill=c, width=lw)
        d.line([(int(S * 0.34), int(S * 0.62)), (int(S * 0.66), int(S * 0.62))], fill=c, width=lw)
        d.line([(int(S * 0.34), int(S * 0.74)), (int(S * 0.54), int(S * 0.74))], fill=c, width=lw)

    elif name == "sun":
        cx, cy = S // 2, S // 2
        r = int(S * 0.18)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=c, width=lw)
        for i in range(8):
            ang = i * math.pi / 4.0
            r1, r2 = S * 0.28, S * 0.40
            d.line(
                [
                    (cx + r1 * math.cos(ang), cy + r1 * math.sin(ang)),
                    (cx + r2 * math.cos(ang), cy + r2 * math.sin(ang)),
                ],
                fill=c,
                width=lw,
            )

    elif name == "expand":
        pad = int(S * 0.18)
        arm = int(S * 0.20)
        d.line([(pad, pad + arm), (pad, pad), (pad + arm, pad)], fill=c, width=lw)
        d.line([(S - pad - arm, pad), (S - pad, pad), (S - pad, pad + arm)], fill=c, width=lw)
        d.line([(pad, S - pad - arm), (pad, S - pad), (pad + arm, S - pad)], fill=c, width=lw)
        d.line([(S - pad - arm, S - pad), (S - pad, S - pad), (S - pad, S - pad - arm)], fill=c, width=lw)

    elif name == "lock":
        d.rounded_rectangle([int(S * 0.22), int(S * 0.46), int(S * 0.78), int(S * 0.86)], radius=int(S * 0.08), outline=c, width=lw)
        d.arc([int(S * 0.32), int(S * 0.16), int(S * 0.68), int(S * 0.56)], start=180, end=0, fill=c, width=lw)
        d.line([(int(S * 0.32), int(S * 0.36)), (int(S * 0.32), int(S * 0.46))], fill=c, width=lw)
        d.line([(int(S * 0.68), int(S * 0.36)), (int(S * 0.68), int(S * 0.46))], fill=c, width=lw)

    elif name == "check":
        d.line([(int(S * 0.20), int(S * 0.52)), (int(S * 0.42), int(S * 0.74)), (int(S * 0.82), int(S * 0.28))], fill=c, width=max(lw, int(S * 0.12)))

    out = img.resize((size, size), Image.Resampling.LANCZOS)
    return ctk.CTkImage(light_image=out, dark_image=out, size=(size, size))


# ============================================================
# 1C. THANH TRƯỢT CHUẨN THIẾT KẾ WEB (WHITE THUMB + BLUE RING)
# ============================================================

class SleekSlider(tk.Canvas):
    """
    Thanh trượt tùy chỉnh vẽ bằng Canvas với nút kéo tròn trắng viền xanh dương (`#2563EB`)
    giống 100% thiết kế mẫu DocuScan.
    """

    def __init__(
        self,
        master,
        from_: float = 0.0,
        to: float = 1.0,
        value: float = 0.5,
        step: float = 0.1,
        command=None,
        bg_color: str = CARD_BG,
        height: int = 22,
    ):
        super().__init__(
            master,
            height=height,
            bg=bg_color,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.from_ = float(from_)
        self.to = float(to)
        self.step = float(step)
        self.value = float(value)
        self.command = command
        self.pad_x = 10

        self.bind("<Configure>", self._redraw)
        self.bind("<Button-1>", self._on_click_or_drag)
        self.bind("<B1-Motion>", self._on_click_or_drag)

    def set(self, val: float):
        self.value = float(np.clip(val, self.from_, self.to))
        self._redraw()

    def get(self) -> float:
        return self.value

    def _on_click_or_drag(self, event):
        w = max(1, self.winfo_width() - 2 * self.pad_x)
        ratio = float(np.clip((event.x - self.pad_x) / w, 0.0, 1.0))
        raw_val = self.from_ + ratio * (self.to - self.from_)
        if self.step > 0:
            steps = round((raw_val - self.from_) / self.step)
            raw_val = self.from_ + steps * self.step
        new_val = float(np.clip(raw_val, self.from_, self.to))
        if abs(new_val - self.value) > 1e-6:
            self.value = new_val
            self._redraw()
            if self.command is not None:
                self.command(self.value)

    def _redraw(self, _event=None):
        self.delete("all")
        cw = self.winfo_width()
        ch = self.winfo_height()
        if cw < 30:
            return
        cy = ch // 2
        x0 = self.pad_x
        x1 = cw - self.pad_x
        ratio = (self.value - self.from_) / max(1e-6, (self.to - self.from_))
        cx = int(round(x0 + ratio * (x1 - x0)))

        # Đường rãnh xám nhạt bên phải
        self.create_line(x0, cy, x1, cy, fill="#CBD5E1", width=4, capstyle="round")
        # Đường tiến trình màu xanh dương bên trái
        if cx > x0:
            self.create_line(x0, cy, cx, cy, fill=PRIMARY, width=4, capstyle="round")

        # Nút tròn trắng có viền xanh dương đậm sắc nét
        r = 7
        self.create_oval(
            cx - r,
            cy - r,
            cx + r,
            cy + r,
            fill="#FFFFFF",
            outline=PRIMARY,
            width=2,
        )


# ============================================================
# 2. CÁC HÀM KẾT NỐI PIPELINE 4 MODULE & XUẤT SEARCHABLE PDF A4
# ============================================================

def validate_and_order_points(points: np.ndarray) -> np.ndarray:
    """
    Chuẩn hóa thứ tự 4 đỉnh bằng hàm `order_points` của Module 2
    kèm kiểm tra tính hợp lệ hình học (không trùng điểm, tứ giác lồi, diện tích hợp lệ).
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)

    if len(np.unique(pts, axis=0)) != 4:
        raise ValueError("Bốn điểm không được trùng nhau.")

    rect = module2_order_points(pts)

    if not cv2.isContourConvex(rect.reshape(4, 1, 2)):
        raise ValueError("Bốn điểm không tạo thành tứ giác lồi.")

    if abs(cv2.contourArea(rect)) < 100:
        raise ValueError("Vùng chọn quá nhỏ hoặc không hợp lệ.")

    return rect.astype(np.float32)


def warp_document(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Hiệu chỉnh phối cảnh tài liệu bằng `four_point_transform` của Module 2 (`perspective_warp.py`).
    """
    rect = validate_and_order_points(points)
    warped, _ = four_point_transform(image, rect, interpolation=cv2.INTER_LINEAR)
    return warped


def compute_canny_preview(
    image: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
    use_auto_canny: bool = False,
) -> np.ndarray:
    """
    Gọi hàm `preprocess_and_detect_edges` của Module 1 (`edge_detector.py`)
    để tạo ảnh biên Canny theo tham số trên giao diện.
    """
    if image is None or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    orig_h, orig_w = image.shape[:2]
    resized, _ = resize_image_with_ratio(image, target_height=900)

    _, raw_edges, _ = preprocess_and_detect_edges(
        resized,
        blur_kernel=(5, 5),
        low_threshold=int(low_threshold),
        high_threshold=int(high_threshold),
        use_auto_canny=bool(use_auto_canny),
        apply_morphology=True,
    )

    if resized.shape[:2] != (orig_h, orig_w):
        return cv2.resize(raw_edges, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    return raw_edges


def detect_document(
    image: np.ndarray,
    low_threshold: int = 50,
    high_threshold: int = 150,
    use_auto_canny: bool = False,
):
    """
    Xử lý ảnh tự động tích hợp Module 1 (`edge_detector.py`) và Module 2 (`perspective_warp.py`).
    """
    if image is None or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ.")

    original_h, original_w = image.shape[:2]
    if min(original_h, original_w) < 40:
        raise ValueError("Ảnh quá nhỏ để xử lý.")

    canny_full = compute_canny_preview(
        image,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        use_auto_canny=use_auto_canny,
    )

    scanned, orig_points, _ = warp_document_pipeline(image, target_process_height=600)
    if scanned is not None and orig_points is not None:
        orig_points = validate_and_order_points(orig_points)
        method = "Module 1 (Robust Edge) + Module 2 (Homography)"
        return canny_full, scanned, orig_points, method

    resized, ratio = resize_image_with_ratio(image, target_height=600)
    _, _, connected_edges = preprocess_and_detect_edges(
        resized,
        blur_kernel=(5, 5),
        low_threshold=int(low_threshold),
        high_threshold=int(high_threshold),
        use_auto_canny=bool(use_auto_canny),
        apply_morphology=True,
    )
    corners_small = get_paper_contour(connected_edges, min_area_ratio=0.05)
    if corners_small is not None:
        orig_points = validate_and_order_points(corners_small * ratio)
        scanned, _ = four_point_transform(image, orig_points)
        method = "Module 1 (Custom Canny) + Module 2 (Homography)"
        return canny_full, scanned, orig_points, method

    return canny_full, None, None, None


def draw_detected_quad_overlay(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """
    Vẽ khung tứ giác 4 góc màu xanh dương và đánh số thứ tự 4 đỉnh (TL, TR, BR, BL)
    lên bản xem trước của ảnh gốc để trực quan hóa kết quả bắt góc.
    """
    vis = image.copy()
    if points is None:
        return vis

    rect = validate_and_order_points(points)
    pts_int = rect.astype(np.int32)
    h, w = vis.shape[:2]
    thickness = max(3, int(round(max(h, w) / 320)))
    radius = max(8, int(round(max(h, w) / 140)))
    font_scale = max(0.7, max(h, w) / 1400.0)

    cv2.polylines(vis, [pts_int.reshape(-1, 1, 2)], isClosed=True, color=(235, 99, 37), thickness=thickness)

    labels = ["1:TL", "2:TR", "3:BR", "4:BL"]
    for pt, label in zip(pts_int, labels):
        x, y = int(pt[0]), int(pt[1])
        cv2.circle(vis, (x, y), radius, (235, 99, 37), -1)
        cv2.circle(vis, (x, y), radius, (255, 255, 255), max(2, thickness // 2))
        tx = int(np.clip(x + radius + 6, 10, max(10, w - 120)))
        ty = int(np.clip(y - radius - 6, 30, max(30, h - 20)))
        cv2.putText(
            vis,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (235, 99, 37),
            max(2, thickness - 1),
            cv2.LINE_AA,
        )
    return vis


def _get_tessdata_dir() -> str:
    """
    Trả về đường dẫn thư mục chứa mô hình ngôn ngữ Tesseract OCR (`vie.traineddata`, `eng.traineddata`).
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    tess_dir = os.path.join(base_dir, "assets", "tessdata")
    os.makedirs(tess_dir, exist_ok=True)
    return tess_dir


def _find_unicode_font_path() -> str | None:
    """
    Tìm font chữ TrueType hỗ trợ đầy đủ bảng mã Unicode Tiếng Việt trên hệ thống.
    """
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _prepare_image_for_ocr(image: np.ndarray, ocr_source_image: np.ndarray | None = None) -> np.ndarray:
    """
    Chuẩn bị ảnh đầu vào tối ưu cho nhận dạng ký tự quang học (Tesseract LSTM OCR):
    - Kết hợp ảnh xám gốc và ảnh đã khử bóng đổ (`correct_illumination`) từ Module 4
      để nền giấy sáng đều mà không làm biến dạng dấu Tiếng Việt mảnh.
    - Làm sạch dải viền 3.5% sát mép ngoài cùng bằng đúng độ sáng nền giấy trung vị.
    """
    base = ocr_source_image if (ocr_source_image is not None and ocr_source_image.size > 0) else image

    if base.ndim == 3 and base.shape[2] == 4:
        gray_raw = cv2.cvtColor(base, cv2.COLOR_BGRA2GRAY)
    elif base.ndim == 3:
        gray_raw = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    else:
        gray_raw = base.copy()

    try:
        norm = correct_illumination(gray_raw, sigma=30.0)
        blended = cv2.addWeighted(norm, 0.65, gray_raw, 0.35, 0)
    except Exception:
        blended = gray_raw.copy()

    h, w = blended.shape[:2]
    pad_x = max(2, int(round(w * 0.035)))
    pad_y = max(2, int(round(h * 0.025)))
    bg_val = int(np.percentile(blended, 85))
    blended[:pad_y, :] = bg_val
    blended[h - pad_y :, :] = bg_val
    blended[:, :pad_x] = bg_val
    blended[:, w - pad_x :] = bg_val

    target_w = 960
    if w < 650 or w > 1250:
        scale = target_w / float(max(w, 1))
        new_w = max(100, int(round(w * scale)))
        new_h = max(100, int(round(h * scale)))
        interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        blended = cv2.resize(blended, (new_w, new_h), interpolation=interp)

    return cv2.cvtColor(blended, cv2.COLOR_GRAY2BGR)


def _append_page_to_searchable_a4_doc(
    out_doc: pymupdf.Document,
    image: np.ndarray,
    ocr_source_image: np.ndarray | None = None,
    enable_ocr: bool = True,
) -> tuple[int, int, str]:
    """
    Thêm 1 trang ảnh bản scan vào tài liệu PyMuPDF chuẩn A4 (300 DPI) kèm lớp văn bản OCR ẩn (`render_mode=3`).
    Trả về `(word_count, line_count, page_text)`.
    """
    if image is None or image.size == 0:
        raise ValueError("Chưa có ảnh bản scan để xuất PDF.")

    if image.ndim == 2:
        pil_img = Image.fromarray(image).convert("RGB")
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        pil_img = Image.fromarray(rgba).convert("RGB")
    else:
        raise ValueError("Định dạng kênh màu không hợp lệ khi xuất PDF.")

    img_w, img_h = pil_img.size

    if img_w > img_h:
        page_w_px, page_h_px = A4_HEIGHT_PX, A4_WIDTH_PX
        page_w_pt, page_h_pt = 841.89, 595.28
    else:
        page_w_px, page_h_px = A4_WIDTH_PX, A4_HEIGHT_PX
        page_w_pt, page_h_pt = 595.28, 841.89

    margin_pt = (A4_MARGIN_PX / A4_DPI) * 72.0
    avail_w_pt = page_w_pt - 2.0 * margin_pt
    avail_h_pt = page_h_pt - 2.0 * margin_pt

    scale_pt = min(avail_w_pt / float(img_w), avail_h_pt / float(img_h))
    disp_w_pt = img_w * scale_pt
    disp_h_pt = img_h * scale_pt
    ox_pt = (page_w_pt - disp_w_pt) / 2.0
    oy_pt = (page_h_pt - disp_h_pt) / 2.0
    img_rect_pt = pymupdf.Rect(ox_pt, oy_pt, ox_pt + disp_w_pt, oy_pt + disp_h_pt)

    avail_w_px = page_w_px - 2 * A4_MARGIN_PX
    avail_h_px = page_h_px - 2 * A4_MARGIN_PX
    scale_px = min(avail_w_px / float(img_w), avail_h_px / float(img_h))
    new_w_px = max(1, int(round(img_w * scale_px)))
    new_h_px = max(1, int(round(img_h * scale_px)))
    resized_pil = pil_img.resize((new_w_px, new_h_px), Image.Resampling.LANCZOS)

    img_bytes_io = io.BytesIO()
    resized_pil.save(img_bytes_io, format="JPEG", quality=95, dpi=(int(A4_DPI), int(A4_DPI)))

    page = out_doc.new_page(width=page_w_pt, height=page_h_pt)

    words = []
    tess_dir = _get_tessdata_dir()
    has_tess_models = os.path.exists(os.path.join(tess_dir, "vie.traineddata")) or os.path.exists(
        os.path.join(tess_dir, "eng.traineddata")
    )

    if enable_ocr and has_tess_models:
        try:
            ocr_bgr = _prepare_image_for_ocr(image, ocr_source_image=ocr_source_image)
            ok_png, png_buf = cv2.imencode(".png", ocr_bgr)
            if ok_png:
                pix_ocr = pymupdf.Pixmap(bytes(png_buf))
                if pix_ocr.alpha:
                    pix_ocr = pymupdf.Pixmap(pix_ocr, 0)

                lang_list = []
                if os.path.exists(os.path.join(tess_dir, "vie.traineddata")):
                    lang_list.append("vie")
                if os.path.exists(os.path.join(tess_dir, "eng.traineddata")):
                    lang_list.append("eng")
                lang_str = "+".join(lang_list) if lang_list else "eng"

                ocr_pdf_bytes = pix_ocr.pdfocr_tobytes(language=lang_str, tessdata=tess_dir)
                ocr_doc = pymupdf.open("pdf", ocr_pdf_bytes)
                if len(ocr_doc) > 0:
                    ocr_page = ocr_doc[0]
                    ocr_rect = ocr_page.rect
                    raw_words = ocr_page.get_text("words")
                    raw_words.sort(key=lambda item: (item[5], item[6], item[7]))
                    sx = disp_w_pt / max(ocr_rect.width, 1.0)
                    sy = disp_h_pt / max(ocr_rect.height, 1.0)
                    for x0, y0, x1, y1, w_text, bno, lno, wno in raw_words:
                        cleaned = w_text.strip()
                        if not cleaned:
                            continue
                        wx0 = ox_pt + x0 * sx
                        wy0 = oy_pt + y0 * sy
                        wx1 = ox_pt + x1 * sx
                        wy1 = oy_pt + y1 * sy
                        words.append((wx0, wy0, wx1, wy1, cleaned, bno, lno, wno))
                ocr_doc.close()
        except Exception:
            traceback.print_exc()

    page.insert_image(img_rect_pt, stream=img_bytes_io.getvalue())

    font_path = _find_unicode_font_path()
    font_obj = None
    font_name = "helv"
    if font_path:
        try:
            font_name = "vie_unicode"
            page.insert_font(fontname=font_name, fontfile=font_path)
            font_obj = pymupdf.Font(fontfile=font_path)
        except Exception:
            font_name = "helv"
            font_obj = None

    lines_dict = {}
    line_boxes = {}
    for wx0, wy0, wx1, wy1, w_text, bno, lno, wno in words:
        key = (bno, lno)
        lines_dict.setdefault(key, []).append(w_text)
        line_boxes.setdefault(key, []).append((wx0, wy0, wx1, wy1, w_text))

    for key, word_items in line_boxes.items():
        line_y0 = float(np.median([item[1] for item in word_items]))
        line_y1 = float(np.median([item[3] for item in word_items]))
        line_h = max(4.0, line_y1 - line_y0)
        shared_baseline_y = line_y0 + line_h * 0.82

        for idx, (wx0, wy0, wx1, wy1, w_text) in enumerate(word_items):
            box_w = max(2.0, wx1 - wx0)
            box_h = max(4.0, wy1 - wy0)
            fontsize = max(4.0, line_h * 0.85)
            if font_obj is not None:
                unit_len = font_obj.text_length(w_text, fontsize=1.0)
                if unit_len > 0.05:
                    fitted_size = box_w / unit_len
                    fontsize = float(np.clip(fitted_size, 3.5, box_h * 1.15))

            suffix = " " if idx < len(word_items) - 1 else ""
            baseline = pymupdf.Point(wx0, shared_baseline_y)
            try:
                page.insert_text(
                    baseline,
                    w_text + suffix,
                    fontname=font_name,
                    fontsize=fontsize,
                    render_mode=3,
                )
            except Exception:
                pass

    page_text = "\n".join(" ".join(line_words) for line_words in lines_dict.values())
    return len(words), len(lines_dict), page_text


def export_images_to_multipage_a4_pdf(
    images: list[np.ndarray],
    pdf_path: str,
    ocr_source_images: list[np.ndarray | None] | None = None,
    enable_ocr: bool = True,
) -> dict:
    """
    Chuyển đổi và xuất danh sách nhiều trang scan thành 1 file **Multi-page Searchable PDF chuẩn A4 (300 DPI)**.
    Mỗi trang đều gồm 2 lớp (Lớp hình ảnh 300 DPI + Lớp văn bản OCR Tiếng Việt/Anh ẩn `render_mode=3`).
    """
    if not images:
        raise ValueError("Danh sách trang scan trống, không thể xuất PDF.")

    out_doc = pymupdf.open()
    total_words = 0
    total_lines = 0
    all_texts = []

    for idx, img in enumerate(images):
        ocr_src = (
            ocr_source_images[idx]
            if (ocr_source_images is not None and idx < len(ocr_source_images))
            else None
        )
        w_cnt, l_cnt, p_txt = _append_page_to_searchable_a4_doc(
            out_doc,
            img,
            ocr_source_image=ocr_src,
            enable_ocr=enable_ocr,
        )
        total_words += w_cnt
        total_lines += l_cnt
        if p_txt:
            all_texts.append(p_txt)

    out_doc.save(pdf_path, garbage=4, deflate=True)
    page_count = len(out_doc)
    out_doc.close()

    return {
        "pdf_path": pdf_path,
        "page_count": page_count,
        "searchable": total_words > 0,
        "word_count": total_words,
        "line_count": total_lines,
        "text": "\n\n".join(all_texts),
    }


def export_image_to_a4_pdf(
    image: np.ndarray,
    pdf_path: str,
    ocr_source_image: np.ndarray | None = None,
    enable_ocr: bool = True,
) -> dict:
    """
    Xuất 1 trang bản scan ra định dạng **Searchable PDF chuẩn A4 (300 DPI)** gồm 2 lớp.
    """
    return export_images_to_multipage_a4_pdf(
        [image],
        pdf_path,
        ocr_source_images=[ocr_source_image],
        enable_ocr=enable_ocr,
    )


# ============================================================
# 3. CỬA SỔ CHỌN 4 GÓC THỦ CÔNG & CỬA SỔ PHÓNG TO BẢN SCAN
# ============================================================

class ManualCornerDialog(ctk.CTkToplevel):

    def __init__(self, master, image, callback):
        super().__init__(master)

        self.title("DocuScan — Chọn 4 góc tài liệu")
        self.geometry("960x740")
        self.minsize(680, 520)
        self.configure(fg_color=BG_MAIN)

        self.callback = callback
        self.points = []

        h, w = image.shape[:2]
        self.original_h = h
        self.original_w = w

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.source = Image.fromarray(rgb)

        self.photo = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=10, border_width=1, border_color=BORDER_COLOR)
        header.grid(row=0, column=0, padx=16, pady=(14, 8), sticky="ew")

        self.info = ctk.CTkLabel(
            header,
            text="Chấm chọn lần lượt 4 góc tài liệu: Trên trái → Trên phải → Dưới phải → Dưới trái",
            font=ctk.CTkFont(family=FONT_FAMILY, size=14, weight="bold"),
            text_color=TEXT_PRIMARY,
        )
        self.info.pack(pady=10, padx=14)

        canvas_card = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER_COLOR)
        canvas_card.grid(row=1, column=0, padx=16, pady=6, sticky="nsew")
        canvas_card.grid_columnconfigure(0, weight=1)
        canvas_card.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_card,
            bg="#0F172A",
            highlightthickness=0,
        )
        self.canvas.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")

        self.canvas.bind("<Configure>", self.redraw)
        self.canvas.bind("<Button-1>", self.add_point)

        toolbar = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=10, border_width=1, border_color=BORDER_COLOR)
        toolbar.grid(row=2, column=0, padx=16, pady=(6, 14), sticky="ew")

        ctk.CTkButton(
            toolbar,
            text="Hoàn tác",
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            width=110,
            command=self.undo_point,
        ).pack(side="left", padx=(12, 6), pady=10)

        ctk.CTkButton(
            toolbar,
            text="Chọn lại",
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            width=110,
            command=self.reset_points,
        ).pack(side="left", padx=6)

        ctk.CTkButton(
            toolbar,
            text="Áp dụng & Làm phẳng",
            fg_color=PRIMARY,
            hover_color=PRIMARY_HOVER,
            text_color="#FFFFFF",
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            width=180,
            command=self.apply_points,
        ).pack(side="right", padx=12, pady=10)

        self.transient(master)
        self.focus_force()

    def redraw(self, event=None):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()

        if cw < 30 or ch < 30:
            return

        self.scale = min(cw / self.original_w, ch / self.original_h)
        width = max(1, int(self.original_w * self.scale))
        height = max(1, int(self.original_h * self.scale))

        self.offset_x = (cw - width) / 2
        self.offset_y = (ch - height) / 2

        preview = self.source.resize((width, height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(preview, master=self)

        self.canvas.delete("all")
        self.canvas.create_image(
            self.offset_x,
            self.offset_y,
            image=self.photo,
            anchor="nw",
        )

        screen_points = []
        for index, (x, y) in enumerate(self.points):
            sx = self.offset_x + x * self.scale
            sy = self.offset_y + y * self.scale
            screen_points.append((sx, sy))

            self.canvas.create_oval(
                sx - 7,
                sy - 7,
                sx + 7,
                sy + 7,
                fill=PRIMARY,
                outline="white",
                width=2,
            )
            self.canvas.create_text(
                sx + 14,
                sy - 14,
                text=str(index + 1),
                fill="#38BDF8",
                font=(FONT_FAMILY, 13, "bold"),
            )

        for i in range(len(screen_points) - 1):
            self.canvas.create_line(
                *screen_points[i],
                *screen_points[i + 1],
                fill="#38BDF8",
                width=2,
            )

        if len(screen_points) == 4:
            self.canvas.create_line(
                *screen_points[3],
                *screen_points[0],
                fill="#38BDF8",
                width=2,
            )

    def add_point(self, event):
        if len(self.points) >= 4:
            return

        x = (event.x - self.offset_x) / self.scale
        y = (event.y - self.offset_y) / self.scale

        if not (0 <= x < self.original_w and 0 <= y < self.original_h):
            return

        self.points.append((x, y))
        self.info.configure(text=f"Đã chọn {len(self.points)}/4 góc tài liệu")
        self.redraw()

    def undo_point(self):
        if self.points:
            self.points.pop()
            self.info.configure(text=f"Đã chọn {len(self.points)}/4 góc tài liệu")
            self.redraw()

    def reset_points(self):
        self.points.clear()
        self.info.configure(text="Chọn lại lần lượt 4 góc tài liệu")
        self.redraw()

    def apply_points(self):
        if len(self.points) != 4:
            messagebox.showwarning(
                "Thiếu điểm",
                "Bạn cần chọn đủ 4 góc tài liệu.",
                parent=self,
            )
            return

        try:
            points = validate_and_order_points(
                np.array(self.points, dtype=np.float32)
            )
            callback = self.callback
            self.destroy()
            callback(points)
        except Exception as error:
            if self.winfo_exists():
                messagebox.showerror(
                    "Lỗi chọn góc",
                    str(error),
                    parent=self,
                )
            else:
                traceback.print_exc()


class FullscreenPreviewDialog(ctk.CTkToplevel):
    """
    Cửa sổ xem phóng to bản scan khi người dùng nhấn nút ⛶ ở góc dưới thẻ Bản scan.
    """

    def __init__(self, master, image: np.ndarray, title_str: str = "Xem chi tiết bản scan"):
        super().__init__(master)
        self.title(f"DocuScan — {title_str}")
        self.geometry("980x820")
        self.minsize(640, 480)
        self.configure(fg_color=BG_MAIN)

        if image.ndim == 2:
            pil = Image.fromarray(image).convert("RGB")
        else:
            pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        self.source = pil
        self.photo = None

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(self, bg="#0F172A", highlightthickness=0)
        self.canvas.grid(row=0, column=0, padx=14, pady=14, sticky="nsew")
        self.canvas.bind("<Configure>", self._redraw)

        self.transient(master)
        self.focus_force()

    def _redraw(self, _event=None):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 30 or ch < 30:
            return
        img_copy = self.source.copy()
        img_copy.thumbnail((cw - 24, ch - 24), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(img_copy, master=self)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self.photo, anchor="center")


# ============================================================
# 4. ỨNG DỤNG DESKTOP CHÍNH — GIAO DIỆN DOCUSCAN CHUẨN THIẾT KẾ
# ============================================================

class DocumentScannerApp(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title(APP_TITLE)
        self.geometry("1440x860")
        self.minsize(1200, 740)
        self.configure(fg_color=BG_MAIN)

        # ----------------------------------------------------
        # KHO ICON VECTOR CHỐNG RĂNG CƯA (4X SUPERSAMPLED)
        # ----------------------------------------------------
        self.icons = {
            "logo": make_vector_icon("logo_scan", 22, "#FFFFFF"),
            "save_normal": make_vector_icon("save", 15, TEXT_SECONDARY),
            "save_disabled": make_vector_icon("save", 15, TEXT_DISABLED),
            "pdf_white": make_vector_icon("download", 15, "#FFFFFF"),
            "pdf_disabled": make_vector_icon("download", 15, TEXT_DISABLED),
            "shield": make_vector_icon("shield", 14, TEXT_SECONDARY),
            "sparkle_white": make_vector_icon("sparkle", 15, "#FFFFFF"),
            "sparkle_disabled": make_vector_icon("sparkle", 15, TEXT_DISABLED),
            "corners_normal": make_vector_icon("corners", 14, TEXT_SECONDARY),
            "corners_disabled": make_vector_icon("corners", 14, TEXT_DISABLED),
            "rot_l_normal": make_vector_icon("rotate_left", 14, TEXT_SECONDARY),
            "rot_l_disabled": make_vector_icon("rotate_left", 14, TEXT_DISABLED),
            "rot_r_normal": make_vector_icon("rotate_right", 14, TEXT_SECONDARY),
            "rot_r_disabled": make_vector_icon("rotate_right", 14, TEXT_DISABLED),
            "image": make_vector_icon("image", 14, TEXT_SECONDARY),
            "image_blue": make_vector_icon("image", 14, PRIMARY),
            "refresh": make_vector_icon("refresh", 14, TEXT_SECONDARY),
            "upload_big": make_vector_icon("upload", 22, PRIMARY),
            "upload_btn": make_vector_icon("upload", 14, "#FFFFFF"),
            "sun": make_vector_icon("sun", 16, TEXT_MUTED),
            "doc_big": make_vector_icon("doc", 26, "#94A3B8"),
            "doc_small": make_vector_icon("doc", 16, TEXT_MUTED),
            "expand": make_vector_icon("expand", 14, TEXT_MUTED),
            "sliders": make_vector_icon("sliders", 16, TEXT_PRIMARY),
            "lock": make_vector_icon("lock", 13, TEXT_MUTED),
            "check": make_vector_icon("check", 13, PRIMARY),
        }

        # ----------------------------------------------------
        # DỮ LIỆU ẢNH VÀ MODULE 3 CORRECTOR
        # ----------------------------------------------------
        self.original_image = None
        self.detected_points = None
        self.canny_image = None
        self.warped_base_image = None
        self.scanned_image = None

        self.image_path = None
        self.ref_image = None
        self.ref_image_path = None
        # Hàng đợi lưu các trang scan để xuất file PDF nhiều trang (Multi-page Searchable PDF)
        self.pdf_pages_queue = []

        self.orientation_corrector = OrientationCorrector(
            n_features=3000,
            min_matches=12,
            ransac_threshold=3.0,
            match_ratio=0.75,
        )

        # ----------------------------------------------------
        # BIẾN ĐIỀU KHIỂN GIAO DIỆN & THAM SỐ MODULE 1 - 4
        # ----------------------------------------------------
        self.var_auto_canny = tk.BooleanVar(value=False)
        self.var_canny_low = tk.IntVar(value=50)
        self.var_canny_high = tk.IntVar(value=150)

        self.var_enable_m3 = tk.BooleanVar(value=True)

        self.var_scan_mode = tk.StringVar(value="Làm nét")
        self.var_sharpen = tk.DoubleVar(value=1.2)
        self.var_block_size = tk.IntVar(value=31)
        self.var_const_c = tk.DoubleVar(value=10.0)

        self.active_scan_tab = "result"
        self.canny_section_expanded = True

        # ----------------------------------------------------
        # BỘ NHỚ HIỂN THỊ & DEBOUNCE JOBS
        # ----------------------------------------------------
        self.canvases = {}
        self.preview_images = {}
        self.photo_refs = {}
        self.resize_jobs = {}
        self.mode_cards = {}
        self.step_circles = {}
        self.step_titles = {}

        self.processing = False
        self.is_closing = False
        self.process_job = None
        self.canny_slider_job = None
        self.enhance_slider_job = None

        self.build_ui()
        self.update_mode_card_styles()
        self.update_scan_tab_styles()
        self.update_buttons()

        self.protocol("WM_DELETE_WINDOW", self.on_close)

    # ========================================================
    # 5. XÂY DỰNG GIAO DIỆN DOCUSCAN (SÁT 100% HÌNH THIẾT KẾ)
    # ========================================================

    def build_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(2, weight=1)

        self._build_top_navbar()
        self._build_stepper_bar()
        self._build_main_workspace()
        self._build_bottom_statusbar()

    # --------------------------------------------------------
    # HÀNG 0: THANH ĐIỀU HƯỚNG TRÊN CÙNG (TOP NAVBAR)
    # --------------------------------------------------------
    def _build_top_navbar(self):
        navbar = ctk.CTkFrame(
            self,
            fg_color=CARD_BG,
            corner_radius=0,
            height=58,
        )
        navbar.grid(row=0, column=0, sticky="ew")
        navbar.grid_columnconfigure(1, weight=1)

        brand_frame = ctk.CTkFrame(navbar, fg_color="transparent")
        brand_frame.grid(row=0, column=0, padx=(24, 12), pady=9, sticky="w")

        logo_box = ctk.CTkFrame(
            brand_frame,
            fg_color=PRIMARY,
            corner_radius=10,
            width=36,
            height=36,
        )
        logo_box.pack(side="left", padx=(0, 10))
        logo_box.pack_propagate(False)

        ctk.CTkLabel(
            logo_box,
            text="",
            image=self.icons["logo"],
        ).place(relx=0.5, rely=0.5, anchor="center")

        brand_text = ctk.CTkFrame(brand_frame, fg_color="transparent")
        brand_text.pack(side="left")

        ctk.CTkLabel(
            brand_text,
            text="DocuScan",
            font=ctk.CTkFont(family=FONT_FAMILY, size=17, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
            height=20,
        ).pack(anchor="w")

        ctk.CTkLabel(
            brand_text,
            text="Quét & làm phẳng tài liệu",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            anchor="w",
            height=15,
        ).pack(anchor="w")

        # Vạch ngăn cách dọc + "Không gian quét" (chữ mảnh thanh thoát)
        sep = ctk.CTkFrame(brand_frame, fg_color=BORDER_COLOR, width=1, height=26)
        sep.pack(side="left", padx=18)

        ctk.CTkLabel(
            brand_frame,
            text="Không gian quét",
            font=ctk.CTkFont(family=FONT_FAMILY, size=13),
            text_color=TEXT_MUTED,
        ).pack(side="left")

        # Nhóm nút Ghép trang PDF, Lưu ảnh & Xuất PDF bên phải
        export_group = ctk.CTkFrame(navbar, fg_color="transparent")
        export_group.grid(row=0, column=2, padx=(12, 24), pady=9, sticky="e")

        self.btn_add_page = ctk.CTkButton(
            export_group,
            text="+ Ghép trang (0)",
            width=128,
            height=36,
            corner_radius=8,
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=self.add_page_to_pdf_queue,
        )
        self.btn_add_page.pack(side="left", padx=(0, 8))

        self.btn_save = ctk.CTkButton(
            export_group,
            text="Lưu ảnh",
            image=self.icons["save_disabled"],
            compound="left",
            width=114,
            height=36,
            corner_radius=8,
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            command=self.save_image,
        )
        self.btn_save.pack(side="left", padx=(0, 10))

        self.btn_export_pdf = ctk.CTkButton(
            export_group,
            text="Xuất PDF",
            image=self.icons["pdf_disabled"],
            compound="left",
            width=142,
            height=36,
            corner_radius=8,
            fg_color=SURFACE_MUTED,
            hover_color=PRIMARY_HOVER,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            command=self.export_pdf_file,
        )
        self.btn_export_pdf.pack(side="left")

        # Đường kẻ mảnh phân cách đáy Navbar
        ctk.CTkFrame(navbar, fg_color=BORDER_COLOR, height=1).grid(
            row=1, column=0, columnspan=3, sticky="ew"
        )

    # --------------------------------------------------------
    # HÀNG 1: THANH TIẾN TRÌNH 3 BƯỚC (STEPPER BAR)
    # --------------------------------------------------------
    def _build_stepper_bar(self):
        step_bar = ctk.CTkFrame(
            self,
            fg_color=CARD_BG,
            corner_radius=0,
            height=54,
        )
        step_bar.grid(row=1, column=0, sticky="ew")
        step_bar.grid_columnconfigure(0, weight=1)

        steps_container = ctk.CTkFrame(step_bar, fg_color="transparent")
        steps_container.grid(row=0, column=0, padx=24, pady=8, sticky="w")

        steps_info = [
            (1, "Chọn ảnh", "Tải ảnh tài liệu để bắt đầu"),
            (2, "Căn chỉnh & xử lý", "Tự động làm phẳng, tăng độ nét"),
            (3, "Lưu & xuất tài liệu", "Ảnh chất lượng cao hoặc PDF A4"),
        ]

        for idx, (num, title, subtitle) in enumerate(steps_info):
            item_frame = ctk.CTkFrame(steps_container, fg_color="transparent")
            item_frame.pack(side="left")

            circle = ctk.CTkLabel(
                item_frame,
                text=str(num),
                width=28,
                height=28,
                corner_radius=14,
                fg_color=PRIMARY if num == 1 else SURFACE_MUTED,
                text_color="#FFFFFF" if num == 1 else TEXT_SECONDARY,
                font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            )
            circle.pack(side="left", padx=(0, 10))
            self.step_circles[num] = circle

            txt_frame = ctk.CTkFrame(item_frame, fg_color="transparent")
            txt_frame.pack(side="left")

            lbl_title = ctk.CTkLabel(
                txt_frame,
                text=title,
                font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
                text_color=TEXT_PRIMARY if num == 1 else TEXT_SECONDARY,
                anchor="w",
                height=16,
            )
            lbl_title.pack(anchor="w")
            self.step_titles[num] = lbl_title

            ctk.CTkLabel(
                txt_frame,
                text=subtitle,
                font=ctk.CTkFont(family=FONT_FAMILY, size=11),
                text_color=TEXT_MUTED,
                anchor="w",
                height=14,
            ).pack(anchor="w")

            if idx < len(steps_info) - 1:
                ctk.CTkLabel(
                    steps_container,
                    text="›",
                    font=ctk.CTkFont(family=FONT_FAMILY, size=18),
                    text_color=TEXT_DISABLED,
                ).pack(side="left", padx=28)

        # Huy hiệu bảo mật góc phải
        badge_privacy = ctk.CTkFrame(
            step_bar,
            fg_color=CARD_SUB,
            corner_radius=16,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        badge_privacy.grid(row=0, column=1, padx=24, pady=9, sticky="e")

        ctk.CTkLabel(
            badge_privacy,
            text="Ảnh chỉ được xử lý trên thiết bị",
            image=self.icons["shield"],
            compound="left",
            padx=6,
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_SECONDARY,
        ).pack(padx=10, pady=4)

        ctk.CTkFrame(step_bar, fg_color=BORDER_COLOR, height=1).grid(
            row=1, column=0, columnspan=2, sticky="ew"
        )

    # --------------------------------------------------------
    # HÀNG 2: KHÔNG GIAN LÀM VIỆC CHÍNH (TRÁI/GIỮA + SIDEBAR PHẢI)
    # --------------------------------------------------------
    def _build_main_workspace(self):
        main_area = ctk.CTkFrame(self, fg_color="transparent")
        main_area.grid(row=2, column=0, padx=24, pady=12, sticky="nsew")
        main_area.grid_columnconfigure(0, weight=1)
        main_area.grid_rowconfigure(0, weight=1)

        # Cột Trái/Giữa: Tiêu đề + Thanh công cụ + 2 Thẻ (Ảnh gốc | Bản scan)
        left_workspace = ctk.CTkFrame(main_area, fg_color="transparent")
        left_workspace.grid(row=0, column=0, padx=(0, 16), sticky="nsew")
        left_workspace.grid_columnconfigure(0, weight=1)
        left_workspace.grid_rowconfigure(2, weight=1)

        self._build_workspace_header_and_toolbar(left_workspace)
        self._build_dual_document_cards(left_workspace)

        # Cột Phải: Sidebar "Điều chỉnh bản scan"
        self._build_right_sidebar(main_area)

    def _build_workspace_header_and_toolbar(self, parent):
        # 1. Hàng tiêu đề "Quét tài liệu" + Nút "✦ Quét tự động"
        header_row = ctk.CTkFrame(parent, fg_color="transparent")
        header_row.grid(row=0, column=0, pady=(0, 8), sticky="ew")
        header_row.grid_columnconfigure(0, weight=1)

        title_block = ctk.CTkFrame(header_row, fg_color="transparent")
        title_block.grid(row=0, column=0, sticky="w")

        ctk.CTkLabel(
            title_block,
            text="Quét tài liệu",
            font=ctk.CTkFont(family=FONT_FAMILY, size=20, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
            height=24,
        ).pack(anchor="w")

        ctk.CTkLabel(
            title_block,
            text="Biến ảnh chụp thành bản scan rõ nét, ngay trên thiết bị của bạn.",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_MUTED,
            anchor="w",
            height=18,
        ).pack(anchor="w", pady=(2, 0))

        self.btn_process = ctk.CTkButton(
            header_row,
            text="Quét tự động",
            image=self.icons["sparkle_disabled"],
            compound="left",
            width=154,
            height=36,
            corner_radius=9,
            fg_color=SURFACE_MUTED,
            hover_color=PRIMARY_HOVER,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=self.process_image,
        )
        self.btn_process.grid(row=0, column=1, sticky="ne", pady=(2, 0))

        # 2. Hàng công cụ thao tác nhanh: [Chọn 4 góc] [Xoay trái] [Xoay phải] ... [Ảnh mẫu] [Làm mới]
        action_row = ctk.CTkFrame(parent, fg_color="transparent")
        action_row.grid(row=1, column=0, pady=(0, 10), sticky="ew")
        action_row.grid_columnconfigure(0, weight=1)

        left_tools = ctk.CTkFrame(action_row, fg_color="transparent")
        left_tools.grid(row=0, column=0, sticky="w")

        self.btn_manual = ctk.CTkButton(
            left_tools,
            text="Chọn 4 góc",
            image=self.icons["corners_disabled"],
            compound="left",
            width=116,
            height=32,
            corner_radius=8,
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            command=self.manual_select,
        )
        self.btn_manual.pack(side="left", padx=(0, 8))

        self.btn_rotate_left = ctk.CTkButton(
            left_tools,
            text="Xoay trái",
            image=self.icons["rot_l_disabled"],
            compound="left",
            width=102,
            height=32,
            corner_radius=8,
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            command=self.rotate_left,
        )
        self.btn_rotate_left.pack(side="left", padx=(0, 8))

        self.btn_rotate_right = ctk.CTkButton(
            left_tools,
            text="Xoay phải",
            image=self.icons["rot_r_disabled"],
            compound="left",
            width=104,
            height=32,
            corner_radius=8,
            fg_color=SURFACE_MUTED,
            hover_color=BORDER_COLOR,
            text_color=TEXT_DISABLED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            command=self.rotate_right,
        )
        self.btn_rotate_right.pack(side="left")

        right_tools = ctk.CTkFrame(action_row, fg_color="transparent")
        right_tools.grid(row=0, column=1, sticky="e")

        self.btn_ref_orb = ctk.CTkButton(
            right_tools,
            text="Ảnh mẫu",
            image=self.icons["image"],
            compound="left",
            width=108,
            height=32,
            corner_radius=8,
            fg_color=CARD_BG,
            hover_color=SURFACE_MUTED,
            border_width=1,
            border_color=BORDER_COLOR,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=self.choose_reference_image,
        )
        self.btn_ref_orb.pack(side="left", padx=(0, 8))

        self.btn_reset = ctk.CTkButton(
            right_tools,
            text="Làm mới",
            image=self.icons["refresh"],
            compound="left",
            width=108,
            height=32,
            corner_radius=8,
            fg_color=CARD_BG,
            hover_color=SURFACE_MUTED,
            border_width=1,
            border_color=BORDER_COLOR,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=self.reset_images,
        )
        self.btn_reset.pack(side="left")

    def _build_dual_document_cards(self, parent):
        cards_grid = ctk.CTkFrame(parent, fg_color="transparent")
        cards_grid.grid(row=2, column=0, sticky="nsew")
        cards_grid.grid_columnconfigure(0, weight=1, uniform="doc_cards")
        cards_grid.grid_columnconfigure(1, weight=1, uniform="doc_cards")
        cards_grid.grid_rowconfigure(0, weight=1)

        # ====================================================
        # THẺ 01: ẢNH GỐC (BÊN TRÁI)
        # ====================================================
        card_orig = ctk.CTkFrame(
            cards_grid,
            fg_color=CARD_BG,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        card_orig.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        card_orig.grid_columnconfigure(0, weight=1)
        card_orig.grid_rowconfigure(2, weight=1)

        orig_header = ctk.CTkFrame(card_orig, fg_color="transparent")
        orig_header.grid(row=0, column=0, padx=16, pady=(11, 9), sticky="ew")
        orig_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            orig_header,
            text="Ảnh gốc",
            font=ctk.CTkFont(family=FONT_FAMILY, size=14, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        right_orig_hdr = ctk.CTkFrame(orig_header, fg_color="transparent")
        right_orig_hdr.grid(row=0, column=1, sticky="e")

        self.btn_change_img_small = ctk.CTkButton(
            right_orig_hdr,
            text="Đổi ảnh",
            width=64,
            height=22,
            corner_radius=6,
            fg_color=PRIMARY_LIGHT,
            hover_color=BORDER_COLOR,
            text_color=PRIMARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=11, weight="bold"),
            command=self.choose_image,
        )

        self.lbl_orig_num = ctk.CTkLabel(
            right_orig_hdr,
            text="01",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_MUTED,
        )
        self.lbl_orig_num.pack(side="right")

        ctk.CTkFrame(card_orig, fg_color=BORDER_COLOR, height=1).grid(
            row=1, column=0, sticky="ew"
        )

        # Khung chứa Canvas Ảnh gốc & Empty State "Thêm ảnh tài liệu"
        orig_body = ctk.CTkFrame(card_orig, fg_color=DROPZONE_BG, corner_radius=10)
        orig_body.grid(row=2, column=0, padx=14, pady=12, sticky="nsew")
        orig_body.grid_columnconfigure(0, weight=1)
        orig_body.grid_rowconfigure(0, weight=1)

        canvas_orig = tk.Canvas(
            orig_body,
            bg=DROPZONE_BG,
            highlightthickness=0,
            borderwidth=0,
            cursor="hand2",
        )
        canvas_orig.grid(row=0, column=0, sticky="nsew")
        self.canvases["original"] = canvas_orig

        # Overlay Empty State trên Canvas Ảnh gốc
        self.orig_empty_overlay = ctk.CTkFrame(orig_body, fg_color="transparent")
        self.orig_empty_overlay.place(relx=0.5, rely=0.5, anchor="center")

        icon_upload_badge = ctk.CTkFrame(
            self.orig_empty_overlay,
            fg_color=UPLOAD_ICON_BG,
            corner_radius=12,
            width=48,
            height=48,
        )
        icon_upload_badge.pack(pady=(0, 12))
        icon_upload_badge.pack_propagate(False)

        ctk.CTkLabel(
            icon_upload_badge,
            text="",
            image=self.icons["upload_big"],
        ).place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(
            self.orig_empty_overlay,
            text="Thêm ảnh tài liệu",
            font=ctk.CTkFont(family=FONT_FAMILY, size=15, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(pady=(0, 3))

        ctk.CTkLabel(
            self.orig_empty_overlay,
            text="Kéo thả ảnh vào đây hoặc chọn từ thiết bị",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_MUTED,
        ).pack(pady=(0, 14))

        self.btn_open = ctk.CTkButton(
            self.orig_empty_overlay,
            text="Chọn ảnh",
            image=self.icons["upload_btn"],
            compound="left",
            width=126,
            height=36,
            corner_radius=8,
            fg_color=PRIMARY,
            hover_color=PRIMARY_HOVER,
            text_color="#FFFFFF",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=self.choose_image,
        )
        self.btn_open.pack(pady=(0, 10))

        ctk.CTkLabel(
            self.orig_empty_overlay,
            text="JPG, PNG, WEBP",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_DISABLED,
        ).pack()

        canvas_orig.bind("<Configure>", lambda e: self.schedule_refresh("original"))
        canvas_orig.bind("<Button-1>", self._on_orig_canvas_click)

        # Khung Mẹo nhỏ ở đáy Thẻ 01
        tip_box = ctk.CTkFrame(
            card_orig,
            fg_color=CARD_SUB,
            corner_radius=9,
        )
        tip_box.grid(row=3, column=0, padx=14, pady=(0, 12), sticky="ew")

        ctk.CTkLabel(
            tip_box,
            text="",
            image=self.icons["sun"],
        ).pack(side="left", padx=(12, 10), pady=10)

        tip_text_frame = ctk.CTkFrame(tip_box, fg_color="transparent")
        tip_text_frame.pack(side="left", pady=7, fill="x", expand=True)

        ctk.CTkLabel(
            tip_text_frame,
            text="Mẹo nhỏ: chụp đủ 4 góc, trên nền tương phản",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11, weight="bold"),
            text_color=TEXT_SECONDARY,
            anchor="w",
            height=15,
        ).pack(anchor="w")

        ctk.CTkLabel(
            tip_text_frame,
            text="và tránh ánh sáng phản chiếu lên tài liệu.",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            anchor="w",
            height=14,
        ).pack(anchor="w")

        # ====================================================
        # THẺ 02: BẢN SCAN (BÊN PHẢI - GỒM TAB KẾT QUẢ & BIÊN CANNY)
        # ====================================================
        card_scan = ctk.CTkFrame(
            cards_grid,
            fg_color=CARD_BG,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        card_scan.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        card_scan.grid_columnconfigure(0, weight=1)
        card_scan.grid_rowconfigure(3, weight=1)

        scan_header = ctk.CTkFrame(card_scan, fg_color="transparent")
        scan_header.grid(row=0, column=0, padx=16, pady=(11, 9), sticky="ew")
        scan_header.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            scan_header,
            text="Bản scan",
            font=ctk.CTkFont(family=FONT_FAMILY, size=14, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).grid(row=0, column=0, sticky="w")

        self.lbl_scan_badge = ctk.CTkLabel(
            scan_header,
            text="Chưa xử lý",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            fg_color=SURFACE_MUTED,
            text_color=TEXT_MUTED,
            corner_radius=11,
            width=82,
            height=22,
        )
        self.lbl_scan_badge.grid(row=0, column=1, sticky="e")

        ctk.CTkFrame(card_scan, fg_color=BORDER_COLOR, height=1).grid(
            row=1, column=0, sticky="ew"
        )

        # Thanh chuyển Tab: [Kết quả] | [Biên Canny]
        tab_bar = ctk.CTkFrame(
            card_scan,
            fg_color=SURFACE_MUTED,
            corner_radius=8,
            height=34,
        )
        tab_bar.grid(row=2, column=0, padx=14, pady=(10, 0), sticky="ew")
        tab_bar.grid_columnconfigure(0, weight=1)
        tab_bar.grid_columnconfigure(1, weight=1)

        self.btn_tab_result = ctk.CTkButton(
            tab_bar,
            text="Kết quả",
            height=26,
            corner_radius=6,
            fg_color=CARD_BG,
            hover_color=CARD_BG,
            text_color=PRIMARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=lambda: self.switch_scan_tab("result"),
        )
        self.btn_tab_result.grid(row=0, column=0, padx=3, pady=3, sticky="ew")

        self.btn_tab_canny = ctk.CTkButton(
            tab_bar,
            text="Biên Canny",
            height=26,
            corner_radius=6,
            fg_color="transparent",
            hover_color=BORDER_COLOR,
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=lambda: self.switch_scan_tab("canny"),
        )
        self.btn_tab_canny.grid(row=0, column=1, padx=3, pady=3, sticky="ew")

        # Khung Canvas hiển thị Bản scan / Biên Canny
        scan_body = ctk.CTkFrame(
            card_scan,
            fg_color=CARD_SUB,
            corner_radius=10,
        )
        scan_body.grid(row=3, column=0, padx=14, pady=10, sticky="nsew")
        scan_body.grid_columnconfigure(0, weight=1)
        scan_body.grid_rowconfigure(0, weight=1)

        canvas_scan = tk.Canvas(
            scan_body,
            bg=CARD_SUB,
            highlightthickness=0,
            borderwidth=0,
        )
        canvas_scan.grid(row=0, column=0, padx=4, pady=4, sticky="nsew")
        self.canvases["scanned"] = canvas_scan

        # Empty state trên Canvas Bản scan
        self.scan_empty_overlay = ctk.CTkFrame(scan_body, fg_color="transparent")
        self.scan_empty_overlay.place(relx=0.5, rely=0.5, anchor="center")

        doc_icon_card = ctk.CTkFrame(
            self.scan_empty_overlay,
            fg_color=CARD_BG,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_COLOR,
            width=56,
            height=68,
        )
        doc_icon_card.pack(pady=(0, 12))
        doc_icon_card.pack_propagate(False)

        ctk.CTkLabel(
            doc_icon_card,
            text="",
            image=self.icons["doc_big"],
        ).place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(
            self.scan_empty_overlay,
            text="Bản scan sẽ hiển thị ở đây",
            font=ctk.CTkFont(family=FONT_FAMILY, size=15, weight="bold"),
            text_color=TEXT_PRIMARY,
        ).pack(pady=(0, 5))

        ctk.CTkLabel(
            self.scan_empty_overlay,
            text="Chọn ảnh, sau đó nhấn “Quét tự động” để\ncăn chỉnh phối cảnh và tối ưu chất lượng.",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_MUTED,
            justify="center",
        ).pack()

        canvas_scan.bind("<Configure>", lambda e: self.schedule_refresh("scanned"))

        # Khung thông tin khổ giấy A4 ở đáy Thẻ 02 (sát 100% thiết kế mẫu)
        a4_footer = ctk.CTkFrame(
            card_scan,
            fg_color=CARD_SUB,
            corner_radius=9,
        )
        a4_footer.grid(row=4, column=0, padx=14, pady=(0, 12), sticky="ew")

        ctk.CTkLabel(
            a4_footer,
            text="",
            image=self.icons["doc_small"],
        ).pack(side="left", padx=(12, 10), pady=10)

        a4_txt = ctk.CTkFrame(a4_footer, fg_color="transparent")
        a4_txt.pack(side="left", pady=7)

        ctk.CTkLabel(
            a4_txt,
            text="Khổ xuất mặc định",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            anchor="w",
            height=14,
        ).pack(anchor="w")

        ctk.CTkLabel(
            a4_txt,
            text="A4 · 210 × 297 mm",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
            height=16,
        ).pack(anchor="w")

        self.btn_zoom_scan = ctk.CTkButton(
            a4_footer,
            text="",
            image=self.icons["expand"],
            width=30,
            height=30,
            corner_radius=7,
            fg_color="transparent",
            hover_color=BORDER_COLOR,
            command=self.open_fullscreen_preview,
        )
        self.btn_zoom_scan.pack(side="right", padx=8)

    # --------------------------------------------------------
    # CỘT PHẢI: SIDEBAR "ĐIỀU CHỈNH BẢN SCAN" (VỪA KHÍT, KHÔNG BỊ CẮT ĐÁY)
    # --------------------------------------------------------
    def _build_right_sidebar(self, parent):
        sidebar = ctk.CTkFrame(
            parent,
            fg_color=CARD_BG,
            corner_radius=12,
            border_width=1,
            border_color=BORDER_COLOR,
            width=320,
        )
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.grid_columnconfigure(0, weight=1)
        sidebar.grid_rowconfigure(0, weight=1)

        inner = ctk.CTkFrame(sidebar, fg_color="transparent")
        inner.grid(row=0, column=0, padx=16, pady=12, sticky="nsew")
        inner.grid_columnconfigure(0, weight=1)

        # Tiêu đề Sidebar
        hdr_row = ctk.CTkFrame(inner, fg_color="transparent")
        hdr_row.pack(fill="x")

        ctk.CTkLabel(
            hdr_row,
            text="",
            image=self.icons["sliders"],
        ).pack(side="left", padx=(0, 8))

        ctk.CTkLabel(
            hdr_row,
            text="Điều chỉnh bản scan",
            font=ctk.CTkFont(family=FONT_FAMILY, size=15, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).pack(side="left")

        ctk.CTkLabel(
            inner,
            text="Thiết lập trước khi bắt đầu quét.",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            anchor="w",
            height=16,
        ).pack(fill="x", pady=(2, 8))

        ctk.CTkFrame(inner, fg_color=BORDER_COLOR, height=1).pack(fill="x", pady=(0, 8))

        # Nhãn CHẾ ĐỘ SCAN
        ctk.CTkLabel(
            inner,
            text="CHẾ ĐỘ SCAN",
            font=ctk.CTkFont(family=FONT_FAMILY, size=10, weight="bold"),
            text_color=TEXT_MUTED,
            anchor="w",
            height=14,
        ).pack(fill="x", pady=(0, 6))

        # Lưới 2x2 thẻ chọn chế độ Module 4 (gọn gàng, sắc nét)
        modes_grid = ctk.CTkFrame(inner, fg_color="transparent")
        modes_grid.pack(fill="x", pady=(0, 10))
        modes_grid.grid_columnconfigure(0, weight=1, uniform="mode_col")
        modes_grid.grid_columnconfigure(1, weight=1, uniform="mode_col")

        mode_specs = [
            ("Màu gốc", "Giữ màu tài liệu", 0, 0),
            ("Khử bóng", "Đều vùng sáng", 0, 1),
            ("Làm nét", "Rõ chữ & chi tiết", 1, 0),
            ("Đen trắng", "Tối ưu văn bản", 1, 1),
        ]

        for mode_name, desc, r_idx, c_idx in mode_specs:
            card = ctk.CTkFrame(
                modes_grid,
                fg_color=CARD_BG,
                corner_radius=9,
                border_width=1,
                border_color=BORDER_COLOR,
                height=52,
                cursor="hand2",
            )
            card.grid(
                row=r_idx,
                column=c_idx,
                padx=(0, 4) if c_idx == 0 else (4, 0),
                pady=(0, 6) if r_idx == 0 else (0, 0),
                sticky="ew",
            )
            card.grid_propagate(False)
            card.grid_columnconfigure(0, weight=1)

            top_line = ctk.CTkFrame(card, fg_color="transparent")
            top_line.grid(row=0, column=0, padx=10, pady=(7, 0), sticky="ew")
            top_line.grid_columnconfigure(0, weight=1)

            lbl_name = ctk.CTkLabel(
                top_line,
                text=mode_name,
                font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
                text_color=TEXT_PRIMARY,
                anchor="w",
                height=16,
            )
            lbl_name.grid(row=0, column=0, sticky="w")

            lbl_check = ctk.CTkLabel(
                top_line,
                text="",
                width=14,
                height=14,
            )
            lbl_check.grid(row=0, column=1, sticky="e")

            lbl_desc = ctk.CTkLabel(
                card,
                text=desc,
                font=ctk.CTkFont(family=FONT_FAMILY, size=10),
                text_color=TEXT_MUTED,
                anchor="w",
                height=14,
            )
            lbl_desc.grid(row=1, column=0, padx=10, pady=(1, 6), sticky="w")

            self.mode_cards[mode_name] = (card, lbl_name, lbl_check, lbl_desc)

            for widget in (card, top_line, lbl_name, lbl_check, lbl_desc):
                widget.bind("<Button-1>", lambda e, m=mode_name: self.select_scan_mode(m))

        # 3 Thanh trượt SleekSlider (nút tròn trắng viền xanh dương giống hệt thiết kế)
        # --- 1. Độ nét ---
        row_sharp = ctk.CTkFrame(inner, fg_color="transparent")
        row_sharp.pack(fill="x")
        ctk.CTkLabel(
            row_sharp,
            text="Độ nét",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_SECONDARY,
            height=16,
        ).pack(side="left")
        self.lbl_sharpen = ctk.CTkLabel(
            row_sharp,
            text="1.2",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            height=16,
        )
        self.lbl_sharpen.pack(side="right")

        self.slider_sharpen = SleekSlider(
            inner,
            from_=0.0,
            to=3.0,
            value=1.2,
            step=0.1,
            command=self.on_sharpen_slide,
            bg_color=CARD_BG,
            height=20,
        )
        self.slider_sharpen.pack(fill="x", pady=(1, 6))

        # --- 2. Kích thước block ---
        row_block = ctk.CTkFrame(inner, fg_color="transparent")
        row_block.pack(fill="x")
        ctk.CTkLabel(
            row_block,
            text="Kích thước block",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_SECONDARY,
            height=16,
        ).pack(side="left")
        self.lbl_block = ctk.CTkLabel(
            row_block,
            text="31",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            height=16,
        )
        self.lbl_block.pack(side="right")

        self.slider_block = SleekSlider(
            inner,
            from_=11,
            to=61,
            value=31,
            step=2,
            command=self.on_block_slide,
            bg_color=CARD_BG,
            height=20,
        )
        self.slider_block.pack(fill="x", pady=(1, 6))

        # --- 3. Ngưỡng C ---
        row_c = ctk.CTkFrame(inner, fg_color="transparent")
        row_c.pack(fill="x")
        ctk.CTkLabel(
            row_c,
            text="Ngưỡng C",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12),
            text_color=TEXT_SECONDARY,
            height=16,
        ).pack(side="left")
        self.lbl_const_c = ctk.CTkLabel(
            row_c,
            text="10",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            height=16,
        )
        self.lbl_const_c.pack(side="right")

        self.slider_const_c = SleekSlider(
            inner,
            from_=2.0,
            to=25.0,
            value=10.0,
            step=1.0,
            command=self.on_const_c_slide,
            bg_color=CARD_BG,
            height=20,
        )
        self.slider_const_c.pack(fill="x", pady=(1, 8))

        ctk.CTkFrame(inner, fg_color=BORDER_COLOR, height=1).pack(fill="x", pady=(0, 8))

        # Tùy chọn Tự động xoay đúng hướng (Module 3)
        m3_frame = ctk.CTkFrame(inner, fg_color="transparent")
        m3_frame.pack(fill="x", pady=(0, 8))

        self.chk_m3 = ctk.CTkCheckBox(
            m3_frame,
            text="Tự động xoay đúng hướng",
            variable=self.var_enable_m3,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            fg_color=PRIMARY,
            hover_color=PRIMARY_HOVER,
            border_color=BORDER_STRONG,
            checkbox_width=16,
            checkbox_height=16,
            corner_radius=4,
        )
        self.chk_m3.pack(anchor="w")

        ctk.CTkLabel(
            m3_frame,
            text="ORB + RANSAC / Deskew",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            height=14,
        ).pack(anchor="w", padx=(24, 0), pady=(1, 0))

        ctk.CTkFrame(inner, fg_color=BORDER_COLOR, height=1).pack(fill="x", pady=(0, 8))

        # Khu vực Phát hiện biên nâng cao (Canny - Module 1)
        canny_hdr = ctk.CTkFrame(inner, fg_color="transparent", cursor="hand2")
        canny_hdr.pack(fill="x")
        canny_hdr.grid_columnconfigure(0, weight=1)

        lbl_adv = ctk.CTkLabel(
            canny_hdr,
            text="Phát hiện biên nâng cao",
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
            height=16,
        )
        lbl_adv.grid(row=0, column=0, sticky="w")

        self.lbl_canny_chevron = ctk.CTkLabel(
            canny_hdr,
            text="⌄",
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            text_color=TEXT_SECONDARY,
            height=16,
        )
        self.lbl_canny_chevron.grid(row=0, column=1, sticky="e")

        lbl_sub_m1 = ctk.CTkLabel(
            canny_hdr,
            text="Canny · Module 1",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            anchor="w",
            height=14,
        )
        lbl_sub_m1.grid(row=1, column=0, columnspan=2, sticky="w", pady=(1, 0))

        for w in (canny_hdr, lbl_adv, self.lbl_canny_chevron, lbl_sub_m1):
            w.bind("<Button-1>", self.toggle_canny_section)

        self.canny_controls_frame = ctk.CTkFrame(inner, fg_color="transparent")
        self.canny_controls_frame.pack(fill="x", pady=(6, 4))

        self.chk_auto_canny = ctk.CTkCheckBox(
            self.canny_controls_frame,
            text="Auto-Canny (Median)",
            variable=self.var_auto_canny,
            command=self.on_canny_param_change,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            text_color=TEXT_PRIMARY,
            fg_color=PRIMARY,
            hover_color=PRIMARY_HOVER,
            border_color=BORDER_STRONG,
            checkbox_width=16,
            checkbox_height=16,
            corner_radius=4,
        )
        self.chk_auto_canny.pack(anchor="w", pady=(0, 8))

        # 2 Hộp tăng giảm Low (50) và High (150) đúng chuẩn thiết kế
        lh_grid = ctk.CTkFrame(self.canny_controls_frame, fg_color="transparent")
        lh_grid.pack(fill="x")
        lh_grid.grid_columnconfigure(0, weight=1, uniform="lh_box")
        lh_grid.grid_columnconfigure(1, weight=1, uniform="lh_box")

        # Hộp Low
        low_box = ctk.CTkFrame(
            lh_grid,
            fg_color=CARD_SUB,
            corner_radius=8,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        low_box.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        ctk.CTkLabel(
            low_box,
            text="Low",
            font=ctk.CTkFont(family=FONT_FAMILY, size=10),
            text_color=TEXT_MUTED,
            anchor="w",
            height=13,
        ).pack(anchor="w", padx=9, pady=(5, 0))

        low_val_row = ctk.CTkFrame(low_box, fg_color="transparent")
        low_val_row.pack(fill="x", padx=9, pady=(0, 5))

        self.lbl_canny_low = ctk.CTkLabel(
            low_val_row,
            text="50",
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
            height=18,
        )
        self.lbl_canny_low.pack(side="left")

        self.btn_low_plus = ctk.CTkButton(
            low_val_row,
            text="+",
            width=22,
            height=20,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BORDER_COLOR,
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=lambda: self.step_canny_low(5),
        )
        self.btn_low_plus.pack(side="right")

        self.btn_low_minus = ctk.CTkButton(
            low_val_row,
            text="−",
            width=22,
            height=20,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BORDER_COLOR,
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=lambda: self.step_canny_low(-5),
        )
        self.btn_low_minus.pack(side="right", padx=(0, 1))

        # Hộp High
        high_box = ctk.CTkFrame(
            lh_grid,
            fg_color=CARD_SUB,
            corner_radius=8,
            border_width=1,
            border_color=BORDER_COLOR,
        )
        high_box.grid(row=0, column=1, padx=(4, 0), sticky="ew")

        ctk.CTkLabel(
            high_box,
            text="High",
            font=ctk.CTkFont(family=FONT_FAMILY, size=10),
            text_color=TEXT_MUTED,
            anchor="w",
            height=13,
        ).pack(anchor="w", padx=9, pady=(5, 0))

        high_val_row = ctk.CTkFrame(high_box, fg_color="transparent")
        high_val_row.pack(fill="x", padx=9, pady=(0, 5))

        self.lbl_canny_high = ctk.CTkLabel(
            high_val_row,
            text="150",
            font=ctk.CTkFont(family=FONT_FAMILY, size=13, weight="bold"),
            text_color=TEXT_PRIMARY,
            height=18,
        )
        self.lbl_canny_high.pack(side="left")

        self.btn_high_plus = ctk.CTkButton(
            high_val_row,
            text="+",
            width=22,
            height=20,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BORDER_COLOR,
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=lambda: self.step_canny_high(5),
        )
        self.btn_high_plus.pack(side="right")

        self.btn_high_minus = ctk.CTkButton(
            high_val_row,
            text="−",
            width=22,
            height=20,
            corner_radius=5,
            fg_color="transparent",
            hover_color=BORDER_COLOR,
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family=FONT_FAMILY, size=12, weight="bold"),
            command=lambda: self.step_canny_high(-5),
        )
        self.btn_high_minus.pack(side="right", padx=(0, 1))

        # Dòng cam kết bảo mật ở đáy Sidebar
        privacy_bottom = ctk.CTkFrame(inner, fg_color="transparent")
        privacy_bottom.pack(side="bottom", fill="x", pady=(6, 0))

        ctk.CTkLabel(
            privacy_bottom,
            text="Không cần tải ảnh lên máy chủ",
            image=self.icons["lock"],
            compound="left",
            padx=6,
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
            anchor="w",
        ).pack(anchor="w")

    # --------------------------------------------------------
    # HÀNG 3: THANH TRẠNG THÁI DƯỚI CÙNG (BOTTOM STATUS BAR)
    # --------------------------------------------------------
    def _build_bottom_statusbar(self):
        footer = ctk.CTkFrame(
            self,
            fg_color=CARD_BG,
            corner_radius=0,
            height=34,
        )
        footer.grid(row=3, column=0, sticky="ew")
        footer.grid_columnconfigure(1, weight=1)

        ctk.CTkFrame(footer, fg_color=BORDER_COLOR, height=1).grid(
            row=0, column=0, columnspan=3, sticky="ew"
        )

        left_status = ctk.CTkFrame(footer, fg_color="transparent")
        left_status.grid(row=1, column=0, padx=24, pady=5, sticky="w")

        self.lbl_status_dot = ctk.CTkLabel(
            left_status,
            text="●",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=SUCCESS_GREEN,
        )
        self.lbl_status_dot.pack(side="left", padx=(0, 6))

        self.status_label = ctk.CTkLabel(
            left_status,
            text="Sẵn sàng quét",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_SECONDARY,
        )
        self.status_label.pack(side="left", padx=(0, 22))

        ctk.CTkLabel(
            left_status,
            text="4 mô-đun đã kết nối",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
        ).pack(side="left")

        right_modules = ctk.CTkLabel(
            footer,
            text="Canny   /   Homography   /   ORB + RANSAC   /   Image Enhancer",
            font=ctk.CTkFont(family=FONT_FAMILY, size=11),
            text_color=TEXT_MUTED,
        )
        right_modules.grid(row=1, column=2, padx=24, pady=5, sticky="e")

    # ========================================================
    # 6. CẬP NHẬT TRẠNG THÁI, STEPPER, TAB & THẺ CHẾ ĐỘ SCAN
    # ========================================================

    def set_status(self, message: str, error: bool = False):
        self.status_label.configure(
            text=message,
            text_color=DANGER_RED if error else TEXT_SECONDARY,
        )
        self.lbl_status_dot.configure(
            text_color=DANGER_RED if error else SUCCESS_GREEN
        )

    def update_stepper(self):
        has_original = self.original_image is not None
        has_scan = self.scanned_image is not None

        if has_scan:
            active_step = 3
        elif has_original:
            active_step = 2
        else:
            active_step = 1

        for num in (1, 2, 3):
            is_active_or_done = num <= active_step
            self.step_circles[num].configure(
                fg_color=PRIMARY if is_active_or_done else SURFACE_MUTED,
                text_color="#FFFFFF" if is_active_or_done else TEXT_SECONDARY,
            )
            self.step_titles[num].configure(
                text_color=TEXT_PRIMARY if is_active_or_done else TEXT_SECONDARY,
            )

    def update_mode_card_styles(self):
        current = self.var_scan_mode.get()
        for mode_name, (card, lbl_name, lbl_check, lbl_desc) in self.mode_cards.items():
            selected = mode_name == current
            card.configure(
                fg_color=PRIMARY_LIGHT if selected else CARD_BG,
                border_color=PRIMARY_BORDER if selected else BORDER_COLOR,
                border_width=1,
            )
            lbl_name.configure(text_color=PRIMARY if selected else TEXT_PRIMARY)
            lbl_check.configure(image=self.icons["check"] if selected else "")
            lbl_desc.configure(text_color=PRIMARY if selected else TEXT_MUTED)

    def select_scan_mode(self, mode_name: str):
        if self.var_scan_mode.get() == mode_name:
            return
        self.var_scan_mode.set(mode_name)
        self.update_mode_card_styles()
        self.on_scan_mode_change()

    def switch_scan_tab(self, tab_key: str):
        if self.active_scan_tab == tab_key:
            return
        self.active_scan_tab = tab_key
        self.update_scan_tab_styles()
        self.refresh_active_scan_panel()

    def update_scan_tab_styles(self):
        is_res = self.active_scan_tab == "result"
        self.btn_tab_result.configure(
            fg_color=CARD_BG if is_res else "transparent",
            text_color=PRIMARY if is_res else TEXT_SECONDARY,
        )
        self.btn_tab_canny.configure(
            fg_color=CARD_BG if not is_res else "transparent",
            text_color=PRIMARY if not is_res else TEXT_SECONDARY,
        )

    def refresh_active_scan_panel(self):
        if self.active_scan_tab == "result":
            if self.scanned_image is not None:
                self.display_image("scanned", self.scanned_image)
            else:
                self.clear_panel("scanned")
        else:
            if self.canny_image is not None:
                self.display_image("scanned", self.canny_image)
            elif self.original_image is not None:
                self.refresh_canny_from_sliders()
            else:
                self.clear_panel("scanned")

    def toggle_canny_section(self, _event=None):
        self.canny_section_expanded = not self.canny_section_expanded
        if self.canny_section_expanded:
            self.canny_controls_frame.pack(fill="x", pady=(6, 4))
            self.lbl_canny_chevron.configure(text="⌄")
        else:
            self.canny_controls_frame.pack_forget()
            self.lbl_canny_chevron.configure(text="›")

    def update_buttons(self):
        has_original = self.original_image is not None
        has_scan = self.scanned_image is not None

        if has_original:
            self.btn_change_img_small.pack(side="left", padx=(0, 8))
        else:
            self.btn_change_img_small.pack_forget()

        if has_scan:
            self.lbl_scan_badge.configure(
                text="Đã xử lý",
                fg_color=SUCCESS_BG,
                text_color=SUCCESS_TEXT,
            )
        else:
            self.lbl_scan_badge.configure(
                text="Chưa xử lý",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_MUTED,
            )

        self.update_stepper()

        if self.processing:
            for btn in (
                self.btn_open,
                self.btn_process,
                self.btn_manual,
                self.btn_rotate_left,
                self.btn_rotate_right,
                self.btn_ref_orb,
                self.btn_save,
                self.btn_export_pdf,
                self.btn_reset,
            ):
                btn.configure(state="disabled")
            return

        self.btn_open.configure(state="normal")
        self.btn_ref_orb.configure(state="normal")
        self.btn_reset.configure(state="normal")

        if has_original:
            self.btn_process.configure(
                state="normal",
                fg_color=PRIMARY,
                text_color="#FFFFFF",
                image=self.icons["sparkle_white"],
            )
            self.btn_manual.configure(
                state="normal",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_PRIMARY,
                image=self.icons["corners_normal"],
            )
        else:
            self.btn_process.configure(
                state="disabled",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
                image=self.icons["sparkle_disabled"],
            )
            self.btn_manual.configure(
                state="disabled",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
                image=self.icons["corners_disabled"],
            )

        if has_scan:
            self.btn_rotate_left.configure(
                state="normal",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_PRIMARY,
                image=self.icons["rot_l_normal"],
            )
            self.btn_rotate_right.configure(
                state="normal",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_PRIMARY,
                image=self.icons["rot_r_normal"],
            )
            self.btn_save.configure(
                state="normal",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_PRIMARY,
                image=self.icons["save_normal"],
            )
            self.btn_add_page.configure(
                state="normal",
                text=f"+ Ghép trang ({len(self.pdf_pages_queue)})",
                fg_color=PRIMARY_LIGHT if self.pdf_pages_queue else SURFACE_MUTED,
                text_color=PRIMARY if self.pdf_pages_queue else TEXT_PRIMARY,
            )
        else:
            self.btn_rotate_left.configure(
                state="disabled",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
                image=self.icons["rot_l_disabled"],
            )
            self.btn_rotate_right.configure(
                state="disabled",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
                image=self.icons["rot_r_disabled"],
            )
            self.btn_save.configure(
                state="disabled",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
                image=self.icons["save_disabled"],
            )
            self.btn_add_page.configure(
                state="disabled",
                text=f"+ Ghép trang ({len(self.pdf_pages_queue)})",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
            )

        if has_scan or len(self.pdf_pages_queue) > 0:
            pdf_lbl = f"Xuất PDF ({len(self.pdf_pages_queue)} trang)" if self.pdf_pages_queue else "Xuất PDF"
            self.btn_export_pdf.configure(
                state="normal",
                text=pdf_lbl,
                fg_color=PRIMARY,
                text_color="#FFFFFF",
                image=self.icons["pdf_white"],
            )
        else:
            self.btn_export_pdf.configure(
                state="disabled",
                text="Xuất PDF",
                fg_color=SURFACE_MUTED,
                text_color=TEXT_DISABLED,
                image=self.icons["pdf_disabled"],
            )

    # ========================================================
    # 7. XỬ LÝ SỰ KIỆN THANH TRƯỢT & NÚT TĂNG GIẢM CANNY
    # ========================================================

    def step_canny_low(self, delta: int):
        if self.var_auto_canny.get():
            return
        low = int(np.clip(self.var_canny_low.get() + delta, 10, 240))
        high = self.var_canny_high.get()
        if low >= high:
            high = min(255, low + 10)
            self.var_canny_high.set(high)
            self.lbl_canny_high.configure(text=str(high))
        self.var_canny_low.set(low)
        self.lbl_canny_low.configure(text=str(low))
        self.on_canny_param_change()

    def step_canny_high(self, delta: int):
        if self.var_auto_canny.get():
            return
        high = int(np.clip(self.var_canny_high.get() + delta, 20, 255))
        low = self.var_canny_low.get()
        if high <= low:
            low = max(10, high - 10)
            self.var_canny_low.set(low)
            self.lbl_canny_low.configure(text=str(low))
        self.var_canny_high.set(high)
        self.lbl_canny_high.configure(text=str(high))
        self.on_canny_param_change()

    def on_canny_param_change(self):
        auto_mode = self.var_auto_canny.get()
        btn_state = "disabled" if auto_mode else "normal"
        for btn in (self.btn_low_minus, self.btn_low_plus, self.btn_high_minus, self.btn_high_plus):
            btn.configure(state=btn_state)

        if self.original_image is None or self.processing:
            return

        if self.canny_slider_job is not None:
            try:
                self.after_cancel(self.canny_slider_job)
            except tk.TclError:
                pass

        self.canny_slider_job = self.after(80, self.refresh_canny_from_sliders)

    def refresh_canny_from_sliders(self):
        self.canny_slider_job = None
        if self.original_image is None:
            return

        try:
            self.canny_image = compute_canny_preview(
                self.original_image,
                low_threshold=self.var_canny_low.get(),
                high_threshold=self.var_canny_high.get(),
                use_auto_canny=self.var_auto_canny.get(),
            )
            if self.active_scan_tab == "canny":
                self.display_image("scanned", self.canny_image)
        except Exception:
            traceback.print_exc()

    def on_sharpen_slide(self, value):
        strength = round(float(value), 1)
        self.var_sharpen.set(strength)
        self.lbl_sharpen.configure(text=f"{strength:.1f}")
        self.schedule_enhancement_update()

    def on_block_slide(self, value):
        block = int(round(value))
        if block % 2 == 0:
            block += 1
        self.var_block_size.set(block)
        self.lbl_block.configure(text=str(block))
        self.schedule_enhancement_update()

    def on_const_c_slide(self, value):
        c_val = int(round(value))
        self.var_const_c.set(float(c_val))
        self.lbl_const_c.configure(text=str(c_val))
        self.schedule_enhancement_update()

    def on_scan_mode_change(self, _value=None):
        self.schedule_enhancement_update()

    def schedule_enhancement_update(self):
        if self.warped_base_image is None or self.processing:
            return

        if self.enhance_slider_job is not None:
            try:
                self.after_cancel(self.enhance_slider_job)
            except tk.TclError:
                pass

        self.enhance_slider_job = self.after(65, self.apply_module4_mode)

    def apply_module4_mode(self):
        """
        Áp dụng các hàm trong Module 4 (`image_enhancer.py`) lên ảnh đã nắn phẳng
        theo chế độ và tham số thanh trượt hiện tại.
        """
        self.enhance_slider_job = None
        if self.warped_base_image is None:
            return

        mode = self.var_scan_mode.get()
        strength = float(self.var_sharpen.get())
        block_size = int(self.var_block_size.get())
        if block_size % 2 == 0:
            block_size += 1
        const_c = float(self.var_const_c.get())

        try:
            if mode == "Màu gốc":
                self.scanned_image = self.warped_base_image.copy()
            elif mode == "Khử bóng":
                self.scanned_image = correct_illumination(
                    self.warped_base_image,
                    sigma=25.0,
                )
            elif mode == "Làm nét":
                corrected = correct_illumination(
                    self.warped_base_image,
                    sigma=25.0,
                )
                self.scanned_image = sharpen_text(
                    corrected,
                    strength=strength,
                )
            else:  # "Đen trắng" (Adaptive Binary)
                _, _, binary = enhance_document(
                    self.warped_base_image,
                    sigma=25.0,
                    sharpen_strength=strength,
                    block_size=block_size,
                    C=const_c,
                )
                self.scanned_image = binary

            self.refresh_active_scan_panel()
            self.update_buttons()
        except Exception as error:
            traceback.print_exc()
            self.set_status(f"Lỗi Module 4: {error}", error=True)

    # ========================================================
    # 8. CHỌN ẢNH GỐC & ẢNH MẪU ORB (MODULE 3)
    # ========================================================

    def _on_orig_canvas_click(self, _event=None):
        if self.original_image is None and not self.processing:
            self.choose_image()

    def choose_image(self):
        if self.processing:
            return

        path = filedialog.askopenfilename(
            parent=self,
            title="Chọn ảnh tài liệu cần quét",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        try:
            with Image.open(path) as opened:
                pil_image = ImageOps.exif_transpose(opened).convert("RGB")

            rgb = np.array(pil_image)
            self.original_image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            self.image_path = path

            self.detected_points = None
            self.canny_image = compute_canny_preview(
                self.original_image,
                low_threshold=self.var_canny_low.get(),
                high_threshold=self.var_canny_high.get(),
                use_auto_canny=self.var_auto_canny.get(),
            )
            self.warped_base_image = None
            self.scanned_image = None

            self.clear_panel("scanned")
            self.display_image("original", self.original_image)
            if self.active_scan_tab == "canny":
                self.display_image("scanned", self.canny_image)

            self.set_status(
                f"Đã tải ảnh: {os.path.basename(path)} — Nhấn “Quét tự động” để xử lý"
            )
            self.update_buttons()
        except Exception as error:
            traceback.print_exc()
            messagebox.showerror("Lỗi mở ảnh", str(error), parent=self)
            self.set_status("Không thể mở ảnh.", error=True)

    def choose_reference_image(self):
        """
        Tùy chọn nạp ảnh mẫu chuẩn (Reference Image) cho Module 3 (ORB + Hamming + RANSAC).
        """
        if self.processing:
            return

        if self.ref_image is not None:
            clear_ref = messagebox.askyesno(
                "Ảnh mẫu ORB (Module 3)",
                f"Đang sử dụng ảnh mẫu ORB: {os.path.basename(self.ref_image_path)}\n\n"
                "Bạn có muốn xóa ảnh mẫu này để quay về chế độ Deskew tự động không?\n"
                "(Chọn 'No' để chọn một ảnh mẫu khác)",
                parent=self,
            )
            if clear_ref:
                self.ref_image = None
                self.ref_image_path = None
                self.btn_ref_orb.configure(
                    text="Ảnh mẫu",
                    image=self.icons["image"],
                    fg_color=CARD_BG,
                    border_color=BORDER_COLOR,
                    text_color=TEXT_PRIMARY,
                )
                self.set_status("Module 3: Đã chuyển về chế độ Deskew tự động.")
                return

        tpl_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "templates")
        init_dir = tpl_dir if os.path.exists(tpl_dir) else None
        path = filedialog.askopenfilename(
            parent=self,
            title="Chọn ảnh mẫu chuẩn 0° cho đối sánh ORB + RANSAC (Module 3)",
            initialdir=init_dir,
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.webp *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        try:
            with Image.open(path) as opened:
                pil_ref = ImageOps.exif_transpose(opened).convert("RGB")
            self.ref_image = cv2.cvtColor(np.array(pil_ref), cv2.COLOR_RGB2BGR)
            self.ref_image_path = path
            short_name = os.path.basename(path)
            if len(short_name) > 10:
                short_name = short_name[:9] + "…"
            self.btn_ref_orb.configure(
                text=short_name,
                image=self.icons["image_blue"],
                fg_color=PRIMARY_LIGHT,
                border_color=PRIMARY_BORDER,
                text_color=PRIMARY,
            )
            self.set_status(
                f"Đã nạp ảnh mẫu ORB + RANSAC: {os.path.basename(path)}"
            )
        except Exception as error:
            traceback.print_exc()
            messagebox.showerror("Lỗi mở ảnh mẫu ORB", str(error), parent=self)

    # ========================================================
    # 9. QUÉT TỰ ĐỘNG TOÀN DIỆN (MODULE 1 -> 2 -> 3 -> 4)
    # ========================================================

    def _run_module3_orientation(self, warped_img: np.ndarray):
        if not self.var_enable_m3.get():
            return warped_img, "Tắt xoay hướng"

        if self.ref_image is not None:
            matrix, angle, success = self.orientation_corrector.estimate_affine_matrix(
                warped_img, self.ref_image
            )
            if success:
                oriented = self.orientation_corrector.process(warped_img, self.ref_image)
                return oriented, f"ORB+RANSAC ({angle:+.1f}°)"

        deskewed, angle = self.orientation_corrector.deskew_standalone(warped_img)
        oriented = self.orientation_corrector.rotate_fallback(deskewed)
        return oriented, f"Deskew ({angle:+.1f}°)"

    def process_image(self):
        if self.original_image is None or self.processing:
            return

        self.processing = True
        self.update_buttons()
        self.set_status("Đang chạy Pipeline Module 1 → Module 2 → Module 3 → Module 4...")

        self.process_job = self.after(40, self.run_processing)

    def run_processing(self):
        self.process_job = None

        try:
            canny, warped, points, method = detect_document(
                self.original_image,
                low_threshold=self.var_canny_low.get(),
                high_threshold=self.var_canny_high.get(),
                use_auto_canny=self.var_auto_canny.get(),
            )

            self.canny_image = canny
            self.detected_points = points

            if warped is None or points is None:
                self.warped_base_image = None
                self.scanned_image = None
                self.display_image("original", self.original_image)
                self.refresh_active_scan_panel()

                self.set_status(
                    "Không tự động tìm thấy đủ 4 góc — Hãy nhấn “Chọn 4 góc”",
                    error=True,
                )
                messagebox.showwarning(
                    "Không tìm thấy tài liệu",
                    (
                        "Thuật toán chưa tìm được 4 góc tài liệu tự động.\n\n"
                        "Bạn hãy nhấn nút “Chọn 4 góc” hoặc điều chỉnh ngưỡng Canny."
                    ),
                    parent=self,
                )
                return

            overlay_orig = draw_detected_quad_overlay(self.original_image, points)
            self.display_image("original", overlay_orig)

            oriented_img, m3_info = self._run_module3_orientation(warped)
            self.warped_base_image = oriented_img

            self.apply_module4_mode()

            self.set_status(
                f"Hoàn tất quét · {m3_info} · Chế độ: {self.var_scan_mode.get()}"
            )

        except Exception as error:
            traceback.print_exc()
            self.canny_image = None
            self.warped_base_image = None
            self.scanned_image = None

            self.clear_panel("scanned")
            self.set_status("Xử lý ảnh thất bại.", error=True)
            messagebox.showerror("Lỗi xử lý ảnh", str(error), parent=self)

        finally:
            self.processing = False
            self.update_buttons()

    # ========================================================
    # 10. CHỌN 4 GÓC THỦ CÔNG & XEM PHÓNG TO
    # ========================================================

    def manual_select(self):
        if self.original_image is None or self.processing:
            return

        ManualCornerDialog(
            self,
            self.original_image,
            self.apply_manual_points,
        )

    def apply_manual_points(self, points):
        try:
            self.detected_points = points
            overlay_orig = draw_detected_quad_overlay(self.original_image, points)
            self.display_image("original", overlay_orig)

            warped = warp_document(self.original_image, points)
            oriented_img, m3_info = self._run_module3_orientation(warped)
            self.warped_base_image = oriented_img

            if self.canny_image is None:
                self.canny_image = compute_canny_preview(
                    self.original_image,
                    low_threshold=self.var_canny_low.get(),
                    high_threshold=self.var_canny_high.get(),
                    use_auto_canny=self.var_auto_canny.get(),
                )

            self.apply_module4_mode()
            self.set_status(
                f"Đã làm phẳng theo 4 góc thủ công · {m3_info} · {self.var_scan_mode.get()}"
            )
            self.update_buttons()

        except Exception as error:
            traceback.print_exc()
            self.set_status("Làm phẳng thủ công thất bại.", error=True)
            messagebox.showerror("Lỗi nắn phẳng", str(error), parent=self)

    def open_fullscreen_preview(self):
        target_img = (
            self.canny_image
            if self.active_scan_tab == "canny" and self.canny_image is not None
            else self.scanned_image
        )
        if target_img is None:
            messagebox.showinfo(
                "Thông báo",
                "Chưa có bản scan để phóng to.",
                parent=self,
            )
            return
        title_str = "Biên Canny (Module 1)" if self.active_scan_tab == "canny" else f"Bản scan ({self.var_scan_mode.get()})"
        FullscreenPreviewDialog(self, target_img, title_str=title_str)

    # ========================================================
    # 11. XOAY ẢNH SCAN TRÁI / PHẢI 90 ĐỘ
    # ========================================================

    def rotate_left(self):
        if self.warped_base_image is None:
            return

        self.warped_base_image = cv2.rotate(
            self.warped_base_image,
            cv2.ROTATE_90_COUNTERCLOCKWISE,
        )
        self.apply_module4_mode()
        self.set_status("Đã xoay bản scan sang trái 90°.")

    def rotate_right(self):
        if self.warped_base_image is None:
            return

        self.warped_base_image = cv2.rotate(
            self.warped_base_image,
            cv2.ROTATE_90_CLOCKWISE,
        )
        self.apply_module4_mode()
        self.set_status("Đã xoay bản scan sang phải 90°.")

    # ========================================================
    # 12. HIỂN THỊ ẢNH & KHUNG VIỀN ĐỨT NÉT TRÊN CANVAS
    # ========================================================

    def display_image(self, key: str, image: np.ndarray):
        if image is None:
            self.clear_panel(key)
            return

        if image.ndim == 2:
            pil = Image.fromarray(image).convert("RGB")
        elif image.ndim == 3 and image.shape[2] == 3:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
        elif image.ndim == 3 and image.shape[2] == 4:
            rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
            pil = Image.fromarray(rgba)
        else:
            raise ValueError("Định dạng ảnh không hỗ trợ.")

        pil.thumbnail(MAX_PREVIEW, Image.Resampling.LANCZOS)
        self.preview_images[key] = pil

        if key == "original":
            self.orig_empty_overlay.place_forget()
            self.canvases["original"].configure(cursor="arrow")
        elif key == "scanned":
            self.scan_empty_overlay.place_forget()

        self.schedule_refresh(key)

    def schedule_refresh(self, key: str):
        if self.is_closing:
            return

        previous_job = self.resize_jobs.pop(key, None)
        if previous_job is not None:
            try:
                self.after_cancel(previous_job)
            except tk.TclError:
                pass

        self.resize_jobs[key] = self.after(
            50,
            lambda k=key: self.refresh_image(k),
        )

    def refresh_image(self, key: str):
        self.resize_jobs.pop(key, None)
        if self.is_closing:
            return

        if key not in self.preview_images:
            self.draw_placeholder(key)
            return

        canvas = self.canvases[key]
        if not canvas.winfo_exists():
            return

        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw < 30 or ch < 30:
            return

        preview = self.preview_images[key].copy()
        preview.thumbnail(
            (max(cw - 20, 1), max(ch - 20, 1)),
            Image.Resampling.LANCZOS,
        )

        photo = ImageTk.PhotoImage(preview, master=self)
        canvas.delete("all")
        canvas.create_image(
            cw // 2,
            ch // 2,
            image=photo,
            anchor="center",
        )
        self.photo_refs[key] = photo

    def draw_placeholder(self, key: str):
        canvas = self.canvases[key]
        if not canvas.winfo_exists():
            return

        canvas.delete("all")
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()

        if key == "original":
            if cw > 40 and ch > 40:
                pad = 2
                canvas.create_rectangle(
                    pad,
                    pad,
                    cw - pad,
                    ch - pad,
                    outline=DASH_COLOR,
                    width=1,
                    dash=(5, 4),
                )
            self.orig_empty_overlay.place(relx=0.5, rely=0.5, anchor="center")
            canvas.configure(cursor="hand2")
        elif key == "scanned":
            self.scan_empty_overlay.place(relx=0.5, rely=0.5, anchor="center")

    def clear_panel(self, key: str):
        job = self.resize_jobs.pop(key, None)
        if job is not None:
            try:
                self.after_cancel(job)
            except tk.TclError:
                pass

        self.preview_images.pop(key, None)
        canvas = self.canvases[key]
        canvas.delete("all")
        self.photo_refs.pop(key, None)
        self.draw_placeholder(key)

    # ========================================================
    # 13. LƯU BẢN SCAN (PNG/JPG/PDF) & XUẤT SEARCHABLE PDF A4
    # ========================================================

    def add_page_to_pdf_queue(self):
        """
        Thêm bản scan hiện tại vào danh sách ghép trang PDF (Multi-page Searchable PDF).
        """
        if self.scanned_image is None:
            return
        base_copy = self.warped_base_image.copy() if self.warped_base_image is not None else self.scanned_image.copy()
        self.pdf_pages_queue.append((self.scanned_image.copy(), base_copy))
        n_pages = len(self.pdf_pages_queue)
        self.update_buttons()
        self.set_status(
            f"Đã thêm Trang {n_pages} vào bộ ghép PDF — Bạn có thể chọn ảnh tiếp theo hoặc nhấn “Xuất PDF ({n_pages} trang)”"
        )

    def export_pdf_file(self):
        """
        Xuất bản scan hiện tại hoặc toàn bộ danh sách trang đã ghép ra file Multi-page Searchable PDF chuẩn A4 (300 DPI + OCR).
        """
        if self.scanned_image is None and not self.pdf_pages_queue:
            messagebox.showwarning(
                "Thông báo",
                "Chưa có bản scan để xuất PDF.",
                parent=self,
            )
            return

        if self.pdf_pages_queue:
            pages_to_export = [item[0] for item in self.pdf_pages_queue]
            ocr_sources = [item[1] for item in self.pdf_pages_queue]
        else:
            pages_to_export = [self.scanned_image]
            ocr_sources = [self.warped_base_image]

        n_export = len(pages_to_export)
        default_stem = f"document_scan_{n_export}pages_A4" if n_export > 1 else "document_scan_A4"
        if self.image_path and n_export == 1:
            default_stem = os.path.splitext(os.path.basename(self.image_path))[0] + "_scan_A4"

        path = filedialog.asksaveasfilename(
            parent=self,
            title=f"Xuất Searchable PDF chuẩn A4 ({n_export} trang - 300 DPI + OCR)",
            defaultextension=".pdf",
            initialfile=f"{default_stem}.pdf",
            filetypes=[("Searchable PDF Document (A4 - 300 DPI + OCR)", "*.pdf")],
        )
        if not path:
            return

        try:
            self.set_status(
                f"Đang nhận dạng OCR (Việt + Anh) và đóng gói {n_export} trang Searchable PDF chuẩn A4..."
            )
            self.update_idletasks()
            pdf_info = export_images_to_multipage_a4_pdf(
                pages_to_export,
                path,
                ocr_source_images=ocr_sources,
                enable_ocr=True,
            )
            w_cnt = pdf_info.get("word_count", 0)
            l_cnt = pdf_info.get("line_count", 0)
            p_cnt = pdf_info.get("page_count", n_export)
            preview_txt = (pdf_info.get("text", "") or "").strip()
            if len(preview_txt) > 220:
                preview_txt = preview_txt[:220] + "..."

            if self.pdf_pages_queue:
                self.pdf_pages_queue.clear()
                self.update_buttons()

            self.set_status(
                f"Đã xuất Searchable PDF A4 ({p_cnt} trang · 300 DPI) · OCR: {w_cnt} từ / {l_cnt} dòng"
            )
            ocr_summary = (
                f"• Số trang PDF A4: {p_cnt} trang (300 DPI)\n"
                f"• Lớp văn bản OCR ẩn: {w_cnt} từ ({l_cnt} dòng) — Bôi đen, Copy (Ctrl+C) & Tìm kiếm (Ctrl+F) được ngay!\n"
                f"• Trích đoạn nhận dạng:\n\"{preview_txt}\""
                if w_cnt > 0
                else f"• Số trang PDF A4: {p_cnt} trang (Trang không chứa văn bản hoặc chỉ chứa hình vẽ)."
            )
            messagebox.showinfo(
                "Xuất Searchable PDF thành công",
                f"Đã xuất {p_cnt} trang bản scan ra Searchable PDF chuẩn A4 (300 DPI) thành công!\n\n"
                f"Đường dẫn: {path}\n\n{ocr_summary}",
                parent=self,
            )
        except Exception as error:
            traceback.print_exc()
            self.set_status("Xuất file PDF thất bại.", error=True)
            messagebox.showerror("Lỗi xuất PDF", str(error), parent=self)

    def save_image(self):
        """
        Lưu bản scan ra định dạng ảnh PNG, JPEG hoặc tài liệu Searchable PDF chuẩn A4.
        """
        if self.scanned_image is None:
            messagebox.showwarning(
                "Thông báo",
                "Chưa có bản scan để lưu.",
                parent=self,
            )
            return

        default_stem = "document_scan"
        if self.image_path:
            default_stem = os.path.splitext(os.path.basename(self.image_path))[0] + "_scan"

        path = filedialog.asksaveasfilename(
            parent=self,
            title="Lưu bản scan",
            defaultextension=".png",
            initialfile=f"{default_stem}.png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg"),
                ("Searchable PDF Document (A4 + OCR)", "*.pdf"),
            ],
        )

        if not path:
            return

        try:
            extension = os.path.splitext(path)[1].lower()

            if extension == ".pdf":
                self.set_status("Đang nhận dạng văn bản OCR (Việt + Anh) và tạo Searchable PDF chuẩn A4...")
                self.update_idletasks()
                pdf_info = export_image_to_a4_pdf(
                    self.scanned_image,
                    path,
                    ocr_source_image=self.warped_base_image,
                    enable_ocr=True,
                )
                w_cnt = pdf_info.get("word_count", 0)
                l_cnt = pdf_info.get("line_count", 0)
                self.set_status(
                    f"Đã xuất Searchable PDF A4 · OCR: {w_cnt} từ / {l_cnt} dòng"
                )
                messagebox.showinfo(
                    "Thành công",
                    f"Đã lưu Searchable PDF chuẩn A4 thành công!\n"
                    f"(Đã nhúng {w_cnt} từ / {l_cnt} dòng văn bản OCR ẩn hỗ trợ bôi đen & Ctrl+F)\n\n{path}",
                    parent=self,
                )
                return

            if extension not in (".png", ".jpg", ".jpeg", ".webp"):
                raise ValueError("Định dạng lưu không hợp lệ (chỉ hỗ trợ .png, .jpg, .webp, .pdf).")

            success, encoded = cv2.imencode(extension, self.scanned_image)
            if not success:
                raise ValueError("Không thể mã hóa bản scan.")

            encoded.tofile(path)
            self.set_status(f"Đã lưu ảnh bản scan: {os.path.basename(path)}")
            messagebox.showinfo(
                "Thành công",
                f"Đã lưu bản scan thành công!\n\n{path}",
                parent=self,
            )

        except Exception as error:
            traceback.print_exc()
            self.set_status("Lưu bản scan thất bại.", error=True)
            messagebox.showerror("Lỗi lưu ảnh", str(error), parent=self)

    # ========================================================
    # 14. LÀM MỚI & ĐÓNG ỨNG DỤNG
    # ========================================================

    def reset_images(self):
        if self.processing:
            return

        self.original_image = None
        self.detected_points = None
        self.canny_image = None
        self.warped_base_image = None
        self.scanned_image = None
        self.image_path = None

        self.clear_panel("original")
        self.clear_panel("scanned")
        self.set_status("Sẵn sàng quét")
        self.update_buttons()

    def on_close(self):
        self.is_closing = True

        for job in (
            self.process_job,
            self.canny_slider_job,
            self.enhance_slider_job,
            *self.resize_jobs.values(),
        ):
            if job is not None:
                try:
                    self.after_cancel(job)
                except tk.TclError:
                    pass

        self.resize_jobs.clear()
        self.destroy()


def main():
    app = DocumentScannerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
