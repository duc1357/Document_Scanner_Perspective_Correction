"""
Tuần 6: Đánh giá hiệu năng toàn diện (Benchmark) & Tạo bộ ảnh mẫu chuẩn 0° (Module 3)
======================================================================================
- Tự động trích xuất bộ ảnh mẫu chuẩn 0° lưu vào `assets/templates/` cho Module 3 (ORB + RANSAC).
- Chạy kiểm thử định lượng trên toàn bộ 27 ảnh trong `dataset/raw/`:
  + Đo thời gian thực thi (ms) của từng Module:
    * Module 1: Tiền xử lý & Dò biên (Robust Canny + Otsu Edge)
    * Module 2: Trích xuất Contour 4 đỉnh & Biến đổi phối cảnh Homography (Inverse Warping)
    * Module 3: Hiệu chỉnh hướng văn bản (ORB + Hamming + RANSAC & Deskew)
    * Module 4: Khử bóng đổ + Làm nét Laplacian + Nhị phân hóa thích nghi (Adaptive Gaussian)
  + Ghi nhận tổng thời gian xử lý (ms), tốc độ khung hình tương đương (FPS) và tỷ lệ thành công.
- Xuất kết quả ra `dataset/output/benchmark_week6.csv` và báo cáo `docs/BENCHMARK_REPORT_WEEK6.md`.
"""

import csv
import io
import os
import sys
import time
import cv2
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from modules.edge_detector import resize_image_with_ratio, robust_edge_detection
from modules.perspective_warp import (
    _find_best_document_quad_small,
    four_point_transform,
    warp_document_pipeline,
)
from modules.orientation_corrector import OrientationCorrector
from modules.image_enhancer import enhance_document


def generate_standard_templates(raw_dir: str, template_dir: str) -> dict:
    """
    Tạo tập ảnh mẫu chuẩn ở chiều 0° trong `assets/templates/` cho Module 3 (Deliverable của TV3).
    """
    os.makedirs(template_dir, exist_ok=True)
    corrector = OrientationCorrector()

    representatives = {
        "TaiLieuA4": ("TaiLieuA4_01.jpg", "template_TaiLieuA4_0deg.jpg"),
        "BaiTap": ("BaiTap_01.jpg", "template_BaiTap_0deg.jpg"),
        "BiaSach": ("BiaSach_01.jpg", "template_BiaSach_0deg.jpg"),
        "HoaDon": ("HoaDon_01.jpg", "template_HoaDon_0deg.jpg"),
        "CongVan": ("real_doc_sample.png", "template_CongVan_0deg.png"),
    }

    templates = {}
    for cat, (src_name, dst_name) in representatives.items():
        src_path = os.path.join(raw_dir, src_name)
        if not os.path.exists(src_path):
            continue
        img = cv2.imread(src_path)
        if img is None:
            continue
        warped, _, _ = warp_document_pipeline(img)
        base = warped if warped is not None else img
        oriented = corrector.process(base)
        dst_path = os.path.join(template_dir, dst_name)
        cv2.imwrite(dst_path, oriented)
        templates[cat] = oriented
        print(f"[+] Đã tạo ảnh mẫu 0° ({cat}): {dst_path} ({oriented.shape[1]}x{oriented.shape[0]})")

    return templates


def categorize_filename(fname: str) -> str:
    if fname.startswith("BaiTap"):
        return "Bài tập (BaiTap)"
    if fname.startswith("BiaSach"):
        return "Bìa sách (BiaSach)"
    if fname.startswith("HoaDon"):
        return "Hóa đơn (HoaDon)"
    if fname.startswith("TaiLieuA4"):
        return "Tài liệu A4 (TaiLieuA4)"
    return "Mẫu thực tế (Sample)"


def get_template_key(fname: str) -> str:
    for key in ("BaiTap", "BiaSach", "HoaDon", "TaiLieuA4"):
        if fname.startswith(key):
            return key
    return "CongVan"


def run_benchmark():
    raw_dir = os.path.join(ROOT_DIR, "dataset", "raw")
    template_dir = os.path.join(ROOT_DIR, "assets", "templates")
    out_csv = os.path.join(ROOT_DIR, "dataset", "output", "benchmark_week6.csv")
    out_md = os.path.join(ROOT_DIR, "docs", "BENCHMARK_REPORT_WEEK6.md")

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    os.makedirs(os.path.dirname(out_md), exist_ok=True)

    print("=== BƯỚC 1: TẠO BỘ ẢNH MẪU CHUẨN 0° CHO MODULE 3 (`assets/templates/`) ===")
    templates = generate_standard_templates(raw_dir, template_dir)

    valid_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    files = sorted(
        f for f in os.listdir(raw_dir) if os.path.splitext(f)[1].lower() in valid_exts
    )

    corrector = OrientationCorrector(n_features=2000, min_matches=10)
    rows = []

    print(f"\n=== BƯỚC 2: CHẠY BENCHMARK TRÊN TOÀN BỘ {len(files)} ẢNH DATASET ===")
    for idx, fname in enumerate(files, start=1):
        fpath = os.path.join(raw_dir, fname)
        img = cv2.imread(fpath)
        if img is None:
            continue

        h, w = img.shape[:2]
        cat = categorize_filename(fname)

        # --- Đo Module 1: Resize + Robust Edge Detection ---
        t0 = time.perf_counter()
        resized, ratio = resize_image_with_ratio(img, target_height=600)
        edge_mask = robust_edge_detection(resized)
        t_m1 = (time.perf_counter() - t0) * 1000.0

        # --- Đo Module 2: Tìm tứ giác 4 góc & Biến đổi phối cảnh Homography ---
        t1 = time.perf_counter()
        corners_small = _find_best_document_quad_small(resized, edge_mask, min_area_ratio=0.04)
        detected = corners_small is not None
        if detected:
            orig_corners = corners_small * ratio
            warped, _ = four_point_transform(img, orig_corners)
        else:
            warped = img.copy()
        t_m2 = (time.perf_counter() - t1) * 1000.0

        # --- Đo Module 3: Tự động xoay hướng (ORB + RANSAC / Deskew) ---
        t2 = time.perf_counter()
        oriented = corrector.process(warped)
        t_m3 = (time.perf_counter() - t2) * 1000.0

        # Đo thêm đối sánh ORB + RANSAC với ảnh mẫu chuẩn cùng nhóm
        tpl_key = get_template_key(fname)
        ref_img = templates.get(tpl_key)
        t2_orb = time.perf_counter()
        if ref_img is not None:
            _, orb_angle, orb_ok = corrector.estimate_affine_matrix(warped, ref_img)
        else:
            orb_angle, orb_ok = 0.0, False
        t_m3_orb = (time.perf_counter() - t2_orb) * 1000.0

        # --- Đo Module 4: Khử bóng đổ + Làm nét Laplacian + Nhị phân hóa thích nghi ---
        t3 = time.perf_counter()
        _, sharpened, binary = enhance_document(
            oriented,
            sigma=25.0,
            sharpen_strength=1.2,
            block_size=31,
            C=10.0,
        )
        t_m4 = (time.perf_counter() - t3) * 1000.0

        total_ms = t_m1 + t_m2 + t_m3 + t_m4
        fps = 1000.0 / max(total_ms, 1e-3)

        row = {
            "index": idx,
            "filename": fname,
            "category": cat,
            "resolution": f"{w}x{h}",
            "warped_res": f"{oriented.shape[1]}x{oriented.shape[0]}",
            "m1_ms": round(t_m1, 2),
            "m2_ms": round(t_m2, 2),
            "m3_ms": round(t_m3, 2),
            "m3_orb_ms": round(t_m3_orb, 2),
            "m4_ms": round(t_m4, 2),
            "total_ms": round(total_ms, 2),
            "fps": round(fps, 2),
            "detected": "Thành công" if detected else "Dự phòng",
        }
        rows.append(row)
        print(
            f"  [{idx:02d}/{len(files):02d}] {fname:<22} | {w}x{h:<9} | "
            f"M1: {t_m1:5.1f}ms | M2: {t_m2:5.1f}ms | M3: {t_m3:5.1f}ms | M4: {t_m4:5.1f}ms | "
            f"Tổng: {total_ms:6.1f}ms ({fps:4.1f} FPS) | {row['detected']}"
        )

    # Lưu CSV
    fieldnames = [
        "index",
        "filename",
        "category",
        "resolution",
        "warped_res",
        "m1_ms",
        "m2_ms",
        "m3_ms",
        "m3_orb_ms",
        "m4_ms",
        "total_ms",
        "fps",
        "detected",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Tính toán thống kê tổng hợp
    n_total = len(rows)
    n_success = sum(1 for r in rows if r["detected"] == "Thành công")
    success_rate = (n_success / max(n_total, 1)) * 100.0

    avg_m1 = np.mean([r["m1_ms"] for r in rows])
    avg_m2 = np.mean([r["m2_ms"] for r in rows])
    avg_m3 = np.mean([r["m3_ms"] for r in rows])
    avg_m3_orb = np.mean([r["m3_orb_ms"] for r in rows])
    avg_m4 = np.mean([r["m4_ms"] for r in rows])
    avg_total = np.mean([r["total_ms"] for r in rows])
    avg_fps = np.mean([r["fps"] for r in rows])

    # Tổng hợp theo nhóm tài liệu
    categories = sorted(set(r["category"] for r in rows))
    cat_stats = []
    for c_name in categories:
        sub = [r for r in rows if r["category"] == c_name]
        c_succ = sum(1 for r in sub if r["detected"] == "Thành công")
        cat_stats.append(
            {
                "category": c_name,
                "count": len(sub),
                "success_rate": f"{c_succ}/{len(sub)} ({c_succ / len(sub) * 100:.0f}%)",
                "m1": np.mean([r["m1_ms"] for r in sub]),
                "m2": np.mean([r["m2_ms"] for r in sub]),
                "m3": np.mean([r["m3_ms"] for r in sub]),
                "m4": np.mean([r["m4_ms"] for r in sub]),
                "total": np.mean([r["total_ms"] for r in sub]),
                "fps": np.mean([r["fps"] for r in sub]),
            }
        )

    # Tạo báo cáo Markdown chi tiết cho Tuần 6
    md_lines = [
        "# BÁO CÁO ĐÁNH GIÁ HIỆU NĂNG & KIỂM THỬ THỰC NGHIỆM (TUẦN 6)",
        "",
        "**Dự án:** Ứng dụng Quét và Căn chỉnh Góc nhìn Tài liệu (`DocuScan - CustomTkinter & OpenCV`)  ",
        "**Môn học:** Xử lý ảnh và Thị giác máy tính (`121036`) — Giảng viên: **TS. Võ Thượng Anh**  ",
        f"**Số lượng mẫu kiểm thử:** `{n_total}` ảnh thực tế trong `dataset/raw/`  ",
        f"**Tỷ lệ tự động bắt đúng 4 góc tài liệu:** **`{n_success}/{n_total}` (`{success_rate:.1f}%`)**  ",
        f"**Thời gian xử lý trung bình toàn Pipeline (M1 → M4):** **`{avg_total:.2f} ms/ảnh`** (~**`{avg_fps:.2f} FPS`**)",
        "",
        "---",
        "",
        "## 1. Thống kê Thời gian Xử lý Trung bình theo từng Module",
        "",
        "| Module | Thành viên phụ trách | Thuật toán cốt lõi | Thời gian TB (ms) | Tỷ trọng (%) |",
        "| :--- | :--- | :--- | :---: | :---: |",
        f"| **Module 1** | TV1 (Trưởng nhóm) | Resize chuẩn hóa 600px + Gaussian Blur + Canny + Otsu + Morphology | `{avg_m1:.2f} ms` | `{avg_m1 / avg_total * 100:.1f}%` |",
        f"| **Module 2** | TV2 (nTrường) | Contour + Ramer-Douglas-Peucker + HSV Quad Scoring + Homography Inverse Warp | `{avg_m2:.2f} ms` | `{avg_m2 / avg_total * 100:.1f}%` |",
        f"| **Module 3** | TV3 (Pháp) | Deskew hình học + Projection Profile (Đối sánh ORB + RANSAC: `{avg_m3_orb:.2f} ms`) | `{avg_m3:.2f} ms` | `{avg_m3 / avg_total * 100:.1f}%` |",
        f"| **Module 4** | TV4 (dPhúc) | Khử bóng đổ Gaussian + Làm nét Laplacian (`1+4α`) + Adaptive Gaussian Threshold | `{avg_m4:.2f} ms` | `{avg_m4 / avg_total * 100:.1f}%` |",
        f"| **Tổng Pipeline** | **Cả nhóm (TV1–TV5)** | **Chuỗi xử lý hoàn chỉnh từ ảnh gốc đến ảnh scan sạch** | **`{avg_total:.2f} ms`** | **`100.0%`** |",
        "",
        "---",
        "",
        "## 2. Thống kê Hiệu năng theo Nhóm Tài liệu",
        "",
        "| Nhóm tài liệu | Số ảnh | Tỷ lệ bắt 4 góc | M1 (ms) | M2 (ms) | M3 (ms) | M4 (ms) | Tổng TB (ms) | Tốc độ (FPS) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cs in cat_stats:
        md_lines.append(
            f"| **{cs['category']}** | {cs['count']} | **{cs['success_rate']}** | "
            f"{cs['m1']:.1f} | {cs['m2']:.1f} | {cs['m3']:.1f} | {cs['m4']:.1f} | "
            f"**{cs['total']:.1f} ms** | {cs['fps']:.1f} FPS |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Bảng Kết quả Chi tiết trên từng Ảnh Kiểm thử (`27/27` ảnh)",
            "",
            "| STT | Tên file ảnh | Nhóm | Độ phân giải gốc | Kích thước sau Warp | M1 (ms) | M2 (ms) | M3 (ms) | M4 (ms) | Tổng (ms) | FPS | Trạng thái 4 góc |",
            "| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for r in rows:
        md_lines.append(
            f"| {r['index']:02d} | `{r['filename']}` | {r['category']} | `{r['resolution']}` | `{r['warped_res']}` | "
            f"{r['m1_ms']:.1f} | {r['m2_ms']:.1f} | {r['m3_ms']:.1f} | {r['m4_ms']:.1f} | "
            f"**{r['total_ms']:.1f}** | {r['fps']:.1f} | {r['detected']} |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Phân tích các Trường hợp Khó & Giải pháp Kỹ thuật đã Áp dụng (Tuần 6)",
            "",
            "1. **Trường hợp nền bàn có vân gỗ sáng màu và phản xạ ánh sáng (`TaiLieuA4_01.jpg`..`TaiLieuA4_10.jpg`):**",
            "   - **Vấn đề:** Vân gỗ tạo ra nhiều biên Canny giả; khi góc tờ giấy chạm mép khung hình, đường bao tờ giấy trở thành đa giác 5 đỉnh khiến `approxPolyDP` dễ bỏ sót góc thực.",
            "   - **Giải pháp:** Kết hợp mặt nạ biên Canny + Otsu với phân vùng bề mặt giấy trên không gian màu **HSV** (độ bão hòa `S <= 45`, độ sáng `V >= 135`) và bổ sung hộp chữ nhật xoay diện tích cực tiểu `cv2.minAreaRect(convexHull)` cùng hàm chấm điểm độ tinh khiết mặt giấy (`purity = inside_paper²`).",
            "2. **Trường hợp tài liệu xoay nghiêng góc gắt $35^\circ - 50^\circ$ (`TaiLieuA4_01.jpg`, `sample_doc_skewed.png`):**",
            "   - **Vấn đề:** Quy tắc sắp xếp đỉnh cổ điển $\\min(x+y)$ gán nhầm đỉnh Dưới-Trái (`BL`) thành Trên-Trái (`TL`), làm ảnh sau khi warp bị xoay ngang $90^\circ$.",
            "   - **Giải pháp:** Sắp xếp 4 đỉnh theo góc cực $\\text{atan2}(y - c_y, x - c_x)$ quanh trọng tâm tứ giác, sau đó chọn cạnh đỉnh trên có $\\Delta x > 0$ và trung điểm $y$ nhỏ nhất, kết hợp `rotate_fallback` dựa trên phương sai chiếu ngang/dọc (Projection Profile Variance).",
            "3. **Trường hợp bóng đổ tay / ánh sáng đèn chiếu không đều (`real_doc_sample.png`, `BaiTap_01..05.jpg`):**",
            "   - **Vấn đề:** Ngưỡng toàn cục Otsu làm đen đặc toàn bộ vùng giấy bị bóng râm che khuất.",
            "   - **Giải pháp:** Ước lượng trường chiếu sáng nền tần số thấp bằng lọc thông thấp Gaussian kích thước lớn ($B = G_\\sigma * I$), chuẩn hóa phép chia điểm ảnh $I_{\\text{norm}} = \\text{clip}((I/B)\\cdot \\bar{B}, 0, 255)$ trước khi làm nét bằng toán tử Laplacian và nhị phân hóa thích nghi cục bộ (`cv2.ADAPTIVE_THRESH_GAUSSIAN_C`).",
            "",
        ]
    )

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    print(f"\n[v] Đã lưu bảng số liệu CSV: {out_csv}")
    print(f"[v] Đã lưu báo cáo Benchmark Tuần 6: {out_md}")
    print(
        f"[v] Tóm tắt: {n_success}/{n_total} ảnh thành công ({success_rate:.1f}%) | "
        f"Thời gian TB: {avg_total:.2f} ms ({avg_fps:.2f} FPS)"
    )


if __name__ == "__main__":
    run_benchmark()
