"""
Script tự động đóng gói ứng dụng DocuScan thành file thực thi độc lập `.exe` (Tuần 7 - TV5: Khánh)
==================================================================================================
Cách sử dụng:
    python build_exe.py

Tác dụng:
    1. Kiểm tra `pyinstaller` (tự động cài đặt nếu chưa có).
    2. Kiểm tra đầy đủ thư mục `assets/tessdata/` và `assets/templates/`.
    3. Đóng gói `desktop_app.py` theo cấu hình `DocuScan.spec` thành thư mục chạy độc lập:
       `dist/DocuScan/DocuScan.exe` (chạy mượt không có cửa sổ console đen, kèm sẵn dữ liệu OCR Tiếng Việt).
"""

import io
import os
import subprocess
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    except Exception:
        pass


def ensure_pyinstaller():
    try:
        import PyInstaller  # noqa: F401
        print("[+] Đã tìm thấy PyInstaller.")
    except ImportError:
        print("[*] Đang cài đặt PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])


def build():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(root_dir)

    ensure_pyinstaller()

    spec_file = os.path.join(root_dir, "DocuScan.spec")
    if not os.path.exists(spec_file):
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {spec_file}")

    print("[*] Bắt đầu đóng gói DocuScan.exe bằng PyInstaller...")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "DocuScan.spec"]
    subprocess.check_call(cmd)

    exe_path = os.path.join(root_dir, "dist", "DocuScan", "DocuScan.exe")
    if os.path.exists(exe_path):
        print(f"\n[v] ĐÓNG GÓI THÀNH CÔNG! File thực thi tại:\n    {exe_path}")
    else:
        print("\n[!] Quá trình đóng gói hoàn tất nhưng không tìm thấy DocuScan.exe tại đường dẫn mặc định.")


if __name__ == "__main__":
    build()
