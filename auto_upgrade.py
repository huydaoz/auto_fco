import random
import subprocess
import time
import warnings
from pathlib import Path
import cv2
import easyocr
import numpy as np

warnings.filterwarnings("ignore")
# python auto_upgrade.py
ADB_ADDR = "127.0.0.1:5555"
TEMPLATES_DIR = Path("templates")
TARGET_LEVEL = 8
SLOTS_PER_ROUND = 3
MAX_ATTEMPTS = 200

reader = easyocr.Reader(["en"], gpu=False, verbose=False)


def run_adb(args: list[str], binary: bool = False):
    cmd = ["adb", "-s", ADB_ADDR, *args]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if binary:
        return res.stdout
    return res.stdout.decode("utf-8", errors="ignore").strip()


def connect_adb() -> bool:
    run_adb(["connect", ADB_ADDR])
    devices = subprocess.run(["adb", "devices"], capture_output=True, text=True).stdout
    return f"{ADB_ADDR}\tdevice" in devices


def capture_screen():
    raw_png = run_adb(["exec-out", "screencap", "-p"], binary=True)
    if not raw_png:
        return None
    arr = np.frombuffer(raw_png, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def find_template(screen, name: str, threshold: float = 0.85):
    path = TEMPLATES_DIR / name
    if screen is None or not path.exists():
        return None
    tpl = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if tpl is None or screen.shape[0] < tpl.shape[0] or screen.shape[1] < tpl.shape[1]:
        return None
    res = cv2.matchTemplate(screen, tpl, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val >= threshold:
        h, w = tpl.shape[:2]
        return (max_loc[0] + w // 2, max_loc[1] + h // 2, max_val, (max_loc[0], max_loc[1], w, h))
    return None


def tap(x: int, y: int, min_delay: float = 0.35, max_delay: float = 0.75):
    jx = x + random.randint(-3, 3)
    jy = y + random.randint(-3, 3)
    run_adb(["shell", "input", "tap", str(jx), str(jy)])
    time.sleep(random.uniform(min_delay, max_delay))


def read_card_level(screen) -> int | None:
    anchor = find_template(screen, "lbl_cap_the.png", threshold=0.8)
    if not anchor:
        return None

    _, y, _, h = anchor[3]
    h_img, w_img = screen.shape[:2]

    # Chỉ crop đúng cột ô cấp thẻ ở bên phải, tránh ghép số sang ngang
    x1 = int(w_img * 0.72)
    x2 = int(w_img * 0.90)
    y1 = max(0, y - int(h * 0.25))
    y2 = min(h_img, y + int(h * 1.25))

    crop = screen[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    results = reader.readtext(gray, allowlist="0123456789")

    for _, text, prob in results:
        if prob < 0.4:
            continue
        digits = "".join(ch for ch in text if ch.isdigit())
        if len(digits) == 1:
            val = int(digits)
            if 1 <= val <= 10:
                return val
    return None


def add_materials(screen):
    tpl = cv2.imread(str(TEMPLATES_DIR / "slot_plus.png"), cv2.IMREAD_COLOR)
    if tpl is None:
        return False
    res = cv2.matchTemplate(screen, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= 0.80)
    if len(xs) == 0:
        return False

    h, w = tpl.shape[:2]
    points = []
    for x, y in zip(xs, ys):
        cx, cy = int(x + w // 2), int(y + h // 2)
        if all(abs(cx - px) > 25 or abs(cy - py) > 25 for px, py in points):
            points.append((cx, cy))

    points.sort(key=lambda p: p[0])
    added = 0
    for cx, cy in points[:SLOTS_PER_ROUND]:
        tap(cx, cy, 0.5, 0.9)
        cur = capture_screen()
        if cur is not None:
            h_img, w_img = cur.shape[:2]
            row_x = int(w_img * 0.55)
            row_y = int(h_img * 0.38)
            tap(row_x, row_y, 0.35, 0.7)

            btn_confirm = find_template(cur, "btn_confirm.png", threshold=0.82)
            if not btn_confirm:
                cur2 = capture_screen()
                btn_confirm = find_template(cur2, "btn_confirm.png", threshold=0.82)
            if btn_confirm:
                tap(btn_confirm[0], btn_confirm[1], 0.5, 0.9)
                added += 1

    return added > 0


def main():
    if not connect_adb():
        print("Không kết nối được với LDPlayer qua ADB.")
        return

    print(f"Bắt đầu auto nâng cấp đến mức thẻ +{TARGET_LEVEL}...")
    attempts = 0

    try:
        while attempts < MAX_ATTEMPTS:
            screen = capture_screen()
            if screen is None:
                time.sleep(0.8)
                continue

            # 1. Nếu đang ở màn hình kết quả -> đọc cấp thẻ trước rồi bấm Chạm để thoát
            exit_btn = find_template(screen, "tap_to_exit.png", threshold=0.78)
            if exit_btn:
                level = read_card_level(screen)
                if level is not None:
                    print(f"Cấp thẻ sau lượt nâng cấp: +{level}")
                    if level >= TARGET_LEVEL:
                        print(f"Đã đạt mục tiêu +{TARGET_LEVEL}. Dừng tool!")
                        break
                tap(exit_btn[0], exit_btn[1], 0.6, 1.1)
                continue

            # 2. Nếu có nút Nâng cấp -> bấm nâng cấp và chờ màn hình kết quả
            upgrade_btn = find_template(screen, "btn_upgrade.png", threshold=0.83)
            if upgrade_btn:
                attempts += 1
                print(f"Thực hiện nâng cấp lần #{attempts}")
                tap(upgrade_btn[0], upgrade_btn[1], 1.5, 2.2)
                continue

            # 3. Ở màn hình chính Nâng cấp -> kiểm tra cấp thẻ hiện tại trước khi thêm phôi
            level = read_card_level(screen)
            if level is not None:
                print(f"Cấp thẻ hiện tại: +{level}")
                if level >= TARGET_LEVEL:
                    print(f"Đã đạt mục tiêu +{TARGET_LEVEL}. Dừng tool!")
                    break

            if add_materials(screen):
                continue

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nĐã dừng tool theo yêu cầu.")

    print(f"Kết thúc. Tổng số lần bấm nâng cấp: {attempts}")


if __name__ == "__main__":
    main()