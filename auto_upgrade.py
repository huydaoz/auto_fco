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
SLOTS_PER_ROUND = 1
MAX_ATTEMPTS = 200
MAX_SLOTS = 5
MAX_PICKS_PER_OPEN = 5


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




def is_max_chance_bar(screen) -> bool:
    """Kiểm tra thanh 'Tăng tỉ lệ nâng cấp' đã sáng xanh lá đầy cả 5 vạch chưa."""
    anchor = find_template(screen, "lbl_cap_the.png", threshold=0.8)
    if screen is None:
        return False

    h_img, w_img = screen.shape[:2]
    # Vùng thanh "Tăng tỉ lệ nâng cấp" nằm khoảng 57% - 63% chiều cao màn hình dọc
    y1 = int(h_img * 0.56)
    y2 = int(h_img * 0.63)
    x1 = int(w_img * 0.12)
    x2 = int(w_img * 0.88)

    if anchor:
        _, ay, _, ah = anchor[3]
        y1 = max(0, min(y1, ay + int(ah * 6.5)))
        y2 = min(h_img, max(y2, ay + int(ah * 8.5)))

    bar = screen[y1:y2, x1:x2]
    if bar.size == 0:
        return False

    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    # Dải màu xanh lá sáng của thanh tăng tỉ lệ (35..85 hue)
    lower_green = np.array([35, 90, 90], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    green_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    # Khi cả 5 vạch 1-2-3-4-5 xanh lá đầy, tỷ lệ pixel xanh trong vùng thanh thường >= 0.45
    return green_ratio >= 0.45


def get_plus_slots(screen):
    tpl = cv2.imread(str(TEMPLATES_DIR / "slot_plus.png"), cv2.IMREAD_COLOR)
    if screen is None or tpl is None:
        return []
    res = cv2.matchTemplate(screen, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= 0.78)
    if len(xs) == 0:
        return []

    h, w = tpl.shape[:2]
    points = []
    for x, y in zip(xs, ys):
        cx, cy = int(x + w // 2), int(y + h // 2)
        if all(abs(cx - px) > 25 or abs(cy - py) > 25 for px, py in points):
            points.append((cx, cy))

    points.sort(key=lambda p: p[0])
    return points[:MAX_SLOTS]




def is_max_chance_bar(screen) -> bool:
    if screen is None:
        return False

    h_img, w_img = screen.shape[:2]
    anchor = find_template(screen, "lbl_cap_the.png", threshold=0.8)

    y1 = int(h_img * 0.56)
    y2 = int(h_img * 0.63)
    x1 = int(w_img * 0.12)
    x2 = int(w_img * 0.88)

    if anchor:
        _, ay, _, ah = anchor[3]
        y1 = max(0, min(y1, ay + int(ah * 6.5)))
        y2 = min(h_img, max(y2, ay + int(ah * 8.5)))

    bar = screen[y1:y2, x1:x2]
    if bar.size == 0:
        return False

    hsv = cv2.cvtColor(bar, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 90, 90], dtype=np.uint8)
    upper_green = np.array([85, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    green_ratio = float(np.count_nonzero(mask)) / float(mask.size)
    return green_ratio >= 0.45


def get_plus_slots(screen):
    tpl = cv2.imread(str(TEMPLATES_DIR / "slot_plus.png"), cv2.IMREAD_COLOR)
    if screen is None or tpl is None:
        return []
    res = cv2.matchTemplate(screen, tpl, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= 0.78)
    if len(xs) == 0:
        return []

    h, w = tpl.shape[:2]
    points = []
    for x, y in zip(xs, ys):
        cx, cy = int(x + w // 2), int(y + h // 2)
        if all(abs(cx - px) > 25 or abs(cy - py) > 25 for px, py in points):
            points.append((cx, cy))

    points.sort(key=lambda p: p[0])
    return points[:MAX_SLOTS]


def add_materials_until_optimal(screen) -> bool:
    if is_max_chance_bar(screen):
        return False

    slots = get_plus_slots(screen)
    if not slots:
        return False

    # Mở danh sách chọn phôi bằng ô '+' đầu tiên còn trống
    cx, cy = slots[0]
    tap(cx, cy, 0.5, 0.9)

    pick_screen = capture_screen()
    if pick_screen is None:
        return False

    h_img, w_img = pick_screen.shape[:2]
    # Tọa độ cột tên/OVR của các hàng cầu thủ từ trên xuống dưới (tránh cột Khóa bên phải)
    row_x = int(w_img * 0.55)
    row_y_ratios = [0.38, 0.445, 0.51, 0.565, 0.61]
    picks_to_make = min(len(slots), MAX_PICKS_PER_OPEN)

    for i in range(picks_to_make):
        ry = int(h_img * row_y_ratios[i])
        tap(row_x, ry, 0.25, 0.45)

    btn_confirm = find_template(pick_screen, "btn_confirm.png", threshold=0.82)
    if not btn_confirm:
        pick_screen2 = capture_screen()
        btn_confirm = find_template(pick_screen2, "btn_confirm.png", threshold=0.82)
    if not btn_confirm:
        return False

    tap(btn_confirm[0], btn_confirm[1], 0.6, 1.0)

    after_screen = capture_screen()
    if after_screen is not None and is_max_chance_bar(after_screen):
        print("Thanh tăng tỉ lệ nâng cấp đã đạt mức tối đa.")
        return False

    # Nếu chưa đạt tối đa vạch xanh và vẫn còn ô '+' trống, trả về True để vòng lặp mở thêm đợt tiếp theo
    return len(get_plus_slots(after_screen)) > 0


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

            if add_materials_until_optimal(screen):
                continue

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nĐã dừng tool theo yêu cầu.")

    print(f"Kết thúc. Tổng số lần bấm nâng cấp: {attempts}")


if __name__ == "__main__":
    main()