import cv2
import os
import glob

# =========================
# 1. 설정값
# =========================
IMAGE_DIR = 'dataset/outputs/개신문화관_2026-03-19-155303'
LABEL_DIR = 'dataset/labels/개신문화관_2026-03-19-155303'

UI_W = 1600
UI_H = 600

os.makedirs(LABEL_DIR, exist_ok=True)

# =========================
# 2. 전역 변수
# =========================
boxes = []
drawing = False
panning = False

start_point = (-1, -1)
mouse_point = (-1, -1)
mouse_win_x, mouse_win_y = 0, 0

current_img = None
current_img_h = UI_H
current_img_w = UI_W

# 줌/이동 관련
zoom_scale = 1.0
pan_x = 0
pan_y = 0
pan_start_m = (0, 0)
pan_start_p = (0, 0)


# =========================
# 3. 좌표 변환 함수
# =========================
def clamp_pan():
    global pan_x, pan_y, zoom_scale, current_img_w, current_img_h

    visible_w = max(1, int(current_img_w / zoom_scale))
    visible_h = max(1, int(current_img_h / zoom_scale))

    max_pan_x = max(0, current_img_w - visible_w)
    max_pan_y = max(0, current_img_h - visible_h)

    pan_x = max(0, min(pan_x, max_pan_x))
    pan_y = max(0, min(pan_y, max_pan_y))


def win_to_img(x, y):
    ix = int(x / zoom_scale) + pan_x
    iy = int(y / zoom_scale) + pan_y

    ix = max(0, min(ix, current_img_w - 1))
    iy = max(0, min(iy, current_img_h - 1))
    return ix, iy


def img_to_win(ix, iy):
    x = int((ix - pan_x) * zoom_scale)
    y = int((iy - pan_y) * zoom_scale)
    return x, y


def reset_view():
    global zoom_scale, pan_x, pan_y
    zoom_scale = 1.0
    pan_x = 0
    pan_y = 0


# =========================
# 4. YOLO 포맷 저장/불러오기
# =========================
def save_yolo_format(txt_path):
    global boxes, current_img_w, current_img_h

    if len(boxes) == 0:
        if os.path.exists(txt_path):
            os.remove(txt_path)
        return

    with open(txt_path, 'w') as f:
        for box in boxes:
            x_min, y_min, x_max, y_max = box

            w = x_max - x_min
            h = y_max - y_min
            cx = x_min + (w / 2.0)
            cy = y_min + (h / 2.0)

            n_cx = cx / current_img_w
            n_cy = cy / current_img_h
            n_w = w / current_img_w
            n_h = h / current_img_h

            f.write(f"0 {n_cx:.6f} {n_cy:.6f} {n_w:.6f} {n_h:.6f}\n")


def load_yolo_format(txt_path):
    global boxes, current_img_w, current_img_h
    boxes = []

    if os.path.exists(txt_path):
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    _, n_cx, n_cy, n_w, n_h = map(float, parts)

                    w = n_w * current_img_w
                    h = n_h * current_img_h
                    cx = n_cx * current_img_w
                    cy = n_cy * current_img_h

                    x_min = int(cx - w / 2)
                    y_min = int(cy - h / 2)
                    x_max = int(cx + w / 2)
                    y_max = int(cy + h / 2)

                    x_min = max(0, min(x_min, current_img_w - 1))
                    y_min = max(0, min(y_min, current_img_h - 1))
                    x_max = max(0, min(x_max, current_img_w - 1))
                    y_max = max(0, min(y_max, current_img_h - 1))

                    if x_max > x_min and y_max > y_min:
                        boxes.append([x_min, y_min, x_max, y_max])


# =========================
# 5. 마우스 이벤트
# =========================
def mouse_callback(event, x, y, flags, param):
    global boxes, drawing, panning, start_point, mouse_point
    global zoom_scale, pan_x, pan_y, pan_start_m, pan_start_p
    global mouse_win_x, mouse_win_y

    mouse_win_x, mouse_win_y = x, y
    ix, iy = win_to_img(x, y)
    mouse_point = (ix, iy)

    # 좌클릭: 박스 시작
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (ix, iy)

    # 좌클릭 해제: 박스 확정
    elif event == cv2.EVENT_LBUTTONUP:
        if drawing:
            drawing = False

            x_min = min(start_point[0], ix)
            x_max = max(start_point[0], ix)
            y_min = min(start_point[1], iy)
            y_max = max(start_point[1], iy)

            if x_max - x_min > 1 and y_max - y_min > 1:
                boxes.append([x_min, y_min, x_max, y_max])

    # 가운데 버튼: pan 시작
    elif event == cv2.EVENT_MBUTTONDOWN:
        panning = True
        pan_start_m = (x, y)
        pan_start_p = (pan_x, pan_y)

    # 가운데 버튼 해제: pan 종료
    elif event == cv2.EVENT_MBUTTONUP:
        panning = False

    # 마우스 이동
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            mouse_point = (ix, iy)

        elif panning:
            dx = (x - pan_start_m[0]) / zoom_scale
            dy = (y - pan_start_m[1]) / zoom_scale

            pan_x = int(pan_start_p[0] - dx)
            pan_y = int(pan_start_p[1] - dy)
            clamp_pan()

            ix, iy = win_to_img(x, y)
            mouse_point = (ix, iy)

    # 우클릭: 박스 삭제
    elif event == cv2.EVENT_RBUTTONDOWN:
        for i in range(len(boxes) - 1, -1, -1):
            bx_min, by_min, bx_max, by_max = boxes[i]
            if bx_min <= ix <= bx_max and by_min <= iy <= by_max:
                boxes.pop(i)
                break

    # 휠: 확대/축소
    elif event == cv2.EVENT_MOUSEWHEEL:
        old_zoom = zoom_scale

        if flags > 0:
            new_zoom = min(zoom_scale * 1.25, 5.0)
        else:
            new_zoom = max(zoom_scale / 1.25, 1.0)

        if new_zoom != old_zoom:
            zoom_scale = new_zoom

            # 커서 위치를 기준으로 줌
            pan_x = ix - int(x / zoom_scale)
            pan_y = iy - int(y / zoom_scale)
            clamp_pan()


# =========================
# 6. 메인
# =========================
def main():
    global current_img, current_img_h, current_img_w
    global boxes, drawing, panning

    image_paths = sorted(glob.glob(os.path.join(IMAGE_DIR, '*.*')))
    image_paths = [
        p for p in image_paths
        if p.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ]

    if not image_paths:
        print(f"[{IMAGE_DIR}] 폴더에 이미지가 없습니다.")
        return

    cv2.namedWindow('Labeling Tool', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Labeling Tool', UI_W, UI_H)
    cv2.setMouseCallback('Labeling Tool', mouse_callback)

    img_index = 0
    total_imgs = len(image_paths)

    while True:
        img_path = image_paths[img_index]
        img_name = os.path.basename(img_path)
        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(LABEL_DIR, txt_name)

        original_img = cv2.imread(img_path)
        if original_img is None:
            print(f"이미지 로드 실패: {img_path}")
            img_index = (img_index + 1) % total_imgs
            continue

        current_img = cv2.resize(original_img, (UI_W, UI_H))
        current_img_h, current_img_w = current_img.shape[:2]

        boxes = []
        drawing = False
        panning = False
        reset_view()
        load_yolo_format(txt_path)

        while True:
            visible_w = max(1, int(current_img_w / zoom_scale))
            visible_h = max(1, int(current_img_h / zoom_scale))

            crop_x1 = pan_x
            crop_y1 = pan_y
            crop_x2 = min(current_img_w, crop_x1 + visible_w)
            crop_y2 = min(current_img_h, crop_y1 + visible_h)

            view_img = current_img[crop_y1:crop_y2, crop_x1:crop_x2]
            temp_view = cv2.resize(view_img, (UI_W, UI_H), interpolation=cv2.INTER_LINEAR)

            # 십자선
            cv2.line(temp_view, (mouse_win_x, 0), (mouse_win_x, UI_H), (200, 200, 200), 1)
            cv2.line(temp_view, (0, mouse_win_y), (UI_W, mouse_win_y), (200, 200, 200), 1)

            # 기존 박스
            for box in boxes:
                bx_min, by_min = img_to_win(box[0], box[1])
                bx_max, by_max = img_to_win(box[2], box[3])
                cv2.rectangle(temp_view, (bx_min, by_min), (bx_max, by_max), (0, 0, 255), 1)

            # 드래그 중 박스
            if drawing:
                sx, sy = img_to_win(start_point[0], start_point[1])
                mx, my = img_to_win(mouse_point[0], mouse_point[1])
                cv2.rectangle(temp_view, (sx, sy), (mx, my), (0, 255, 0), 1)

            info_text = (
                f"[{img_index + 1}/{total_imgs}] {img_name} | "
                f"Boxes: {len(boxes)} | Zoom: {zoom_scale:.2f}x"
            )
            cv2.putText(
                temp_view,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 0),
                2
            )

            help_text = "A: prev  D: next  R: reset view  Q/ESC: save & quit"
            cv2.putText(
                temp_view,
                help_text,
                (10, UI_H - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow('Labeling Tool', temp_view)
            key = cv2.waitKey(20) & 0xFF

            if key == ord('a'):
                save_yolo_format(txt_path)
                img_index = (img_index - 1) % total_imgs
                break

            elif key == ord('d'):
                save_yolo_format(txt_path)
                img_index = (img_index + 1) % total_imgs
                break

            elif key == ord('r'):
                reset_view()

            elif key == ord('q') or key == 27:
                save_yolo_format(txt_path)
                cv2.destroyAllWindows()
                print("저장 후 종료되었습니다.")
                return


if __name__ == "__main__":
    main()