def xyxy_to_yolo(box, img_w, img_h):          # 픽셀 박스(왼쪽 위, 오른쪽 아래)를 YOLO 숫자 4개로
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / img_w                # 가운데 x를 사진 가로로 나눈다
    cy = (y1 + y2) / 2 / img_h                # 가운데 y를 사진 세로로 나눈다
    w = (x2 - x1) / img_w                     # 가로 길이를 사진 가로로 나눈다
    h = (y2 - y1) / img_h                     # 세로 길이를 사진 세로로 나눈다
    return cx, cy, w, h

img_w, img_h = 1280, 720                                             # 사진 크기
objects = [(0, (400, 200, 656, 380)), (1, (900, 500, 1000, 620))]    # (종류번호, 픽셀 박스) 두 개
lines = []
for cls, box in objects:
    cx, cy, w, h = xyxy_to_yolo(box, img_w, img_h)
    lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")         # 소수점 6자리로 한 줄 만들기
print("\n".join(lines))                                              # 라벨 파일에 들어갈 내용
# 0 0.412500 0.402778 0.200000 0.250000
# 1 0.742188 0.777778 0.078125 0.166667
