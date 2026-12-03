import cv2
import numpy as np
from ultralytics import YOLO

SRC = "20261114_203821.jpg"                                             # 사진 경로
MAX_SIDE = 640                                                          # 긴 변이 이보다 크면 줄인다 (세로 사진이면 480x640)


def shrink(img, max_side=MAX_SIDE):
    h, w = img.shape[:2]
    scale = max_side / max(h, w)                                        # 긴 변을 max_side에 맞추는 비율
    if scale >= 1:                                                      # 이미 작으면 그대로 둔다
        return img
    new_size = (round(w * scale), round(h * scale))                     # 가로세로 비율은 유지한다
    print(f"사진이 커서 줄인다: {w}x{h} -> {new_size[0]}x{new_size[1]}")
    return cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)      # 줄일 때는 INTER_AREA가 깔끔하다


img = cv2.imdecode(np.fromfile(SRC, np.uint8), cv2.IMREAD_COLOR)        # 사진을 읽는다 (한글 경로도 되도록 fromfile 사용)
if img is None:
    raise SystemExit(f"사진을 읽을 수 없다: {SRC}")
img = shrink(img)                                                       # 갤럭시 S24 기본 사진(4000x3000)처럼 크면 640 정도로 줄인다

model = YOLO("yolo11n-seg.pt")                                          # 세그먼테이션 모델 (처음엔 내려받는다)
r = model(img, conf=0.5, verbose=False)[0]                              # 줄인 사진에서 물체를 찾고 모양(마스크)까지 구한다

img = r.orig_img.copy()                                                 # 원본 사진 (BGR)
h, w = img.shape[:2]
overlay = img.copy()                                                    # 마스크를 칠할 그림
rng = np.random.default_rng(0)                                          # 물체마다 다른 색을 고르기 위한 난수

print(f"찾은 물체 {len(r.boxes)}개")
for i in range(len(r.boxes)):                                           # 물체 하나씩
    name = r.names[int(r.boxes.cls[i])]                                 # 클래스 이름
    conf = float(r.boxes.conf[i])                                       # 확률
    mask = r.masks.data[i].cpu().numpy()                                # 0/1 마스크 (모델 입력 크기)
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5   # 원본 크기로 맞춘 True/False 마스크
    color = rng.integers(0, 255, 3).tolist()                            # 이 물체의 색
    overlay[mask] = color                                               # 마스크 픽셀만 색칠한다

    poly = r.masks.xy[i].astype(np.int32)                               # 마스크 외곽선 (원본 좌표의 점 목록)
    cv2.polylines(img, [poly], True, color, 2)                          # 외곽선을 그린다
    x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy().astype(int)          # 박스 좌표 (비교용)
    cv2.putText(img, f"{name} {conf:.2f}", (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    box_area = (x2 - x1) * (y2 - y1)                                    # 박스 넓이
    mask_area = int(mask.sum())                                         # 마스크 넓이 (실제 물체 픽셀 수)
    print(f"  {name:10s} {conf:.2f}  박스 {box_area:7d}px  마스크 {mask_area:7d}px  ({mask_area / box_area:.0%})")

result = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)                   # 색칠한 마스크를 반투명하게 겹친다
cv2.imwrite("seg_result.jpg", result)                                   # 결과를 파일로 저장한다
cv2.imshow("segmentation", result)                                      # 창에 보여 준다
cv2.waitKey(0)                                                          # 아무 키나 누르면 끝낸다
cv2.destroyAllWindows()
