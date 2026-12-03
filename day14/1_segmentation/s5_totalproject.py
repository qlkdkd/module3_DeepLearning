import cv2
import numpy as np
from ultralytics import YOLO

KNOWN_MM = 85.6                                    # 보정에 쓸 물체의 실제 긴 변 길이 (신용카드)
model = YOLO("yolo11n-seg.pt")
CAM = 0                                            # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))   # 잡티 정리 도구
mm_per_px = None                                   # 보정 전에는 비율을 모른다
last = None
while True:
    ok, frame = cap.read()                         # 한 장 읽는다
    if not ok:
        break
    h, w = frame.shape[:2]
    r = model(frame, conf=0.4, verbose=False)[0]
    view = frame.copy()
    best, best_area, best_name = None, 0, ""       # 가장 큰 물체의 마스크, 넓이, 이름
    if r.masks is not None:
        cls = r.boxes.cls.cpu().numpy().astype(int)
        for poly, c in zip(r.masks.xy, cls):
            if c == 0 or len(poly) < 3:            # 사람이거나 점이 너무 적으면 건너뛴다
                continue
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [poly.astype(np.int32)], 255)
            a = np.count_nonzero(m)
            if a > best_area:                      # 지금까지 중 가장 크면 기억한다
                best, best_area, best_name = m, a, r.names[c]

    length_px = None                               # 이번 화면에서 잰 긴 변(픽셀)
    if best is not None:
        m = cv2.morphologyEx(best, cv2.MORPH_OPEN, k)      # 작은 점 없애기
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)        # 작은 구멍 메우기
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)   # 덩어리마다 번호와 넓이
        if n > 1:                                  # 배경 말고 덩어리가 있으면
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # 가장 큰 덩어리 번호 (0번 배경 제외)
            m = np.where(labels == keep, 255, 0).astype(np.uint8)   # 그 덩어리만 남긴다
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            rect = cv2.minAreaRect(contours[0])    # 회전 사각형
            length_px, width_px = max(rect[1]), min(rect[1])
            area_px = np.count_nonzero(m)
            cv2.drawContours(view, [cv2.boxPoints(rect).astype(np.int32)], 0, (0, 255, 255), 2)
            view[m > 0] = (0.5 * view[m > 0] + [0, 80, 0]).astype(np.uint8)   # 마스크 부분을 초록빛으로
            if mm_per_px:                          # 보정했으면 mm로
                text = f"{best_name}: L {length_px * mm_per_px:.1f}mm  W {width_px * mm_per_px:.1f}mm  A {area_px * mm_per_px ** 2:.0f}mm2"
            else:                                  # 보정 전이면 px로
                text = f"{best_name}: L {length_px:.0f}px  W {width_px:.0f}px  A {area_px}px (press c)"
            last = text
            cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("mask measure", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("c") and length_px:              # c 키: 지금 긴 변 = KNOWN_MM으로 보정
        mm_per_px = KNOWN_MM / length_px
        print(f"보정 완료: 1px = {mm_per_px:.3f}mm")
    elif key == ord("q"):                          # q 키로 끝낸다
        break

print("마지막 측정:", last)
cap.release()
cv2.destroyAllWindows()
