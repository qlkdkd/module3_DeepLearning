from collections import defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO

det = YOLO("yolo11n.pt")                       # 검출 모델: 어디에 있나
cls = YOLO("yolo11n-cls.pt")                   # 분류 모델: 무엇인가
CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

def crop_with_margin(img, box, margin=0.1):    # 2-3의 함수 (범위는 돌려주지 않는다)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    x2, y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
    return img[y1:y2, x1:x2]

def pad_to_square(img, value=114):             # 2-5의 함수
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.full((s, s, 3), value, dtype=img.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return out

history = defaultdict(lambda: deque(maxlen=10))        # ID마다 최근 10장의 확률
final = {}                                     # ID별 마지막 판정
while True:
    ok, frame = cap.read()                     # 한 장 읽는다
    if not ok:
        break
    r = det.track(frame, persist=True, conf=0.4, classes=[39, 41], verbose=False)[0]   # 병, 컵만 추적
    view = frame.copy()
    if r.boxes.id is not None:                 # 추적된 물체가 있으면
        for box, tid in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy().astype(int)):
            crop = crop_with_margin(frame, box)        # 여유 있게 자른다
            if crop.size == 0:                 # 잘린 게 비어 있으면 건너뛴다
                continue
            c = cls(pad_to_square(crop), verbose=False)[0]     # 정사각형으로 맞춰 분류한다
            history[tid].append(c.probs.data.cpu().numpy())    # 이 ID의 확률 기록에 추가
            mean = np.mean(history[tid], axis=0)       # 최근 10장 평균 확률
            best = int(mean.argmax())          # 평균의 1등 번호
            label = c.names[best] if mean[best] >= 0.4 else "unsure"   # 낮으면 보류
            final[int(tid)] = (label, round(float(mean[best]), 2))
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(view, f"ID {tid}: {label} {mean[best]:.2f}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("detect then classify", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("ID별 마지막 판정:", final)
cap.release()
cv2.destroyAllWindows()
