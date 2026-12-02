import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")                 # 분류 모델

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

def pad_square(img):                           # 짧은 쪽을 검은색으로 채워 정사각형 (2-4)
    h, w = img.shape[:2]
    s = max(h, w)                              # 긴 쪽 길이
    out = np.zeros((s, s, 3), np.uint8)        # 검은 정사각형 바탕
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img   # 가운데에 붙인다
    return out

cv2.namedWindow("crop")                        # 트랙바를 붙일 창
cv2.createTrackbar("margin %", "crop", 10, 50, lambda v: None)   # 여유 (박스 크기의 몇 %)
roi = (220, 140, 200, 200)                     # 처음 영역 (x, y, 폭, 높이)
answers = None                                 # 마지막 (늘리기 답, 패딩 답)
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    x, y, w, h = roi
    m = cv2.getTrackbarPos("margin %", "crop") / 100   # 여유 비율
    x1, y1 = max(int(x - w * m), 0), max(int(y - h * m), 0)          # 여유를 둔 왼쪽 위 (화면 밖으로 안 나가게)
    x2, y2 = min(int(x + w * (1 + m)), 640), min(int(y + h * (1 + m)), 480)   # 여유를 둔 오른쪽 아래
    crop = frame[y1:y2, x1:x2]                 # 잘라 낸 사진
    stretched = cv2.resize(crop, (224, 224))   # 방법 1: 억지로 늘린다
    padded = cv2.resize(pad_square(crop), (224, 224))   # 방법 2: 채워서 정사각형
    answers = []
    for img in (stretched, padded):            # 두 사진을 각각 분류
        r = model(img, verbose=False)[0]       # 분류 결과
        answers.append((r.names[r.probs.top1], float(r.probs.top1conf)))   # (1등 이름, 확률)
        cv2.putText(img, f"{answers[-1][0]} {answers[-1][1]:.2f}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)   # 사진 위에 답
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)    # 자른 영역 표시
    cv2.imshow("crop", np.hstack([cv2.resize(frame, (448, 336))[:224], stretched, padded]))   # 원본 일부, 늘리기, 패딩
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key == ord("r"):                        # r 키: 마우스로 영역을 다시 지정
        sel = cv2.selectROI("crop", frame, showCrosshair=False)   # 끌어서 고르고 Enter
        if sel[2] > 0 and sel[3] > 0:          # 폭과 높이가 0이 아니면
            roi = tuple(int(v) for v in sel)   # 새 영역으로 바꾼다
    elif key == ord("q"):                      # q 키: 끝낸다
        break

print("영역:", roi, " 늘리기 답, 패딩 답:", [(n, round(c, 2)) for n, c in answers or []])
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
