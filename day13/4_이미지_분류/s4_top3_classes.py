import cv2
from ultralytics import YOLO

model = YOLO("yolo11n-cls.pt")                 # 분류 모델
CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

last = None                                    # 마지막 결과
while True:
    ok, frame = cap.read()                     # 한 장 읽는다
    if not ok:
        break
    h, w = frame.shape[:2]
    s = min(h, w) // 2                         # 정사각형 한 변: 짧은 쪽의 절반
    x1, y1 = (w - s) // 2, (h - s) // 2        # 가운데에 오도록 왼쪽 위 위치 계산
    roi = frame[y1:y1 + s, x1:x1 + s]          # 가운데 정사각형 영역 (세로가 먼저)

    r = model(roi, verbose=False)[0]           # 잘라 낸 부분만 분류한다
    top = list(zip(r.probs.top5[:3], r.probs.top5conf.cpu().numpy()[:3]))   # 상위 3개 (번호, 확률)
    best_conf = float(top[0][1])               # 1등 확률
    title = r.names[top[0][0]] if best_conf >= 0.5 else "unsure"           # 낮으면 보류
    last = (title, round(best_conf, 2))

    cv2.rectangle(frame, (x1, y1), (x1 + s, y1 + s), (0, 255, 0), 2)       # 분류 영역 표시
    cv2.putText(frame, f"{title} ({best_conf:.2f})", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    for k, (i, p) in enumerate(top):           # 상위 3개를 한 줄씩
        cv2.putText(frame, f"{k + 1}. {r.names[i]} {p:.2f}", (10, 65 + 25 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imshow("classify center", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("마지막 결과:", last)
cap.release()
cv2.destroyAllWindows()
