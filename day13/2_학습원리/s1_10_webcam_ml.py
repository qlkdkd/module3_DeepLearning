import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

xs, ys = [], []                                # 특징(밝기 0~1)과 정답(정상 0, 불량 1)
w, b = 0.0, 0.0                                # 모델 안의 숫자: 가중치와 편향 (처음엔 0)
lr = 2.0                                       # 학습률: 한 번에 고치는 크기
losses = []                                    # t를 누를 때마다 기록한 손실
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    x = cv2.cvtColor(frame[190:290, 270:370], cv2.COLOR_BGR2GRAY).mean() / 255   # 특징: 가운데 평균 밝기 (0~1)
    p = 1 / (1 + np.exp(-(w * x + b)))         # 예측: 불량일 확률 (0~1)
    cv2.rectangle(frame, (270, 190), (370, 290), (0, 255, 0), 2)    # 특징을 재는 영역
    cv2.putText(frame, f"normal {ys.count(0)}  defect {ys.count(1)}  w {w:.1f} b {b:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)   # 모은 수와 모델 숫자
    cv2.putText(frame, f"P(defect) {p:.2f}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)   # 지금 화면의 예측
    if losses:                                 # 학습 기록이 있으면
        cv2.putText(frame, f"loss {losses[0]:.3f} -> {losses[-1]:.3f}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)   # 손실이 줄었는지
    cv2.imshow("train", frame)                 # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key in (ord("1"), ord("2")):            # 1 정상, 2 불량 예시 추가
        xs.append(x)
        ys.append(0 if key == ord("1") else 1)   # 정상 0, 불량 1
    elif key == ord("t") and len(set(ys)) == 2:   # t 키: 두 종류가 다 있을 때만 학습
        X, Y = np.array(xs), np.array(ys)      # 모은 예시를 배열로
        for _ in range(20):                    # 예측, 채점, 수정을 20번
            P = 1 / (1 + np.exp(-(w * X + b))) # 1. 예측
            loss = float(np.mean(-(Y * np.log(P + 1e-9) + (1 - Y) * np.log(1 - P + 1e-9))))   # 2. 채점 (틀린 정도)
            w -= lr * float(np.mean((P - Y) * X))   # 3. 수정: 틀린 방향의 반대로 가중치를 옮긴다
            b -= lr * float(np.mean(P - Y))         #    편향도 같은 방식으로 옮긴다
        losses.append(loss)
    elif key == ord("q"):                      # q 키: 끝낸다
        break

print(f"예시 {len(xs)}개, 학습 {len(losses)}번, 손실 기록:", [round(v, 3) for v in losses])
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
