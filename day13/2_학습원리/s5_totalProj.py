import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

X, y = [], []                                  # 모은 예시의 특징과 정답(A=0, B=1)
w = np.zeros(3)                                # 가중치 3개 (B, G, R 평균색용)
b = 0.0                                        # 편향
losses = []                                    # 학습할 때마다 벌점을 적어 둔다
last = None                                    # 마지막 판정 결과
while True:
    # 카메라 세팅
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break

    # 이미지 전처리
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    box = frame[190:290, 270:370]              # 가운데 100x100 사각형을 잘라 온다
    feat = box.reshape(-1, 3).mean(axis=0) / 255      # 사각형의 B, G, R 평균을 0~1로
    
    # 예측
    p = 1 / (1 + np.exp(-(feat @ w + b)))      # 예측: B일 가능성 (0~1)
    label = "B" if p > 0.5 else "A"            # 0.5보다 크면 B, 아니면 A
    last = (label, round(float(p), 2))         # 마지막 판정을 기억해 둔다

    # 학습/추론 구역
    cv2.rectangle(frame, (270, 190), (370, 290), (0, 255, 0), 2)   # 사각형을 화면에 그린다
    info = f"pred {label} (p_B={p:.2f})  samples A:{y.count(0)} B:{y.count(1)}"
    if losses:                                 # 학습을 한 번이라도 했으면
        info += f"  loss {losses[-1]:.3f}"     # 마지막 벌점도 표시한다
    cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, "1: add A  2: add B  t: train 200 steps  q: quit",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.imshow("train a neuron", frame)        # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다

    # 예시 저장
    if key in (ord("1"), ord("2")):            # 1이나 2를 누르면 예시를 저장한다
        X.append(feat)                         # 지금 특징
        y.append(0 if key == ord("1") else 1)  # 1 키는 A(0), 2 키는 B(1)
    elif key == ord("t") and 0 in y and 1 in y:   # t 키, A와 B 예시가 모두 있을 때만
        Xa, ya = np.array(X), np.array(y)      # 목록을 숫자 표로 바꾼다
        for _ in range(200):                   # 예측, 채점, 수정을 200번
            pa = 1 / (1 + np.exp(-(Xa @ w + b)))           # 예측
            w = w - 5.0 * Xa.T @ (pa - ya) / len(ya)       # 수정: 가중치 (학습률 5.0)
            b = b - 5.0 * np.mean(pa - ya)                 # 수정: 편향
        pa = 1 / (1 + np.exp(-(Xa @ w + b)))   # 학습 뒤 다시 예측해서
        loss = -np.mean(ya * np.log(pa + 1e-9) + (1 - ya) * np.log(1 - pa + 1e-9))   # 벌점 계산
        losses.append(float(loss))             # 벌점 기록에 추가한다
    elif key == ord("q"):                      # q 키를 누르면 끝낸다
        break

print("예시:", len(y), "개, 학습 횟수:", len(losses), "번, 벌점 기록:", [round(v, 3) for v in losses])
print("가중치:", w.round(2).tolist(), " 편향:", round(b, 2), " 마지막 판정:", last)
cap.release()
cv2.destroyAllWindows()
