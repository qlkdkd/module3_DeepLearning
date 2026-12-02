import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

train, val = [], []                            # (특징, 정답) 목록. 정답은 0(A) 또는 1(B)

def memorize(x, data):                         # 외우기 모델: 가장 가까운 예시 하나의 답
    d = [np.linalg.norm(x - f) for f, _ in data]   # 예시마다 거리
    return data[int(np.argmin(d))][1]

def average(x, data):                          # 평균 모델: 종류별 평균에 더 가까운 쪽
    c = [np.mean([f for f, y in data if y == k], axis=0) for k in (0, 1)]   # A, B 평균색
    return int(np.linalg.norm(x - c[1]) < np.linalg.norm(x - c[0]))

def accuracy(model, test, data):               # test 예시를 data로 판정했을 때 맞힌 비율
    return np.mean([model(f, data) == y for f, y in test]) if test else 0.0

text = "1/2: train A/B  3/4: val A/B"          # 처음 안내 문구
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    feat = frame[190:290, 270:370].reshape(-1, 3).mean(axis=0)   # 특징: 가운데 평균색
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key in (ord("1"), ord("2")):            # 학습용 예시
        train.append((feat, key - ord("1")))   # 1이면 A(0), 2면 B(1)
    elif key in (ord("3"), ord("4")):          # 검증용 예시
        val.append((feat, key - ord("3")))     # 3이면 A(0), 4면 B(1)
    elif key == ord("q"):                      # q 키: 끝낸다
        break
    if len({y for _, y in train}) == 2:        # 학습용에 두 종류가 다 있으면 점수를 낸다
        scores = {name: (accuracy(m, train, train), accuracy(m, val, train)) for name, m in (("memorize", memorize), ("average", average))}   # 모델별 (학습 점수, 검증 점수)
        text = "  ".join(f"{k}: train {a:.0%} val {v:.0%}" for k, (a, v) in scores.items())   # 학습 점수와 검증 점수
    cv2.rectangle(frame, (270, 190), (370, 290), (0, 255, 0), 2)    # 특징을 재는 영역
    cv2.putText(frame, f"train {len(train)}  val {len(val)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)   # 모은 수
    cv2.putText(frame, text, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)   # 점수
    cv2.imshow("overfit", frame)               # 창에 보여 준다

print("학습용", len(train), "개, 검증용", len(val), "개 /", text)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
