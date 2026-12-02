import csv
import sys

import cv2
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss

# 사용법
#   python s1_10_b_webcam_ml_sgd_csv.py               -> 빈 데이터로 시작
#   python s1_10_b_webcam_ml_sgd_csv.py data.csv      -> CSV를 불러와 바로 학습하고 시작
# 키
#   1 정상 예시 추가, 2 불량 예시 추가, t 학습(20 에포크)
#   l CSV 불러오기(파일 선택 창), s 지금까지 모은 데이터를 CSV로 저장, q 종료
# CSV 형식: 헤더 "x,y" (x = ROI 평균 밝기 0~1, y = 정상 0 / 불량 1). 헤더는 없어도 된다.

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
EPOCHS = 20                                    # t를 한 번 누를 때 반복하는 횟수 (원본과 동일)
SAVE_PATH = "webcam_data.csv"                  # s 키로 저장할 기본 파일 이름

xs, ys = [], []                                # 특징(밝기 0~1)과 정답(정상 0, 불량 1)
losses = []                                    # 학습할 때마다 기록한 손실
rng = np.random.default_rng(0)

model = SGDClassifier(
    loss="log_loss",           # 시그모이드 + 크로스 엔트로피 (원본의 직접 구현과 같은 식)
    penalty=None,              # 규제 없음 (원본과 동일)
    learning_rate="constant",  # 고정 학습률
    eta0=1.0,                  # 학습률. SGD는 예시 한 개마다 고치므로 원본(2.0, 평균 기울기)보다 작게 둔다
    random_state=0,
)
fitted = False                                 # 한 번이라도 학습했는지


def load_csv(path):
    """CSV에서 (x, y) 목록을 읽는다. 숫자로 바꿀 수 없는 줄(헤더 등)은 건너뛴다."""
    new_x, new_y = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                x, y = float(row[0]), int(float(row[1]))
            except ValueError:
                continue                       # 헤더나 깨진 줄
            if y in (0, 1):
                new_x.append(x)
                new_y.append(y)
    return new_x, new_y


def save_csv(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "y"])
        writer.writerows(zip(xs, ys))


def ask_csv_path():
    """파일 선택 창을 띄워 CSV 경로를 받는다. 취소하면 빈 문자열."""
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)          # OpenCV 창 뒤에 숨지 않게
    path = filedialog.askopenfilename(title="학습 데이터 CSV 선택", filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
    root.destroy()
    return path


def add_csv(path):
    new_x, new_y = load_csv(path)
    xs.extend(new_x)
    ys.extend(new_y)
    print(f"{path}: {len(new_x)}개 불러옴 (정상 {new_y.count(0)}, 불량 {new_y.count(1)})")


def train():
    """모은 예시 전체로 EPOCHS번 학습하고 손실을 기록한다."""
    global fitted
    X, Y = np.array(xs).reshape(-1, 1), np.array(ys)   # sklearn은 (예시 수, 특징 수) 모양을 원한다
    for _ in range(EPOCHS):
        idx = rng.permutation(len(Y))          # 정상만 몰아서 보고 불량만 몰아서 보지 않도록 섞는다
        model.partial_fit(X[idx], Y[idx], classes=[0, 1])   # 1 에포크: 예측, 채점, 수정
    fitted = True
    losses.append(log_loss(Y, model.predict_proba(X)[:, 1], labels=[0, 1]))


if len(sys.argv) > 1:                          # 실행할 때 CSV를 넘겼으면 불러와서 학습
    add_csv(sys.argv[1])
    if len(set(ys)) == 2:
        train()

cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))
    x = cv2.cvtColor(frame[190:290, 270:370], cv2.COLOR_BGR2GRAY).mean() / 255   # 특징: 가운데 평균 밝기 (0~1)
    p = model.predict_proba([[x]])[0, 1] if fitted else 0.5                     # 예측: 불량일 확률
    w = model.coef_[0, 0] if fitted else 0.0
    b = model.intercept_[0] if fitted else 0.0
    cv2.rectangle(frame, (270, 190), (370, 290), (0, 255, 0), 2)
    cv2.putText(frame, f"normal {ys.count(0)}  defect {ys.count(1)}  w {w:.1f} b {b:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"P(defect) {p:.2f}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if losses:
        cv2.putText(frame, f"loss {losses[0]:.3f} -> {losses[-1]:.3f}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, "1 normal  2 defect  t train  l load csv  s save csv  q quit", (10, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imshow("train (SGDClassifier)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("1"), ord("2")):            # 1 정상, 2 불량 예시 추가
        xs.append(x)
        ys.append(0 if key == ord("1") else 1)
    elif key == ord("t") and len(set(ys)) == 2:   # 두 종류가 다 있을 때만 학습
        train()
    elif key == ord("l"):                      # CSV 불러오기 → 두 종류가 있으면 바로 학습
        path = ask_csv_path()
        if path:
            add_csv(path)
            if len(set(ys)) == 2:
                train()
    elif key == ord("s") and xs:               # 모은 데이터 저장
        save_csv(SAVE_PATH)
        print(f"{SAVE_PATH}에 {len(xs)}개 저장")
    elif key == ord("q"):
        break

print(f"예시 {len(xs)}개, 학습 {len(losses)}번, 손실 기록:", [round(v, 3) for v in losses])
cap.release()
cv2.destroyAllWindows()
