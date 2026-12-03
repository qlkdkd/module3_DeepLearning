import hashlib
import os
import time
import cv2

LABELS = {ord("1"): "ok", ord("2"): "scratch"}              # 키와 종류 이름
root = "cls_dataset"                                        # 분류 데이터셋 폴더

def assign(group):                                          # 3-2와 같은 해시 분할
    h = int(hashlib.md5(group.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 90 else "test"

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

session = time.strftime("s%Y%m%d_%H%M%S")                   # 세션 이름 = 시작 시각
split = assign(session)                                     # 이 세션의 사진이 갈 분할
label, counts = "ok", {}                                    # 지금 종류, (분할, 종류)별 저장 수
while True:
    ok, frame = cap.read()
    if not ok:
        break
    view = frame.copy()
    cv2.putText(view, f"session {session} -> {split}   label: {label}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(view, "1/2: label  space: save  n: new session  q: quit", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(view, str(counts), (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imshow("split while collecting", view)
    key = cv2.waitKey(1) & 0xFF
    if key in LABELS:                                       # 1, 2 키: 종류 바꾸기
        label = LABELS[key]
    elif key == ord(" "):                                   # 스페이스: 저장
        d = os.path.join(root, split, label)                # 예: cls_dataset/train/ok
        os.makedirs(d, exist_ok=True)
        n = len(os.listdir(d))                              # 폴더에 이미 있는 장수로 번호를 정한다
        if cv2.imwrite(os.path.join(d, f"{session}_{n:04d}.jpg"), frame):
            counts[(split, label)] = counts.get((split, label), 0) + 1
    elif key == ord("n"):                                   # n 키: 자리나 조명을 바꿨을 때 새 세션
        session = time.strftime("s%Y%m%d_%H%M%S")
        split = assign(session)
    elif key == ord("q"):
        break

print("저장 수(분할, 종류):", counts)
cap.release()
cv2.destroyAllWindows()
