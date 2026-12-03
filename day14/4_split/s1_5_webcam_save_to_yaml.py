import os
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                     # 라벨 초안을 만들 모델
ROOT = "cam_dataset"                           # 데이터셋 맨 위 폴더
for sub in ("images/train", "labels/train"):   # YOLO가 찾는 폴더 모양 (1-1)
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)   # 폴더를 만든다

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

n = 0                                          # 저장한 사진 수
used = set()                                   # 라벨에 나온 종류 번호
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    r = model(frame, conf=0.5, verbose=False)[0]   # 라벨 초안
    view = r.plot()                            # 박스가 그려진 사본
    cv2.putText(view, f"space: save  saved {n}  q: quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # 안내
    cv2.imshow("dataset", view)                # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key == ord(" "):                        # 스페이스: 사진과 라벨을 짝으로 저장
        n += 1
        name = f"cam_{n:04d}"                  # 사진과 라벨은 이름이 같아야 짝이 된다
        cv2.imwrite(os.path.join(ROOT, "images/train", name + ".jpg"), frame)   # 사진
        with open(os.path.join(ROOT, "labels/train", name + ".txt"), "w", encoding="utf-8") as f:   # 라벨
            for k, (cx, cy, w, h) in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):   # 박스마다 한 줄
                f.write(f"{int(k)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
                used.add(int(k))
    elif key == ord("q"):                      # q 키: 끝낸다
        break
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다

with open(os.path.join(ROOT, "data.yaml"), "w", encoding="utf-8") as f:   # 데이터셋 안내문 (1-2)
    f.write(f"path: {os.path.abspath(ROOT)}\ntrain: images/train\nval: images/train\n")
    f.write("names:\n" + "".join(f"  {k}: {model.names[k]}\n" for k in range(len(model.names))))   # 번호: 이름
for dirpath, _, files in sorted(os.walk(ROOT)):   # 폴더 구조와 파일 수
    print(f"{dirpath}: 파일 {len(files)}개")
print("라벨에 나온 종류:", sorted(model.names[k] for k in used))
