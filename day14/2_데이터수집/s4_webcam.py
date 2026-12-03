import csv
import os
import time
import cv2

LABELS = {ord("1"): "ok", ord("2"): "scratch", ord("3"): "dent"}   # 키와 종류 이름
root = "dataset_raw"                                               # 저장 폴더 (경로는 영문으로)
os.makedirs(root, exist_ok=True)                                   # 폴더가 없으면 만든다
log = open(os.path.join(root, "meta.csv"), "a", newline="", encoding="utf-8")   # 기록 파일 (이어 쓰기)
writer = csv.writer(log)

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

label, msg, saved = "ok", "", {v: 0 for v in LABELS.values()}     # 지금 종류, 안내 문구, 종류별 저장 수
while True:
    ok, frame = cap.read()                     # 한 장 읽는다
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()   # 선명도 (2-4)
    bright = gray.mean()                       # 평균 밝기
    view = frame.copy()
    cv2.putText(view, f"label: {label}  sharp {sharp:.0f}  bright {bright:.0f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(view, "  ".join(f"{k}:{v}" for k, v in saved.items()), (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(view, msg, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("collector", view)
    key = cv2.waitKey(1) & 0xFF
    if key in LABELS:                          # 1,1 2, 3 키: 종류 바꾸기
        label = LABELS[key]
    elif key == ord(" "):                      # 스페이스: 저장 시도
        if sharp < 50:
            msg = "not saved: blurry"          # 흐리면 저장하지 않는다
        elif bright < 40:
            msg = "not saved: too dark"        # 어두우면 저장하지 않는다
        else:
            name = time.strftime("%Y%m%d_%H%M%S") + f"_{label}_{saved[label]:05d}.jpg"   # 날짜_시각_종류_번호
            if cv2.imwrite(os.path.join(root, name), frame):                            # 저장 성공했을 때만
                writer.writerow([name, label, round(sharp, 1), round(bright, 1)])      # 기록 파일에 한 줄
                saved[label] += 1
                msg = f"saved {name}"
    elif key == ord("q"):                      # q 키로 끝낸다
        break

log.close()
print("저장한 사진 수:", saved)
cap.release()
cv2.destroyAllWindows()
