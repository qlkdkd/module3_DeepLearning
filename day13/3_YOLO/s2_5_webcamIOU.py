import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                     # 검출 모델 (추적에도 같은 모델을 쓴다)

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

all_ids = set()                                # 지금까지 나온 번호 전체
most_at_once = 0                               # 한 화면에 동시에 있었던 가장 많은 사람 수
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    r = model.track(
        frame, persist=True, classes=[0], conf=0.4, verbose=False
    )[0]   # 사람만 추적, 앞 화면의 번호를 이어 쓴다
    ids = [] if r.boxes.id is None else [int(i) for i in r.boxes.id.tolist()]   # 이번 화면의 번호들
    all_ids.update(ids)                        # 전체 번호 모음에 더한다
    most_at_once = max(most_at_once, len(ids)) # 동시에 있던 최대 인원
    view = r.plot()                            # 번호가 붙은 박스를 그린 사본
    cv2.putText(view, f"now {len(ids)}  max at once {most_at_once}  ids used {len(all_ids)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)   # 인원과 번호 수
    cv2.imshow("track ids", view)              # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print(f"쓰인 번호 {len(all_ids)}개, 동시 최대 {most_at_once}명, 번호가 바뀐 횟수(대략) {max(len(all_ids) - most_at_once, 0)}")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
