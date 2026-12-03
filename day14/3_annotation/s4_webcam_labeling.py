import os
import time
import cv2

NAMES = {0: "bolt", 1: "nut", 2: "washer"}           # 종류 번호와 이름
os.makedirs("my_labels/images", exist_ok=True)       # 사진 폴더
os.makedirs("my_labels/labels", exist_ok=True)       # 라벨 폴더

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)
if not cap.isOpened():
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit

state = {"start": None, "cur": None}                 # 드래그 시작점, 지금 마우스 위치
boxes, frozen, cls, saved = [], None, 0, 0           # 그린 박스들, 멈춘 화면, 지금 종류, 저장 수

def on_mouse(event, x, y, flags, param):             # 마우스를 움직이거나 누를 때마다 불린다
    if frozen is None:                               # 화면이 멈춰 있을 때만 그린다
        return
    if event == cv2.EVENT_LBUTTONDOWN:               # 왼쪽 버튼 누름: 드래그 시작
        state["start"], state["cur"] = (x, y), (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and state["start"]:   # 드래그 중: 지금 위치 기록
        state["cur"] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP and state["start"]:   # 버튼 뗌: 박스 완성
        (x1, y1), (x2, y2) = state["start"], (x, y)
        if abs(x2 - x1) >= 10 and abs(y2 - y1) >= 10:       # 가이드: 10픽셀 미만은 그리지 않는다 (2-1)
            boxes.append((cls, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))   # 어느 방향으로 끌어도 왼쪽 위, 오른쪽 아래로 정리
        state["start"] = None

cv2.namedWindow("labeler")
cv2.setMouseCallback("labeler", on_mouse)            # 이 창의 마우스 동작을 on_mouse로 보낸다
while True:
    if frozen is None:                               # 실시간 화면
        ok, frame = cap.read()
        if not ok:
            break
        view = frame.copy()
    else:                                            # 멈춘 화면 위에 박스를 그린다
        view = frozen.copy()
        for c, x1, y1, x2, y2 in boxes:
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(view, NAMES[c], (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if state["start"]:                           # 드래그 중인 박스는 얇은 노란 선
            cv2.rectangle(view, state["start"], state["cur"], (0, 255, 255), 1)
    mode = "LIVE (space: freeze)" if frozen is None else f"FROZEN class={NAMES[cls]} boxes={len(boxes)} (s: save, u: undo, space: live)"
    cv2.putText(view, mode, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("labeler", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(" "):                              # 스페이스: 멈춤 <-> 실시간
        frozen = None if frozen is not None else frame.copy()
        boxes.clear()
    elif key in (ord("0"), ord("1"), ord("2")):      # 숫자 키: 종류 바꾸기
        cls = key - ord("0")
    elif key == ord("u") and boxes:                  # u: 마지막 박스 취소
        boxes.pop()
    elif key == ord("s") and frozen is not None:     # s: 사진과 라벨 저장
        name = time.strftime("%Y%m%d_%H%M%S")        # 사진과 라벨에 같은 이름을 쓴다
        H, W = frozen.shape[:2]
        cv2.imwrite(f"my_labels/images/{name}.jpg", frozen)
        with open(f"my_labels/labels/{name}.txt", "w", encoding="utf-8") as f:
            for c, x1, y1, x2, y2 in boxes:          # 박스마다 YOLO 한 줄 (1-2)
                f.write(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}\n")
        saved += 1
        frozen = None                                # 저장 후 실시간으로 돌아간다
        boxes.clear()
    elif key == ord("q"):                            # q: 끝내기
        break

print("저장한 사진 수:", saved)
cap.release()
cv2.destroyAllWindows()
