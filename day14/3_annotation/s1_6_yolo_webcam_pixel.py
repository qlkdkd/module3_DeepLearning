import cv2

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

drag = {"p1": None, "p2": None, "down": False} # 끄는 중인 박스의 두 모서리
lines = []                                     # 완성된 YOLO 줄



def on_mouse(event, x, y, flags, param):       # 마우스가 움직일 때마다 불린다
    '''마우스 상호작용 콜백 함수'''
    if event == cv2.EVENT_LBUTTONDOWN:         # 누른 순간: 시작점
        drag.update(p1=(x, y), p2=(x, y), down=True)   # 두 모서리를 같은 점으로 시작
    elif event == cv2.EVENT_MOUSEMOVE and drag["down"]:   # 끄는 중: 끝점을 따라간다
        drag["p2"] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:         # 놓은 순간: 박스 완성
        drag.update(p2=(x, y), down=False)     # 끝점을 확정
        lines.append(to_yolo(drag["p1"], drag["p2"], 640, 480))   # YOLO 줄로 바꿔 쌓는다

def to_yolo(p1, p2, W, H):                     # 픽셀 두 모서리 -> YOLO 줄 (1-2의 순서)
    x1, x2 = sorted([p1[0], p2[0]])            # 왼쪽, 오른쪽
    y1, y2 = sorted([p1[1], p2[1]])            # 위, 아래
    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H   # 가운데를 사진 크기로 나눈다
    w, h = (x2 - x1) / W, (y2 - y1) / H        # 폭, 높이를 사진 크기로 나눈다
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"

cv2.namedWindow("label")                       # 마우스를 붙일 창
cv2.setMouseCallback("label", on_mouse)        # 이 창에서 마우스를 쓰면 on_mouse가 불린다
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다 (W=640, H=480)
    if drag["p1"]:                             # 박스가 있으면
        cv2.rectangle(frame, drag["p1"], drag["p2"], (0, 255, 0), 2)   # 박스를 그린다
        cv2.putText(frame, f"pixel {drag['p1']} {drag['p2']}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)   # 픽셀 좌표
        cv2.putText(frame, "yolo " + to_yolo(drag["p1"], drag["p2"], 640, 480), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)   # YOLO 숫자
    cv2.putText(frame, f"lines {len(lines)}  drag: draw  q: quit", (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)   # 안내
    cv2.imshow("label", frame)                 # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("완성된 YOLO 줄:")
for line in lines:
    print(" ", line)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
