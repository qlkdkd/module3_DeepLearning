import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

cv2.namedWindow("mask vs box")                 # 트랙바를 붙일 창
cv2.createTrackbar("threshold", "mask vs box", 100, 255, lambda v: None)   # 이보다 어두우면 물체
last = None                                    # 마지막 (마스크 넓이, 박스 넓이)
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    thr = cv2.getTrackbarPos("threshold", "mask vs box")       # 기준 밝기
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)             # 흑백으로
    mask = (gray < thr).astype(np.uint8)       # 마스크: 기준보다 어두우면 1, 아니면 0
    n, labels, st, _ = cv2.connectedComponentsWithStats(mask)  # 붙어 있는 덩어리별로 번호와 넓이
    view = frame.copy()                        # 결과를 그릴 사본
    if n > 1:                                  # 0번은 배경이므로 덩어리가 하나 이상 있으면
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))       # 가장 큰 덩어리 번호
        x, y, w, h, area = st[k]               # 박스 위치, 크기, 마스크 넓이
        view[labels == k] = (0, 200, 0)        # 마스크 픽셀을 초록으로 칠한다
        cv2.rectangle(view, (x, y), (x + w, y + h), (0, 0, 255), 2)   # 박스는 빨강
        last = (int(area), int(w * h))         # 끝날 때 출력할 값
        cv2.putText(view, f"mask {area} px  box {w * h} px  fill {area / (w * h):.0%}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)   # 넓이 비교
    cv2.imshow("mask vs box", view)            # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("마지막 (마스크 넓이, 박스 넓이):", last)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
