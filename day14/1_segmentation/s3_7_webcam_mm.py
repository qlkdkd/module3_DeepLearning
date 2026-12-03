import cv2
import numpy as np

MM_PER_PX = 0.25                               # 픽셀 하나가 몇 mm인지 (자를 찍어 직접 구한 값으로 바꾼다)

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

cv2.namedWindow("measure")                     # 트랙바를 붙일 창
cv2.createTrackbar("threshold", "measure", 100, 255, lambda v: None)   # 이보다 어두우면 물체
cv2.createTrackbar("clean", "measure", 2, 10, lambda v: None)          # 정리 강도 (커널 크기 = 2 x 값 + 1)
last = None                                    # 마지막 측정 (긴 변 mm, 짧은 변 mm, 정리 전후 덩어리 수)
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    thr = cv2.getTrackbarPos("threshold", "measure")           # 기준 밝기
    k = 2 * cv2.getTrackbarPos("clean", "measure") + 1         # 커널 크기 (홀수)
    mask = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < thr).astype(np.uint8) * 255   # 정리 전 마스크
    before = cv2.connectedComponents(mask)[0] - 1              # 정리 전 덩어리 수 (배경 제외)
    kernel = np.ones((k, k), np.uint8)         # 정리에 쓸 사각 커널
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)     # 열림: 작은 점을 지운다
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)   # 닫힘: 작은 구멍을 메운다
    after = cv2.connectedComponents(clean)[0] - 1              # 정리 후 덩어리 수
    view = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)             # 정리된 마스크를 보여 줄 바탕
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # 덩어리 윤곽
    if contours:
        c = max(contours, key=cv2.contourArea) # 가장 큰 덩어리
        rect = cv2.minAreaRect(c)              # 회전 사각형 ((중심), (폭, 높이), 각도)
        long_px, short_px = max(rect[1]), min(rect[1])         # 긴 변, 짧은 변 (픽셀)
        cv2.drawContours(view, [np.int32(cv2.boxPoints(rect))], 0, (0, 0, 255), 2)   # 회전 사각형을 그린다
        last = (round(long_px * MM_PER_PX, 1), round(short_px * MM_PER_PX, 1), before, after)   # mm로 바꾼 값
        cv2.putText(view, f"{last[0]} x {last[1]} mm  blobs {before} -> {after}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)   # 측정값과 덩어리 수
    cv2.imshow("measure", np.hstack([cv2.resize(frame, (320, 240)), cv2.resize(view, (320, 240))]))   # 왼쪽 원본, 오른쪽 정리된 마스크
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("마지막 측정 (긴 변 mm, 짧은 변 mm, 정리 전 덩어리, 정리 후 덩어리):", last)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
