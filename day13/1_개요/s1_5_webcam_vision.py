import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

mode = 1                                       # 1 분류, 2 검출, 3 세그멘테이션
names = {1: "classify", 2: "detect", 3: "segment"}   # 화면에 보여 줄 이름
answer = ""                                    # 마지막 답 (끝날 때 출력)
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)            # 흑백으로 바꾼다
    gray = cv2.GaussianBlur(gray, (7, 7), 0)                  # 잡티를 줄인다
    diff = cv2.absdiff(gray, np.full_like(gray, np.median(gray)))   # 화면의 대표 밝기(배경)와의 차이
    mask = (diff > 40).astype(np.uint8) * 255                 # 배경과 40 넘게 다르면 물체 픽셀
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # 작은 점은 지운다
    view = frame.copy()                        # 결과를 그릴 사본
    if mode == 1:                              # 분류: 사진 전체에 답 하나
        ratio = mask.mean() / 255              # 물체 픽셀의 비율
        answer = "OBJECT" if ratio > 0.02 else "EMPTY"         # 2%가 넘으면 물체가 있다고 본다
        cv2.putText(view, f"{answer} ({ratio:.1%})", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)   # 답 하나를 크게 쓴다
    elif mode == 2:                            # 검출: 물체마다 박스 하나
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # 물체 덩어리 찾기
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 1500]    # 작은 덩어리는 뺀다
        for x, y, w, h in boxes:               # 덩어리마다 박스를 그린다
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)   # 초록 박스
        answer = f"{len(boxes)} boxes"         # 답 = 박스 목록
    else:                                      # 세그멘테이션: 픽셀마다 답
        view[mask > 0] = (0.5 * view[mask > 0] + (0, 128, 0)).astype(np.uint8)   # 물체 픽셀을 초록으로 칠한다
        answer = f"{int((mask > 0).sum())} pixels"             # 답 = 물체 픽셀 수
    cv2.putText(view, f"[{names[mode]}] {answer}  1/2/3: mode  q: quit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)   # 모드와 안내
    cv2.imshow("three tasks", view)            # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key in (ord("1"), ord("2"), ord("3")):  # 1, 2, 3 키: 일을 바꾼다
        mode = key - ord("0")
    elif key == ord("q"):                      # q 키: 끝낸다
        break

print("마지막 모드:", names[mode], " 마지막 답:", answer)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
