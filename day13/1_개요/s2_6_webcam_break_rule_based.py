import cv2

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

cv2.namedWindow("rule")                        # 트랙바를 붙일 창을 먼저 만든다
cv2.createTrackbar("threshold", "rule", 100, 255, lambda v: None)   # 판정 기준 (0~255, 처음 100)
means = []                                     # 프레임마다 잰 평균 밝기
counts = {"OK": 0, "NG": 0}                    # 판정 횟수
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    thr = cv2.getTrackbarPos("threshold", "rule")              # 지금 기준값
    roi = cv2.cvtColor(frame[190:290, 270:370], cv2.COLOR_BGR2GRAY)   # 가운데 100x100을 흑백으로
    m = float(roi.mean())                      # 사각형 안의 평균 밝기 = 규칙이 보는 숫자 하나
    result = "OK" if m > thr else "NG"         # 규칙: 기준보다 밝으면 OK
    means.append(m)
    counts[result] += 1
    color = (0, 200, 0) if result == "OK" else (0, 0, 255)     # OK는 초록, NG는 빨강
    cv2.rectangle(frame, (270, 190), (370, 290), color, 3)     # 판정 영역을 그린다
    cv2.putText(frame, f"{result}  mean {m:.0f}  thr {thr}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)   # 판정과 숫자
    cv2.imshow("rule", frame)                  # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

if means:
    print(f"평균 밝기 범위: {min(means):.0f} ~ {max(means):.0f}, 판정 횟수: {counts}")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
