import cv2

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

cv2.namedWindow("confidence")                  # 트랙바를 붙일 창
cv2.createTrackbar("threshold", "confidence", 100, 255, lambda v: None)   # 판정 기준 밝기
cv2.createTrackbar("min conf x100", "confidence", 70, 100, lambda v: None) # 이보다 낮은 신뢰도는 모르겠음
counts = {"OK": 0, "NG": 0, "UNSURE": 0}       # 판정 횟수
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    thr = cv2.getTrackbarPos("threshold", "confidence")        # 기준 밝기
    need = cv2.getTrackbarPos("min conf x100", "confidence") / 100   # 필요한 신뢰도 (0.70이면 70)
    m = float(cv2.cvtColor(frame[190:290, 270:370], cv2.COLOR_BGR2GRAY).mean())   # 가운데 평균 밝기
    gap = abs(m - thr)                         # 기준에서 떨어진 거리
    conf = 0.5 + 0.5 * min(gap / 60, 1.0)      # 거리 0이면 0.5(반반), 60 이상 떨어지면 1.0
    result = ("OK" if m > thr else "NG") if conf >= need else "UNSURE"   # 확신이 모자라면 모르겠음
    counts[result] += 1
    color = {"OK": (0, 200, 0), "NG": (0, 0, 255), "UNSURE": (0, 200, 255)}[result]   # 판정별 색
    cv2.rectangle(frame, (270, 190), (370, 290), color, 3)     # 판정 영역
    cv2.rectangle(frame, (10, 60), (10 + int(300 * conf), 80), color, -1)          # 신뢰도 막대
    cv2.line(frame, (10 + int(300 * need), 55), (10 + int(300 * need), 85), (255, 255, 255), 2)   # 필요한 신뢰도 위치
    cv2.putText(frame, f"{result}  conf {conf:.2f}  mean {m:.0f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)   # 판정과 신뢰도
    cv2.imshow("confidence", frame)            # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

total = sum(counts.values())                   # 전체 판정 수
if total:
    print("판정 비율:", {k: f"{v / total:.0%}" for k, v in counts.items()})
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
