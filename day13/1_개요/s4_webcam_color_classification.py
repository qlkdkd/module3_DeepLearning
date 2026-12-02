import cv2
import numpy as np

# 카메라 연결
CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

examples = {"A": [], "B": []}                  # 종류별로 모은 예시(평균색)
last = None                                    # 마지막 판정
while True:
    # 웹캠 설정
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    roi = frame[190:290, 270:370]              # 가운데 100x100 사각형을 잘라 온다

    # 평균 색 구하기
    feat = roi.reshape(-1, 3).mean(axis=0)     # 사각형 안의 평균색(B, G, R) = 특징
    text = "1: add A, 2: add B"                # 예시가 부족할 때 보여 줄 안내

    # 색깔로 물체 구분 -> 물체의 색 평균 구한 후, 더 가까운 색으로 판정
    # KNN 사용
    if examples["A"] and examples["B"]:        # 두 종류 예시가 모두 있으면
        centers = {k: np.mean(v, axis=0) for k, v in examples.items()}         # 종류별 평균색
        dist = {k: np.linalg.norm(feat - c) for k, c in centers.items()}       # 평균까지의 거리
        best = min(dist, key=dist.get)         # 더 가까운 종류 = 답
        other = max(dist, key=dist.get)        # 더 먼 종류
        conf = dist[other] / (dist[best] + dist[other] + 1e-6)   # 가까울수록 1에 가까운 신뢰도
        text = f"{best}  conf {conf:.2f}"
        last = (best, round(float(conf), 2))

    # 화면 표시
    cv2.rectangle(frame, (270, 190), (370, 290), (0, 255, 0), 2)    # 사각형을 그린다
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(frame, f"A:{len(examples['A'])}  B:{len(examples['B'])}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)    # 모은 예시 수
    cv2.imshow("teach by example", frame)      # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key == ord("1"):                        # 1 키: 지금 색을 A 예시로 저장
        examples["A"].append(feat)
    elif key == ord("2"):                      # 2 키: 지금 색을 B 예시로 저장
        examples["B"].append(feat)
    elif key == ord("q"):                      # q 키: 끝낸다
        break

print("모은 예시 수:", {k: len(v) for k, v in examples.items()}, " 마지막 판정:", last)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
