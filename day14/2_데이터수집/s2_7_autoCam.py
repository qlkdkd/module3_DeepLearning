import os
import cv2
import numpy as np

os.makedirs("auto_pick", exist_ok=True)        # 뽑은 사진을 저장할 폴더
DIFF_MIN = 12                                  # 마지막 저장 사진과의 평균 차이가 이보다 커야 저장 (2-2)
SHARP_MIN = 80                                 # 흐림 점수가 이보다 커야 저장 (2-4)

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

last = None                                    # 마지막으로 저장한 사진의 작은 흑백판
stat = {"saved": 0, "similar": 0, "blurry": 0} # 저장, 비슷해서 건너뜀, 흐려서 건너뜀
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    small = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)   # 비교용으로 작게 줄인 흑백
    sharp = cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()   # 흐림 점수 (클수록 선명)
    diff = 255.0 if last is None else float(np.mean(cv2.absdiff(small, last)))         # 마지막 저장 사진과의 평균 차이
    if diff < DIFF_MIN:                        # 거의 같은 장면이면
        stat["similar"] += 1
    elif sharp < SHARP_MIN:                    # 다르지만 흐리면
        stat["blurry"] += 1
    else:                                      # 다르고 선명하면 저장
        stat["saved"] += 1
        cv2.imwrite(os.path.join("auto_pick", f"pick_{stat['saved']:04d}.jpg"), frame)   # 번호를 붙여 저장
        last = small                           # 비교 기준을 방금 저장한 사진으로 바꾼다
    cv2.putText(frame, f"diff {diff:.0f}  sharp {sharp:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)   # 지금 숫자
    cv2.putText(frame, f"saved {stat['saved']}  similar {stat['similar']}  blurry {stat['blurry']}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)   # 누적 결과
    cv2.imshow("auto pick", frame)             # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

total = sum(stat.values())                     # 본 장면 수
if total:
    print(f"본 장면 {total}장 중 저장 {stat['saved']}장({stat['saved'] / total:.0%}), 비슷함 {stat['similar']}, 흐림 {stat['blurry']}")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
