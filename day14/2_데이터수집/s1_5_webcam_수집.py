import os
import cv2

CONDS = ["bright_front", "bright_side", "dark_front", "dark_side"]   # 1~4번 칸: 조명 x 방향
TARGET = 5                                     # 칸마다 목표 장수
counts = {c: 0 for c in CONDS}                 # 칸마다 저장한 장수
for c in CONDS:                                # 칸마다 폴더를 만든다
    os.makedirs(os.path.join("plan_shots", c), exist_ok=True)   # plan_shots/칸 이름

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

cur = 0                                        # 지금 고른 칸 번호
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    view = frame.copy()                        # 표를 그릴 사본 (저장은 원본으로)
    for i, c in enumerate(CONDS):              # 네 칸의 진행 상황
        color = (0, 200, 0) if counts[c] >= TARGET else (0, 0, 255)   # 다 찼으면 초록
        mark = ">" if i == cur else " "        # 지금 고른 칸 표시
        cv2.putText(view, f"{mark}{i + 1} {c:13s} {counts[c]}/{TARGET}", (10, 30 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)   # 칸 이름과 장수
    cv2.putText(view, "1-4: choose cell  space: save  q: quit", (10, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)   # 안내
    cv2.imshow("plan", view)                   # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if ord("1") <= key <= ord("4"):            # 1~4 키: 칸을 고른다
        cur = key - ord("1")
    elif key == ord(" "):                      # 스페이스: 지금 칸에 저장
        c = CONDS[cur]                         # 지금 칸 이름
        counts[c] += 1                         # 장수를 하나 늘린다
        cv2.imwrite(os.path.join("plan_shots", c, f"{c}_{counts[c]:03d}.jpg"), frame)   # 칸 이름이 들어간 파일 이름
    elif key == ord("q"):                      # q 키: 끝낸다
        break

print("칸별 장수:", counts)
print("아직 부족한 칸:", [c for c in CONDS if counts[c] < TARGET] or "없음")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
