import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다


# 커널 종류(세로, 가로, 블러링)
KERNELS = {                                    # 화면에 적용할 필터 세 개
    "vertical edge": np.array([[-1, 0, 1],     # 세로 경계: 왼쪽은 빼고 오른쪽은 더한다
                               [-2, 0, 2],
                               [-1, 0, 1]], np.float32),
    "horizontal edge": np.array([[-1, -2, -1], # 가로 경계: 위는 빼고 아래는 더한다
                                 [0, 0, 0],
                                 [1, 2, 1]], np.float32),
    "blur": np.ones((5, 5), np.float32) / 25,  # 흐림: 5x5 주변의 평균
}


shown = 0                                      # 보여 준 프레임 수를 센다
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:                                 # 못 읽으면 끝낸다
        break

    # 사진 조정
    small = cv2.resize(frame, (320, 240))      # 네 칸에 넣기 위해 작게 줄인다
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)   # 흑백으로 바꾼다
    gray = gray.astype(np.float32) / 255       # 0~1 사이 숫자로 바꾼다
    tiles = [gray]                             # 첫 칸은 원래 화면

    # 커널별 컨볼루션 적용
    for name, k in KERNELS.items():            # 필터 세 개를 차례로
        fmap = np.abs(cv2.filter2D(gray, -1, k))      # 필터를 화면 전체에 찍어 특징 맵을 만든다
        fmap = fmap / (fmap.max() + 1e-6)      # 가장 큰 값이 흰색(1)이 되도록 맞춘다
        tiles.append(np.clip(fmap, 0, 1))      # 0~1 범위로 자르고 칸 목록에 넣는다
    top = cv2.hconcat(tiles[:2])               # 위쪽 두 칸을 옆으로 붙인다
    bottom = cv2.hconcat(tiles[2:])            # 아래쪽 두 칸을 옆으로 붙인다
    view = (cv2.vconcat([top, bottom]) * 255).astype(np.uint8)   # 위아래로 붙이고 0~255로 바꾼다
    
    names = ["input"] + list(KERNELS)          # 칸마다 붙일 이름
    spots = [(5, 20), (325, 20), (5, 260), (325, 260)]          # 이름을 쓸 위치
    for (x, y), name in zip(spots, names):
        cv2.putText(view, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)   # 이름을 쓴다
    cv2.imshow("feature maps", view)           # 창에 보여 준다
    shown += 1
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키를 누르면 끝낸다
        break

print("보여 준 프레임 수:", shown)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
