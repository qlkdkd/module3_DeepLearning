import cv2
import numpy as np

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

def max_pool(img, k):                          # k x k 칸마다 가장 큰 값만 남긴다
    '''풀링 연산'''
    h, w = img.shape[0] // k * k, img.shape[1] // k * k            # k로 나누어떨어지게 자른다
    return img[:h, :w].reshape(h // k, k, w // k, k).max(axis=(1, 3))   # 칸 단위로 묶어 최댓값


sizes = []                                     # 단계별 지도 크기 (끝날 때 출력)
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    gray = cv2.cvtColor(cv2.resize(frame, (256, 192)), cv2.COLOR_BGR2GRAY)   # 작게 줄인 흑백 화면
    tiles, sizes = [], []

    # 풀링 단계별 이미지 크기 정도
    for k in (1, 2, 4, 8, 16):                 # 1배(원본), 2, 4, 8, 16배 풀링
        pooled = gray if k == 1 else max_pool(gray, k)                 # 풀링한 지도
        sizes.append(f"{pooled.shape[1]}x{pooled.shape[0]}")           # 가로x세로 칸 수
        big = cv2.resize(pooled, (256, 192), interpolation=cv2.INTER_NEAREST)   # 칸이 보이게 원래 크기로 늘린다
        cv2.putText(big, sizes[-1], (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)   # 칸 수를 적는다
        tiles.append(big)
    view = np.hstack(tiles[:3])                # 위 줄: 원본, 2배, 4배
    view = np.vstack([view, np.hstack(tiles[3:] + [np.zeros_like(gray)])])   # 아래 줄: 8배, 16배, 빈칸
    cv2.imshow("pooling", view)                # 창에 보여 준다
    if cv2.waitKey(1) & 0xFF == ord("q"):      # q 키로 끝낸다
        break

print("단계별 지도 크기:", sizes)
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
