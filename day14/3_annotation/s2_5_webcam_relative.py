import cv2

CAM = 0                                        # 노트북 웹캠은 보통 0, 검사용 USB 카메라는 1이나 2
cap = cv2.VideoCapture(CAM)                    # 카메라를 연다
if not cap.isOpened():                         # 열리지 않으면
    print("카메라를 열 수 없다. 번호를 1로 바꿔 보거나 연결을 확인한다.")
    raise SystemExit                           # 프로그램을 끝낸다

def iou(a, b):                                 # (x, y, 폭, 높이) 박스 두 개의 IoU
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]   # 오른쪽 아래 모서리
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))   # 겹친 폭
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))   # 겹친 높이
    inter = iw * ih                            # 겹친 넓이
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)

ious = []                                      # 측정한 IoU 목록
while True:
    ok, frame = cap.read()                     # 카메라에서 한 장 읽는다
    if not ok:
        break
    frame = cv2.resize(frame, (640, 480))      # 크기를 640x480으로 맞춘다
    cv2.putText(frame, f"space: freeze and draw A, B   done {len(ious)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)   # 안내
    cv2.imshow("two labelers", frame)          # 창에 보여 준다
    key = cv2.waitKey(1) & 0xFF                # 누른 키를 읽는다
    if key == ord(" "):                        # 스페이스: 멈추고 두 사람이 차례로 그린다
        still = frame.copy()                   # 멈춘 화면
        a = cv2.selectROI("labeler A", still, showCrosshair=False)   # A가 그린다 (Enter로 확정)
        b = cv2.selectROI("labeler B", still, showCrosshair=False)   # B가 그린다
        cv2.destroyWindow("labeler A")         # 그리기 창을 닫는다
        cv2.destroyWindow("labeler B")
        if a[2] > 0 and b[2] > 0:              # 둘 다 그렸으면
            ious.append(iou(a, b))
            print(f"A {tuple(a)}  B {tuple(b)}  IoU {ious[-1]:.2f}")
    elif key == ord("q"):                      # q 키: 끝낸다
        break

if ious:
    print(f"{len(ious)}번 측정, IoU 평균 {sum(ious) / len(ious):.2f}, 가장 낮은 값 {min(ious):.2f}")
cap.release()                                  # 카메라를 닫는다
cv2.destroyAllWindows()                        # 창을 닫는다
