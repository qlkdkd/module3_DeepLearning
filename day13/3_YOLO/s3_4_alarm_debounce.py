detections = [0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0]   # 화면마다 검출 결과
ON_N, OFF_N = 3, 5                             # 켜는 데 필요한 연속 장수, 끄는 데 필요한 연속 장수
alarm, on_run, off_run = False, 0, 0           # 경보 상태, 연속 1 개수, 연속 0 개수
raw, stable = [], []                           # 기록용
for d in detections:                           # 화면마다
    on_run = on_run + 1 if d else 0            # 1이면 연속 1 개수를 늘리고, 0이면 0으로
    off_run = off_run + 1 if not d else 0      # 0이면 연속 0 개수를 늘리고, 1이면 0으로
    if not alarm and on_run >= ON_N:           # 꺼져 있고 3장 연속 1이면
        alarm = True                           # 켠다
    elif alarm and off_run >= OFF_N:           # 켜져 있고 5장 연속 0이면
        alarm = False                          # 끈다
    raw.append(d)
    stable.append(int(alarm))
print("검출 결과:", "".join(map(str, raw)))
print("경보 상태:", "".join(map(str, stable)))
changes = lambda s: sum(1 for i in range(1, len(s)) if s[i] != s[i - 1])   # 값이 바뀐 횟수를 센다
print("상태가 바뀐 횟수: 검출", changes(raw), "번, 경보", changes(stable), "번")
# 검출 결과: 010111101100000010
# 경보 상태: 000001111111110000
# 상태가 바뀐 횟수: 검출 8 번, 경보 2 번
