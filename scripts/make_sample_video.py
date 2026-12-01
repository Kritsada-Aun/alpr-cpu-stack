from pathlib import Path
import cv2
import numpy as np

output_path = Path("/app/data/sample_gate.mp4")
output_path.parent.mkdir(parents=True, exist_ok=True)

width, height, fps, total_frames = 1280, 720, 15, 75
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

for i in range(total_frames):
    frame = np.full((height, width, 3), 45, dtype=np.uint8)
    # พื้นถนน
    cv2.rectangle(frame, (100, 220), (1180, 700), (70, 70, 70), -1)

    # จำลองรถวิ่งเคลื่อนลงมาผ่านกรอบ ROI และเส้น Tripwire
    y_top = 240 + i * 4
    car_x1, car_y1 = 440, y_top
    car_x2, car_y2 = 840, y_top + 180
    cv2.rectangle(frame, (car_x1, car_y1), (car_x2, car_y2), (180, 180, 190), -1)

    # จำลองกรอบป้ายทะเบียน
    px1, py1 = 560, car_y2 - 55
    px2, py2 = 720, car_y2 - 15
    cv2.rectangle(frame, (px1, py1), (px2, py2), (255, 255, 255), -1)
    cv2.rectangle(frame, (px1, py1), (px2, py2), (20, 20, 20), 2)
    cv2.putText(
        frame,
        "AB 1234",
        (px1 + 14, py2 - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (10, 10, 10),
        2,
        cv2.LINE_AA,
    )
    writer.write(frame)

writer.release()
print(f"Created {output_path} ({output_path.stat().st_size} bytes)")