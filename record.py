import cv2
import time
import os
import re

label = input("Class name: ").strip()
samples = int(input("how many videos to record: "))

if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 _-]*", label):
    raise SystemExit("Enter one label without path separators.")
save_path = os.path.join("data", label)
if os.path.islink(save_path):
    raise SystemExit("Choose a plain local folder.")
os.makedirs(save_path, exist_ok=True)
numbers = [int(m[1]) for f in os.listdir(save_path)
           if (m := re.fullmatch(re.escape(label) + r"_(\d+)\.mp4", f))]
start_count = max(numbers, default=0)
if input("This records raw video to data/. Type RECORD to proceed: ") != "RECORD":
    raise SystemExit("Cancelled.")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 256)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 256)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

print("\nCamera ready")
print("Press ENTER to record video | press Q to quit\n")

count = start_count
while count < start_count + samples:
    ret, frame = cap.read()
    cv2.imshow("preview", frame)

    key = cv2.waitKey(1)

    if key == ord('q'):
        break

    if key == 13:  # ENTER
        count += 1
        print(f"video {count}/{start_count + samples} will start in 2 seconds...")
        time.sleep(2)

        filename = f"{save_path}/{label}_{count}.mp4"
        if os.path.exists(filename):
            raise FileExistsError(filename)
        out = cv2.VideoWriter(filename, fourcc, 30, (256,256))

        record_frames = 90   # 3 seconds @30fps

        for i in range(record_frames):
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.resize(frame, (256,256))
            out.write(frame)
            cv2.imshow("preview", frame)
            cv2.waitKey(1)

        out.release()
        print("saved:", filename)

cap.release()
cv2.destroyAllWindows()
