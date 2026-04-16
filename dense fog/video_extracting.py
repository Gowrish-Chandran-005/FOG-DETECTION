import cv2
import os

def extract_frames(video_path, output_folder, frame_interval=30):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            filename = os.path.join(output_folder, f"{saved_count}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"Finished {video_path} → Saved {saved_count} images")


# ====== CHANGE THESE LINES ======
extract_frames("1.mp4", "dense fog", 30)
extract_frames("2.mp4", "dense fog", 30)
extract_frames("3.mp4", "dense fog", 30)
extract_frames("4.mp4", "dense fog", 30)
extract_frames("5.mp4", "dense fog", 30)