import cv2
import time
from classificationface import classify_faces


def classify_from_camera(db_path):
    """
    使用摄像头进行实时人脸分类，并显示 FPS
    """
    cap = cv2.VideoCapture(1)  # 摄像头索引，根据实际情况修改cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    prev_time = 0
    fps_display_interval = 0.1  # 100ms 刷新一次
    fps = 0
    frames = 0

    while True:
        ret, frame = cap.read()
        print(frame.shape, "current = ", time.time())
        if not ret:
            break

        # 调用 classify_faces 核心逻辑处理单帧
        # 假设 classify_faces 能处理单张图片并返回结果
        result = classify_faces(frame, None, db_path=db_path, return_result=True)

        # FPS 计算
        current_time = time.time()
        elapsed = current_time - prev_time
        frames = frames + 1
        if elapsed > fps_display_interval:
            fps = frames / elapsed
            frames = 0
            prev_time = current_time

        # 显示结果和 FPS
        cv2.putText(frame, f"Result: {result}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"FPS: {fps:.2f}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("Camera Classification", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # 按 ESC 退出
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    classify_from_camera(db_path="C:/Users/z1305/Desktop/Work/MyCode/classifyFace/face_db.pkl")
