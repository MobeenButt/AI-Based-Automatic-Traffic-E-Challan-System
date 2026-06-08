import cv2

class FrameExtractor:
    def __init__(self, video_path, target_fps=10):
        self.cap = cv2.VideoCapture(video_path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.target_fps = target_fps
        self.frame_interval = max(1, int(self.fps / target_fps))

    def __iter__(self):
        frame_count = 0
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            if frame_count % self.frame_interval == 0:
                yield frame_count, frame
            frame_count += 1
        self.cap.release()

    def __del__(self):
        if self.cap.isOpened():
            self.cap.release()
