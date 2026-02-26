import cv2
import os
from datetime import datetime

class VideoRecorder:
    def __init__(self, config):
        self.config = config['video']
        self.recording_path = config['video']['recording_path']
        self.resolution = tuple(config['video']['resolution'])
        self.fps = config['video']['fps']
        self.writer = None
        self.filename = None
        self.frame_count = 0
        self.start_time = datetime.now()
        
    def start_recording(self):
        if not os.path.exists(self.recording_path):
            os.makedirs(self.recording_path)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.recording_path, f"webcam_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            self.filename,
            fourcc,
            self.fps,
            self.resolution
        )
        if self.writer.isOpened():
            print(f"✅ Video recording started: {self.filename}")
        else:
            print(f"❌ Failed to start video recording: {self.filename}")
            # Try alternative codec
            self.filename = os.path.join(self.recording_path, f"webcam_{timestamp}_alt.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            self.writer = cv2.VideoWriter(
                self.filename,
                fourcc,
                self.fps,
                self.resolution
            )
            if self.writer.isOpened():
                print(f"✅ Video recording started (alternative codec): {self.filename}")
            else:
                print("❌ Failed to start video recording with alternative codec")
        
    def record_frame(self, frame):
        if self.writer:
            # Resize frame to match the expected resolution
            resized_frame = cv2.resize(frame, self.resolution)
            self.writer.write(resized_frame)
            self.frame_count += 1
            if self.frame_count % 100 == 0:  # Print every 100 frames
                print(f"📹 Recorded {self.frame_count} frames")
        else:
            print("⚠ Video writer not initialized - frame not recorded")
            
    def stop_recording(self):
        if self.writer:
            self.writer.release()
            self.writer = None
            duration = (datetime.now() - self.start_time).total_seconds()
            print(f"✅ Video recording stopped: {self.filename}, {self.frame_count} frames, {duration:.2f}s")
            return {
                'filename': self.filename,
                'frame_count': self.frame_count,
                'duration': duration,
                'fps': self.frame_count / duration if duration > 0 else 0
            }
        return None
