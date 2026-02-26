import cv2
import numpy as np
from mss import mss
from datetime import datetime
import os
import threading
import time

class ScreenRecorder:
    def __init__(self, config):
        self.config = config['screen']
        self.monitor = {'top': 0, 'left': 0, 'width': 1920, 'height': 1080}  # Default values
        self.writer = None
        self.frame_count = 0
        self.recording_path = config['video']['recording_path']
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        
    def _initialize_sct(self):
        """Initialize MSS in the thread where it will be used"""
        self.sct = mss()
        monitors = self.sct.monitors
        if len(monitors) > self.config['monitor_index'] + 1:  # +1 because monitor 0 is all screens
            self.monitor = monitors[self.config['monitor_index'] + 1]
        else:
            self.monitor = monitors[1]  # Default to first monitor
        
    def start_recording(self):
        if not os.path.exists(self.recording_path):
            os.makedirs(self.recording_path)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = os.path.join(self.recording_path, f"screen_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # Initialize writer with monitor dimensions
        self._initialize_sct()
        self.writer = cv2.VideoWriter(
            self.filename,
            fourcc,
            self.config['fps'],
            (self.monitor['width'], self.monitor['height'])
        )

        if self.writer.isOpened():
            print(f"✅ Screen recording started: {self.filename}")
        else:
            print(f"❌ Failed to start screen recording with mp4v codec: {self.filename}")
            # Try alternative codec
            self.filename = os.path.join(self.recording_path, f"screen_{timestamp}_alt.mp4")
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
            self.writer = cv2.VideoWriter(
                self.filename,
                fourcc,
                self.config['fps'],
                (self.monitor['width'], self.monitor['height'])
            )
            if self.writer.isOpened():
                print(f"✅ Screen recording started (alternative codec): {self.filename}")
            else:
                print("❌ Failed to start screen recording with alternative codec")

        # Start capture thread
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._capture_loop)
        self.thread.start()
        
    def _capture_loop(self):
        """Main capture loop running in separate thread"""
        self._initialize_sct()  # Initialize MSS in this thread
        
        while not self.stop_event.is_set():
            with self.lock:
                screenshot = self.sct.grab(self.monitor)
                frame = np.array(screenshot)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                
                if self.writer:
                    self.writer.write(frame)
                    self.frame_count += 1
                
            # Control capture rate
            time.sleep(1.0 / self.config['fps'])
    
    def stop_recording(self):
        """Stop recording and clean up"""
        self.stop_event.set()
        if self.thread:
            self.thread.join()
            self.thread = None

        if self.writer:
            self.writer.release()
            self.writer = None
            duration = self.frame_count / self.config['fps'] if self.frame_count > 0 else 0
            print(f"✅ Screen recording stopped: {self.filename}, {self.frame_count} frames, {duration:.2f}s")
            return {
                'filename': self.filename,
                'frame_count': self.frame_count,
                'duration': duration
            }
        else:
            print("⚠ Screen writer not initialized - no recording to stop")
            return None
