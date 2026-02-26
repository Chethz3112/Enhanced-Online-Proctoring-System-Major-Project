import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class MouthMonitor:
    def __init__(self, config):
        # Create the FaceLandmarker using the new MediaPipe Tasks API
        base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True
        )
        
        self.face_landmarker = vision.FaceLandmarker.create_from_options(options)
        
        # Frame counter for video timestamps
        self.frame_count = 0
            
        self.mouth_threshold = config['detection']['mouth']['movement_threshold']
        self.mouth_movement_count = 0
        self.last_mouth_time = None
        self.alert_logger = None  # Will be set externally
        
    def set_alert_logger(self, alert_logger):
        self.alert_logger = alert_logger
        
    def monitor_mouth(self, frame):
        # Increment frame count for timestamp
        self.frame_count += 1
        timestamp_ms = int(self.frame_count * 33.33)  # Approximate timestamp in ms (30fps)
        
        # Convert frame to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Use the new MediaPipe Tasks API
        results = self.face_landmarker.detect_for_video(rgb_frame, timestamp_ms)
        
        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return False
            
        face_landmarks = results.face_landmarks[0]
        
        # Get mouth landmarks (using more points for better accuracy)
        mouth_points = [
            13,  # Upper inner lip
            14,  # Lower inner lip
            78,  # Right corner
            306,  # Left corner
            312,  # Upper outer lip
            317,  # Lower outer lip
        ]
        
        # Calculate mouth openness
        upper_lip = face_landmarks[13].y
        lower_lip = face_landmarks[14].y
        mouth_open = lower_lip - upper_lip
        
        # Calculate mouth width
        right_corner = face_landmarks[78].x
        left_corner = face_landmarks[306].x
        mouth_width = abs(right_corner - left_corner)
        
        if mouth_open > 0.03 or mouth_width > 0.2:  # Thresholds for mouth movement
            self.mouth_movement_count += 1
            
            if self.mouth_movement_count > self.mouth_threshold and self.alert_logger:
                self.alert_logger.log_alert(
                    "MOUTH_MOVEMENT", 
                    "Excessive mouth movement detected (possible talking)"
                )
                self.mouth_movement_count = 0
            return True
        else:
            self.mouth_movement_count = max(0, self.mouth_movement_count - 1)
            return False