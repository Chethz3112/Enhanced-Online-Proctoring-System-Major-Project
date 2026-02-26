import pyaudio
import numpy as np
import threading
from collections import deque
import whisper
import time

class AudioMonitor:
    def __init__(self, config):
        self.config = config['detection']['audio_monitoring']
        self.sample_rate = self.config['sample_rate']
        self.chunk_size = 512  # 32ms chunks for low latency
        self.energy_threshold = self.config['energy_threshold']
        self.zcr_threshold = self.config['zcr_threshold']
        self.running = False
        self.audio_buffer = deque(maxlen=15)  # 480ms buffer
        self.alert_system = None
        self.alert_logger = None
        self.last_voice_time = 0  # Track last voice detection time

        if self.config['whisper_enabled']:
            self.whisper_model = whisper.load_model(self.config['whisper_model'])
        
    def start(self):
        """Start audio monitoring thread"""
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        
    def stop(self):
        """Stop audio monitoring"""
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1)
            
    def _run(self):
        """Main audio processing loop"""
        p = pyaudio.PyAudio()
        stream = p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        
        try:
            while self.running:
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                audio = np.frombuffer(data, dtype=np.int16)
                self.audio_buffer.append(audio)
                
                if self._is_voice(audio):
                    self._handle_voice_detection()
                    
        finally:
            stream.stop_stream()
            stream.close()
            p.terminate()
    
    def _is_voice(self, audio):
        """Ultra-fast voice detection"""
        audio_norm = audio / 32768.0

        # 1. Energy detection
        energy = np.mean(audio_norm**2)
        if energy < self.energy_threshold:
            return False

        # 2. Zero-crossing rate
        zcr = np.mean(np.abs(np.diff(np.sign(audio_norm))))
        if zcr > self.zcr_threshold:
            return False

        # 3. Additional check: RMS amplitude
        rms = np.sqrt(np.mean(audio_norm**2))
        if rms < 0.005:  # Lowered RMS threshold
            return False

        return True
    
    def _handle_voice_detection(self):
        """Process detected voice"""
        self.last_voice_time = time.time()  # Update last voice detection time
        print(f"🎤 Voice detected at {time.strftime('%H:%M:%S')}")  # Debug print
        if self.alert_system:
            self.alert_system.speak_alert("VOICE_DETECTED")
        else:
            print("⚠ Alert system not available for voice alerts")

        if self.alert_logger:
            self.alert_logger.log_alert("VOICE_DETECTED", "Voice activity detected")

        if self.config['whisper_enabled']:
            self._process_with_whisper()

    def is_noise_detected(self):
        """Check if voice was detected recently (within last 2 seconds)"""
        return time.time() - self.last_voice_time < 2.0
    
    def _process_with_whisper(self):
        """Optional Whisper processing"""
        try:
            audio = np.concatenate(self.audio_buffer)
            result = self.whisper_model.transcribe(
                audio.astype(np.float32) / 32768.0,
                fp16=False,
                language='en'
            )
            
            text = result['text'].strip().lower()
            if any(word in text for word in ['help', 'answer', 'whisper']):
                if self.alert_system:
                    self.alert_system.speak_alert("SPEECH_VIOLATION")
                    
        except Exception as e:
            if self.alert_logger:
                self.alert_logger.log_alert("WHISPER_ERROR", str(e))