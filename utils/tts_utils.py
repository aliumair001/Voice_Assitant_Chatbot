import torch
from transformers import VitsModel, AutoTokenizer
import scipy.io.wavfile
import tempfile
import numpy as np
import os

class SimpleTTS:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cpu"
        self.load_model()
    
    def load_model(self):
        """Load simple VITS TTS model"""
        try:
            print("🔄 Loading Simple TTS model...")
            
            self.tokenizer = AutoTokenizer.from_pretrained("facebook/mms-tts-eng")
            self.model = VitsModel.from_pretrained("facebook/mms-tts-eng")
            self.model = self.model.to(self.device)
            
            print("✅ Simple TTS model loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading TTS model: {e}")
            raise
    
    def generate_speech(self, text):
        """Convert text to speech"""
        try:
            # Limit text length to avoid issues
            if len(text) > 500:
                text = text[:500] + "..."
            
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                output = self.model(**inputs)
                waveform = output.waveform.cpu().numpy().squeeze()
            
            sample_rate = self.model.config.sampling_rate
            print(f"✅ Generated audio: {len(waveform)} samples, {sample_rate}Hz")
            return waveform, sample_rate
            
        except Exception as e:
            print(f"❌ Speech generation error: {e}")
            raise

# Global instance
simple_tts = SimpleTTS()

def simple_text_to_speech(text):
    """Simple text to speech conversion"""
    try:
        print(f"🔄 Converting text to speech: {text[:100]}...")
        audio_array, sample_rate = simple_tts.generate_speech(text)
        
        # Create temporary file with proper permissions
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            scipy.io.wavfile.write(tmp_file.name, sample_rate, audio_array)
            print(f"✅ Audio file saved: {tmp_file.name}")
            return tmp_file.name
            
    except Exception as e:
        print(f"❌ TTS conversion error: {e}")
        # Fallback audio - create a longer, more noticeable beep
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            sample_rate = 22050
            duration = 2.0  # 2 seconds
            t = np.linspace(0, duration, int(sample_rate * duration))
            audio_array = 0.5 * np.sin(2 * np.pi * 440 * t)  # A tone
            scipy.io.wavfile.write(tmp_file.name, sample_rate, audio_array)
            print(f"⚠️  Using fallback audio: {tmp_file.name}")
            return tmp_file.name