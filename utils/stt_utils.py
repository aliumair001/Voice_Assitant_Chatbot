import torch
from transformers import pipeline
import tempfile
import os
from pydub import AudioSegment
import warnings

# Suppress user warnings for cleaner logs
warnings.filterwarnings("ignore", category=UserWarning)

class STTProcessor:
    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.load_model()
    
    def load_model(self):
        """Load Whisper model with proper config"""
        try:
            # Use new recommended arguments
            self.model = pipeline(
                "automatic-speech-recognition",
                model="openai/whisper-small",
                device=self.device,
                generate_kwargs={
                    "task": "transcribe",  # or "translate" if you always want English output
                    "language": "en"       # Force English transcription
                }
            )
            print("✅ Whisper model loaded successfully (v5-ready, clean config)")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
    
    def transcribe(self, audio_path):
        """Transcribe audio to text"""
        try:
            result = self.model(audio_path)
            return result["text"]
        except Exception as e:
            print(f"Transcription error: {e}")
            return "Sorry, I couldn't transcribe that audio."

# Global instance
stt_processor = STTProcessor()

def transcribe_audio(audio_file):
    """Main function to transcribe audio"""
    # Save uploaded file to temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
        if hasattr(audio_file, 'read'):
            tmp_file.write(audio_file.read())
        else:
            tmp_file.write(audio_file)
        tmp_path = tmp_file.name
    
    try:
        # Convert to WAV if needed
        if not tmp_path.endswith('.wav'):
            audio = AudioSegment.from_file(tmp_path)
            wav_path = tmp_path.replace(os.path.splitext(tmp_path)[1], '.wav')
            audio.export(wav_path, format='wav')
            os.remove(tmp_path)
            tmp_path = wav_path
        
        # Transcribe
        transcription = stt_processor.transcribe(tmp_path)
        return transcription
        
    except Exception as e:
        return f"Transcription failed: {str(e)}"
    finally:
        # Clean up
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass
