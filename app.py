import streamlit as st
import os
import tempfile
import sys
import time

# Add utils to path
sys.path.append('utils')

try:
    from utils.stt_utils import transcribe_audio
    from utils.tts_utils import simple_text_to_speech as text_to_speech
    from utils.gemini_utils import get_gemini_response
except ImportError as e:
    st.error(f"❌ Failed to import required modules: {e}")
    st.stop()

# Page configuration
st.set_page_config(
    page_title="Voice Assistant",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

class VoiceAssistant:
    def __init__(self):
        self.setup_session_state()
        
    def setup_session_state(self):
        """Initialize session state variables"""
        if 'audio_file' not in st.session_state:
            st.session_state.audio_file = None
        if 'transcribed_text' not in st.session_state:
            st.session_state.transcribed_text = ""
        if 'tts_audio' not in st.session_state:
            st.session_state.tts_audio = None
        if 'processing_complete' not in st.session_state:
            st.session_state.processing_complete = False
        if 'ai_response' not in st.session_state:
            st.session_state.ai_response = ""
        if 'audio_bytes' not in st.session_state:
            st.session_state.audio_bytes = None

    def display_header(self):
        """Display application header"""
        st.title("🎤 Voice Assistant - Speech Output")
        st.markdown("""
        <div style='text-align: center; color: #666; font-size: 1.1em; margin-bottom: 2rem;'>
            Complete voice interaction: Your Speech → AI Response (Speech)
        </div>
        """, unsafe_allow_html=True)

    def audio_upload_section(self):
        """Audio upload section"""
        st.header("🎵 Step 1: Upload Your Audio")
        
        uploaded_file = st.file_uploader(
            "Upload an audio file (WAV, MP3, FLAC, M4A)",
            type=['wav', 'mp3', 'flac', 'm4a'],
            help="Record your question and upload the audio file"
        )
        
        if uploaded_file:
            st.session_state.audio_file = uploaded_file
            st.audio(uploaded_file, format='audio/wav')
            st.success("✅ Audio file uploaded successfully!")

    def process_audio_pipeline(self):
        """Complete processing pipeline: STT → AI → TTS"""
        if not st.session_state.audio_file:
            st.warning("Please upload an audio file first")
            return
            
        # Create a progress container
        progress_container = st.container()
        
        with progress_container:
            st.header("🔄 Processing Pipeline")
            
            # Step 1: STT
            with st.status("🎯 Step 1: Converting Speech to Text...", expanded=True) as status:
                try:
                    transcribed_text = transcribe_audio(st.session_state.audio_file)
                    st.session_state.transcribed_text = transcribed_text
                    st.write(f"**Your question:** {transcribed_text}")
                    status.update(label="✅ Speech-to-Text Complete", state="complete")
                except Exception as e:
                    st.error(f"Transcription failed: {str(e)}")
                    return
            
            # Step 2: AI Processing
            with st.status("🤖 Step 2: Generating AI Response...", expanded=True) as status:
                try:
                    ai_response = get_gemini_response(st.session_state.transcribed_text)
                    st.session_state.ai_response = ai_response
                    st.write("✅ AI response generated")
                    status.update(label="✅ AI Response Generated", state="complete")
                except Exception as e:
                    st.error(f"AI response failed: {str(e)}")
                    return
            
            # Step 3: TTS - FIXED AUDIO HANDLING
            with st.status("🔊 Step 3: Converting to Speech...", expanded=True) as status:
                try:
                    audio_path = text_to_speech(st.session_state.ai_response)
                    st.session_state.tts_audio = audio_path
                    
                    # Read audio bytes immediately and store in session state
                    with open(audio_path, "rb") as f:
                        st.session_state.audio_bytes = f.read()
                    
                    st.write("✅ Speech generation complete")
                    status.update(label="✅ Speech Generation Complete", state="complete")
                except Exception as e:
                    st.error(f"Speech generation failed: {str(e)}")
                    return
            
            st.session_state.processing_complete = True

    def speech_output_section(self):
        """Display the speech output"""
        if st.session_state.processing_complete and st.session_state.audio_bytes:
            st.header("🎵 AI Speech Response")
            
            # Display audio player
            st.audio(st.session_state.audio_bytes, format='audio/wav')
            
            # Download button
            st.download_button(
                label="📥 Download Speech Response",
                data=st.session_state.audio_bytes,
                file_name="ai_response.wav",
                mime="audio/wav",
                use_container_width=True
            )
            
            # Show what was processed
            with st.expander("See Processing Details"):
                st.write("**Your Question:**")
                st.info(st.session_state.transcribed_text)
                st.write("**AI Response Text:**")
                st.success(st.session_state.ai_response)

    def clear_conversation(self):
        """Clear conversation and reset state"""
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    def sidebar_info(self):
        """Sidebar information"""
        with st.sidebar:
            st.header("ℹ️ How It Works")
            st.markdown("""
            1. **Upload Audio** - Record and upload your question  
            2. **Auto Processing** - System converts speech to text  
            3. **AI Processing** - Gemini generates response  
            4. **Speech Output** - Listen to AI's spoken response  
            """)
            
            if st.session_state.transcribed_text:
                st.subheader("Your Question")
                st.info(st.session_state.transcribed_text)
            
            if st.button("🗑️ Clear All", use_container_width=True):
                self.clear_conversation()

    def run(self):
        """Main application runner"""
        self.display_header()
        self.sidebar_info()
        
        # Main workflow
        self.audio_upload_section()
        
        # Process button
        if st.session_state.audio_file and not st.session_state.processing_complete:
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                if st.button("🚀 Process Audio & Get Speech Response", 
                            type="primary", 
                            use_container_width=True):
                    self.process_audio_pipeline()
        
        # Display speech output
        self.speech_output_section()

if __name__ == "__main__":
    assistant = VoiceAssistant()
    assistant.run()