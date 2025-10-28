import google.generativeai as genai
import os
from dotenv import load_dotenv
import streamlit as st

# Load environment variables from .env file
load_dotenv()

class GeminiChat:
    def __init__(self):
        self.model = None
        self.setup_api()
    
    def setup_api(self):
        """Setup Gemini API using .env file"""
        try:
            # Get API key from .env file
            api_key = os.getenv("GEMINI_API_KEY")
            
            if not api_key:
                st.error("""
                ❌ Gemini API Key not found in .env file!
                
                Please make sure:
                1. You have a `.env` file in your project root
                2. It contains: `GEMINI_API_KEY=your_actual_api_key_here`
                3. You have `python-dotenv` installed
                """)
                st.stop()
            
            # Configure Gemini
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel('gemini-2.5-flash')
            
            st.sidebar.success("✅ Gemini API configured from .env file")
            
        except Exception as e:
            st.error(f"❌ Failed to setup Gemini API: {str(e)}")
            st.stop()
    
    def get_response(self, user_input):
        """Get response from Gemini optimized for speech"""
        try:
            prompt = f"""
            You are a voice assistant that provides responses that will be converted to speech.
            The user said: "{user_input}"
            
            Provide a clear, concise response that sounds natural when spoken. 
            Keep it conversational and easy to understand when listened to.
            Respond in 2-3 sentences maximum for better speech synthesis.
            """
            
            response = self.model.generate_content(prompt)
            return response.text
            
        except Exception as e:
            return f"I apologize, but I encountered an error: {str(e)}"

# Global instance
gemini_chat = GeminiChat()

def get_gemini_response(user_input):
    """Get response from Gemini model"""
    return gemini_chat.get_response(user_input)