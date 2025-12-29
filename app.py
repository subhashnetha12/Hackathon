import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# -------------------------------------------------
# Load environment variables
# -------------------------------------------------
load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("❌ GEMINI_API_KEY not found in .env file.")
    st.stop()

# -------------------------------------------------
# Initialize Gemini Client
# -------------------------------------------------
client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3-flash-preview"

# -------------------------------------------------
# Streamlit Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Renewable Energy AI Assistant",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 Renewable Energy AI Assistant")
st.caption(
    "Educational assistant for **Solar & Wind Energy Systems**. "
    "This system provides explanations only — no control or prediction."
)

# -------------------------------------------------
# User Input
# -------------------------------------------------
user_input = st.text_area(
    "Ask your question about solar or wind energy:",
    height=150,
    placeholder="Example: Explain how a solar power plant generates electricity."
)

# -------------------------------------------------
# Button
# -------------------------------------------------
if st.button("Get Explanation"):

    if not user_input.strip():
        st.warning("Please enter a question.")
        st.stop()

    with st.spinner("Analyzing and generating explanation..."):

        try:
            contents = [
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"""
You are an AI assistant designed ONLY for educational purposes 
in the renewable energy domain (solar and wind power).

Your responsibilities:
- Explain how renewable energy systems work
- Explain safety practices and operational concepts
- Support learning and sustainability awareness

STRICT RULES:
- DO NOT control, operate, or simulate equipment
- DO NOT provide predictions or forecasts
- DO NOT provide real-time system decisions
- If user asks outside renewable energy education, politely refuse

User Question:
{user_input}
"""
                        )
                    ],
                )
            ]

            config = types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(
                    thinking_level="HIGH"
                )
            )

            response_text = ""

            for chunk in client.models.generate_content_stream(
                model=MODEL_NAME,
                contents=contents,
                config=config,
            ):
                if chunk.text:
                    response_text += chunk.text

            st.subheader("📘 Explanation")
            st.markdown(response_text)

        except Exception as e:
            st.error(f"⚠️ Error: {str(e)}")

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("---")
st.caption("🔒 This system is for educational use only. No operational control is performed.")
