import streamlit as st
import os

# Add src to path so imports work correctly
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.agent import process_conversational_query

st.set_page_config(page_title="College Admission Assistant", page_icon="🎓", layout="centered")

# Custom CSS for rich aesthetics
st.markdown("""
<style>
    /* Main Background */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Gradient */
    h1 {
        background: -webkit-linear-gradient(45deg, #58a6ff, #bc8cff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        text-align: center;
        margin-bottom: 20px;
    }

    /* Chat Bubbles */
    .stChatMessage {
        border-radius: 12px;
        padding: 10px;
        margin-bottom: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }

    /* Input box styling */
    .stChatInputContainer {
        border-radius: 20px !important;
        border: 1px solid #30363d !important;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
</style>
""", unsafe_allow_html=True)

st.title("🎓 College Admission Assistant")
st.markdown("<p style='text-align: center; color: #8b949e; margin-bottom: 30px;'>Your AI-powered guide for data-driven college recommendations based strictly on verified dataset constraints.</p>", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("About")
    st.info("This assistant uses **RAG**, **LangGraph**, and **Groq LLM** to provide college recommendations. It strictly filters out colleges that don't match your criteria (exam, budget, cutoff rank, etc.) and will not hallucinate outside the dataset.")
    
    st.subheader("Example Queries:")
    st.markdown("- *Suggest colleges for JEE rank 40000*")
    st.markdown("- *Best MBBS colleges for NEET rank 12000 in Karnataka*")
    st.markdown("- *Low fees engineering colleges under 1 lakh*")
    st.markdown("- *Colleges for OBC category with 75% in 12th*")
    
# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am your College Admission Assistant. Ask me anything about college admissions, cutoffs, and recommendations. To help me better, please include your preferred course, entrance exam rank, and category if applicable."}
    ]

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("E.g., Suggest B.Tech colleges in Bangalore under 2 Lakhs"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Thinking..."):
        try:
            # Pass the full session state messages to the agent for memory
            response = process_conversational_query(st.session_state.messages)
        except Exception as e:
            response = f"An error occurred: {str(e)}"
            
    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        st.markdown(response)
    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": response})
