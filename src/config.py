import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
DATA_FILE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "colleges.csv")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is not set in the environment.")
