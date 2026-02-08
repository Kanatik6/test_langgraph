import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "docs"
DATA_DIR.mkdir(parents=True, exist_ok=True)

COLLECTION_NAME = "kg_legislation"

SOURCE_URL = "https://dpi.kg/ru/activity/legislation/legislation-laws/"
BASE_SITE_URL = "https://dpi.kg"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 10
