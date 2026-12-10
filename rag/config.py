"""Configuration centrale (variables d'environnement via .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# --- Services ---
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://maintidoc:maintidoc@localhost:5432/maintidoc")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen2.5vl:3b")

# --- Embeddings ---
TEXT_EMBED_MODEL = os.getenv("TEXT_EMBED_MODEL", "intfloat/multilingual-e5-base")
TEXT_EMBED_DIM = int(os.getenv("TEXT_EMBED_DIM", "768"))
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
CLIP_DIM = 512

# --- Extraction ---
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
MIN_IMAGE_SIZE = 80              # px : ignore icônes et filets
VECTOR_DRAWINGS_THRESHOLD = 40   # nb de tracés vectoriels pour considérer qu'une page contient une figure
PAGE_RENDER_DPI = 130

# --- Chemins ---
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
UPLOADS_DIR = DATA_DIR / "uploads"
QUERIES_DIR = DATA_DIR / "queries"
HISTORY_FILE = DATA_DIR / "historique_interventions.json"
TICKETS_FILE = DATA_DIR / "tickets.json"
for _d in (IMAGES_DIR, UPLOADS_DIR, QUERIES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- MCP ---
MCP_HOST = os.getenv("MCP_HOST", "127.0.0.1")
MCP_PORT = int(os.getenv("MCP_PORT", "8000"))
MCP_URL = f"http://{MCP_HOST}:{MCP_PORT}/mcp"
