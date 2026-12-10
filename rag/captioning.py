"""Descriptions textuelles d'images via un modèle vision servi par Ollama."""
import ollama

from rag.config import OLLAMA_BASE_URL, VISION_MODEL

PROMPT = (
    "Tu aides des techniciens de maintenance. Décris cette image en français, de façon factuelle : "
    "type de figure (schéma, photo, tableau, graphique), éléments visibles, texte lisible, "
    "voyants et leurs couleurs, légendes, flèches et relations entre composants. "
    "N'invente rien qui ne soit pas visible."
)


def caption_image(image_path: str) -> str:
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        resp = client.chat(
            model=VISION_MODEL,
            messages=[{"role": "user", "content": PROMPT, "images": [image_path]}],
            options={"temperature": 0.1},
        )
        return resp["message"]["content"].strip()
    except Exception as exc:  # modèle absent, Ollama arrêté...
        print(f"[captioning] échec pour {image_path}: {exc}")
        return ""
