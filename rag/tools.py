"""Étape 5 : le retriever devient un outil LangChain utilisable par l'agent."""
from langchain_core.tools import tool

from rag.captioning import caption_image
from rag.retriever import multimodal_search


def _format(res: dict) -> str:
    lines = []
    if res["query_image_description"]:
        lines.append(f"[Description de l'image de la requête] {res['query_image_description']}\n")
    for h in res["texts"]:
        tag = {"text": "TEXTE", "table": "TABLEAU", "image_caption": "LÉGENDE_IMAGE"}.get(h["kind"], h["kind"])
        extra = f" image={h['image_path']}" if h["image_path"] else ""
        lines.append(f"[{tag} | {h['filename']} p.{h['page']} | score={h['score']:.2f}{extra}]\n{h['content'][:900]}\n")
    for h in res["images"]:
        cap = f" — légende : {h['content'][:300]}" if h["content"] else ""
        lines.append(f"[IMAGE | {h['filename']} p.{h['page']} | clip={h['score']:.2f} | fichier={h['image_path']}]{cap}\n")
    return "\n".join(lines) or "Aucun résultat."


@tool(response_format="content_and_artifact")
def retriever_tool(query: str = "", image_path: str = "", k: int = 4):
    """Recherche dans les documents techniques indexés (manuels, procédures, schémas, photos).

    À utiliser pour TOUTE question technique : le contenu des documents est la seule source de vérité.
    - query : question ou mots-clés (texte). Peut aussi retrouver des images par leur sens (CLIP).
    - image_path : chemin d'une photo fournie par l'utilisateur (ex. panneau de commande) ;
      l'outil retrouve les figures similaires et les passages liés.
    - k : nombre de résultats par catégorie.
    Renvoie des extraits numérotés avec fichier et page, à citer dans la réponse."""
    res = multimodal_search(query=query, image_path=image_path, k=k)
    artifact = res["texts"] + res["images"]
    return _format(res), artifact


@tool
def describe_image_tool(image_path: str) -> str:
    """Décrit en français le contenu d'une image (photo de panneau, voyants, schéma).
    À utiliser pour comprendre une photo avant de formuler une requête de recherche précise."""
    return caption_image(image_path) or "Description indisponible."
