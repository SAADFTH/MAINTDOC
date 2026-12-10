"""Étape 3 (AP5-C) : serveur MCP exposant deux tools, transport streamable-http.

Lancer :  python -m mcp_server.server        (endpoint : http://127.0.0.1:8000/mcp)
Tester :  npx @modelcontextprotocol/inspector   -> Transport "Streamable HTTP", URL ci-dessus
"""
import json
import uuid

from mcp.server.fastmcp import FastMCP

from rag import history
from rag.agent import ask, build_agent
from rag.config import MCP_HOST, MCP_PORT

mcp = FastMCP("MaintiDoc", host=MCP_HOST, port=MCP_PORT)
_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


@mcp.tool()
def rag_multimodal(question: str, image_path: str = "") -> str:
    """Répond à une question technique de maintenance à partir des manuels indexés (texte, tableaux,
    figures). Accepte un chemin d'image (photo de panneau, voyant). Retourne une réponse sourcée
    (fichier, page) produite par un agent RAG."""
    r = ask(_get_agent(), question, image_path or None, thread_id=str(uuid.uuid4()))
    src = sorted({f"{s['filename']} p.{s['page']} ({s['kind']})" for s in r["sources"]})
    return r["answer"] + ("\n\nSources : " + "; ".join(src) if src else "")


@mcp.tool()
def consulter_historique(equipement: str, limit: int = 5) -> str:
    """Consulte (lecture seule) l'historique des dernières interventions pour un équipement,
    une rame ou un symptôme. Retourne du JSON, du plus récent au plus ancien."""
    return json.dumps(history.consulter_historique(equipement, limit), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
