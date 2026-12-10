"""Usage :
  python -m orchestrator.run "Voici une photo du panneau. Que signifie le voyant orange ? Prépare un ticket si nécessaire." --image data/queries/panneau.jpg
Prérequis : serveur MCP lancé (python -m mcp_server.server) et Ollama démarré."""
import argparse
import asyncio
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from orchestrator.graph import build_graph


async def main(question: str, image: str | None):
    graph = await build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}  # un thread par demande
    text = question + (f"\n[Image jointe : image_path={image}]" if image else "")

    result = await graph.ainvoke({"messages": [HumanMessage(content=text)]}, cfg)

    while result.get("__interrupt__"):          # validation humaine du ticket
        payload = result["__interrupt__"][0].value
        print("\n=== TICKET PROPOSÉ ===")
        for k, v in payload["ticket"].items():
            print(f"{k}: {v}")
        ok = input("\nValider la création du ticket ? (o/n) ").strip().lower() == "o"
        result = await graph.ainvoke(Command(resume={"approve": ok}), cfg)

    print("\ncatégorie :", result.get("category"))
    print("\n" + result["final_answer"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--image")
    args = ap.parse_args()
    asyncio.run(main(args.question, args.image))
