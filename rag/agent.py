"""Étape 6 : agent ReAct (MIND = LLM Qwen/Ollama, BODY = outils) avec mémoire de conversation."""
from __future__ import annotations

import re

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from rag.config import LLM_MODEL, OLLAMA_BASE_URL
from rag.tools import describe_image_tool, retriever_tool

SYSTEM_PROMPT = """Tu es MaintiDoc, assistant documentaire pour techniciens de maintenance.

Règles :
1. Tu réponds UNIQUEMENT à partir des extraits renvoyés par les outils. Pour toute question technique,
   appelle d'abord `retriever_tool` (tu peux l'appeler plusieurs fois avec des requêtes reformulées).
2. Si une image est jointe (image_path), utilise-la : `describe_image_tool` puis `retriever_tool`
   avec image_path et une requête précise.
3. Cite chaque affirmation importante avec sa source : (fichier, p.X) ou (figure, p.X).
4. Si les extraits ne permettent pas de répondre, dis-le clairement. N'invente jamais de valeur,
   de référence ou de procédure.
5. Tu ne pilotes aucun équipement. Rappelle de suivre les consignes de sécurité du constructeur
   et de faire valider toute intervention par un technicien habilité.
6. Réponds en français, de façon concise et structurée."""


def build_agent(checkpointer=None):
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    return create_agent(
        model=llm,
        tools=[retriever_tool, describe_image_tool],
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer or InMemorySaver(),
    )


def _clean(text) -> str:
    if isinstance(text, list):
        text = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in text)
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()


def ask(agent, question: str, image_path: str | None = None, thread_id: str = "default") -> dict:
    """Pose une question. Retourne {answer, sources, trace} (trace = appels d'outils, pour l'étape 7)."""
    content = question
    if image_path:
        content += f"\n\n[Image jointe : image_path={image_path}]"
    result = agent.invoke(
        {"messages": [{"role": "user", "content": content}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    msgs = result["messages"]
    last_human = max(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage))
    turn = msgs[last_human + 1:]

    sources, trace = [], []
    for m in turn:
        if isinstance(m, AIMessage):
            trace += [{"tool": tc["name"], "args": tc["args"]} for tc in (m.tool_calls or [])]
        if isinstance(m, ToolMessage) and m.artifact:
            sources.extend(m.artifact)
    return {"answer": _clean(msgs[-1].content), "sources": sources, "trace": trace}
