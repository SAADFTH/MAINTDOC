"""Orchestrateur LangGraph (étape 3 + travail de synthèse AP5-D).

analyser (orchestrateur) ─┬─> agent_documentaire ─┐   outil DISTANT rag_multimodal (MCP)
                          ├─> agent_historique ───┤   outil LOCAL consulter_historique (lecture seule)
                          └─> agent_ticket ─> valider_ticket (humain) ─┐
        ^──────────────────────────────────────────────────────────────┘
L'orchestrateur termine dès qu'une réponse finale est disponible. Une demande = une seule catégorie.
"""
import json
from typing import Annotated, Literal, TypedDict

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from rag import history
from rag.config import LLM_MODEL, MCP_URL, OLLAMA_BASE_URL


class State(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    category: str
    draft: str
    final_answer: str


class Route(BaseModel):
    category: Literal["documentation", "historique", "ticket"] = Field(
        description="documentation: question technique/photo à expliquer ; "
                    "historique: consulter les interventions passées uniquement ; "
                    "ticket: la demande demande de préparer/ouvrir un ticket de maintenance")
    reason: str


class Ticket(BaseModel):
    titre: str
    equipement: str
    priorite: Literal["basse", "moyenne", "haute"]
    symptome: str
    diagnostic_probable: str
    actions_recommandees: list[str]
    sources: list[str] = Field(default_factory=list)


ROUTER_PROMPT = """Tu es l'orchestrateur de MaintiDoc. Classe la demande en UNE seule catégorie :
- documentation : comprendre un voyant, une procédure, un schéma, une valeur (manuels) ;
- historique : consulter les dernières interventions d'un équipement, sans autre action ;
- ticket : la demande contient la préparation / création d'un ticket de maintenance
  (même si elle demande aussi de consulter les manuels ou l'historique)."""


@tool
def consulter_historique_local(equipement: str, limit: int = 5) -> str:
    """Consulte en lecture seule l'historique des interventions (équipement, rame ou symptôme)."""
    return json.dumps(history.consulter_historique(equipement, limit), ensure_ascii=False)


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


async def build_graph():
    llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    # Client MCP -> outil distant rag_multimodal (streamable-http)
    client = MultiServerMCPClient({"maintidoc": {"transport": "streamable_http", "url": MCP_URL}})
    mcp_tools = {t.name: t for t in await client.get_tools()}
    rag_tool = mcp_tools["rag_multimodal"]

    agent_doc = create_agent(
        llm, tools=[rag_tool],
        system_prompt="Tu es agent_documentaire. Utilise rag_multimodal (transmets image_path s'il est donné) "
                      "et restitue sa réponse sourcée. N'invente rien.")
    agent_hist = create_agent(
        llm, tools=[consulter_historique_local],
        system_prompt="Tu es agent_historique. Utilise consulter_historique_local et résume les interventions "
                      "(date, symptôme, action) en français. Lecture seule.")
    agent_tick = create_agent(
        llm, tools=[rag_tool, consulter_historique_local],
        system_prompt="Tu es agent_ticket. 1) Explique le problème avec rag_multimodal (transmets image_path), "
                      "2) consulte l'historique avec consulter_historique_local, 3) rédige un diagnostic probable, "
                      "une priorité et des actions recommandées, avec sources. Tu NE crées PAS le ticket : "
                      "il sera soumis à validation humaine.")

    def agent_node(agent, field: str):
        async def node(state: State):
            res = await agent.ainvoke({"messages": state["messages"]})
            return {"messages": res["messages"][len(state["messages"]):],
                    field: _text(res["messages"][-1].content)}
        return node

    async def analyser(state: State):
        if state.get("final_answer"):          # réponse finale disponible -> rien à faire
            return {}
        user_text = _text(state["messages"][0].content)
        route = await llm.with_structured_output(Route).ainvoke(
            [("system", ROUTER_PROMPT), ("user", user_text)])
        return {"category": route.category}

    def aiguiller(state: State):
        if state.get("final_answer"):
            return END
        return {"documentation": "agent_documentaire", "historique": "agent_historique",
                "ticket": "agent_ticket"}[state["category"]]

    async def valider_ticket(state: State):
        ticket = await llm.with_structured_output(Ticket).ainvoke([
            ("system", "Rédige le ticket de maintenance à partir de la demande et de l'analyse."),
            ("user", f"Demande : {_text(state['messages'][0].content)}\n\nAnalyse :\n{state.get('draft', '')}"),
        ])
        # --- Human In The Loop : le graphe s'arrête ici jusqu'à la décision ---
        decision = interrupt({"action": "valider_creation_ticket", "ticket": ticket.model_dump()})
        if isinstance(decision, dict) and decision.get("approve"):
            created = history.creer_ticket(ticket.model_dump())
            return {"final_answer": f"Ticket {created['id']} créé après validation.\n\n{state.get('draft', '')}"}
        return {"final_answer": f"Création du ticket refusée par l'opérateur.\n\n{state.get('draft', '')}"}

    g = StateGraph(State)
    g.add_node("analyser", analyser)
    g.add_node("agent_documentaire", agent_node(agent_doc, "final_answer"))
    g.add_node("agent_historique", agent_node(agent_hist, "final_answer"))
    g.add_node("agent_ticket", agent_node(agent_tick, "draft"))
    g.add_node("valider_ticket", valider_ticket)

    g.add_edge(START, "analyser")
    g.add_conditional_edges("analyser", aiguiller,
                            ["agent_documentaire", "agent_historique", "agent_ticket", END])
    g.add_edge("agent_documentaire", "analyser")   # l'agent rend la main à l'orchestrateur
    g.add_edge("agent_historique", "analyser")
    g.add_edge("agent_ticket", "valider_ticket")
    g.add_edge("valider_ticket", "analyser")
    return g.compile(checkpointer=InMemorySaver())
