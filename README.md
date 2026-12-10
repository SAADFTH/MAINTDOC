# MaintiDoc — assistant documentaire de maintenance (RAG multimodal agentique)

Couvre : **Étape 1** (RAG agentique multimodal, AP3), **Étape 3** (LangChain/LangGraph + MCP, AP5 et travail de synthèse).
Étape 2 (fine-tuning, lié à l'AP4) et étape 4 (Telegram/Discord, sécurité, déploiement) : à venir.

## Architecture
```
PDF ─► PyMuPDF (images, tableaux) + LlamaIndex (chunks) ─► légendes (Qwen-VL/Ollama)
    ─► embeddings texte (multilingual-e5) + CLIP ViT-B-32 ─► PostgreSQL / pgvector
Streamlit ─► agent ReAct (Qwen/Ollama + retriever_tool) ─► réponse sourcée
Orchestrateur LangGraph ─► agent_documentaire ─(client MCP)─► serveur MCP: rag_multimodal
                        ─► agent_historique (outil local, lecture seule)
                        ─► agent_ticket ─► validation humaine (interrupt) ─► création du ticket
```

## Étapes détaillées

### 0. Prérequis
Python 3.11+, Docker, Node.js (pour MCP Inspector), ~10 Go libres.

### 1. Environnement
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Services (PostgreSQL+pgvector, Ollama)
```bash
docker compose up -d
# Si Ollama est installé en local, n'utilise que : docker compose up -d db
ollama pull qwen2.5:7b        # LLM (supporte les tool calls)
ollama pull qwen2.5vl:3b      # légendes d'images
```
> Le premier lancement télécharge aussi multilingual-e5-base et CLIP (~1,5 Go).

### 3. Indexer un PDF (étapes 1-3 du projet / étapes 1-3 AP3)
```bash
python -m scripts.ingest_cli "Attention is all you need.pdf"
```
Le SHA-256 du PDF est l'identifiant du document : relancer la commande ne réindexe pas (`--force` pour forcer).
Vérification SQL : `docker exec -it maintidoc-db psql -U maintidoc -c "select kind, count(*) from text_chunks group by 1;"`

### 4. Tester l'agent en ligne de commande (étape 7 AP3)
```bash
python -m scripts.test_agent                    # 4 questions : texte, schéma, tableau, hors corpus
python -m scripts.test_agent photo.jpg          # + requête image
```
Observe `Outils appelés` : l'agent décide d'appeler (ou non) le retriever, puis répond avec les sources.

### 5. Interface Streamlit
```bash
streamlit run ui/streamlit_app.py
```
Charger le PDF → Indexer → (photo facultative) → poser les questions.

### 6. Serveur MCP (AP5-C)
```bash
python -m mcp_server.server                     # http://127.0.0.1:8000/mcp
npx @modelcontextprotocol/inspector             # Transport: Streamable HTTP, URL ci-dessus
```
Deux tools : `rag_multimodal`, `consulter_historique`. Pour n8n : nœud « MCP Client Tool »,
endpoint `http://host.docker.internal:8000/mcp`, transport HTTP Streamable.

### 7. Orchestrateur LangGraph (synthèse AP5-D)
Dans un 2e terminal (serveur MCP démarré) :
```bash
python -m orchestrator.run "Voici une photo du panneau de commande. Que signifie le voyant orange ? Consulte les dernières interventions et prépare un ticket si nécessaire." --image data/queries/panneau.jpg
python -m orchestrator.run "Quelles sont les dernières interventions sur le pantographe de TRAM-105 ?"
```
Le ticket n'est créé (`data/tickets.json`) qu'après réponse « o » à la validation humaine.

## Remarques
- « Attention is all you need » : ses figures sont **vectorielles** ; elles sont donc indexées via un rendu de la page.
- Les scores CLIP (~0,2-0,3) et texte (~0,7-0,9) ne sont pas comparables : résultats séparés.
- Aucune clé API cloud : tout tourne en local (Ollama). Ne commite jamais `.env`.
- Passer à de vrais manuels de maintenance : remplace le PDF, remplis `data/historique_interventions.json`.

## Liens avec les activités
| Activité | Où dans le code |
|---|---|
| AP3 RAG multimodal agentique | `rag/ingest.py`, `rag/retriever.py`, `rag/tools.py`, `rag/agent.py` |
| AP5 LangChain (agent, mémoire, tools) | `rag/agent.py` (create_agent + InMemorySaver) |
| AP5 Human In The Loop | `orchestrator/graph.py` (`interrupt`) |
| AP5 LangGraph / Agentic RAG | `orchestrator/graph.py` |
| AP5 MCP + synthèse | `mcp_server/server.py`, `orchestrator/` |
