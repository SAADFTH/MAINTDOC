"""Étape 7 : tests de l'agent. Usage : python -m scripts.test_agent [chemin_image]"""
import sys
import uuid

from rag.agent import ask, build_agent

QUESTIONS = [
    "Que signifie 'multi-head attention' et comment est-elle calculée ?",              # texte
    "Montre-moi le schéma de l'architecture du Transformer et décris ses blocs.",      # texte -> image
    "Quels sont les résultats BLEU du Transformer sur WMT 2014 anglais-allemand ?",    # tableau
    "Quelle est la capitale de la France ?",                                           # hors corpus : doit refuser/avouer
]

if __name__ == "__main__":
    agent = build_agent()
    img = sys.argv[1] if len(sys.argv) > 1 else None
    for q in QUESTIONS + ([("Que montre cette image ? Cherche une figure similaire.", img)] if img else []):
        question, image = (q if isinstance(q, tuple) else (q, None))
        r = ask(agent, question, image, thread_id=str(uuid.uuid4()))
        print("=" * 80, f"\nQ: {question}\nOutils appelés: {r['trace']}\nSources: {len(r['sources'])}\nR: {r['answer']}\n")
