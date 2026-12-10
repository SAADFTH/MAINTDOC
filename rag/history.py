"""Historique des interventions (lecture seule) et enregistrement de tickets (après validation humaine)."""
import json
from datetime import datetime

from rag.config import HISTORY_FILE, TICKETS_FILE


def consulter_historique(equipement: str, limit: int = 5) -> list[dict]:
    """Lecture seule. Filtre sur l'équipement ou la rame, du plus récent au plus ancien."""
    data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    key = equipement.strip().lower()
    rows = [r for r in data if key in r["equipement"].lower() or key in r.get("rame", "").lower()
            or key in r["symptome"].lower()]
    rows.sort(key=lambda r: r["date"], reverse=True)
    return rows[:limit]


def creer_ticket(ticket: dict) -> dict:
    """À n'appeler QU'APRÈS validation humaine explicite."""
    tickets = json.loads(TICKETS_FILE.read_text(encoding="utf-8")) if TICKETS_FILE.exists() else []
    ticket = {**ticket, "id": f"TCK-{len(tickets) + 1:04d}", "cree_le": datetime.now().isoformat(timespec="seconds"),
              "statut": "ouvert"}
    tickets.append(ticket)
    TICKETS_FILE.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
    return ticket
