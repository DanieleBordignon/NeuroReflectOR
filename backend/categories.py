"""
backend/categories.py
Categoria semantica degli stimoli (animali, frutta e verdura, ...), per gli errori per categoria.

Fuori dal grafo LangGraph, come il report: un LLM testuale legge la descrizione del VLM di ogni stimolo
e restituisce nome dell'oggetto in italiano e categoria, scelta da un elenco fisso. La valutazione del
paziente non cambia. Soluzione provvisoria: con il riconoscimento degli stimoli per confronto con un
dataset annotato, la categoria verrà direttamente dal dataset.
"""

import json
import re
from typing import Any, Dict, List

from backend.engine import PROVIDER_REMOTE, get_llm, load_prompt, resolve_provider

# Categorie indicate dal clinico (novembre 2026)
STIMULUS_CATEGORIES = [
    "Indumenti",
    "Animali",
    "Frutta",
    "Oggetti di casa e arredamento",
    "Utensili da lavoro",
    "Mezzi di trasporto",
    "Verdura e alimenti",
    "Altro",
]


def has_current_categories(state: Dict[str, Any]) -> bool:
    """Clip classificata con l'elenco attuale (dopo un cambio di elenco va riclassificata)."""
    stored = state.get("stimulus_categories") or {}
    return bool(stored) and all(v.get("category") in STIMULUS_CATEGORIES for v in stored.values())


def _parse_response(text: str) -> Dict[int, Dict[str, str]]:
    """Stimoli classificati dalla risposta JSON dell'LLM; scarta le categorie non in elenco."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return {}
    try:
        items = json.loads(match.group(0)).get("stimoli", [])
    except (json.JSONDecodeError, AttributeError):
        return {}
    result = {}
    for item in items:
        try:
            number = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        category = str(item.get("categoria", "")).strip()
        if category in STIMULUS_CATEGORIES:
            result[number] = {"object": str(item.get("oggetto", "")).strip(), "category": category}
    return result


def classify_stimuli(stimuli: List[Dict[str, Any]], settings: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """
    Nome e categoria di ogni stimolo ({"<numero>": {"object", "category"}}), con il modello dell'evaluator.
    Gli stimoli senza risposta valida vengono richiesti una seconda volta; se mancano ancora, restano esclusi.
    """
    provider = resolve_provider(settings.get("neuro_llm_provider", "remote"))
    effort = settings.get("neuro_reasoning_effort") if provider == PROVIDER_REMOTE else None
    llm = get_llm(provider, settings.get("neuro_llm_model", "qwen3.8-27b"), temperature=0.0, reasoning_effort=effort)
    template = load_prompt("stimulus_categories_prompt.txt")

    pending = {s["item_number"]: s.get("description") or "" for s in stimuli}
    classified: Dict[int, Dict[str, str]] = {}
    for _ in range(2):
        if not pending:
            break
        prompt = (template
                  .replace("{categories}", "\n".join(f"- {c}" for c in STIMULUS_CATEGORIES))
                  .replace("{stimuli}", "\n".join(f"{n}: {d}" for n, d in pending.items())))
        found = _parse_response(llm.invoke(prompt).content)
        for number in list(pending):
            if number in found:
                classified[number] = found[number]
                del pending[number]
    if not classified:
        raise RuntimeError("Nessuna categoria valida nella risposta dell'LLM")
    return {str(n): v for n, v in sorted(classified.items())}
