"""
backend/review.py
Revisione dei verdetti da parte del clinico.

I verdetti dell'IA (parsed_verdicts) non vengono mai sovrascritti: le correzioni del clinico
sono salvate a parte in state["clinician_verdicts"] ({"<numero stimolo>": verdetto}) e prevalgono
nella plancia, negli indicatori, nell'Excel e nel report dell'intervento.
Uno stimolo scartato è escluso dal calcolo della percentuale di errori.

Una scena senza verdetto dell'LLM ("Non valutabile") e senza correzione del clinico vale come Errato:
compare tra gli errori (tacca rossa, filtro "Solo errori") e conta nel tasso di errore, così il clinico la
controlla in revisione invece di trattarla di fatto come corretta. È solo una regola di conteggio e di
visualizzazione: in parsed_verdicts il verdetto dell'LLM resta mancante e non viene scritto nulla in
clinician_verdicts.
"""

from typing import Any, Dict, List, Optional

from backend.categories import STIMULUS_CATEGORIES, has_current_categories

CLINICIAN_VERDICTS = ("Corretto", "Errato", "Scartato")
AI_VERDICTS = ("Corretto", "Errato")


def reviewed_stimuli(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Stimoli con il verdetto in vigore: del clinico se presente, altrimenti dell'IA, altrimenti (scena senza
    verdetto dell'LLM) Errato, segnalato da no_ai_verdict.
    """
    edits = state.get("clinician_verdicts") or {}
    categories = (state.get("stimulus_categories") or {}) if has_current_categories(state) else {}
    stimuli = []
    for item in state.get("parsed_verdicts") or []:
        ai_verdict = item.get("verdict", "Non valutabile")
        no_ai_verdict = ai_verdict not in AI_VERDICTS
        ai_is_error = no_ai_verdict or bool(item.get("is_error"))
        clinician = edits.get(str(item["item_number"]))
        category = categories.get(str(item["item_number"])) or {}
        stimuli.append({
            **item,
            "object_name": category.get("object"),
            "category": category.get("category"),
            "ai_verdict": ai_verdict,
            "verdict": clinician or ("Errato" if no_ai_verdict else ai_verdict),
            "is_error": clinician == "Errato" if clinician else ai_is_error,
            "ai_is_error": ai_is_error,
            "no_ai_verdict": no_ai_verdict,
            "discarded": clinician == "Scartato",
            "edited": clinician is not None
        })
    return stimuli


def review_metrics(state: Dict[str, Any], stimuli: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Indicatori calcolati sui verdetti in vigore. Le scene senza verdetto dell'LLM contano come errori, sia nel
    tasso rivisto sia in quello dell'IA (ai_error_percentage, su tutte le scene: l'IA non scarta nulla).
    no_verdict_count conta le scene senza verdetto dell'LLM non ancora corrette dal clinico (già tra gli errori).
    """
    total = len(stimuli)
    discarded = sum(1 for s in stimuli if s["discarded"])
    valid = total - discarded
    errors = sum(1 for s in stimuli if s["is_error"])
    correct = sum(1 for s in stimuli if not s["is_error"] and s["verdict"] == "Corretto")
    return {
        "total_stimuli": total,
        "valid_stimuli": valid,
        "discarded_count": discarded,
        "errors_count": errors,
        "correct_count": correct,
        "no_verdict_count": sum(1 for s in stimuli if s["no_ai_verdict"] and not s["edited"]),
        "error_percentage": round(errors / valid * 100, 1) if valid else 0.0,
        "ai_error_percentage": round(sum(1 for s in stimuli if s["ai_is_error"]) / total * 100, 1) if total else 0.0,
        "edited_count": sum(1 for s in stimuli if s["edited"])
    }


def category_counts(stimuli: List[Dict[str, Any]]) -> Dict[str, List[int]]:
    """{categoria: [stimoli validi, errori]} sui verdetti in vigore, esclusi gli stimoli scartati e quelli senza categoria."""
    counts: Dict[str, List[int]] = {}
    for s in stimuli:
        if s["discarded"] or not s.get("category"):
            continue
        entry = counts.setdefault(s["category"], [0, 0])
        entry[0] += 1
        entry[1] += 1 if s["is_error"] else 0
    return counts


def category_stats(counts: Dict[str, List[int]]) -> List[Dict[str, Any]]:
    """Righe per categoria, nell'ordine dell'elenco delle categorie."""
    return [
        {"category": c, "stimuli": counts[c][0], "errors": counts[c][1],
         "error_percentage": round(counts[c][1] / counts[c][0] * 100, 1) if counts[c][0] else 0.0}
        for c in STIMULUS_CATEGORIES if c in counts
    ]


def normalize_clinician_verdict(verdict: Optional[str]) -> Optional[str]:
    if verdict is None:
        return None
    for choice in CLINICIAN_VERDICTS:
        if verdict.strip().lower() == choice.lower():
            return choice
    raise ValueError(f"Verdetto non valido: {verdict}")
