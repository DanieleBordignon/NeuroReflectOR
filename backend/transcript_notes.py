"""
backend/transcript_notes.py
Note sulla trascrizione di una clip per il report dell'intervento (nodo report_notes del grafo, backend/engine.py).

È l'unica parte del report scritta da un LLM: legge la trascrizione della clip e segnala solo le
criticità evidenti (malesseri o sintomi riferiti dal paziente, test interrotto).
Non valuta le risposte: i verdetti sono dell'evaluator e del clinico, e la trascrizione può essere sbagliata.
Numeri ed errori per categoria del report sono calcolati dal codice.

Le note sono salvate nello state.json della clip insieme all'impronta della trascrizione da cui sono
state scritte: restano valide finché la trascrizione non cambia (una nuova analisi le rende da rifare).
I verdetti del clinico non le influenzano.
"""

import hashlib
import json
import re
from datetime import datetime
from typing import Any, Dict, List

from backend.engine import PROVIDER_REMOTE, get_llm, load_prompt, resolve_provider

MAX_NOTES = 3


def transcript_fingerprint(state: Dict[str, Any]) -> str:
    return hashlib.sha1((state.get("transcription") or "").encode("utf-8")).hexdigest()


def notes_are_current(state: Dict[str, Any]) -> bool:
    """Note già scritte per la trascrizione attuale della clip."""
    return state.get("transcript_notes") is not None and state.get("transcript_notes_source") == transcript_fingerprint(state)


def _parse_response(text: str) -> List[str]:
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError("Risposta dell'LLM senza JSON")
    notes = json.loads(match.group(0)).get("criticita")
    if not isinstance(notes, list):
        raise ValueError("Campo 'criticita' mancante nella risposta dell'LLM")
    return [str(n).strip() for n in notes if str(n).strip()][:MAX_NOTES]


def write_transcript_notes(state: Dict[str, Any], settings: Dict[str, Any]) -> List[str]:
    """Criticità evidenti nella trascrizione della clip (elenco vuoto se nessuna), con l'LLM del report."""
    transcription = (state.get("transcription") or "").strip()
    if not transcription:
        return []
    provider = resolve_provider(settings.get("summary_llm_provider", "remote"))
    effort = settings.get("summary_reasoning_effort") if provider == PROVIDER_REMOTE else None
    llm = get_llm(provider, settings.get("summary_llm_model", "qwen3.8-27b"), temperature=0.0, reasoning_effort=effort)
    prompt = load_prompt("transcript_notes_prompt.txt").replace("{transcription}", transcription)

    last_error = None
    for _ in range(2):
        try:
            return _parse_response(llm.invoke(prompt).content)
        except (ValueError, json.JSONDecodeError) as e:
            last_error = e
    raise RuntimeError(f"Note sulla trascrizione non valide: {last_error}")


def notes_fields(state: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, Any]:
    """Campi dello stato della clip con le note sulla trascrizione attuale (solleva un'eccezione se l'LLM non risponde)."""
    return {
        "transcript_notes": write_transcript_notes(state, settings),
        "transcript_notes_source": transcript_fingerprint(state),
        "transcript_notes_at": datetime.now().isoformat(timespec="seconds"),
        "transcript_notes_model": settings.get("summary_llm_model")
    }
