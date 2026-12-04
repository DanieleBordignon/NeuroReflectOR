"""
backend/engine.py
NeuroReflectOR - LangGraph Pure Engine

Porting fedele della logica LangGraph di clinical-multimodal-agent/app_gui.py.
I nodi extractor, transcriber, vision_scene, evaluator e le funzioni di supporto
(get_llm, assign_segments_to_scenes, partition_stimuli_by_token_budget,
deterministic_reduce, parse_llm_verdicts) riproducono l'originale riga per riga.
Le uniche differenze sono:
- st.info / st.progress / st.warning sostituiti da update_progress (telemetria JOB_PROGRESS) e logger;
- persistenza di state.json a fine nodo, riuso dei risultati intermedi e interruzione cooperativa;
- grafo lineare (i flag do_* della GUI Streamlit sono sostituiti dalla cache su disco);
- calcolo dei KPI clinici a valle dei verdetti;
- nodo video_crop in testa al grafo (nuovo): per i video caricati interi, ritaglio del quadrante in basso a destra
  dove compare lo stimolo, usato da scene e VLM al posto del video intero (backend/video_crop.py);
- nodo report_notes in coda al grafo (nuovo): note sulle criticità evidenti nella trascrizione, per il
  report dell'intervento; il resto del report è composto dal codice (backend/server.py, intervention_report).
"""

import os
import re
import json
import time
import io
import base64
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import TypedDict, List, Dict, Any, Optional

import numpy as np
import requests
from dotenv import load_dotenv
from moviepy import VideoFileClip, AudioFileClip
from PIL import Image
import mlx_whisper
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from backend.video_crop import crop_is_current, crop_video, cropped_video_path

# Load environment configuration
load_dotenv()

logger = logging.getLogger("clinical_engine")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = WORKSPACE_ROOT / "prompts"
DATA_DIR = WORKSPACE_ROOT / "data"

# Timeout (secondi) per ogni richiesta al VLM su Ollama: evita che un Ollama bloccato congeli l'interfaccia
VLM_TIMEOUT_S = 120

# Trascrizione sempre fissa su whisper-large-v3 (specifiche plancia clinica)
WHISPER_MODEL = "mlx-community/whisper-large-v3-mlx"

# Nomi provider usati dalla logica originale di app_gui.py
PROVIDER_OLLAMA = "Ollama (Locale)"
PROVIDER_REMOTE = "Server Remoto (API OpenAI)"

# Global dictionary for live telemetry / progress reporting
JOB_PROGRESS: Dict[str, Dict[str, Any]] = {}

# Active cancellation events per clip_id
CANCEL_EVENTS: Dict[str, threading.Event] = {}


class PipelineCancelledException(Exception):
    """Raised when an active pipeline run is explicitly cancelled by the user."""
    pass


def request_pipeline_cancel(clip_id: str) -> bool:
    """Signals an active pipeline to cancel immediately and marks telemetry as interrupted."""
    event = CANCEL_EVENTS.get(clip_id)
    if event:
        event.set()
    JOB_PROGRESS[clip_id] = {
        "clip_id": clip_id,
        "stage": "Interrotto",
        "progress": 0,
        "detail": "Analisi interrotta dall'utente.",
        "status": "interrotto",
        "timestamp": time.time()
    }
    return event is not None


def is_pipeline_cancelled(clip_id: str) -> bool:
    event = CANCEL_EVENTS.get(clip_id)
    return event.is_set() if event is not None else False


def check_cancellation(clip_id: str):
    if is_pipeline_cancelled(clip_id):
        raise PipelineCancelledException(f"Pipeline per la clip {clip_id} interrotta dall'utente.")


class AgentState(TypedDict, total=False):
    # --- Campi dello stato originale di app_gui.py ---
    video_path: str
    audio_path: str
    transcription: str
    llm_provider: str
    remote_model: str
    do_eval_chunking: bool
    eval_model: str
    segments: list
    vision_timeline: list
    evaluation_report: str
    evaluation_reports: dict
    whisper_model: str
    vision_model: str
    reasoning_effort: Optional[str]
    # --- Campi della plancia clinica ---
    clip_id: str
    patient_id: str
    patient_name: str
    intervention_number: str
    video_filename: str
    work_dir: str
    # Video intero: scene e VLM usano il ritaglio in basso a destra (nodo video_crop)
    crop_for_analysis: bool
    analysis_video_path: str
    vision_incomplete: bool
    paired_items: List[Dict[str, Any]]
    parsed_verdicts: List[Dict[str, Any]]
    total_stimuli: int
    errors_count: int
    error_percentage: float
    # Note sulla trascrizione (nodo report_notes)
    transcript_notes: Optional[List[str]]
    transcript_notes_source: Optional[str]
    transcript_notes_at: Optional[str]
    transcript_notes_model: Optional[str]
    status: str
    stage: str
    progress: int
    error_message: Optional[str]
    # Configurazione modelli scelta nelle impostazioni (metadati per UI ed export; summary_* = LLM delle note del report)
    vlm_model: str
    vlm_provider: str
    neuro_llm_provider: str
    neuro_llm_model: str
    neuro_reasoning_effort: Optional[str]
    summary_llm_provider: str
    summary_llm_model: str
    summary_reasoning_effort: Optional[str]
    force_rerun: bool
    force_fresh: bool
    analysis_completed_at: str


def update_progress(clip_id: str, stage: str, progress: int, detail: str = ""):
    """Updates telemetry dictionary for real-time frontend monitoring and checks for cancellation."""
    check_cancellation(clip_id)
    JOB_PROGRESS[clip_id] = {
        "clip_id": clip_id,
        "stage": stage,
        "progress": progress,
        "detail": detail,
        "timestamp": time.time(),
        "status": "in_corso" if progress < 100 else "completato"
    }
    logger.info(f"[{clip_id}] Stage: {stage} ({progress}%) - {detail}")


def resolve_provider(provider: Optional[str]) -> str:
    """Converte il valore del selettore impostazioni ('remote' / 'ollama') nel nome provider di app_gui.py."""
    p = (provider or "").lower().strip()
    if p in ["ollama", "local", "ollama (locale)"]:
        return PROVIDER_OLLAMA
    return PROVIDER_REMOTE


def save_state_to_disk(state: AgentState):
    """Persists intermediate node state to disk for immediate loading and recovery, preserving metadata."""
    work_dir = Path(state.get("work_dir", ""))
    if not work_dir.exists():
        work_dir.mkdir(parents=True, exist_ok=True)

    state_file = work_dir / "state.json"
    existing_data = {}
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
        except Exception:
            pass

    safe_copy = {**existing_data, **dict(state)}
    # Use atomic write via temporary file
    temp_file = work_dir / "state.tmp"
    try:
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(safe_copy, f, indent=2, ensure_ascii=False)
        os.replace(temp_file, state_file)
    except Exception as e:
        logger.error(f"Failed to persist state.json for {state.get('clip_id')}: {e}")
        try:
            with open(state_file, "w", encoding="utf-8") as f:
                json.dump(safe_copy, f, indent=2, ensure_ascii=False)
        except Exception:
            pass


def load_state_from_disk(work_dir: Path) -> Optional[Dict[str, Any]]:
    """Loads existing state.json if present."""
    state_file = work_dir / "state.json"
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error reading {state_file}: {e}")
    return None


# ==========================================
# HELPER (identici a app_gui.py)
# ==========================================
def is_reasoning_model(model_name: str) -> bool:
    """Verifica se il modello supporta nativamente il parametro reasoning_effort."""
    if not model_name:
        return False
    m = model_name.lower().strip()
    return "qwen3.8" in m or "qwq" in m or "deepseek-r1" in m


# --- Configurazione LLM (Helper) ---
def get_llm(provider: str, model_name: str, temperature: float = 0.7, reasoning_effort: str = None) -> ChatOpenAI:
    if provider == "Ollama (Locale)":
        return ChatOpenAI(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model=model_name,
            temperature=temperature,
            timeout=60
        )
    else:
        kwargs = {
            "model": model_name,
            "temperature": temperature,
            "timeout": 200
        }
        if reasoning_effort and is_reasoning_model(model_name):
            kwargs["reasoning_effort"] = reasoning_effort
        return ChatOpenAI(**kwargs)


def format_timeline_timestamp(ts):
    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
        return f"[{int(ts[0] // 60):02d}:{int(ts[0] % 60):02d} -> {int(ts[1] // 60):02d}:{int(ts[1] % 60):02d}]"
    else:
        return f"[{int(ts // 60):02d}:{int(ts % 60):02d}]"


def load_prompt(filename: str) -> str:
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Errore caricamento prompt {filename}: {e}"


# ==========================================
# 0. VIDEO CROP NODE (nuovo, non in app_gui.py)
# ==========================================
def video_crop_node(state: AgentState) -> Dict[str, Any]:
    """Video su cui lavorano scene e VLM: il ritaglio in basso a destra per i video interi, altrimenti il video caricato."""
    clip_id = state["clip_id"]
    video_path = state["video_path"]

    check_cancellation(clip_id)

    if not state.get("crop_for_analysis"):
        return {"analysis_video_path": video_path}

    crop_path = cropped_video_path(state["work_dir"])
    if crop_is_current(video_path, crop_path):
        update_progress(clip_id, "Ritaglio del video", 10, "Ritaglio dello stimolo già disponibile.")
    else:
        update_progress(clip_id, "Ritaglio del video", 5, "Ritaglio dello stimolo in basso a destra...")
        clip = VideoFileClip(video_path)
        duration = float(clip.duration or 0)
        clip.close()
        crop_video(
            video_path, crop_path, duration,
            on_progress=lambda f: update_progress(clip_id, "Ritaglio del video", 5 + int(5 * f), "Ritaglio dello stimolo in basso a destra..."),
            should_stop=lambda: is_pipeline_cancelled(clip_id)
        )
        check_cancellation(clip_id)
        update_progress(clip_id, "Ritaglio del video", 10, "Ritaglio completato.")

    result = {"analysis_video_path": str(crop_path)}
    save_state_to_disk({**state, **result})
    return result


# ==========================================
# 1. EXTRACTOR NODE (app_gui.py:90-107)
# ==========================================
def extractor_node(state: AgentState) -> Dict[str, Any]:
    clip_id = state["clip_id"]
    video_path = state["video_path"]
    audio_path = state["audio_path"]

    check_cancellation(clip_id)

    # Riusa l'audio solo se estratto dopo l'ultimo caricamento del video (evita l'audio di un video precedente)
    if os.path.exists(audio_path) and os.path.getmtime(audio_path) >= os.path.getmtime(video_path):
        update_progress(clip_id, "Estrazione Audio", 20, "Traccia audio già estratta.")
        save_state_to_disk({**state, "audio_path": audio_path})
        return {"audio_path": audio_path}

    update_progress(clip_id, "Estrazione Audio", 10, "Estrazione traccia audio in corso...")

    try:
        video_audio = AudioFileClip(video_path)
        video_audio.write_audiofile(audio_path, logger=None)
        video_audio.close()
    except Exception as e:
        logger.error(f"Errore nell'estrazione audio: {e}")
        raise e

    update_progress(clip_id, "Estrazione Audio", 20, "Estrazione audio completata.")
    save_state_to_disk({**state, "audio_path": audio_path})
    return {"audio_path": audio_path}


# ==========================================
# 2. TRANSCRIBER NODE (app_gui.py:109-139)
# ==========================================
def transcriber_node(state: AgentState) -> Dict[str, Any]:
    clip_id = state["clip_id"]

    check_cancellation(clip_id)

    # Riuso della trascrizione già presente (equivalente a do_transcription=False con trascrizione nello stato)
    if state.get("transcription") and state.get("segments") and not state.get("force_fresh"):
        update_progress(clip_id, "Trascrizione audio", 40, "Trascrizione già disponibile.")
        return {"transcription": state["transcription"], "segments": state["segments"]}

    audio_path = state["audio_path"]
    audio_to_transcribe = audio_path

    whisper_model = state.get("whisper_model", "mlx-community/whisper-large-v3-mlx")
    model_short = whisper_model.split("/")[-1]
    update_progress(clip_id, "Trascrizione audio", 25, "Trascrizione in corso...")

    risultato = mlx_whisper.transcribe(
        audio_to_transcribe,
        path_or_hf_repo=whisper_model,
        condition_on_previous_text=False,
        no_speech_threshold=0.6
    )

    update_progress(clip_id, "Trascrizione audio", 40, "Trascrizione completata.")

    def fmt_time(t):
        h, m, s = int(t // 3600), int((t % 3600) // 60), int(t % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

    if "segments" in risultato and risultato["segments"]:
        formatted_text = "".join(
            f"[{fmt_time(seg['start'])} -> {fmt_time(seg['end'])}] {seg['text'].strip()}\n"
            for seg in risultato["segments"]
        )
        final_transcription = formatted_text.strip()
    else:
        final_transcription = risultato.get("text", "")

    result = {"transcription": final_transcription, "segments": risultato.get("segments", [])}
    save_state_to_disk({**state, **result})
    return result


# ==========================================
# 3. VISION SCENE NODE (app_gui.py:141-244)
# ==========================================
def vision_scene_node(state: AgentState) -> Dict[str, Any]:
    clip_id = state["clip_id"]
    # Per i video interi: il ritaglio del nodo video_crop (stesso tempo del video intero)
    video_path = state.get("analysis_video_path") or state["video_path"]
    vision_timeline = []

    check_cancellation(clip_id)

    # Riuso della timeline visiva già completata (equivalente a do_vision_scene=False con timeline nello stato)
    existing_timeline = state.get("vision_timeline")
    if existing_timeline and not state.get("vision_incomplete") and not state.get("force_fresh"):
        update_progress(clip_id, "Riconoscimento stimoli", 70, f"{len(existing_timeline)} stimoli già riconosciuti.")
        return {"vision_timeline": existing_timeline}

    vision_incomplete = False
    clip = None

    try:
        update_progress(clip_id, "Rilevamento stimoli", 45, "Rilevamento degli stimoli nel video...")
        clip = VideoFileClip(video_path)
        duration = float(clip.duration) if clip.duration else 0.0

        if duration == 0:
            logger.warning("Durata video = 0 secondi.")
            clip.close()
            return {"vision_timeline": []}

        fps = 4  # Scansione a 4 fps per maggiore precisione nel rilevamento dei cambi
        timestamps = np.arange(0, duration, 1.0 / fps)

        prev_frame = None
        raw_scene_cuts = [0.0]
        # Prima erano 2.0 e 0.5 s
        threshold = 1.14  # Soglia di differenza media di luminosità/pixel: valle tra rumore e cambi di slide
        min_scene_duration = 1.62  # Durata minima per considerare una scena valida (secondi): tra transizioni e slide ferme

        for i, t in enumerate(timestamps):
            frame = clip.get_frame(t)
            gray = np.mean(frame, axis=2)
            if prev_frame is not None:
                diff = float(np.mean(np.abs(gray - prev_frame)))
                if diff > threshold:
                    # Debounce: evita tagli multipli dovuti a dissolvenze o animazioni progressive
                    if t - raw_scene_cuts[-1] >= min_scene_duration:
                        raw_scene_cuts.append(t)
            prev_frame = gray
            if i % 40 == 0 or i == len(timestamps) - 1:
                pct = 45 + int(10 * (i + 1) / len(timestamps))
                update_progress(clip_id, "Rilevamento stimoli", pct, "Rilevamento degli stimoli nel video...")

        if raw_scene_cuts[-1] < duration:
            raw_scene_cuts.append(duration)

        # Costruzione degli intervalli di scena stabili
        sample_scenes = []
        for i in range(len(raw_scene_cuts) - 1):
            start_scene = raw_scene_cuts[i]
            end_scene = raw_scene_cuts[i + 1]
            scene_duration = end_scene - start_scene

            if scene_duration >= min_scene_duration:
                frame_t = start_scene + 0.5
                sample_scenes.append((start_scene, end_scene, frame_t))

        # Elaborazione dei frame estratti con il VLM
        num_frames = len(sample_scenes)
        update_progress(clip_id, "Riconoscimento stimoli", 55, f"Rilevati {num_frames} stimoli. Riconoscimento in corso...")
        for idx, (start_scene, end_scene, t) in enumerate(sample_scenes):
            try:
                frame = clip.get_frame(t)
                pil_img = Image.fromarray(frame)
                buffer = io.BytesIO()
                pil_img.save(buffer, format="JPEG", quality=85)
                base64_image = base64.b64encode(buffer.getvalue()).decode('utf-8')

                vision_model = state.get("vision_model", "moondream")
                prompt = load_prompt("vision_primary.txt").strip()
                payload = {
                    "model": vision_model,
                    "messages": [
                        {"role": "user", "content": prompt, "images": [base64_image]}
                    ],
                    "stream": False
                }
                response = requests.post("http://localhost:11434/api/chat", json=payload, timeout=VLM_TIMEOUT_S)
                description = ""
                if response.status_code == 200:
                    description = response.json().get("message", {}).get("content", "").strip()

                if not description:
                    payload["messages"][0]["content"] = load_prompt("vision_fallback.txt").strip()
                    fallback_response = requests.post("http://localhost:11434/api/chat", json=payload, timeout=VLM_TIMEOUT_S)
                    if fallback_response.status_code == 200:
                        description = fallback_response.json().get("message", {}).get("content", "").strip()

                if description:
                    vision_timeline.append({
                        "timestamp": [round(start_scene, 2), round(end_scene, 2)],
                        "frame_time": round(t, 2),
                        "description": description
                    })

                pct = 55 + int(15 * (idx + 1) / num_frames)
                update_progress(clip_id, "Riconoscimento stimoli", pct, f"Riconoscimento stimolo {idx+1}/{num_frames}...")
            except PipelineCancelledException:
                raise
            except Exception as e:
                logger.warning(f"Errore VLM al secondo {t:.1f}: {e}")

        if hasattr(clip, 'close'):
            clip.close()

    except PipelineCancelledException:
        if clip is not None and hasattr(clip, 'close'):
            clip.close()
        raise
    except Exception as e:
        logger.error(f"Errore in vision_scene_node: {e}")
        # La timeline parziale prosegue nella pipeline (come in app_gui.py) ma non viene riusata come cache
        vision_incomplete = True

    result = {"vision_timeline": vision_timeline, "vision_incomplete": vision_incomplete}
    save_state_to_disk({**state, **result})
    return result


# ==========================================
# 4. ASSEGNAZIONE SEGMENTI-SCENE, PARTITIONING, REDUCE, PARSING (identici a app_gui.py)
# ==========================================
def assign_segments_to_scenes(vision_timeline: list, segments: list) -> list:
    """
    Assegna deterministicamente a ogni scena di vision_timeline [T_start, T_end]
    i segmenti di Whisper che si sovrappongono alla finestra [T_start - 0.2s, T_end + 1.0s].
    Una scena può ricevere zero o più segmenti, e lo stesso segmento può finire in due scene.
    """
    paired_items = []

    def fmt_time(t):
        h, m, s = int(t // 3600), int((t % 3600) // 60), int(t % 60)
        return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

    for idx, item in enumerate(vision_timeline):
        ts = item.get("timestamp", [0, 0])
        if isinstance(ts, (list, tuple)) and len(ts) >= 2:
            t_start, t_end = float(ts[0]), float(ts[1])
        else:
            t_start = float(ts)
            t_end = t_start + 2.0

        desc = item.get("description", "").strip()

        # Finestra della scena in cui cercare i segmenti: 0.2s prima dell'inizio, 1.0s dopo la fine
        w_start = max(0.0, t_start - 0.2)
        w_end = t_end + 1.0

        matching_segs = []
        if segments:
            for s in segments:
                s_start = float(s.get("start", 0))
                s_end = float(s.get("end", 0))
                if max(s_start, w_start) < min(s_end, w_end):
                    s_text = s.get("text", "").strip()
                    if s_text:
                        matching_segs.append(f"[{fmt_time(s_start)} -> {fmt_time(s_end)}] \"{s_text}\"")

        if matching_segs:
            speech_text = " ".join(matching_segs)
        else:
            speech_text = "[Nessuna risposta vocale - Silenzio]"

        paired_items.append({
            "item_number": idx + 1,
            "t_start": t_start,
            "t_end": t_end,
            "formatted_time": format_timeline_timestamp(ts),
            "description": desc,
            "speech": speech_text
        })

    return paired_items


def format_paired_items_text(paired_items: list) -> str:
    lines = []
    for p in paired_items:
        lines.append(
            f"STIMOLO #{p['item_number']} {p['formatted_time']}\n"
            f"- Oggetto Mostrato (VLM): {p['description']}\n"
            f"- Parlato Trascritto: {p['speech']}\n"
        )
    return "\n".join(lines)


_VERDICT_RE = re.compile(r"\b(non\s+corretto|scorretto|incorretto|errato|corretto)\b", re.IGNORECASE)


def normalize_verdict(text) -> Optional[str]:
    """
    Riduce il testo di una cella a "Corretto", "Errato" oppure None (nessun verdetto riconoscibile).
    Decide la PRIMA parola-verdetto che compare nella cella (come metrics.normalize_verdict in clinical-multimodal-agent):
    "Corretto - il paziente non esita" resta Corretto; "Non corretto", "Scorretto" e "Incorretto" diventano Errato.
    """
    if text is None:
        return None
    match = _VERDICT_RE.search(str(text).strip())
    if not match:
        return None
    return "Corretto" if match.group(1).lower() == "corretto" else "Errato"


def parse_llm_verdicts(evaluation_report: str) -> dict:
    """
    Estrae {numero stimolo: "Corretto"/"Errato"} dalla tabella Markdown del report (identica a
    metrics.parse_llm_verdicts in clinical-multimodal-agent).
    Per ogni riga legge il numero nella prima cella e cerca il verdetto partendo dall'ultima cella.
    Le righe senza verdetto riconoscibile non compaiono (= "Non valutabile" a valle).

    Più righe per lo stesso stimolo (es. una riga per ogni frase del paziente): vale la PRIMA riga con un verdetto
    riconoscibile; se è sbagliata resta un errore del modello.
    Uno stimolo elencato in "Stimoli Senza Verdetto" ("nessun verdetto per #N") è mancante anche se ha una riga in
    tabella: la sua chiamata è fallita e quella riga viene dalla chiamata di un altro stimolo.
    """
    if not evaluation_report:
        return {}
    table_part, _, missing_part = evaluation_report.partition("### Stimoli Senza Verdetto")
    failed = {
        int(n)
        for listed in re.findall(r"nessun verdetto per ([^\n]*)", missing_part)
        for n in re.findall(r"#(\d+)", listed)
    }
    found = {}
    for line in table_part.strip().split("\n"):
        line = line.strip()
        if not (line.startswith("|") and line.endswith("|")):
            continue
        parts = [p.strip() for p in line.split("|")[1:-1]]
        if not parts:
            continue
        first = parts[0]
        if first.startswith("---") or "stimolo" in first.lower() or first == "#":
            continue
        num_match = re.search(r"\d+", first)
        if not num_match:
            continue
        for cell in reversed(parts):
            verdict = normalize_verdict(cell)
            if verdict:
                found.setdefault(int(num_match.group(0)), verdict)
                break
    return {n: v for n, v in found.items() if n not in failed}


def deterministic_reduce(reports: list, chunks: list) -> str:
    """
    Fase REDUCE deterministica in puro Python.
    Estrae le righe tabulari Markdown da ciascun pacchetto MAP ed assembla
    un'unica tabella consolidata.
    Gli stimoli senza verdetto (timeout, righe omesse, risposta non tabellare) NON vengono inventati:
    sono elencati fuori dalla tabella, così tutti i parser a valle li trattano come mancanti.
    Di ogni pacchetto si tengono solo le righe dei suoi stimoli: righe con il numero di un altro stimolo
    (il modello a volte valuta anche la risposta allo stimolo successivo) vengono scartate.
    """
    table_header = (
        "| Stimolo # | Timestamp | Oggetto Mostrato (VLM) | Risposta del Paziente | Verdetto (Corretto/Errato) |\n"
        "|:---:|:---:|:---|:---|:---:|"
    )

    table_rows = []
    missing_blocks = []

    for idx, (rep, chunk) in enumerate(zip(reports, chunks)):
        expected_nums = [p["item_number"] for p in chunk]
        returned_nums = set()
        lines = (rep or "").strip().split("\n")
        chunk_rows = []
        other_lines = []

        for line in lines:
            line_str = line.strip()
            if line_str.startswith("|") and line_str.endswith("|"):
                # Ignora righe separatore (|---|) o intestazioni ripetute
                clean_core = line_str.replace("-", "").replace(":", "").replace("|", "").strip()
                if not clean_core:
                    continue
                if "stimolo" in line_str.lower() and "verdetto" in line_str.lower():
                    continue

                # Normalizza la riga Markdown garantendo l'indice numerico puro (senza #)
                parts = [p.strip() for p in line_str.split("|")[1:-1]]
                if parts:
                    num_match = re.search(r'\d+', parts[0])
                    if num_match:
                        parts[0] = str(int(num_match.group(0)))
                        # Righe di stimoli che questo pacchetto non doveva valutare: scartate
                        if int(parts[0]) not in expected_nums:
                            continue
                        returned_nums.add(int(parts[0]))
                    norm_line = f"| {' | '.join(parts)} |"
                    chunk_rows.append(norm_line)
                else:
                    chunk_rows.append(line_str)
            elif line_str:
                other_lines.append(line_str)

        table_rows.extend(chunk_rows)

        missing_nums = [n for n in expected_nums if n not in returned_nums]
        if missing_nums:
            block = (
                f"**Pacchetto {idx+1}** (stimoli #{expected_nums[0]}-#{expected_nums[-1]}): "
                f"nessun verdetto per {', '.join(f'#{n}' for n in missing_nums)}"
            )
            if not chunk_rows:
                # Risposta non tabellare (o messaggio di errore/timeout): la conserviamo integralmente
                block += "\n" + ("\n".join(other_lines) if other_lines else "[Risposta vuota dall'LLM]")
            missing_blocks.append(block)

    output_parts = []
    if table_rows:
        output_parts.append(table_header)
        output_parts.extend(table_rows)

    if missing_blocks:
        output_parts.append("\n\n### Stimoli Senza Verdetto\n" + "\n\n".join(missing_blocks))

    final_report = "\n".join(output_parts)
    return final_report


def partition_stimuli_by_token_budget(paired_items: list, chunk_prompt_template: str, local_llm, max_tokens: int = 650, max_items: int = 5) -> list:
    """
    Raggruppa gli stimoli in pacchetti dinamici basandosi su un budget massimo di token (es. 650 tok).
    Garantisce che nessun pacchetto ecceda la soglia critica del server, isolando automaticamente
    schermate prolungate con dialoghi lunghi o allucinazioni acustiche.
    """
    chunks = []
    current_chunk = []

    for item in paired_items:
        candidate_chunk = current_chunk + [item]
        candidate_text = format_paired_items_text(candidate_chunk)
        candidate_prompt = chunk_prompt_template.format(paired_items=candidate_text)
        try:
            tok_count = local_llm.get_num_tokens(candidate_prompt)
        except Exception:
            tok_count = len(candidate_prompt.split()) * 4 // 3

        if current_chunk and (tok_count > max_tokens or len(candidate_chunk) > max_items):
            chunks.append(current_chunk)
            current_chunk = [item]
        else:
            current_chunk = candidate_chunk

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


# ==========================================
# 5. EVALUATOR NODE (app_gui.py:551-703)
# ==========================================
def build_clinical_metrics(paired_items: list, evaluation_report: Optional[str]) -> Dict[str, Any]:
    """
    KPI clinici della plancia, calcolati a valle del report dell'evaluator.
    Gli stimoli senza verdetto restano "Non valutabile" in parsed_verdicts (is_error False): il verdetto dell'LLM
    resta mancante. Nella plancia valgono come errori finché il clinico non li corregge (backend/review.py).
    """
    verdicts_map = parse_llm_verdicts(evaluation_report or "")

    parsed_verdicts = []
    errors_count = 0
    for item in paired_items:
        num = item["item_number"]
        verdict = verdicts_map.get(num, "Non valutabile")
        is_error = "errato" in verdict.lower()
        if is_error:
            errors_count += 1

        parsed_verdicts.append({
            "item_number": num,
            "t_start": item["t_start"],
            "t_end": item["t_end"],
            "formatted_time": item["formatted_time"],
            "description": item["description"],
            "speech": item["speech"],
            "verdict": verdict,
            "is_error": is_error
        })

    total_stimuli = len(paired_items)
    error_percentage = round((errors_count / total_stimuli * 100), 1) if total_stimuli > 0 else 0.0

    return {
        "paired_items": paired_items,
        "parsed_verdicts": parsed_verdicts,
        "total_stimuli": total_stimuli,
        "errors_count": errors_count,
        "error_percentage": error_percentage
    }


def evaluator_node(state: AgentState) -> Dict[str, Any]:
    clip_id = state["clip_id"]
    check_cancellation(clip_id)

    result = _evaluate(state)

    # KPI clinici a valle (non presenti in app_gui.py, non alterano il report dell'evaluator)
    paired_items = assign_segments_to_scenes(state.get("vision_timeline", []), state.get("segments", []))
    result.update(build_clinical_metrics(paired_items, result.get("evaluation_report")))

    update_progress(
        clip_id, "Valutazione Neurocognitiva", 85,
        f"{result['errors_count']} errori su {result['total_stimuli']} stimoli."
    )
    save_state_to_disk({**state, **result})
    return result


def _evaluate(state: AgentState) -> Dict[str, Any]:
    """Corpo di evaluator_node di app_gui.py, con st.* sostituiti dalla telemetria."""
    clip_id = state["clip_id"]
    do_chunking = state.get("do_eval_chunking", False)
    provider = state.get("llm_provider", "Ollama (Locale)")

    if provider == "Server Remoto (API OpenAI)":
        eval_model = state.get("remote_model", "qwen3.8-27b")
    else:
        eval_model = state.get("eval_model", "gemma4:12b-mlx")

    segments = state.get("segments", [])
    vision_timeline = state.get("vision_timeline", [])

    if not vision_timeline:
        logger.warning("Nessuna timeline visiva trovata. Impossibile eseguire la valutazione stimolo-risposta.")
        return {"evaluation_report": "Nessuna timeline visiva disponibile per la valutazione."}

    paired_items = assign_segments_to_scenes(vision_timeline, segments)
    update_progress(clip_id, "Valutazione Neurocognitiva", 72, f"{len(paired_items)} stimoli abbinati alle risposte del paziente.")

    effort = state.get("reasoning_effort")
    # Temperatura 0: verdetti riproducibili tra esecuzioni diverse dello stesso modello
    local_llm = get_llm(provider, eval_model, temperature=0.0, reasoning_effort=effort)

    if do_chunking:
        update_progress(clip_id, "Valutazione Neurocognitiva", 74, "Valutazione delle risposte in corso...")
        chunk_prompt_template = load_prompt("evaluator_chunk_prompt.txt")

        # Partizionamento dinamico con cap massimo di token per pacchetto (max 650 token)
        # TEMPORANEO: un solo stimolo per chiamata (originale: max_tokens=650, max_items=5), per evitare che il
        # modello assegni le parole agli stimoli consecutivi in sequenza quando una frase di Whisper ne copre più di uno
        chunks = partition_stimuli_by_token_budget(paired_items, chunk_prompt_template, local_llm, max_tokens=1500, max_items=1)
        num_chunks = len(chunks)
        reports = []

        total_prompt_tokens = 0
        total_completion_tokens = 0

        for idx, chunk in enumerate(chunks):
            check_cancellation(clip_id)
            chunk_idx = idx + 1
            chunk_text = format_paired_items_text(chunk)
            prompt = chunk_prompt_template.format(paired_items=chunk_text)

            # Calcolo preventivo token di input
            try:
                p_tokens = local_llm.get_num_tokens(prompt)
            except Exception:
                p_tokens = len(prompt.split()) * 4 // 3

            c_tokens = 0
            chunk_res_text = ""
            max_retries = 2
            attempts_used = 1
            attempt_logs = []
            tok_per_sec = 0.0
            t_chunk_start = time.time()
            pct = 74 + int(11 * idx / num_chunks)

            for attempt in range(max_retries):
                attempts_used = attempt + 1
                t_att_start = time.time()
                if attempt > 0:
                    update_progress(clip_id, "Valutazione Neurocognitiva", pct, f"Stimoli #{chunk[0]['item_number']}-#{chunk[-1]['item_number']}: nuovo tentativo in corso...")

                try:
                    response = local_llm.invoke(prompt)
                    if response and response.content and response.content.strip():
                        chunk_res_text = response.content.strip()
                        usage = getattr(response, "usage_metadata", None) or getattr(response, "response_metadata", {}).get("token_usage", {})
                        if usage:
                            p_tokens = usage.get("input_tokens") or usage.get("prompt_tokens") or p_tokens
                            c_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or 0
                        if not c_tokens:
                            try:
                                c_tokens = local_llm.get_num_tokens(chunk_res_text)
                            except Exception:
                                c_tokens = len(chunk_res_text.split()) * 4 // 3
                        att_dur = time.time() - t_att_start
                        tok_per_sec = (c_tokens / att_dur) if att_dur > 0 and c_tokens > 0 else 0.0
                        attempt_logs.append(f"T{attempts_used} completato in {att_dur:.1f}s ({tok_per_sec:.1f} tok/s)")
                        break
                except Exception as e:
                    att_dur = time.time() - t_att_start
                    attempt_logs.append(f"T{attempts_used} fallito ({att_dur:.1f}s)")
                    if attempt < max_retries - 1:
                        logger.warning(f"Pacchetto {chunk_idx}/{num_chunks}: Tentativo {attempts_used} in timeout/errore dopo {att_dur:.1f}s ({e})")
                        update_progress(
                            clip_id, "Valutazione Neurocognitiva", pct,
                            f"Stimoli #{chunk[0]['item_number']}-#{chunk[-1]['item_number']}: nessuna risposta dal modello, nuovo tentativo in corso..."
                        )
                        time.sleep(2)
                    else:
                        chunk_res_text = f"[Errore di rete/timeout pacchetto: {e}]"

            t_chunk_elapsed = time.time() - t_chunk_start
            if not chunk_res_text:
                chunk_res_text = f"[Risposta vuota dall'LLM per il pacchetto stimoli #{chunk[0]['item_number']}-#{chunk[-1]['item_number']}]"

            total_prompt_tokens += p_tokens
            total_completion_tokens += c_tokens
            reports.append(chunk_res_text)

            speed_str = f" | {tok_per_sec:.1f} tok/s" if tok_per_sec > 0 else ""
            retry_tag = f" [T{attempts_used}]" if attempts_used > 1 else ""
            logger.info(
                f"Pacchetto {chunk_idx}/{num_chunks}{retry_tag} (#{chunk[0]['item_number']}-#{chunk[-1]['item_number']}) | "
                f"Inviati: {p_tokens} tok | Generati: {c_tokens} tok ({t_chunk_elapsed:.1f}s{speed_str})"
            )
            update_progress(
                clip_id, "Valutazione Neurocognitiva", 74 + int(11 * chunk_idx / num_chunks),
                f"Valutati gli stimoli fino al #{chunk[-1]['item_number']} di {len(paired_items)}..."
            )
            if attempts_used > 1:
                logger.info(f"Pacchetto {chunk_idx}/{num_chunks} riuscito al Tentativo {attempts_used}/{max_retries}: {', '.join(attempt_logs)}")

        update_progress(clip_id, "Valutazione Neurocognitiva", 85, "Raccolta dei verdetti...")
        final_report = deterministic_reduce(reports, chunks)

        logger.info(f"Valutazione completata ({total_prompt_tokens + total_completion_tokens} token totali).")
        reports_dict = dict(state.get("evaluation_reports", {})) if isinstance(state.get("evaluation_reports"), dict) else {}
        eval_key = f"{eval_model} ({effort})" if (is_reasoning_model(eval_model) and effort) else eval_model
        reports_dict[eval_key] = final_report
        return {"evaluation_report": final_report, "evaluation_reports": reports_dict}
    else:
        update_progress(clip_id, "Valutazione Neurocognitiva", 74, "Valutazione in corso...")
        prompt_template = load_prompt("evaluator_prompt.txt")
        paired_text = format_paired_items_text(paired_items)
        prompt = prompt_template.format(paired_items=paired_text)
        try:
            p_tokens = local_llm.get_num_tokens(prompt)
        except Exception:
            p_tokens = len(prompt.split()) * 4 // 3
        update_progress(clip_id, "Valutazione Neurocognitiva", 75, "Valutazione delle risposte in corso...")
        t0 = time.time()
        try:
            response = local_llm.invoke(prompt)
            elapsed = time.time() - t0
            usage = getattr(response, "usage_metadata", None) or getattr(response, "response_metadata", {}).get("token_usage", {})
            c_tokens = 0
            if usage:
                p_tokens = usage.get("input_tokens") or usage.get("prompt_tokens") or p_tokens
                c_tokens = usage.get("output_tokens") or usage.get("completion_tokens") or 0
            if not c_tokens and response.content:
                try:
                    c_tokens = local_llm.get_num_tokens(response.content)
                except Exception:
                    c_tokens = len(response.content.split()) * 4 // 3
            speed = (c_tokens / elapsed) if elapsed > 0 and c_tokens > 0 else 0.0
            logger.info(f"Valutazione completata in {elapsed:.1f}s ({speed:.1f} tok/s).")
            reports_dict = dict(state.get("evaluation_reports", {})) if isinstance(state.get("evaluation_reports"), dict) else {}
            eval_key = f"{eval_model} ({effort})" if (is_reasoning_model(eval_model) and effort) else eval_model
            reports_dict[eval_key] = response.content
            return {"evaluation_report": response.content, "evaluation_reports": reports_dict}
        except Exception as e:
            logger.error(f"Errore durante la valutazione: {e}")
            return {}


# ==========================================
# 6. NOTE SULLA TRASCRIZIONE (unico nodo nuovo rispetto a app_gui.py)
# ==========================================
def report_notes_node(state: AgentState) -> Dict[str, Any]:
    """
    Criticità evidenti nella trascrizione (malesseri o sintomi riferiti dal paziente, test interrotto) per il
    report dell'intervento, con l'LLM del report. Non valuta le risposte e non attribuisce frasi a chi parla.
    Se l'LLM non risponde la clip resta analizzata senza note: la plancia le richiede all'apertura dell'intervento.
    """
    # Import qui: transcript_notes usa get_llm e load_prompt di questo modulo
    from backend.transcript_notes import notes_fields

    clip_id = state["clip_id"]
    check_cancellation(clip_id)
    update_progress(clip_id, "Note sulla trascrizione", 90, "Ricerca di criticità evidenti nella trascrizione...")
    try:
        result = notes_fields(state, state)
    except Exception as e:
        logger.error(f"Note sulla trascrizione non generate per {clip_id}: {e}")
        return {}
    check_cancellation(clip_id)
    update_progress(
        clip_id, "Note sulla trascrizione", 95,
        f"{len(result['transcript_notes'])} criticità evidenti." if result["transcript_notes"] else "Nessuna criticità evidente."
    )
    save_state_to_disk({**state, **result})
    return result


# ==========================================
# 7. GRAPH BUILDER & EXECUTION
# ==========================================
def build_clinical_graph():
    """Grafo della plancia: catena dei nodi di app_gui.py, con video_crop in testa e report_notes in coda."""
    workflow = StateGraph(AgentState)

    workflow.add_node("video_crop", video_crop_node)
    workflow.add_node("extractor", extractor_node)
    workflow.add_node("transcriber", transcriber_node)
    workflow.add_node("vision_scene", vision_scene_node)
    workflow.add_node("evaluator", evaluator_node)
    workflow.add_node("report_notes", report_notes_node)

    workflow.set_entry_point("video_crop")
    workflow.add_edge("video_crop", "extractor")
    workflow.add_edge("extractor", "transcriber")
    workflow.add_edge("transcriber", "vision_scene")
    workflow.add_edge("vision_scene", "evaluator")
    workflow.add_edge("evaluator", "report_notes")
    workflow.add_edge("report_notes", END)

    return workflow.compile()


def execute_pipeline(
    clip_id: str,
    patient_id: str,
    patient_name: str,
    intervention_number: str,
    video_path: str,
    work_dir: str,
    video_filename: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Executes the full pipeline for a clip, managing persistence and updates.
    """
    config = config or {}
    work_dir_path = Path(work_dir)
    work_dir_path.mkdir(parents=True, exist_ok=True)

    # Check if already completed on disk
    cached_state = load_state_from_disk(work_dir_path)
    if not video_filename and cached_state:
        video_filename = cached_state.get("video_filename")

    if not config.get("force_rerun") and cached_state and cached_state.get("status") == "completato" and cached_state.get("parsed_verdicts"):
        logger.info(f"Clip {clip_id} is already processed. Loading from state.json.")
        JOB_PROGRESS[clip_id] = {
            "clip_id": clip_id,
            "stage": "Completato",
            "progress": 100,
            "detail": "Risultati caricati da archivio.",
            "status": "completato",
            "timestamp": time.time()
        }
        return cached_state

    # Register cancellation token
    cancel_event = threading.Event()
    CANCEL_EVENTS[clip_id] = cancel_event

    # Traduzione delle impostazioni della plancia negli input del grafo di app_gui.py
    llm_provider = resolve_provider(config.get("neuro_llm_provider", "remote"))
    neuro_model = config.get("neuro_llm_model", "qwen3.8-27b")
    effort_choice = config.get("neuro_reasoning_effort", "none")
    # Come nella GUI originale: reasoning effort solo per server remoto e modelli compatibili
    reasoning_effort = effort_choice if (llm_provider == PROVIDER_REMOTE and is_reasoning_model(neuro_model)) else None

    initial_state: AgentState = {
        "clip_id": clip_id,
        "patient_id": patient_id,
        "patient_name": patient_name,
        "intervention_number": intervention_number,
        "video_path": video_path,
        "audio_path": str(work_dir_path / "audio.wav"),
        "video_filename": video_filename or Path(video_path).name,
        "work_dir": work_dir,
        "crop_for_analysis": bool((cached_state or {}).get("crop_for_analysis")),
        "status": "in_corso",
        "stage": "Avvio",
        "progress": 5,
        # Input del grafo originale
        "llm_provider": llm_provider,
        "remote_model": neuro_model,
        "eval_model": neuro_model,
        "reasoning_effort": reasoning_effort,
        "do_eval_chunking": bool(config.get("do_eval_chunking", True)),
        "whisper_model": WHISPER_MODEL,
        "vision_model": config.get("vlm_model", "moondream"),
        # Metadati impostazioni (UI / export)
        "vlm_model": config.get("vlm_model", "moondream"),
        "vlm_provider": config.get("vlm_provider", "ollama"),
        "neuro_llm_provider": config.get("neuro_llm_provider", "remote"),
        "neuro_llm_model": neuro_model,
        "neuro_reasoning_effort": effort_choice,
        "summary_llm_provider": config.get("summary_llm_provider", "remote"),
        "summary_llm_model": config.get("summary_llm_model", "qwen3.8-27b"),
        "summary_reasoning_effort": config.get("summary_reasoning_effort", "medium"),
        "force_fresh": bool(config.get("force_fresh", False))
    }

    # Una nuova analisi riparte dai verdetti dell'IA: revisione del clinico, categorie e note sulla trascrizione vengono azzerate
    save_state_to_disk({
        "clip_id": clip_id,
        "work_dir": work_dir,
        "clinician_verdicts": {},
        "stimulus_categories": None,
        "categories_generated_at": None,
        "transcript_notes": None,
        "transcript_notes_source": None,
        "transcript_notes_at": None
    })

    # Riuso dei risultati intermedi sicuri (es. esecuzione precedente interrotta)
    if cached_state and not config.get("force_fresh"):
        for field in ["transcription", "segments", "vision_timeline", "vision_incomplete", "evaluation_reports"]:
            if field in cached_state:
                initial_state[field] = cached_state[field]

    update_progress(clip_id, "Inizializzazione", 5, "Preparazione dell'analisi...")

    app = build_clinical_graph()
    try:
        final_state = app.invoke(initial_state)
        update_progress(clip_id, "Completato", 100, "Analisi completata con successo.")
        completed = {
            "status": "completato",
            "stage": "Completato",
            "progress": 100,
            "analysis_completed_at": datetime.now().isoformat(timespec="seconds")
        }
        save_state_to_disk({**final_state, **completed})
        return {**final_state, **completed}
    except PipelineCancelledException as pe:
        logger.warning(f"Pipeline cancelled by user for {clip_id}: {pe}")
        cancelled_state = dict(initial_state)
        disk_state = load_state_from_disk(work_dir_path)
        if disk_state:
            cancelled_state.update(disk_state)
        cancelled_state["status"] = "interrotto"
        cancelled_state["stage"] = "Interrotto"
        cancelled_state["progress"] = 0
        cancelled_state["error_message"] = "Analisi interrotta dall'utente."
        save_state_to_disk(cancelled_state)

        JOB_PROGRESS[clip_id] = {
            "clip_id": clip_id,
            "stage": "Interrotto",
            "progress": 0,
            "detail": "Analisi interrotta dall'utente.",
            "status": "interrotto",
            "timestamp": time.time()
        }
        return cancelled_state
    except Exception as e:
        logger.error(f"Pipeline execution error for {clip_id}: {e}", exc_info=True)
        JOB_PROGRESS[clip_id] = {
            "clip_id": clip_id,
            "stage": "Errore",
            "progress": 0,
            "detail": f"Errore durante l'elaborazione: {str(e)}",
            "status": "errore",
            "timestamp": time.time()
        }
        error_state = dict(initial_state)
        disk_state = load_state_from_disk(work_dir_path)
        if disk_state:
            error_state.update(disk_state)
        error_state["status"] = "errore"
        error_state["error_message"] = str(e)
        save_state_to_disk(error_state)
        raise e
    finally:
        CANCEL_EVENTS.pop(clip_id, None)
