"""
backend/server.py
FastAPI Web Server for NeuroReflectOR

Features:
- Video upload with patient and intervention hierarchy (data/<patient_slug>/intervento_<n>/<clip_id>/)
- Asynchronous pipeline execution via LangGraph engine
- Live telemetry and status polling
- HTTP Range Request Video Streaming (206 Partial Content) for zero-latency timeline seeking
- Intervention report (totals and errors per category computed in code, transcript notes by an LLM), as PDF
- Excel (.xlsx) export of the intervention totals via openpyxl
- Deletion of a clip, a whole intervention or a whole patient
"""

import os
import re
import json
import uuid
import mimetypes
import shutil
from io import BytesIO
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from urllib.parse import quote

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import logging
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import openpyxl
from openpyxl.styles import Font, Alignment

from backend.pdf_report import build_intervention_report_pdf
from backend.categories import STIMULUS_CATEGORIES, classify_stimuli, has_current_categories
from backend.transcript_notes import notes_are_current, notes_fields
from backend.video_crop import CROP_FILENAME, cropped_video_path
from backend.review import (
    category_counts,
    category_stats,
    normalize_clinician_verdict,
    review_metrics,
    reviewed_stimuli
)
from backend.engine import (
    JOB_PROGRESS,
    execute_pipeline,
    load_state_from_disk,
    save_state_to_disk,
    request_pipeline_cancel,
    WORKSPACE_ROOT,
    DATA_DIR
)

# File and stream logging configuration
log_file = WORKSPACE_ROOT / "server.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(str(log_file), encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("server")


def recover_interrupted_runs() -> int:
    """
    JOB_PROGRESS vive solo in memoria: se il server si riavvia durante un'analisi,
    lo state.json della clip resta "in_corso" senza alcun processo attivo.
    All'avvio queste clip vengono portate a "interrotto", conservando i risultati intermedi
    (audio, trascrizione, timeline visiva) per il riavvio dell'analisi.
    """
    recovered = 0
    for state_file in DATA_DIR.glob("*/*/*/state.json"):
        state = load_state_from_disk(state_file.parent)
        if not state or state.get("status") != "in_corso":
            continue
        state["work_dir"] = str(state_file.parent)
        state["status"] = "interrotto"
        state["stage"] = "Interrotto"
        state["progress"] = 0
        state["error_message"] = "Analisi interrotta dal riavvio del server."
        save_state_to_disk(state)
        recovered += 1
        logger.warning(f"Clip {state_file.parent.name}: analisi rimasta in corso prima del riavvio, segnata come interrotta.")
    return recovered


@asynccontextmanager
async def lifespan(app: FastAPI):
    recover_interrupted_runs()
    yield


app = FastAPI(title="NeuroReflectOR API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR = WORKSPACE_ROOT / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Default settings storage
SETTINGS_FILE = WORKSPACE_ROOT / "settings.json"
DEFAULT_SETTINGS = {
    "vlm_model": "moondream",
    "vlm_provider": "ollama",
    "neuro_llm_provider": "remote",
    "neuro_llm_model": "qwen3.8-27b",
    "neuro_reasoning_effort": "none",
    "summary_llm_provider": "remote",
    "summary_llm_model": "qwen3.8-27b",
    "summary_reasoning_effort": "medium",
    "do_eval_chunking": True,
    "whisper_model": "mlx-community/whisper-large-v3-mlx"
}


def get_current_settings() -> Dict[str, Any]:
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
                return {**DEFAULT_SETTINGS, **saved}
        except Exception:
            pass
    return DEFAULT_SETTINGS.copy()


def save_current_settings(settings: Dict[str, Any]):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "_", text)
    return text or "paziente"


def natural_sort_key(text: str) -> list:
    """Chiave di ordinamento naturale: i numeri nel testo sono confrontati come interi."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(text))]


def find_clip_dir(clip_id: str) -> Optional[Path]:
    """Scans data directory to locate the folder matching clip_id."""
    for p_dir in DATA_DIR.iterdir():
        if p_dir.is_dir():
            for int_dir in p_dir.iterdir():
                if int_dir.is_dir():
                    clip_dir = int_dir / clip_id
                    if clip_dir.exists() and clip_dir.is_dir():
                        return clip_dir
    return None


# Tipi di prova: l'analisi automatica (pipeline di app_gui.py) valuta solo la denominazione
TEST_TYPES = ["Denominazione", "Conta", "Altro"]
ANALYZABLE_TEST_TYPE = "Denominazione"


def test_type_from_filename(filename: str) -> str:
    """Tipo di prova suggerito dal nome del file (es. "paziente_denominazione_1.mp4" -> "Denominazione")."""
    name = Path(filename).stem.lower()
    return next((t for t in TEST_TYPES[:-1] if t.lower() in name), "Altro")


def clip_test_type(state: Dict[str, Any], filename: str) -> str:
    """Tipo di prova scelto dal clinico; per le clip caricate prima della scelta, quello suggerito dal nome."""
    return state.get("test_type") or test_type_from_filename(filename)


def is_clip_running(clip_dir: Path) -> bool:
    if JOB_PROGRESS.get(clip_dir.name, {}).get("status") == "in_corso":
        return True
    return (load_state_from_disk(clip_dir) or {}).get("status") == "in_corso"


def delete_data_folder(folder: Path, what: str) -> int:
    """
    Elimina definitivamente una cartella di data/ (clip, intervento o paziente) con tutto il contenuto.
    Rifiuta se una delle clip contenute ha un'analisi in corso. Restituisce il numero di clip eliminate.
    """
    folder = folder.resolve()
    if DATA_DIR.resolve() not in folder.parents or not folder.is_dir():
        raise HTTPException(status_code=404, detail=f"{what} non trovato.")
    clip_dirs = [d.parent for d in folder.rglob("state.json")]
    if any(is_clip_running(d) for d in clip_dirs):
        raise HTTPException(status_code=409, detail="Un'analisi è in corso: interromperla prima di eliminare.")
    shutil.rmtree(folder)
    for d in clip_dirs:
        JOB_PROGRESS.pop(d.name, None)
    # Cartelle di intervento e paziente rimaste vuote
    for parent in (folder.parent, folder.parent.parent):
        if parent.resolve() != DATA_DIR.resolve() and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
    logger.info(f"{what} eliminato: {folder.relative_to(DATA_DIR.resolve())} ({len(clip_dirs)} clip)")
    return len(clip_dirs)


SAFE_NAME = re.compile(r"^[\w-]+$")


# ==========================================
# API ROUTES
# ==========================================

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        with open(index_file, "r", encoding="utf-8") as f:
            html = f.read()
        # Versione del CSS nell'URL: dopo una ricompilazione il browser non usa la copia in cache
        css_version = int((STATIC_DIR / "css" / "app.css").stat().st_mtime)
        return HTMLResponse(content=html.replace("/static/css/app.css", f"/static/css/app.css?v={css_version}"))
    return HTMLResponse("<h1>NeuroReflectOR</h1><p>Frontend in caricamento...</p>")


@app.get("/api/settings")
async def api_get_settings():
    return {
        "settings": get_current_settings(),
        "env": {
            "has_remote_key": bool(os.getenv("OPENAI_API_KEY")),
            "remote_base_url": os.getenv("OPENAI_BASE_URL", ""),
            "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        }
    }


class SettingsUpdatePayload(BaseModel):
    vlm_model: Optional[str] = "moondream"
    vlm_provider: Optional[str] = "ollama"
    neuro_llm_provider: Optional[str] = "remote"
    neuro_llm_model: Optional[str] = "qwen3.8-27b"
    neuro_reasoning_effort: Optional[str] = "none"
    summary_llm_provider: Optional[str] = "remote"
    summary_llm_model: Optional[str] = "qwen3.8-27b"
    summary_reasoning_effort: Optional[str] = "medium"


@app.post("/api/settings")
async def api_save_settings(payload: SettingsUpdatePayload):
    current = get_current_settings()
    updated = {**current, **payload.model_dump(exclude_unset=True)}
    save_current_settings(updated)
    return {"status": "ok", "settings": updated}


@app.get("/api/library")
async def api_get_library():
    """
    Returns hierarchical structure: Patients -> Interventions -> Clips.
    """
    patients_map: Dict[str, Dict[str, Any]] = {}

    for p_dir in sorted(DATA_DIR.iterdir()):
        if not p_dir.is_dir():
            continue

        patient_id = p_dir.name
        for int_dir in sorted(p_dir.iterdir()):
            if not int_dir.is_dir():
                continue

            # e.g. "intervento_1"
            int_name = int_dir.name.replace("intervento_", "").replace("_", " ").title()
            for clip_dir in sorted(int_dir.iterdir()):
                if not clip_dir.is_dir():
                    continue

                clip_id = clip_dir.name
                state = load_state_from_disk(clip_dir) or {}

                # Look for original video filename first from state
                video_files = list(clip_dir.glob("*.mp4")) + list(clip_dir.glob("*.mov")) + list(clip_dir.glob("*.avi"))
                video_filename = state.get("video_filename")
                if not video_filename and video_files:
                    video_filename = video_files[0].name
                if not video_filename:
                    video_filename = "video.mp4"

                patient_name = state.get("patient_name", patient_id.replace("_", " ").title())
                int_num = str(state.get("intervention_number", int_name))

                if patient_id not in patients_map:
                    patients_map[patient_id] = {
                        "patient_id": patient_id,
                        "patient_name": patient_name,
                        "interventions": {}
                    }

                if int_num not in patients_map[patient_id]["interventions"]:
                    patients_map[patient_id]["interventions"][int_num] = {
                        "intervention_number": int_num,
                        "intervention_id": int_dir.name,
                        "clips": []
                    }

                status = state.get("status", "pronto")
                if clip_id in JOB_PROGRESS and JOB_PROGRESS[clip_id].get("status") == "in_corso":
                    status = "in_corso"
                stimuli = reviewed_stimuli(state)
                metrics = review_metrics(state, stimuli)

                patients_map[patient_id]["interventions"][int_num]["clips"].append({
                    "clip_id": clip_id,
                    "filename": video_filename,
                    "test_type": clip_test_type(state, video_filename),
                    "status": status,
                    "total_stimuli": metrics["total_stimuli"],
                    "valid_stimuli": metrics["valid_stimuli"],
                    "discarded_count": metrics["discarded_count"],
                    "errors_count": metrics["errors_count"],
                    "correct_count": metrics["correct_count"],
                    "no_verdict_count": metrics["no_verdict_count"],
                    "error_percentage": metrics["error_percentage"],
                    "edited_count": metrics["edited_count"],
                    "category_counts": category_counts(stimuli) if has_current_categories(state) else None
                })

    # Format into list, ordinato Paziente -> Intervento # -> Clip (ordine naturale: clip_2 prima di clip_10)
    result = []
    for p_id, p_data in sorted(patients_map.items(), key=lambda kv: natural_sort_key(kv[1]["patient_name"])):
        interventions_list = []
        for i_num, i_data in sorted(p_data["interventions"].items(), key=lambda kv: natural_sort_key(kv[0])):
            interventions_list.append({
                "intervention_number": i_num,
                "intervention_id": i_data["intervention_id"],
                "clips": sorted(i_data["clips"], key=lambda c: natural_sort_key(c["filename"])),
                "report": intervention_report(DATA_DIR / p_id / i_data["intervention_id"])
            })
        result.append({
            "patient_id": p_id,
            "patient_name": p_data["patient_name"],
            "interventions": interventions_list
        })

    return {"patients": result, "test_types": TEST_TYPES, "stimulus_categories": STIMULUS_CATEGORIES}


@app.post("/api/upload")
async def api_upload_batch(
    patient_name: str = Form(...),
    intervention_number: str = Form(...),
    test_type: Optional[str] = Form(None),
    crop_for_analysis: bool = Form(False),
    files: List[UploadFile] = File(...)
):
    """
    Accepts batch video uploads and organizes them into patient/intervention folders.
    """
    if test_type is not None and test_type not in TEST_TYPES:
        raise HTTPException(status_code=400, detail=f"Tipo di prova non valido: {test_type}")
    clean_p_name = patient_name.strip()
    p_slug = slugify(clean_p_name)
    int_clean = re.sub(r"[^\w]", "", intervention_number.strip()) or "1"
    int_folder = f"intervento_{int_clean}"

    created_clips = []

    for file in files:
        if not file.filename:
            continue

        clip_id = f"clip_{uuid.uuid4().hex[:8]}"
        clip_dir = DATA_DIR / p_slug / int_folder / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)

        # Save video file
        ext = Path(file.filename).suffix or ".mp4"
        dest_video = clip_dir / f"video{ext}"
        
        with open(dest_video, "wb") as f_out:
            while chunk := await file.read(1024 * 1024):  # 1MB chunks
                f_out.write(chunk)

        # Initialize base state
        initial_state = {
            "clip_id": clip_id,
            "patient_id": p_slug,
            "patient_name": clean_p_name,
            "intervention_number": int_clean,
            "video_path": str(dest_video),
            "video_filename": file.filename,
            "test_type": test_type or test_type_from_filename(file.filename),
            # Video intero: l'analisi usa il ritaglio in basso a destra (backend/video_crop.py)
            "crop_for_analysis": crop_for_analysis,
            "work_dir": str(clip_dir),
            "status": "pronto",
            "stage": "Caricato",
            "progress": 0,
            "total_stimuli": 0,
            "errors_count": 0,
            "error_percentage": 0.0
        }
        with open(clip_dir / "state.json", "w", encoding="utf-8") as f:
            json.dump(initial_state, f, indent=2, ensure_ascii=False)

        created_clips.append({
            "clip_id": clip_id,
            "filename": file.filename,
            "patient_name": clean_p_name,
            "intervention_number": int_clean
        })

    return {"status": "ok", "uploaded_count": len(created_clips), "clips": created_clips}


@app.delete("/api/clip/{clip_id}")
async def api_delete_clip(clip_id: str):
    clip_dir = find_clip_dir(clip_id) if SAFE_NAME.match(clip_id) else None
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip non trovata.")
    delete_data_folder(clip_dir, "Clip")
    return {"status": "eliminato", "deleted_clips": 1}


@app.delete("/api/intervention/{patient_id}/{intervention_id}")
async def api_delete_intervention(patient_id: str, intervention_id: str):
    if not (SAFE_NAME.match(patient_id) and SAFE_NAME.match(intervention_id)):
        raise HTTPException(status_code=404, detail="Intervento non trovato.")
    deleted = delete_data_folder(DATA_DIR / patient_id / intervention_id, "Intervento")
    return {"status": "eliminato", "deleted_clips": deleted}


@app.delete("/api/patient/{patient_id}")
async def api_delete_patient(patient_id: str):
    if not SAFE_NAME.match(patient_id):
        raise HTTPException(status_code=404, detail="Paziente non trovato.")
    deleted = delete_data_folder(DATA_DIR / patient_id, "Paziente")
    return {"status": "eliminato", "deleted_clips": deleted}


class TestTypePayload(BaseModel):
    test_type: str


@app.post("/api/test-type/{clip_id}")
async def api_set_test_type(clip_id: str, payload: TestTypePayload):
    """Tipo di prova della clip, scelto dal clinico."""
    clip_dir = find_clip_dir(clip_id) if SAFE_NAME.match(clip_id) else None
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip non trovata.")
    if payload.test_type not in TEST_TYPES:
        raise HTTPException(status_code=400, detail=f"Tipo di prova non valido: {payload.test_type}")
    if is_clip_running(clip_dir):
        raise HTTPException(status_code=409, detail="Un'analisi è in corso: attendere la fine o interromperla.")
    state = load_state_from_disk(clip_dir) or {}
    state["test_type"] = payload.test_type
    state["work_dir"] = str(clip_dir)
    save_state_to_disk(state)
    return {"clip_id": clip_id, "test_type": payload.test_type}


class RunRequestPayload(BaseModel):
    vlm_model: Optional[str] = None
    vlm_provider: Optional[str] = None
    neuro_llm_provider: Optional[str] = None
    neuro_llm_model: Optional[str] = None
    neuro_reasoning_effort: Optional[str] = None
    summary_llm_provider: Optional[str] = None
    summary_llm_model: Optional[str] = None
    summary_reasoning_effort: Optional[str] = None
    force_rerun: Optional[bool] = False
    force_fresh: Optional[bool] = False  # rifà anche trascrizione e scene invece di riusarle


def run_pipeline_worker(
    clip_id: str,
    patient_id: str,
    patient_name: str,
    intervention_number: str,
    video_path: str,
    work_dir: str,
    video_filename: str,
    config: Dict[str, Any]
):
    try:
        execute_pipeline(
            clip_id=clip_id,
            patient_id=patient_id,
            patient_name=patient_name,
            intervention_number=intervention_number,
            video_path=video_path,
            work_dir=work_dir,
            video_filename=video_filename,
            config=config
        )
    except Exception as e:
        # State and progress already updated in engine
        pass


@app.post("/api/run/{clip_id}")
async def api_run_pipeline(
    clip_id: str,
    background_tasks: BackgroundTasks,
    payload: Optional[RunRequestPayload] = None
):
    clip_dir = find_clip_dir(clip_id)
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip video non trovata.")

    state = load_state_from_disk(clip_dir) or {}
    video_path = state.get("video_path")
    if not video_path or not Path(video_path).exists():
        # Fallback search inside folder
        v_files = list(clip_dir.glob("video.*"))
        if not v_files:
            raise HTTPException(status_code=400, detail="File video assente nella cartella della clip.")
        video_path = str(v_files[0])

    video_filename = state.get("video_filename") or Path(video_path).name
    if clip_test_type(state, video_filename) != ANALYZABLE_TEST_TYPE:
        raise HTTPException(status_code=400, detail="L'analisi automatica è disponibile solo per i test di denominazione.")

    # Merge current default settings with payload overrides
    current_settings = get_current_settings()
    if payload:
        overrides = payload.model_dump(exclude_unset=True)
        current_settings.update(overrides)

    # Stato "in corso" subito, prima che il worker parta: il primo polling non deve ricevere
    # lo stato completato dell'analisi precedente (fermerebbe l'aggiornamento della barra)
    JOB_PROGRESS[clip_id] = {
        "clip_id": clip_id,
        "stage": "Avvio",
        "progress": 0,
        "detail": "Preparazione dell'analisi...",
        "status": "in_corso",
        "timestamp": datetime.now().timestamp()
    }

    background_tasks.add_task(
        run_pipeline_worker,
        clip_id=clip_id,
        patient_id=state.get("patient_id", "paziente"),
        patient_name=state.get("patient_name", "Paziente"),
        intervention_number=str(state.get("intervention_number", "1")),
        video_path=video_path,
        work_dir=str(clip_dir),
        video_filename=video_filename,
        config=current_settings
    )

    return {"status": "in_corso", "clip_id": clip_id}


@app.post("/api/stop/{clip_id}")
async def api_stop_pipeline(clip_id: str):
    """
    Aborts the running analysis immediately and updates disk state to 'interrotto'.
    """
    clip_dir = find_clip_dir(clip_id)
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip video non trovata.")

    signalled = request_pipeline_cancel(clip_id)
    logger.info(f"Cancellation requested for clip {clip_id} (active process signalled: {signalled})")

    # Persist interrupted status immediately to disk state
    state = load_state_from_disk(clip_dir) or {}
    state["status"] = "interrotto"
    state["stage"] = "Interrotto"
    state["progress"] = 0
    state["error_message"] = "Analisi interrotta dall'utente."
    save_state_to_disk(state)

    return {"status": "interrotto", "clip_id": clip_id, "signalled": signalled}


@app.get("/api/status/{clip_id}")
async def api_get_status(clip_id: str):
    clip_dir = find_clip_dir(clip_id)
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip non trovata.")

    state = load_state_from_disk(clip_dir) or {}
    live = JOB_PROGRESS.get(clip_id, {})

    status = live.get("status") or state.get("status", "pronto")
    stage = live.get("stage") or state.get("stage", "Pronto")
    progress = live.get("progress") if live.get("progress") is not None else state.get("progress", 0)
    detail = live.get("detail", "")
    return clip_payload(clip_id, state, status, stage, progress, detail)


def clip_payload(clip_id: str, state: Dict[str, Any], status: str, stage: str, progress: int, detail: str = "") -> Dict[str, Any]:
    """Dati della clip per la plancia, con i verdetti in vigore (rivisti dal clinico dove modificati)."""
    stimuli = reviewed_stimuli(state)
    response_data = {
        "clip_id": clip_id,
        "status": status,
        "stage": stage,
        "progress": progress,
        "detail": detail,
        "patient_name": state.get("patient_name", ""),
        "video_filename": state.get("video_filename", ""),
        "test_type": clip_test_type(state, state.get("video_filename", "")),
        "analyzable": clip_test_type(state, state.get("video_filename", "")) == ANALYZABLE_TEST_TYPE,
        "intervention_number": state.get("intervention_number", "1"),
        **review_metrics(state, stimuli),
        "stimuli": stimuli,
        "category_stats": category_stats(category_counts(stimuli)) if has_current_categories(state) else None,
        "categories_generated_at": state.get("categories_generated_at"),
        "transcription": state.get("transcription", ""),
        "error_message": state.get("error_message"),
        "crop_for_analysis": bool(state.get("crop_for_analysis")),
        "crop_available": crop_view_available(state)
    }
    return response_data


def crop_view_available(state: Dict[str, Any]) -> bool:
    """Ritaglio usato dall'analisi già pronto (pulsante Intero / Ritagliato del player)."""
    work_dir = state.get("work_dir")
    return bool(state.get("crop_for_analysis") and work_dir and cropped_video_path(work_dir).exists())


def load_completed_clip(clip_id: str) -> tuple:
    """Cartella e stato di una clip con analisi completata e non in esecuzione (per revisione e report)."""
    clip_dir, state = load_analyzed_clip(clip_id)
    live_status = JOB_PROGRESS.get(clip_id, {}).get("status")
    if live_status == "in_corso" or state.get("status") != "completato":
        raise HTTPException(status_code=409, detail="L'analisi della clip non è completata.")
    return clip_dir, state


class VerdictPayload(BaseModel):
    item_number: int
    verdict: Optional[str] = None  # None = ripristina il verdetto dell'IA


@app.post("/api/verdict/{clip_id}")
async def api_set_verdict(clip_id: str, payload: VerdictPayload):
    """Verdetto del clinico per uno stimolo: Corretto, Errato, Scartato, oppure None per tornare a quello dell'IA."""
    clip_dir, state = load_completed_clip(clip_id)
    try:
        verdict = normalize_clinician_verdict(payload.verdict)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    stimulus = next((s for s in state["parsed_verdicts"] if s["item_number"] == payload.item_number), None)
    if not stimulus:
        raise HTTPException(status_code=404, detail="Stimolo non trovato.")

    edits = dict(state.get("clinician_verdicts") or {})
    key = str(payload.item_number)
    # Un verdetto uguale a quello dell'IA non è una modifica
    if verdict is None or verdict == stimulus.get("verdict"):
        edits.pop(key, None)
    else:
        edits[key] = verdict
    state["clinician_verdicts"] = edits
    state["work_dir"] = str(clip_dir)
    save_state_to_disk(state)
    return clip_payload(clip_id, state, "completato", state.get("stage", "Completato"), 100)


@app.post("/api/categories/{clip_id}")
def api_classify_stimuli(clip_id: str):
    """Classifica gli stimoli della clip per categoria (animali, frutta e verdura, ...) con l'LLM dell'evaluator."""
    clip_dir, state = load_completed_clip(clip_id)
    settings = get_current_settings()
    try:
        categories = classify_stimuli(state["parsed_verdicts"], settings)
    except Exception as e:
        logger.error(f"Classificazione degli stimoli non riuscita per {clip_id}: {e}")
        raise HTTPException(status_code=502, detail="Classificazione degli stimoli non riuscita. Riprovare tra poco.")

    state = load_state_from_disk(clip_dir) or state
    state.update({
        "work_dir": str(clip_dir),
        "stimulus_categories": categories,
        "categories_generated_at": datetime.now().isoformat(timespec="seconds"),
        "categories_model": settings.get("neuro_llm_model")
    })
    save_state_to_disk(state)
    return clip_payload(clip_id, state, "completato", state.get("stage", "Completato"), 100)


# ==========================================
# HTTP RANGE REQUESTS VIDEO STREAMING (206)
# ==========================================
@app.get("/api/video/{clip_id}")
async def api_stream_video(clip_id: str, request: Request, view: str = "full"):
    """Video della clip: quello caricato (view=full) o il ritaglio usato dall'analisi (view=crop)."""
    clip_dir = find_clip_dir(clip_id)
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip non trovata.")

    # Locate video file
    if view == "crop":
        v_files = [p for p in [cropped_video_path(str(clip_dir))] if p.exists()]
    else:
        v_files = list(clip_dir.glob("video.*")) + [p for p in list(clip_dir.glob("*.mp4")) + list(clip_dir.glob("*.mov")) if p.name != CROP_FILENAME]
    if not v_files:
        raise HTTPException(status_code=404, detail="File video non trovato.")
    video_path = v_files[0]

    file_size = video_path.stat().st_size
    range_header = request.headers.get("range")

    content_type, _ = mimetypes.guess_type(str(video_path))
    content_type = content_type or "video/mp4"

    CHUNK_SIZE = 1024 * 1024  # 1MB chunk

    if range_header:
        # e.g. "bytes=1048576-" or "bytes=0-1000"
        byte_range_match = re.search(r"bytes=(\d+)-(\d*)", range_header)
        start = int(byte_range_match.group(1)) if byte_range_match and byte_range_match.group(1) else 0
        end_val = byte_range_match.group(2) if byte_range_match and byte_range_match.group(2) else ""
        end = int(end_val) if end_val else min(start + CHUNK_SIZE - 1, file_size - 1)
        end = min(end, file_size - 1)
        content_length = end - start + 1

        def iter_chunk(file_path: Path, offset: int, length: int):
            with open(file_path, "rb") as f:
                f.seek(offset)
                remaining = length
                while remaining > 0:
                    read_bytes = min(64 * 1024, remaining)
                    data = f.read(read_bytes)
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Content-Type": content_type,
        }
        return StreamingResponse(
            iter_chunk(video_path, start, content_length),
            status_code=206,
            headers=headers
        )

    # Full content fallback
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(file_size),
        "Content-Type": content_type
    }
    return StreamingResponse(open(video_path, "rb"), headers=headers)


# ==========================================
# REPORT DELL'INTERVENTO (PDF) ED EXCEL (.xlsx via openpyxl)
# ==========================================
def load_analyzed_clip(clip_id: str) -> tuple:
    """Cartella e stato di una clip analizzata."""
    clip_dir = find_clip_dir(clip_id)
    if not clip_dir:
        raise HTTPException(status_code=404, detail="Clip non trovata.")
    state = load_state_from_disk(clip_dir) or {}
    if not state.get("parsed_verdicts"):
        raise HTTPException(status_code=400, detail="Analisi non disponibile per questa clip.")
    return clip_dir, state


def attachment_headers(filename: str, ascii_fallback: str) -> Dict[str, str]:
    filename = re.sub(r'[\\/:*?"<>|\s]+', "_", filename)
    ascii_name = filename.encode("ascii", "ignore").decode() or ascii_fallback
    return {"Content-Disposition": f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(filename)}'}


def intervention_clips(intervention_dir: Path) -> List[Dict[str, Any]]:
    """Clip dell'intervento in ordine di nome file, con tipo di prova e stato dell'analisi."""
    clips = []
    for state_file in intervention_dir.glob("*/state.json"):
        state = load_state_from_disk(state_file.parent) or {}
        filename = state.get("video_filename") or state_file.parent.name
        running = JOB_PROGRESS.get(state_file.parent.name, {}).get("status") == "in_corso"
        naming = clip_test_type(state, filename) == ANALYZABLE_TEST_TYPE
        clips.append({
            "dir": state_file.parent,
            "state": state,
            "filename": filename,
            "naming": naming,
            # Clip di denominazione con analisi completata: le sole che entrano nel report e nell'Excel
            "analyzed": naming and state.get("status") == "completato" and not running
        })
    return sorted(clips, key=lambda c: natural_sort_key(c["filename"]))


def intervention_report(intervention_dir: Path) -> Dict[str, Any]:
    """
    Report dell'intervento: dati aggregati delle clip di denominazione analizzate, sui verdetti in vigore
    (stimoli scartati esclusi), errori per categoria e note sulla trascrizione di ogni clip.
    Tutto calcolato dal codice tranne le note, scritte dall'LLM nel nodo report_notes del grafo.
    """
    clips = intervention_clips(intervention_dir)
    report = {
        "patient_name": None, "intervention_number": None,
        "clips_total": len(clips), "clips": 0, "analyzed": 0,
        "stimuli": 0, "discarded": 0, "errors": 0, "edited": 0,
        "categories_classified": 0, "notes_pending": 0, "notes": []
    }
    counts: Dict[str, List[int]] = {}
    for clip in clips:
        state = clip["state"]
        report["patient_name"] = report["patient_name"] or state.get("patient_name")
        report["intervention_number"] = report["intervention_number"] or state.get("intervention_number")
        if not clip["naming"]:
            continue
        report["clips"] += 1
        if not clip["analyzed"]:
            continue
        stimuli = reviewed_stimuli(state)
        m = review_metrics(state, stimuli)
        report["analyzed"] += 1
        report["stimuli"] += m["valid_stimuli"]
        report["discarded"] += m["discarded_count"]
        report["errors"] += m["errors_count"]
        report["edited"] += m["edited_count"]
        if has_current_categories(state):
            report["categories_classified"] += 1
            for category, (n, e) in category_counts(stimuli).items():
                entry = counts.setdefault(category, [0, 0])
                entry[0] += n
                entry[1] += e
        current = notes_are_current(state)
        report["notes_pending"] += 0 if current else 1
        report["notes"].append({
            "clip_id": clip["dir"].name,
            "filename": clip["filename"],
            "notes": state.get("transcript_notes") if current else None
        })
    report["error_rate"] = report["errors"] / report["stimuli"] if report["stimuli"] else 0.0
    report["error_percentage"] = round(report["error_rate"] * 100, 1)
    report["categories"] = category_stats(counts)
    report["categories_pending"] = report["analyzed"] - report["categories_classified"]
    return report


def find_intervention_dir(patient_id: str, intervention_id: str) -> Path:
    intervention_dir = DATA_DIR / patient_id / intervention_id
    if not (SAFE_NAME.match(patient_id) and SAFE_NAME.match(intervention_id)) or not intervention_dir.is_dir():
        raise HTTPException(status_code=404, detail="Intervento non trovato.")
    return intervention_dir


def clip_report_extras(state: Dict[str, Any], settings: Dict[str, Any], regenerate_notes: bool = False) -> tuple:
    """
    Note sulla trascrizione di una clip fuori dal grafo (se mancano, se la trascrizione è cambiata o con
    regenerate_notes): di norma le scrive il nodo report_notes durante l'analisi.
    Restituisce (campi da salvare, True se non riuscite). Le categorie degli stimoli no: le assegna il clinico.
    """
    extras: Dict[str, Any] = {}
    failed = False
    name = state.get("video_filename") or state.get("clip_id")
    if regenerate_notes or not notes_are_current(state):
        try:
            extras = notes_fields(state, settings)
        except Exception as e:
            logger.error(f"Note sulla trascrizione non riuscite per {name}: {e}")
            failed = True
    return extras, failed


# Interventi con le note in rigenerazione (una sola alla volta per intervento)
REPORT_JOBS: set = set()


@app.post("/api/intervention-report/{patient_id}/{intervention_id}")
def api_generate_intervention_notes(patient_id: str, intervention_id: str, regenerate: bool = False):
    """
    Note sulla trascrizione delle clip di denominazione analizzate. Di norma sono già generate a fine analisi:
    la plancia chiama questo endpoint da sola quando apre un intervento con note mancanti (LLM non raggiungibile
    a fine analisi). Con regenerate=true riscrive tutte le note, dopo un cambio di prompt o di modello:
        curl -X POST "http://localhost:8000/api/intervention-report/<paziente>/<intervento>?regenerate=true"
    Una clip non riuscita non ferma le altre.
    """
    intervention_dir = find_intervention_dir(patient_id, intervention_id)
    job_key = f"{patient_id}/{intervention_id}"
    if job_key in REPORT_JOBS:
        raise HTTPException(status_code=409, detail="Le note di questo intervento sono già in generazione.")
    REPORT_JOBS.add(job_key)
    failed = []
    try:
        settings = get_current_settings()
        for clip in intervention_clips(intervention_dir):
            if not clip["analyzed"]:
                continue
            extras, clip_failed = clip_report_extras(clip["state"], settings, regenerate_notes=regenerate)
            if clip_failed:
                failed.append(clip["filename"])
            # Una nuova analisi partita nel frattempo azzera le note: non scrivere quelle vecchie
            if extras and not is_clip_running(clip["dir"]):
                save_state_to_disk({"clip_id": clip["dir"].name, "work_dir": str(clip["dir"]), **extras})
    finally:
        REPORT_JOBS.discard(job_key)

    report = intervention_report(intervention_dir)
    report["failed_clips"] = failed
    return report


@app.get("/api/intervention-report-pdf/{patient_id}/{intervention_id}")
async def api_export_intervention_report_pdf(patient_id: str, intervention_id: str):
    """PDF A4 del report dell'intervento, con gli stessi contenuti del riquadro della plancia."""
    report = intervention_report(find_intervention_dir(patient_id, intervention_id))
    if not report["analyzed"]:
        raise HTTPException(status_code=400, detail="Nessuna clip di denominazione analizzata in questo intervento.")
    patient = report["patient_name"] or patient_id
    number = report["intervention_number"] or intervention_id
    pdf_bytes = build_intervention_report_pdf(report, f"Report {patient} - Intervento {number}")
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers=attachment_headers(f"Report_{patient}_Intervento_{number}.pdf", f"Report_{patient_id}_{intervention_id}.pdf")
    )


@app.get("/api/export-intervention/{patient_id}/{intervention_id}")
async def api_export_intervention_excel(patient_id: str, intervention_id: str):
    """
    Excel dell'intervento: solo i dati aggregati di tutte le clip di denominazione analizzate.
    Foglio semplice, pensato per copiare le celle in un altro Excel.
    """
    t = intervention_report(find_intervention_dir(patient_id, intervention_id))
    if not t["analyzed"]:
        raise HTTPException(status_code=400, detail="Nessuna clip di denominazione analizzata in questo intervento.")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Riepilogo intervento"
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 18
    bold = Font(bold=True)
    rows = [
        ("Paziente", t["patient_name"] or patient_id, None),
        ("Intervento", str(t["intervention_number"] or intervention_id), None),
        None,
        ("Stimoli totali", t["stimuli"], "0"),
        ("Errori", t["errors"], "0"),
        ("Percentuale errori", t["error_rate"], "0.0%"),
        None,
        ("Clip analizzate", f"{t['analyzed']} di {t['clips']}", None),
    ]
    for r, item in enumerate(rows, start=1):
        if item is None:
            continue
        label, value, number_format = item
        ws.cell(row=r, column=1, value=label).font = bold
        cell = ws.cell(row=r, column=2, value=value)
        cell.alignment = Alignment(horizontal="left")
        if number_format:
            cell.number_format = number_format
    note = ws.cell(row=len(rows) + 1, column=1,
                   value="Test di denominazione, verdetti rivisti dal clinico; stimoli scartati esclusi.")
    note.font = Font(italic=True, size=9, color="6E6D68")

    stream = BytesIO()
    wb.save(stream)
    headers_resp = attachment_headers(
        f"Riepilogo_{t['patient_name'] or patient_id}_Intervento_{t['intervention_number'] or intervention_id}.xlsx",
        f"Riepilogo_{patient_id}_{intervention_id}.xlsx")
    return Response(
        content=stream.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers=headers_resp
    )
