# NeuroReflectOR

A web dashboard that lets clinicians analyze videos of picture-naming tests (awake surgery and cognitive screening).
The clinician uploads the clips of a procedure, starts the analysis with one click and gets the patient's error rate and a video timeline with errors marked in red. After checking (and, if needed, correcting) the verdicts, the clinician gets a report of the whole procedure (also as PDF) and an Excel file with its totals.

The pipeline is the LangGraph graph from [`clinical-multimodal-agent`](https://github.com/DanieleBordignon/clinical-multimodal-agent) (`app_gui.py`), ported without Streamlit and with the same logic:

1. **Audio extraction** from the video (MoviePy).
2. **Transcription** with Whisper large-v3 (`mlx-community/whisper-large-v3-mlx`).
3. **Visual stimulus detection** (scene changes at 4 fps), each stimulus described by a VLM running on Ollama.
4. **Neurocognitive evaluation**: each stimulus is paired with the patient's answer and an LLM assigns a Correct/Wrong verdict.

Two nodes are added. The first, **video crop**, runs before the others for clips uploaded as full recordings: scene detection and the VLM work only on the bottom-right quarter of the frame, where the stimulus is shown (same ffmpeg crop as the tool used to prepare the research videos), while the clinician still watches the full video. The last, **report notes**: an LLM reads the transcription and notes only evident critical events (symptoms or discomfort reported by the patient, test interrupted). It never judges the answers, which are evaluated by the previous node and reviewed by hand by the clinician, also because the automatic transcription is often wrong. The rest of the **procedure report** (clips, stimuli, errors, error rate, errors per category) is computed in code from the verdicts reviewed by the clinician.

The interface is in Italian.

## Requirements

- **Mac with Apple Silicon** (M1 or later): transcription uses `mlx-whisper`, which only runs on Apple Silicon.
- **Python 3.11** and [**uv**](https://docs.astral.sh/uv/) (`brew install uv`).
- [**Ollama**](https://ollama.com) running locally on port `11434`, with the vision model:
  ```bash
  ollama pull moondream
  ```
- **Access to a remote LLM server with an OpenAI-compatible API** (address and API key), or an LLM on Ollama for evaluation and reports.
- About **4 GB of free disk space** for the Whisper model, downloaded automatically from Hugging Face on the first analysis.

Node.js is only needed to rebuild the interface CSS (see [Changing the interface](#changing-the-interface)).

## Installation

```bash
git clone https://github.com/DanieleBordignon/NeuroReflectOR.git
cd NeuroReflectOR

uv venv --python 3.11
uv pip install -r requirements.txt

cp .env.example .env
```

Then open `.env` and fill in `OPENAI_BASE_URL` (the address of the remote LLM server) and `OPENAI_API_KEY` (its key).

The versions in [requirements.txt](requirements.txt) are pinned to match `clinical-multimodal-agent`, because some of them affect the results (for example `tiktoken`, which decides how stimuli are split into batches). Do not upgrade them without re-checking that the pipeline still matches the original.

## Running

With Ollama already running:

```bash
.venv/bin/uvicorn backend.server:app --port 8000
```

Then open [http://localhost:8000](http://localhost:8000).

On startup the server marks as "interrupted" any analysis that was still running when the server last stopped: it can be resumed from the dashboard without redoing the transcription.

## Usage

1. **Carica Video** (upload): enter the patient's name or ID, the procedure number and the test type (Denominazione, Conta, Altro; suggested from the file names), and select (or drag in) one or more video clips. Leave **Video intero: ritaglia lo stimolo per l'analisi** checked for full recordings (the analysis uses only the bottom-right quarter, where the stimulus is shown); uncheck it for clips already cropped. The test type of the open clip can be changed later from the session bar; the automatic analysis is available only for naming tests (Denominazione).
2. Pick patient, procedure and clip from the menus at the top and press **Avvia Analisi Clinica** (start analysis). Progress is shown live and the analysis can be stopped.
3. When the analysis finishes:
   - the KPIs show the number of stimuli, the error rate and any stimuli that could not be evaluated;
   - for clips uploaded as full recordings, **Intero / Ritagliato** above the video switches between the full video and the crop used by the analysis, at the same point in time;
   - on the timeline under the video, errors are red: clicking one jumps the video to that stimulus and scrolls the table to its row (clicking a row also jumps the video);
   - the verdict of each stimulus can be changed from the table (**Corretto**, **Errato** or **Scarta stimolo**, which excludes it from the error rate). The AI verdict is kept and shown next to the modified ones, and can be restored. The error rate updates immediately;
   - **Classifica stimoli** assigns each stimulus a category (clothing, animals, fruit, household objects, work tools, vehicles, vegetables and food, other) with the LLM and shows the errors per category, for the clip and summed in the procedure summary;
   - the **Report dell'Intervento** panel shows the report of the whole procedure: patient and procedure, number of clips, stimuli, errors and error rate, errors per category (all computed from the current verdicts, so they update immediately) and notes from the transcriptions. Transcription notes are written by the last node of the analysis, while categories are assigned only when the clinician presses **Classifica stimoli** on a clip (after reviewing the verdicts). If the LLM could not be reached at the end of an analysis, the missing notes are generated automatically the next time the procedure is opened. To rewrite all notes of a procedure (for example after changing the prompt or the model): `curl -X POST "http://localhost:8000/api/intervention-report/<patient_id>/<intervention_id>?regenerate=true"`. The report can be copied or downloaded as a PDF (**Scarica PDF**);
   - **Scarica Excel** exports the totals of the selected procedure: patient, procedure, total stimuli, errors and error rate over all analysed naming clips (on the current verdicts), ready to be copied into another spreadsheet.
   - **Rianalizza Clip** analyses the clip again from scratch (transcription, scenes and evaluation, so it takes a few minutes): modified verdicts, categories and transcription notes of the clip are lost (a confirmation is asked first).
4. The **Riepilogo intervento** (intervention summary) under the session bar lists all clips of the selected patient and procedure, with the overall error rate per test type (errors summed over the analysed clips) and which clips still need an analysis. Clicking a clip opens it.
5. The trash icon next to each entry of the patient, procedure and clip menus deletes that patient, procedure or clip (after a confirmation; for a patient, the name must be typed). Deletion is permanent.
6. **Impostazioni Modelli** (model settings): VLM, LLM for the evaluation (with reasoning effort for models that support it) and LLM for the report notes. Transcription is fixed to Whisper large-v3.

## Data and prompts

- Clips are stored in `data/<patient>/intervento_<n>/<clip_id>/`, together with the extracted audio and `state.json` (intermediate and final results). The original file name is kept in `state.json` and is the one shown in the dashboard.
- `data/`, `.env`, `settings.json` and `server.log` are excluded from git because they contain patient data or credentials.
- Prompts are in [prompts/](prompts) and are re-read from disk on every analysis, so changing them does not require a server restart.

**Privacy**: when the remote server is the provider, the transcript of the patient's speech is sent to that remote server. To keep everything local, choose Ollama as the provider of both LLMs in the settings.

## Repository layout

```text
backend/
  engine.py      LangGraph graph (pipeline nodes, persistence, progress reporting)
  server.py      FastAPI API, video streaming, procedure report and Excel export
  review.py      Verdicts reviewed by the clinician (kept apart from the AI verdicts)
  categories.py  Stimulus categories (LLM on the VLM descriptions), for errors per category
  transcript_notes.py  Report notes: evident critical events in a clip transcription (LLM)
  pdf_report.py  PDF report of a procedure
  video_crop.py  Crop of full recordings to the stimulus area (bottom-right quarter), for the analysis
  fonts/         TTF fonts for the PDF report
static/
  index.html     Interface (HTML + JavaScript)
  css/, fonts/   Compiled CSS and local fonts (no internet connection needed)
prompts/         Prompts for the VLM, the evaluator and the report
frontend/        Tooling to rebuild CSS and fonts (not needed to use the dashboard)
```

## Changing the interface

The CSS is Tailwind, compiled into `static/css/app.css`. If you add Tailwind classes to `static/index.html` that are not used anywhere yet, rebuild the CSS (requires Node.js):

```bash
cd frontend
npm install
npm run build
```

The PDF report uses the same fonts as TTF files in `backend/fonts/`. If the fonts change, regenerate them after `npm run build`:

```bash
uv run --no-project --with fonttools==4.60.1 --with brotli==1.1.0 python frontend/make_pdf_fonts.py
```

## Fonts

Fonts: Inter, JetBrains Mono and Newsreader, licensed under the SIL Open Font License 1.1 (see `static/fonts/OFL.txt`).
