"""HTTP API over the RAG pipeline.

    uvicorn api.main:app --port 8000
    curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
         -d "{\"question\": \"What is the AEPS thruster qualification status?\"}"

The GPU models and the DB connection are loaded once at startup. Requests run in FastAPI's
thread pool; a lock serialises access to the single retriever (one GPU, one connection).
"""
from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pathlib import Path

from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from generation.gemini_rag import DEFAULT, LADDER, RAG, RAGAnswer

state: dict = {}
lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    rag = RAG()
    rag.retriever.retrieve("warm-up")  # load embedder + reranker before the first request
    state["rag"] = rag
    yield
    state.clear()


app = FastAPI(title="NASA NTRS Hybrid RAG", version="0.4.0", lifespan=lifespan)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    step: str = Field(default=DEFAULT.name, description=f"ladder step, one of {list(LADDER)}")


DEMO_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>NASA NTRS Hybrid RAG</title>
<style>body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:40px auto;padding:0 16px;color:#1b1f24}
textarea{width:100%;font:inherit;padding:8px;box-sizing:border-box}select,button{font:inherit;padding:6px 12px}
#out{white-space:pre-wrap;margin-top:20px}.muted{color:#5b6470;font-size:14px}.bad{color:#a40e26}
li{margin:2px 0}</style></head><body>
<h1>NASA NTRS Hybrid RAG</h1>
<p class="muted">Ask about ~400 NASA propulsion reports (2018+). Answers cite [report, page]; unsupported sentences are
removed by the citation verifier. API docs: <a href="/docs">/docs</a></p>
<textarea id="q" rows="3">What erosion rate was measured on the AEPS Hall thruster pole covers during wear testing?</textarea>
<p><select id="step"></select> <button id="go">Ask</button> <span id="status" class="muted"></span></p>
<div id="out"></div>
<script>
const $ = id => document.getElementById(id);
fetch('/health').then(r => r.json()).then(h => {
  h.steps.forEach(s => $('step').add(new Option(s, s, s === 'g2_verified', s === 'g2_verified')));
});
const esc = s => s.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
$('go').onclick = async () => {
  $('status').textContent = 'Retrieving and answering...'; $('out').innerHTML = '';
  const r = await fetch('/ask', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({question: $('q').value, step: $('step').value})});
  const d = await r.json();
  if (!r.ok) { $('status').textContent = ''; $('out').innerHTML = '<p class="bad">' + esc(JSON.stringify(d)) + '</p>'; return; }
  $('status').textContent = (d.timings_ms.total / 1000).toFixed(1) + ' s';
  const v = d.verification ? `<p class="muted">Verified ${d.verification.supported}/${d.verification.checked} sentences; citation precision ${d.verification.citation_precision ?? '-'}</p>` : '';
  const cites = d.citations.map(c => `<li class="${c.valid ? '' : 'bad'}">${esc(c.report_number)}, p. ${c.page} ${c.valid ? '' : '(not in retrieved pages)'}</li>`).join('');
  const hits = d.hits.map(h => `<li>${esc(h.report_number)} pp. ${h.page_start}-${h.page_end}: ${esc(h.title)}</li>`).join('');
  $('out').innerHTML = `<h3>Answer</h3><p>${esc(d.answer)}</p>${v}<h3>Citations</h3><ul>${cites || '<li class="muted">none</li>'}</ul><h3>Retrieved</h3><ol>${hits}</ol>`;
};
</script></body></html>"""


STATIC_DIR = Path(__file__).resolve().parent.parent / "static"   # built by: cd frontend; npm run build
if (STATIC_DIR / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    index = STATIC_DIR / "index.html"
    # The React frontend when built; otherwise the minimal inline page.
    return FileResponse(index) if index.exists() else HTMLResponse(DEMO_PAGE)


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if "rag" in state else "loading", "steps": list(LADDER)}


@app.post("/ask", response_model=RAGAnswer)
def ask(req: AskRequest) -> RAGAnswer:  # sync def -> runs in the thread pool, not the event loop
    if req.step not in LADDER:
        raise HTTPException(422, f"unknown step {req.step!r}")
    with lock:
        return state["rag"].answer(req.question, LADDER[req.step])
