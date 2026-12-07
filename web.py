"""Meeting Assistant — interface web local.

Reaproveita o núcleo do app.py (Whisper, VAD, microfone, ata via Ollama) e serve
uma página em http://127.0.0.1:8765. Só aceita conexões locais.

    python web.py            (ou run_web.bat)
"""
import asyncio
import datetime
import gc
import json
import os
import queue
import re
import threading
import traceback
import webbrowser

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

import app as core
from app import SR, LABELS, hms, log, safe_name, stamp

WEB_DIR = os.path.join(core.APP_DIR, "web")
LINE_RE = re.compile(r"^\[(\d+):(\d+):(\d+)\]")
ID_RE = re.compile(r"^[\w\-. ]+$")
FILE_KINDS = {"transcricao.txt", "ata.md", "ata.json", "gravacao.wav"}


class Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- Event bus (threads -> SSE)
class Bus:
    """Guarda o estado do job atual e o transmite para todos os navegadores conectados."""

    def __init__(self):
        self.lock = threading.Lock()
        self.subs = set()
        self.state = self._idle()

    @staticmethod
    def _idle():
        return {"phase": "idle", "status": "Pronto.", "progress": None, "lines": [],
                "ata": None, "md": None, "id": None, "kind": None, "fonte": None, "started_at": None}

    def _apply(self, ev):
        st, t = self.state, ev["type"]
        if t == "reset":
            self.state = self._idle()
            self.state.update(ev.get("job", {}))
        elif t == "status":
            st["status"], st["progress"] = ev["msg"], ev.get("progress")
        elif t == "phase":
            st["phase"] = ev["phase"]
            st.update(ev.get("extra", {}))
        elif t == "line":
            st["lines"].append(ev["line"])
        elif t == "ata":
            st["ata"], st["md"], st["id"] = ev["ata"], ev["md"], ev["id"]

    def publish(self, ev):
        with self.lock:
            self._apply(ev)
            subs = list(self.subs)
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, ev)
            except RuntimeError:  # loop fechado
                pass

    def subscribe(self, loop):
        q = asyncio.Queue()
        with self.lock:
            self.subs.add((loop, q))
            snap = json.loads(json.dumps(self.state))
        return q, snap

    def unsubscribe(self, loop, q):
        with self.lock:
            self.subs.discard((loop, q))

    # atalhos
    def status(self, msg, progress=None):
        log.info(msg)
        if progress is None:  # mensagens do generate_ata: "trecho i/n"
            m = re.search(r"trecho (\d+)/(\d+)", msg)
            if m and msg.startswith("Ata"):
                progress = (int(m[1]) - 1) / int(m[2])
        self.publish({"type": "status", "msg": msg, "progress": progress})

    def phase(self, phase, **extra):
        self.publish({"type": "phase", "phase": phase, "extra": extra})


# --------------------------------------------------------------------------- Jobs
class Runner:
    def __init__(self, cfg, bus):
        self.cfg = cfg
        self.bus = bus
        self.out_dir = os.path.join(core.APP_DIR, cfg["output_dir"])
        os.makedirs(self.out_dir, exist_ok=True)
        self.lock = threading.Lock()
        self.busy = False
        self.rec = None
        self.cancel = threading.Event()

    # ---- infra
    def start(self, kind, fonte, fn, *args):
        with self.lock:
            if self.busy:
                raise HTTPException(409, "Já existe um processamento em andamento.")
            self.busy = True
        self.cancel.clear()
        self.bus.publish({"type": "reset", "job": {
            "kind": kind, "fonte": fonte, "phase": "starting", "status": "Iniciando…",
            "started_at": datetime.datetime.now().isoformat(timespec="seconds")}})

        def wrapper():
            try:
                fn(*args)
            except Cancelled:
                self.bus.status("Cancelado. A transcrição parcial ficou salva.")
                self.bus.phase("cancelled")
            except Exception as e:
                log.error(traceback.format_exc())
                self.bus.status(f"Erro: {e}")
                self.bus.phase("error", error=str(e))
            finally:
                self.rec = None
                with self.lock:
                    self.busy = False

        threading.Thread(target=wrapper, daemon=True).start()

    def path_for(self, mid, kind):
        if not ID_RE.match(mid or "") or kind not in FILE_KINDS:
            raise HTTPException(400, "Identificador inválido.")
        p = os.path.realpath(os.path.join(self.out_dir, f"{mid}_{kind}"))
        if os.path.dirname(p) != os.path.realpath(self.out_dir):
            raise HTTPException(400, "Identificador inválido.")
        return p

    def _emit(self, seg, f):
        line = seg.line()
        f.write(line + "\n")
        f.flush()
        self.bus.publish({"type": "line", "line": line})
        return line

    # ---- arquivo de áudio
    def job_file(self, path, display, lang):
        from faster_whisper import decode_audio

        mid = f"{safe_name(os.path.splitext(display)[0])}_{stamp()}"
        lines, dur = [], 0.0
        try:
            self.bus.phase("decoding", id=mid)
            self.bus.status("Decodificando áudio…")
            audio = decode_audio(path, sampling_rate=SR)
            dur = len(audio) / SR
            chunks = core.split_speech(audio, self.cfg["file_max_chunk_s"])
            tr = core.Transcriber(self.cfg, self.bus.status)
            self.bus.phase("transcribing", device=tr.device)
            try:
                with open(self.path_for(mid, "transcricao.txt"), "w", encoding="utf-8") as f:
                    for i, (s, e) in enumerate(chunks, 1):
                        if self.cancel.is_set():
                            raise Cancelled()
                        self.bus.status(f"Transcrevendo ({tr.device}) trecho {i}/{len(chunks)} · "
                                        f"{hms(e / SR)} de {hms(dur)}", progress=(i - 1) / len(chunks))
                        for seg in tr.transcribe_chunk(audio[s:e], s / SR):
                            lines.append(self._emit(seg, f))
            finally:
                tr.close()
                del tr
                gc.collect()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        self.finish(mid, lines, lang, display, dur)

    # ---- microfone
    def job_mic(self, device, lang):
        mid = f"reuniao_{stamp()}"
        self.bus.phase("loading", id=mid)
        tr = core.Transcriber(self.cfg, self.bus.status)
        chunk_q = queue.Queue()
        lines, dur = [], 0.0
        try:
            self.rec = core.MicRecorder(device, chunk_q.put, self.cfg, self.path_for(mid, "gravacao.wav"))
            self.rec.start()
            self.bus.phase("recording", device=tr.device,
                           rec_started=datetime.datetime.now().isoformat(timespec="seconds"))
            self.bus.status(f"Whisper em {tr.device} · fale normalmente, a transcrição aparece em segundos")
            with open(self.path_for(mid, "transcricao.txt"), "w", encoding="utf-8") as f:
                while True:
                    item = chunk_q.get()
                    if item is None:
                        break
                    audio, off = item
                    backlog = chunk_q.qsize()
                    if self.rec and self.rec.stop_ev.is_set():
                        self.bus.status(f"Finalizando transcrição… ({backlog} trechos na fila)")
                    elif backlog > 2:
                        self.bus.status(f"Fila de transcrição: {backlog} trechos")
                    for seg in tr.transcribe_chunk(audio, off):
                        lines.append(self._emit(seg, f))
            dur = self.rec.emitted / SR
        finally:
            if self.rec:
                self.rec.stop()
            tr.close()
            del tr
            gc.collect()
        self.finish(mid, lines, lang, "microfone", dur)

    def stop_mic(self):
        if not self.rec:
            raise HTTPException(409, "Nenhuma gravação em andamento.")
        self.rec.stop()
        self.bus.phase("stopping")
        self.bus.status("Parando… transcrevendo o restante do áudio.")

    # ---- transcrição existente (.txt enviado ou do histórico)
    def job_txt(self, mid, lang, fonte):
        with open(self.path_for(mid, "transcricao.txt"), encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        self.bus.phase("loaded", id=mid)
        for ln in lines:
            self.bus.publish({"type": "line", "line": ln})
        m = LINE_RE.match(lines[-1]) if lines else None
        dur = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0
        self.finish(mid, lines, lang, fonte, dur)

    # ---- ata
    def finish(self, mid, lines, lang, fonte, dur):
        if not lines:
            self.bus.status("Nenhuma fala reconhecida.")
            self.bus.phase("empty")
            return
        ok, msg = core.ollama_check(self.cfg)
        if not ok:
            raise core.LLMError(f"Transcrição salva, mas a ata não foi gerada: {msg}")
        self.bus.phase("ata")
        self.bus.status("O modelo local está lendo a transcrição…", progress=None)
        ata = core.generate_ata(lines, self.cfg, lang, self.bus.status)
        meta = {"data": datetime.datetime.now().strftime("%d/%m/%Y %H:%M"),
                "fonte": fonte, "duracao": hms(dur), "idioma": lang}
        md = core.render_md(ata, lang, meta)
        with open(self.path_for(mid, "ata.md"), "w", encoding="utf-8") as f:
            f.write(md)
        with open(self.path_for(mid, "ata.json"), "w", encoding="utf-8") as f:
            json.dump({"meta": meta, **ata}, f, ensure_ascii=False, indent=2)
        self.bus.publish({"type": "ata", "ata": {"meta": meta, **ata}, "md": md, "id": mid})
        self.bus.status("Arquivos salvos na pasta das atas.", progress=1.0)
        self.bus.phase("done")

    # ---- histórico
    def history(self):
        items = []
        for name in os.listdir(self.out_dir):
            if not name.endswith("_transcricao.txt"):
                continue
            mid = name[: -len("_transcricao.txt")]
            tp = os.path.join(self.out_dir, name)
            jp = os.path.join(self.out_dir, f"{mid}_ata.json")
            item = {"id": mid, "titulo": None, "data": None, "duracao": None, "fonte": None,
                    "has_ata": os.path.exists(jp), "mtime": os.path.getmtime(tp)}
            if item["has_ata"]:
                try:
                    with open(jp, encoding="utf-8") as f:
                        d = json.load(f)
                    meta = d.get("meta", {})
                    item.update(titulo=d.get("titulo"), data=meta.get("data"),
                                duracao=meta.get("duracao"), fonte=meta.get("fonte"))
                except Exception:
                    pass
            items.append(item)
        items.sort(key=lambda x: x["mtime"], reverse=True)
        return items

    def meeting(self, mid):
        tp = self.path_for(mid, "transcricao.txt")
        if not os.path.exists(tp):
            raise HTTPException(404, "Reunião não encontrada.")
        with open(tp, encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        ata = md = None
        jp, mp = self.path_for(mid, "ata.json"), self.path_for(mid, "ata.md")
        if os.path.exists(jp):
            with open(jp, encoding="utf-8") as f:
                ata = json.load(f)
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                md = f.read()
        files = [k for k in sorted(FILE_KINDS) if os.path.exists(self.path_for(mid, k))]
        return {"id": mid, "lines": lines, "ata": ata, "md": md, "files": files}


# --------------------------------------------------------------------------- API
cfg = core.load_config()
PORT = int(cfg.get("web_port", 8765))
bus = Bus()
runner = Runner(cfg, bus)
api = FastAPI(title="Meeting Assistant", docs_url=None, redoc_url=None)
ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}


@api.middleware("http")
async def local_only(request: Request, call_next):
    # Host fixo evita DNS rebinding; header próprio em POST força preflight CORS (bloqueia outros sites).
    if request.headers.get("host") not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Host não permitido."}, status_code=403)
    if request.method == "POST" and request.headers.get("x-ma") != "1":
        return JSONResponse({"detail": "Requisição recusada."}, status_code=403)
    return await call_next(request)


def lang_ok(lang):
    if lang not in LABELS:
        raise HTTPException(400, "Idioma da ata inválido.")
    return lang


@api.get("/")
def index():
    return FileResponse(os.path.join(WEB_DIR, "index.html"), headers={"Cache-Control": "no-store"})


@api.get("/api/info")
def info():
    ok, msg = core.ollama_check(cfg)
    try:
        devs, default = core.list_input_devices()
        mics = [{"id": i, "name": n} for i, n in devs]
    except Exception as e:
        log.warning("microfones: %s", e)
        mics, default = [], None
    return {"ollama": {"ok": ok, "msg": msg}, "mics": mics, "default_mic": default,
            "languages": list(LABELS), "ata_language": cfg["ata_language"],
            "llm_model": cfg["llm_model"], "whisper_model": cfg["whisper_model"],
            "out_dir": runner.out_dir, "busy": runner.busy}


@api.get("/api/events")
async def events(request: Request):
    loop = asyncio.get_running_loop()
    q, snap = bus.subscribe(loop)

    async def gen():
        try:
            yield f"data: {json.dumps({'type': 'snapshot', 'state': snap}, ensure_ascii=False)}\n\n"
            while True:
                if await request.is_disconnected():
                    break
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15)
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
        finally:
            bus.unsubscribe(loop, q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def save_body(request, dest, limit):
    size = 0
    with open(dest, "wb") as f:
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                f.close()
                os.remove(dest)
                raise HTTPException(413, "Arquivo grande demais.")
            f.write(chunk)
    if size == 0:
        os.remove(dest)
        raise HTTPException(400, "Arquivo vazio.")


@api.post("/api/jobs/audio")
async def job_audio(request: Request, name: str, lang: str):
    lang_ok(lang)
    if runner.busy:
        raise HTTPException(409, "Já existe um processamento em andamento.")
    up_dir = os.path.join(runner.out_dir, "_uploads")
    os.makedirs(up_dir, exist_ok=True)
    display = os.path.basename(name) or "audio"
    dest = os.path.join(up_dir, f"{stamp()}_{safe_name(display)}")
    await save_body(request, dest, 4 * 1024 ** 3)
    runner.start("file", display, runner.job_file, dest, display, lang)
    return {"ok": True}


@api.post("/api/jobs/txt")
async def job_txt(request: Request, name: str, lang: str):
    lang_ok(lang)
    if runner.busy:
        raise HTTPException(409, "Já existe um processamento em andamento.")
    display = os.path.basename(name) or "transcricao.txt"
    stem = re.sub(r"_transcricao$", "", os.path.splitext(display)[0])
    mid = f"{safe_name(stem)}_{stamp()}"
    await save_body(request, runner.path_for(mid, "transcricao.txt"), 50 * 1024 ** 2)
    runner.start("txt", display, runner.job_txt, mid, lang, display)
    return {"ok": True}


@api.post("/api/jobs/mic")
async def job_mic(request: Request):
    body = await request.json()
    lang = lang_ok(body.get("lang", cfg["ata_language"]))
    device = body.get("device")
    if not isinstance(device, int):
        raise HTTPException(400, "Selecione um microfone.")
    runner.start("mic", "microfone", runner.job_mic, device, lang)
    return {"ok": True}


@api.post("/api/jobs/stop")
def job_stop():
    runner.stop_mic()
    return {"ok": True}


@api.post("/api/jobs/cancel")
def job_cancel():
    if not runner.busy:
        raise HTTPException(409, "Nada em andamento.")
    runner.cancel.set()
    bus.status("Cancelando após o trecho atual…")
    return {"ok": True}


@api.post("/api/jobs/regen")
async def job_regen(request: Request):
    body = await request.json()
    mid, lang = body.get("id", ""), lang_ok(body.get("lang", cfg["ata_language"]))
    if not os.path.exists(runner.path_for(mid, "transcricao.txt")):
        raise HTTPException(404, "Transcrição não encontrada.")
    fonte = mid
    try:
        with open(runner.path_for(mid, "ata.json"), encoding="utf-8") as f:
            fonte = json.load(f).get("meta", {}).get("fonte") or mid
    except (OSError, ValueError):
        pass
    runner.start("regen", fonte, runner.job_txt, mid, lang, fonte)
    return {"ok": True}


@api.get("/api/history")
def history():
    return runner.history()


@api.get("/api/meetings/{mid}")
def meeting(mid: str):
    return runner.meeting(mid)


@api.get("/api/files/{mid}/{kind}")
def download(mid: str, kind: str):
    p = runner.path_for(mid, kind)
    if not os.path.exists(p):
        raise HTTPException(404, "Arquivo não encontrado.")
    return FileResponse(p, filename=os.path.basename(p))


@api.post("/api/open-folder")
def open_folder():
    if os.name != "nt":
        raise HTTPException(501, "Só no Windows.")
    os.startfile(runner.out_dir)
    return {"ok": True}


def main():
    url = f"http://127.0.0.1:{PORT}"
    print(f"Meeting Assistant em {url}  (Ctrl+C para sair)")
    if not os.environ.get("MA_NO_BROWSER"):
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(api, host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
