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
import time
import traceback
import wave
import webbrowser

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

import app as core
import diarize
import glossary
import sysaudio
import tracks
import transcripts
import translate
from app import SR, LABELS, hms, log, safe_name, stamp

WEB_DIR = os.path.join(core.APP_DIR, "web")
LINE_RE = re.compile(r"^\[(\d+):(\d+):(\d+)\]")
ID_RE = re.compile(r"^[\w\-. ]+$")
CODES = {"português": "pt", "English": "en", "中文": "zh"}
# ata.* é a principal, no idioma escolhido; ata.en.* etc. são as traduções dela
FILE_KINDS = {"transcricao.txt", "gravacao.wav"} | {f"ata{c}.{x}" for c in ("", ".pt", ".en", ".zh") for x in ("md", "json", "pdf")}
LABEL_RE = re.compile(r"^Falante \d+$")
TEXT_RE = re.compile(r"^(\[[\d:]+\]\s*(?:\[[\w-]+\]\s*)?(?:\[[^\]]+\]\s*)?)(.*)$")
NAME_BAD = re.compile(r"[\[\]\x00-\x1f]")


def clean_text(t):
    """Texto digitado na ata: uma linha só, sem caracteres de controle."""
    return re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f]", " ", t)).strip()[:6000]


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
                "ata": None, "md": None, "versions": {}, "id": None, "kind": None, "fonte": None, "started_at": None,
                "speakers": []}

    def _apply(self, ev):
        st, t = self.state, ev["type"]
        if t == "reset":
            self.state = self._idle()
            self.state.update(ev.get("job", {}))
            self.state["phase_at"] = self.state["started_at"]
        elif t == "status":
            st["status"], st["progress"] = ev["msg"], ev.get("progress")
        elif t == "phase":
            if st["phase"] != ev["phase"]:
                st["phase_at"] = datetime.datetime.now().isoformat(timespec="seconds")
            st["phase"] = ev["phase"]
            st.update(ev.get("extra", {}))
        elif t == "alert":
            st["alert"] = ev["msg"]
        elif t == "queued":  # nomes já salvos: a ata começa sozinha depois da revisão
            st["queued"] = True
        elif t == "line":
            st["lines"].append(ev["line"])
        elif t == "lines":  # troca a transcrição inteira (revisão final / falantes identificados)
            st["lines"], st["speakers"] = list(ev["lines"]), ev.get("speakers", [])
        elif t == "ata":
            st["ata"], st["md"], st["id"], st["versions"] = ev["ata"], ev["md"], ev["id"], {}
        elif t == "version":
            st["versions"][ev["lang"]] = ev["version"]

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
        self.model_dir = os.path.join(core.APP_DIR, "models", "diarizacao")
        self.names_lock = threading.Lock()  # dar nomes x gravar a ata
        self.ata_mid = None  # reunião cuja ata está sendo gerada
        self.go = {}  # id -> idioma: "Salvar e gerar ata" clicado antes de a transcrição terminar de ser revisada
        self.when = {}  # id -> quando a reunião aconteceu (começo da gravação ou data do arquivo)
        self.voices = diarize.Voices(os.path.join(core.APP_DIR, "vozes.json"))

    # ---- infra
    def blocked(self):
        """Ocupado de verdade. Tradução não conta: ela para na hora para dar lugar a outra reunião."""
        return self.busy and self.bus.state["phase"] != "translate"

    def start(self, kind, fonte, fn, *args):
        if self.busy and self.bus.state["phase"] == "translate" and kind != "translate":
            self.cancel.set()  # traduzir pode ficar para depois; gravar a próxima reunião, não
            self.bus.status("Encerrando a tradução…")
            end = time.monotonic() + 60
            while self.busy and time.monotonic() < end:
                time.sleep(0.1)
        with self.lock:
            if self.busy:
                raise HTTPException(409, "Já existe um processamento em andamento.")
            self.busy = True
        os.makedirs(self.out_dir, exist_ok=True)
        self.cancel.clear()
        self.go.clear()
        self.bus.publish({"type": "reset", "job": {
            "kind": kind, "fonte": fonte, "phase": "starting", "status": "Iniciando…",
            "started_at": datetime.datetime.now().isoformat(timespec="seconds")}})

        def wrapper():
            try:
                core.keep_awake(True)
                fn(*args)
            except Cancelled:
                self.bus.status("Cancelado. Nada mudou nesta reunião." if kind == "redo" else "Cancelado. A transcrição parcial ficou salva.")
                self.bus.phase("cancelled")
            except Exception as e:
                log.error(traceback.format_exc())
                self.bus.status(f"Erro: {e}")
                self.bus.phase("error", error=str(e))
            finally:
                self.rec = None
                core.keep_awake(False)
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

    def _internal(self, mid, kind):
        """Arquivos de apoio (falantes.json, falante_N.wav): mesma validação, fora da lista de downloads."""
        return self.path_for(mid, "ata.json")[: -len("ata.json")] + kind

    def _when(self, mid):
        """dd/mm/aaaa HH:MM da reunião. Sem outra informação, vale a hora que está no id."""
        if mid not in self.when:
            m = re.search(r"_(\d{8}_\d{6})$", mid)
            try:
                self.when[mid] = datetime.datetime.strptime(m[1], "%Y%m%d_%H%M%S")
            except (TypeError, ValueError):
                self.when[mid] = datetime.datetime.now()
        return self.when[mid].strftime("%d/%m/%Y %H:%M")

    def _write(self, path, text):
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(path + ".tmp", path)

    def _emit(self, seg, f):
        line = seg.line()
        f.write(line + "\n")
        f.flush()
        self.bus.publish({"type": "line", "line": line})
        return line

    # ---- transcrição completa + falantes (arquivo e revisão da gravação)
    def _transcribe_all(self, tr, audio, label, on_seg=None, alt=None):
        dur = len(audio) / SR
        chunks = core.split_speech(audio, self.cfg["file_max_chunk_s"])
        tr.ctx.clear()
        tr.set_level(audio, chunks)
        regs = self._survey(tr, audio, chunks)
        segs = []
        for i, (s, e) in enumerate(chunks, 1):
            if self.cancel.is_set():
                raise Cancelled()
            self.bus.status(f"{label} ({tr.device}) trecho {i}/{len(chunks)} · {hms(e / SR)} de {hms(dur)}",
                            progress=(i - 1) / len(chunks))
            for seg in tr.transcribe_chunk(audio[s:e], s / SR, words=True, alt=None if alt is None else alt[s:e],
                                           regs=regs[i - 1]):
                segs.append(seg)
                if on_seg:
                    on_seg(seg)
        return segs

    def _survey(self, tr, audio, chunks):
        """Ouve a gravação inteira antes de transcrever, para saber quais idiomas foram falados de verdade. Sem isso,
        uma respiração no meio de uma reunião em português vira "Thank you"."""
        tr.heard.clear()
        regs = []
        for i, (s, e) in enumerate(chunks):
            if self.cancel.is_set():
                raise Cancelled()
            self.bus.status(f"Conferindo os idiomas falados {i + 1}/{len(chunks)}…", progress=i / len(chunks))
            regs.append(tr.regions(audio[s:e]))
            tr.listen(regs[-1])
        log.info("Idiomas falados: %s", ", ".join(f"{k} {v:.0f}s" for k, v in tr.heard.items()) or "nenhum claro")
        return regs

    def _start_diar(self, wav, num, who=None):
        """Roda na CPU enquanto o Whisper usa a GPU. Falha aqui nunca derruba a ata."""
        if not self.cfg.get("diarization", True) or num == 1:
            return None
        try:
            diarize.ensure_models(self.model_dir, self.bus.status)
            return diarize.Job(wav, self.model_dir, num, self.cfg["diar_similarity"], tracks=who)
        except Exception as e:
            self._diar_failed(e)
            return None

    def _diar_failed(self, e):
        log.error("Diarização: %s", e)
        self.bus.publish({"type": "warn", "msg": f"Não deu para identificar quem fala: {e}"})

    def _finish_diar(self, job, segs, mid, audio, tr, fonte, known=None):
        """Espera a diarização, cruza com as falas e grava transcrição + falantes. Devolve as linhas.
        known: falantes de uma transcrição anterior da mesma gravação, para aproveitar os nomes."""
        lines = [g.line() for g in segs]
        if job and segs:
            self.bus.phase("speakers")
            self.bus.status("Identificando quem fala…")
            try:
                d = job.wait(lambda p: self.bus.status("Identificando quem fala…", p), self.cancel.is_set)
                if d["segs"]:
                    data = self._build_speakers(d, segs, mid, audio, known)
                    data["meta"] = {"data": self._when(mid), "fonte": fonte, "duracao": hms(len(audio) / SR)}
                    self._save_speakers(mid, data)
                    try:
                        self._repair_langs(tr, audio, data)
                        self._save_speakers(mid, data)
                    except Exception:  # sem o reparo, a transcrição continua válida
                        log.error("Idiomas: %s", traceback.format_exc())
                    lines = self._lines(data)
                    self.bus.publish({"type": "lines", "lines": lines, "speakers": self._public(data)})
                    return lines
            except Exception as e:
                if not self.cancel.is_set():
                    self._diar_failed(e)
                self.cancel.clear()  # "Pular" só pula esta etapa
        self._write(self.path_for(mid, "transcricao.txt"), "".join(ln + "\n" for ln in lines))
        self.bus.publish({"type": "lines", "lines": lines, "speakers": []})
        return lines

    def _repair_langs(self, tr, audio, data):
        """Falas curtas saem com o idioma do vizinho, e aí o Whisper TRADUZ ("可以" vira "Sim").
        Agora que se sabe quem falou, confere o idioma usando também o costume de cada pessoa."""
        segs = data["segs"]
        cut = {id(x) for x in segs if x.pop("cut", False) and x["end"] - x["start"] < 3}
        if len({x["lang"] for x in segs}) < 2:
            return
        use = {}
        for x in segs:
            d = x["end"] - x["start"]
            if d >= 2.5:
                u = use.setdefault(x["spk"], {})
                u[x["lang"]] = u.get(x["lang"], 0) + d

        spoken = {l for u in use.values() for l in u}  # idiomas em que alguém de fato falou nesta reunião

        def suspect(x):
            if spoken and x["lang"] not in spoken:
                return True
            u = use.get(x["spk"])
            if not u:
                return id(x) not in cut  # pedaço solto de uma fala maior: o idioma foi visto com mais contexto
            main = max(u, key=u.get)
            if id(x) in cut and x["lang"] == main:
                return False
            mixed = sum(v for k, v in u.items() if k != main)
            return x["lang"] != main or (mixed >= 2.5 and x["end"] - x["start"] < 6)

        todo = [i for i, x in enumerate(segs) if suspect(x)]
        for n, i in enumerate(todo, 1):
            if self.cancel.is_set():
                return
            self.bus.status(f"Conferindo o idioma das falas {n}/{len(todo)}…", n / len(todo))
            x, u = segs[i], use.get(segs[i]["spk"], {})
            lo = (segs[i - 1]["end"] + x["start"]) / 2 if i else 0
            hi = (segs[i + 1]["start"] + x["end"]) / 2 if i + 1 < len(segs) else len(audio) / SR
            a = min(x["start"], max(lo, x["start"] - 0.3))
            b = max(x["end"], min(hi, x["end"] + 0.3))
            clip = audio[int(a * SR):int(b * SR)]
            probs = tr.lang_probs(clip) if len(clip) >= SR * 0.2 else {}
            if not probs:
                continue
            tot = sum(u.values()) + len(tr.langs)
            score = {k: max(p, 1e-3) * (u.get(k, 0) + 1) / tot for k, p in probs.items()}
            stray = spoken and x["lang"] not in spoken  # "Daim, prezdobri", "Thank you" numa reunião toda em português
            if stray and tr.clear(probs, b - a) == x["lang"]:
                continue  # uma frase curta, mas dita mesmo no outro idioma
            if stray:
                score = {k: v for k, v in score.items() if k in spoken}
            best = max(score, key=score.get)
            if best == x["lang"]:
                continue
            text, sure = tr.redo(clip, a, best)
            here = tr.redo(clip, a, x["lang"])[1]
            log.info("Idioma em dúvida %s: [%s] %s (%.2f) | [%s] %s (%.2f)", hms(x["start"]), x["lang"], x["text"], here, best, text, sure)
            # a detecção erra em pedaço curto ou áudio ruim: só troca se o Whisper entender melhor no outro idioma
            if text and not (stray and core.phantom(text)) and (sure > here + 0.05 or (stray and sure > -1.0)):
                x["lang"], x["text"] = best, text
            elif stray and (here < -0.6 or len(x["text"].split()) <= 2):
                x["text"] = ""  # ninguém falou esse idioma e no da reunião também não deu para entender: é ruído
        segs[:] = [x for x in segs if x["text"]]

    def _build_speakers(self, d, segs, mid, audio, known=None):
        known = [(sp["name"], diarize.unit(sp["embedding"])) for sp in known or [] if sp.get("name") and sp.get("embedding")]
        fix = glossary.load(core.APP_DIR).fix
        falas = diarize.assign(segs, d["segs"], fix)
        used = {x["spk"] for x in falas}
        speakers = []
        for sp in d["speakers"]:
            if sp["id"] not in used:
                continue
            name, score = (self.voices.match(sp["embedding"], self.cfg["voice_threshold"])
                           if sp["embedding"] else (None, 0.0))
            log.info("Falante %d: %.0fs, voz mais próxima %.2f -> %s", sp["id"], sp["dur"], score, name)
            if known and sp["embedding"]:  # mesma gravação: a voz é quase idêntica à de antes
                near, who = max((float(v @ diarize.unit(sp["embedding"])), n) for n, v in known)
                if near >= 0.7:
                    name, score = who, near
            a, b = sp["clip"]
            diarize.write_wav(self._internal(mid, f"falante_{sp['id']}.wav"), audio[int(a * SR):int(b * SR)])
            speakers.append({"id": sp["id"], "name": name, "auto": bool(name), "score": round(score, 2),
                             "dur": sp["dur"], "embedding": sp["embedding"]})
        return {"speakers": speakers, "segs": falas}

    @staticmethod
    def _label(sp):
        return sp["name"] or f"Falante {sp['id']}"

    def _lines(self, data):
        names = {sp["id"]: self._label(sp) for sp in data["speakers"]}
        return [f"[{hms(x['start'])}] [{x['lang']}] " + (f"[{names[x['spk']]}] " if x["spk"] in names else "")
                + x["text"] for x in data["segs"]]

    def _public(self, data):
        return [{**{k: v for k, v in sp.items() if k != "embedding"}, "label": f"Falante {sp['id']}",
                 "can_remember": bool(sp["embedding"])} for sp in data["speakers"]]

    def _save_speakers(self, mid, data):
        self._write(self._internal(mid, "falantes.json"), json.dumps(data, ensure_ascii=False))
        self._write(self.path_for(mid, "transcricao.txt"), "".join(ln + "\n" for ln in self._lines(data)))

    def _load_speakers(self, mid):
        try:
            with open(self._internal(mid, "falantes.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def rename(self, mid, names, remember, lang=None):
        """names: {id: nome}. Atualiza transcrição e ata. Devolve True se a ata precisa ser regerada."""
        with self.names_lock:
            regen = self._rename(mid, names, remember)
            st = self.bus.state
            if lang and self.busy and st["id"] == mid and st["phase"] == "speakers":
                self.go[mid] = lang  # review_or_finish segue direto para a ata
                self.bus.publish({"type": "queued"})
            return regen

    def _rename(self, mid, names, remember):
        data = self._load_speakers(mid)
        if not data:
            raise HTTPException(404, "Esta reunião não tem falantes identificados.")
        jp, ata = self.path_for(mid, "ata.json"), None
        if os.path.exists(jp):
            with open(jp, encoding="utf-8") as f:
                ata = json.load(f)
        edited = bool(ata and ata["meta"].get("editada"))
        swap, regen = {}, False
        for sp in data["speakers"]:
            if str(sp["id"]) not in names:
                continue
            old = self._label(sp)
            new = re.sub(r"\s+", " ", NAME_BAD.sub(" ", str(names[str(sp["id"])] or ""))).strip()[:60]
            new = "" if LABEL_RE.match(new) else glossary.nice_name(new)
            if new and remember and sp["embedding"] and not (sp["auto"] and new == sp["name"]):
                if sp["name"]:
                    self.voices.forget(sp["name"], sp["embedding"])
                self.voices.add(new, sp["embedding"])
            if (new or None) == sp["name"]:
                continue
            sp["name"], sp["auto"] = new or None, False
            if LABEL_RE.match(old):
                swap[old] = new
            elif edited:  # refazer apagaria o que foi editado à mão: só troca o nome no texto
                swap[old] = self._label(sp)
            else:  # nome trocado por outro: o nome antigo pode ter sido citado na conversa
                regen = True
        self._save_speakers(mid, data)
        if ata:
            before = translate.digest(ata)
            ata = self._swap_names(ata, swap)
            self._participants(ata["meta"], data)
            self._save_ata(mid, ata)
            for v in self._versions(mid, ata).values():
                synced = v.get("base") == before
                memory = {self._swap_names(a, swap): self._swap_names(b, swap) for a, b in v.get("memoria", {}).items()}
                v = {**self._swap_names(v, swap), "base": translate.digest(ata) if synced else v.get("base"), "memoria": memory}
                self._participants(v["meta"], data)
                self._save_ata(mid, v, v["meta"]["idioma"])
        if self.bus.state["id"] == mid:
            self.bus.publish({"type": "lines", "lines": self._lines(data), "speakers": self._public(data)})
        return regen and os.path.exists(jp) and self.ata_mid != mid

    def move_line(self, mid, index, text, spk):
        """Passa uma fala para outra pessoa (spk = id, ou 0 para alguém que ainda não está na lista)."""
        with self.names_lock:
            data = self._load_speakers(mid)
            if not data or not 0 <= index < len(data["segs"]) or data["segs"][index]["text"] != text:
                raise HTTPException(409, "A transcrição mudou. Abra a reunião de novo.")
            ids = {sp["id"] for sp in data["speakers"]}
            if spk == 0:
                spk = max(ids) + 1
                x = data["segs"][index]
                data["speakers"].append({"id": spk, "name": None, "auto": False, "score": 0.0,
                                         "dur": x["end"] - x["start"], "embedding": None})
            elif spk not in ids:
                raise HTTPException(400, "Pessoa inválida.")
            data["segs"][index]["spk"] = spk
            dur = {}
            for x in data["segs"]:
                dur[x["spk"]] = dur.get(x["spk"], 0) + x["end"] - x["start"]
            data["speakers"] = [{**sp, "dur": round(dur[sp["id"]], 1)} for sp in data["speakers"] if sp["id"] in dur]
            data["rev"] = data.get("rev", 0) + 1
            self._save_speakers(mid, data)
            if self.bus.state["id"] == mid:
                self.bus.publish({"type": "lines", "lines": self._lines(data), "speakers": self._public(data)})

    def _not_running(self, mid):
        """Antes da ata, o processamento regrava a transcrição inteira: uma correção feita ali se perderia."""
        st = self.bus.state
        if self.busy and st["id"] == mid and st["phase"] not in ("ata", "loaded", "translate", "done"):
            raise HTTPException(409, "Espere terminar a transcrição para corrigir.")

    def edit_line(self, mid, index, text, new):
        """Corrige o texto de uma fala. Vazio apaga a fala."""
        new = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f]", " ", str(new or ""))).strip()[:4000]
        new = re.sub(r"^\[([^\]]*)\]", r"(\1)", new)  # "[...]" no começo seria lido como nome de quem fala
        with self.names_lock:
            self._not_running(mid)
            data = self._load_speakers(mid)
            if data:
                if not 0 <= index < len(data["segs"]) or data["segs"][index]["text"] != text:
                    raise HTTPException(409, "A transcrição mudou. Abra a reunião de novo.")
                if not new and len(data["segs"]) == 1:
                    raise HTTPException(400, "Esta é a única fala da reunião.")
                if new:
                    data["segs"][index]["text"] = new
                else:
                    del data["segs"][index]
                    left = {x["spk"] for x in data["segs"]}
                    data["speakers"] = [sp for sp in data["speakers"] if sp["id"] in left]
                data["rev"] = data.get("rev", 0) + 1  # se a ata estiver sendo gerada, recomeça com o texto certo
                self._save_speakers(mid, data)
                lines = self._lines(data)
            else:
                if self.ata_mid == mid:
                    raise HTTPException(409, "Espere a ata ficar pronta para corrigir.")
                tp = self.path_for(mid, "transcricao.txt")
                if not os.path.exists(tp):
                    raise HTTPException(404, "Reunião não encontrada.")
                with open(tp, encoding="utf-8") as f:
                    lines = [ln.rstrip("\n") for ln in f if ln.strip()]
                m = TEXT_RE.match(lines[index]) if 0 <= index < len(lines) else None
                if not m or m[2] != text:
                    raise HTTPException(409, "A transcrição mudou. Abra a reunião de novo.")
                if not new and len(lines) == 1:
                    raise HTTPException(400, "Esta é a única fala da reunião.")
                lines[index:index + 1] = [m[1] + new] if new else []
                self._write(tp, "".join(ln + "\n" for ln in lines))
            if self.bus.state["id"] == mid:
                self.bus.publish({"type": "lines", "lines": lines, "speakers": self._public(data) if data else []})

    def edit_ata(self, mid, new, when, version=None):
        """Grava a ata corrigida à mão (md, json e pdf). version: idioma da versão editada; None = a principal.
        Editar a principal deixa as traduções desatualizadas; editar uma tradução só muda ela."""
        with self.names_lock:
            if self.ata_mid == mid:
                raise HTTPException(409, "A ata está sendo gerada agora. Espere terminar.")
            main = old = self._main(mid)
            if not main:
                raise HTTPException(404, "Esta reunião ainda não tem ata.")
            if version in (None, main["meta"].get("idioma", "português")):
                version = None
            else:
                when, old = None, self._versions(mid, main).get(version)  # a data se muda na principal
                if not old:
                    raise HTTPException(404, "Esta reunião ainda não tem ata neste idioma.")
            ata, meta = core.normalize_ata(core.map_text(new, clean_text)), old["meta"]
            lang = meta.get("idioma", "português")
            L = LABELS.get(lang, LABELS["português"])
            ata["topicos"] = [{"titulo": t["titulo"].strip(), "resumo": t["resumo"].strip()} for t in ata["topicos"]
                              if t["titulo"].strip() or t["resumo"].strip()]
            ata["acoes"] = [{"responsavel": a["responsavel"] or L["nd"], "tarefa": a["tarefa"], "prazo": a["prazo"] or L["nd"]}
                            for a in ata["acoes"] if a["tarefa"]]
            if core.ata_vazia(ata):
                raise HTTPException(400, "A ata ficou vazia.")
            before, meta["data"] = meta.get("data"), when or meta.get("data")
            ata = core.date_ata(ata, meta["data"], lang, core.normalize_ata(old), before)
            same = ata == core.normalize_ata(old)
            meta["editada"] = meta.get("editada", False) or not same
            full = {"meta": meta, **ata}
            if version:
                self._save_ata(mid, {**full, "base": old.get("base"), "memoria": old.get("memoria", {})}, version)
                return
            md = self._save_ata(mid, full)
            for v in self._versions(mid, main).values():  # a data da reunião é uma só
                if v["meta"].get("data") != meta["data"]:
                    v["meta"]["data"] = meta["data"]
                    self._save_ata(mid, v, v["meta"]["idioma"])
            data = self._load_speakers(mid)
            if data and data.get("meta"):  # para regerar com a data certa
                data["meta"]["data"] = meta["data"]
                self._write(self._internal(mid, "falantes.json"), json.dumps(data, ensure_ascii=False))
            if self.bus.state["id"] == mid:
                self.bus.publish({"type": "ata", "ata": full, "md": md, "id": mid})

    @staticmethod
    def _swap_names(ata, swap):
        if not swap:
            return ata
        edge = "A-Za-zÀ-ÿ0-9"
        rx = re.compile("|".join(re.escape(k) + r"(?!\d)" if LABEL_RE.match(k) else rf"(?<![{edge}]){re.escape(k)}(?![{edge}])"
                                 for k in sorted(swap, key=len, reverse=True)))
        return core.map_text(ata, lambda t: rx.sub(lambda m: swap[m[0]], t))

    def _participants(self, meta, data):
        if data:
            meta["participantes"] = list(dict.fromkeys(self._label(sp) for sp in data["speakers"]))

    def _read_json(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _main(self, mid):
        return self._read_json(self.path_for(mid, "ata.json"))

    def _versions(self, mid, main):
        """{idioma: ata} das traduções guardadas (sem a principal)."""
        out = {}
        for lang, code in CODES.items():
            v = self._read_json(self.path_for(mid, f"ata.{code}.json")) if lang != main["meta"].get("idioma", "português") else None
            if v:
                out[lang] = v
        return out

    def _show(self, v, main=None):
        """Uma versão como a tela recebe. stale: a principal mudou depois desta tradução."""
        lang = v["meta"].get("idioma", "português")
        return {"ata": {k: x for k, x in v.items() if k not in ("base", "memoria")}, "md": core.render_md(v, lang, v["meta"]),
                "prefix": f"ata.{CODES[lang]}" if main else "ata", "stale": bool(main) and v.get("base") != translate.digest(main)}

    def _save_ata(self, mid, ata, version=None):
        """version: idioma, se for uma tradução."""
        meta, name = ata["meta"], f"ata.{CODES[version]}" if version else "ata"
        md = core.render_md(ata, meta.get("idioma", "português"), meta)
        self._write(self.path_for(mid, name + ".md"), md)
        self._write(self.path_for(mid, name + ".json"), json.dumps(ata, ensure_ascii=False, indent=2))
        try:
            self.make_pdf(mid, ata, name)
        except Exception:  # ex.: PDF aberto no leitor; é refeito no download
            log.error("PDF: %s", traceback.format_exc())
        return md

    def make_pdf(self, mid, ata, name="ata"):
        from ata_pdf import build_pdf

        build_pdf(ata, self.path_for(mid, name + ".pdf"))

    def _drop_atas(self, mid, main=False):
        """Apaga as traduções (e a principal, se main)."""
        for c in ([""] if main else []) + [".pt", ".en", ".zh"]:
            for x in ("json", "md", "pdf"):
                try:
                    os.remove(self.path_for(mid, f"ata{c}.{x}"))
                except FileNotFoundError:
                    pass
                except OSError as e:  # PDF aberto no leitor
                    log.warning("Ata antiga: %s", e)

    # ---- arquivo de áudio
    def job_file(self, path, display, lang, num=0, when=None):
        from faster_whisper import decode_audio

        mid = f"{safe_name(os.path.splitext(display)[0])}_{stamp()}"
        if when:
            self.when[mid] = when
        wav, diar = self.path_for(mid, "gravacao.wav"), None  # fica guardado: ouvir as falas e refazer a transcrição
        try:
            self.bus.phase("decoding", id=mid)
            self.bus.status("Decodificando áudio…")
            audio = decode_audio(path, sampling_rate=SR)
            dur = len(audio) / SR
            diarize.write_wav(wav, audio)
            diar = self._start_diar(wav, num)
            tr = core.Transcriber(self.cfg, self.bus.status)
            self.bus.phase("transcribing", device=tr.device)
            try:
                with open(self.path_for(mid, "transcricao.txt"), "w", encoding="utf-8") as f:
                    segs = self._transcribe_all(tr, audio, "Transcrevendo", lambda g: self._emit(g, f))
                lines = self._finish_diar(diar, segs, mid, audio, tr, display)
            finally:
                tr.close()
                del tr
                gc.collect()
        finally:
            if diar:
                diar.close()
            for p in (path, *([] if os.path.exists(self.path_for(mid, "transcricao.txt")) else [wav])):
                try:
                    os.remove(p)
                except OSError:
                    pass
        self.review_or_finish(mid, lines, lang, display, dur)

    # ---- de novo, a partir da gravação guardada
    def job_redo(self, mid, lang, num=0):
        """Refaz a transcrição com o glossário e o programa de agora. Até ela ficar pronta, nada do que existe é mexido."""
        wav, duo = self.path_for(mid, "gravacao.wav"), self._internal(mid, "faixas.wav")
        old = self._load_speakers(mid)
        meta = {**((old or {}).get("meta") or {}), **((self._main(mid) or {}).get("meta") or {})}
        fonte = meta.get("fonte") or ("reunião online" if os.path.exists(duo) else "microfone")
        try:
            self.when[mid] = datetime.datetime.strptime(meta.get("data", ""), "%d/%m/%Y %H:%M")
        except ValueError:
            pass
        self.bus.phase("loading", id=mid)
        diar, tr = None, core.Transcriber(self.cfg, self.bus.status)
        try:
            self.bus.phase("refining")
            full, who, alt = (self._merge_tracks(mid, wav) if os.path.exists(duo) else None) or (diarize.read_wav(wav), None, None)
            diar = self._start_diar(wav, num, who)
            segs = self._transcribe_all(tr, full, "Refazendo a transcrição",
                                        lambda g: self.bus.publish({"type": "line", "line": g.line()}), alt)
            if not segs:
                raise RuntimeError("nenhuma fala reconhecida na gravação. A transcrição anterior foi mantida.")
            lines = self._finish_diar(diar, segs, mid, full, tr, fonte, (old or {}).get("speakers"))
            if not self._same_run(mid, lines):  # a identificação de quem fala foi pulada ou falhou: os nomes antigos não valem mais
                self._remove(self._internal(mid, "falantes.json"))
            with self.names_lock:
                self._drop_atas(mid, main=True)
        finally:
            if diar:
                diar.close()
            tr.close()
            del tr
            gc.collect()
        self.review_or_finish(mid, lines, lang, fonte, len(full) / SR)

    def _same_run(self, mid, lines):
        data = self._load_speakers(mid)
        return not data or self._lines(data) == lines

    @staticmethod
    def _remove(path):
        try:
            os.remove(path)
        except OSError:
            pass

    # ---- microfone
    def _levels(self, online):
        """Volume ao vivo na tela; avisa se a reunião online estiver muda."""
        t0, heard = datetime.datetime.now(), [0.0, False]

        def fn(mic, pc):
            self.bus.publish({"type": "level", "mic": round(mic, 4), "pc": round(pc, 4) if online else None})
            heard[0] = max(heard[0], pc)
            if online and not heard[1] and (datetime.datetime.now() - t0).total_seconds() > 45:
                heard[1] = True
                if heard[0] < 0.001:
                    self.warn("Nenhum som do PC em 45 s. Se alguém já falou na reunião, confira se o som sai neste "
                              "computador e se o dispositivo escolhido é o mesmo da chamada.")
        return fn

    def warn(self, msg):
        self.bus.publish({"type": "warn", "msg": msg})

    def alert(self, msg):
        """Aviso que fica na tela até o problema passar ("" = passou)."""
        if msg:
            log.warning(msg)
        self.bus.publish({"type": "alert", "msg": msg})

    def _merge_tracks(self, mid, wav):
        """Reunião online: refaz a gravação a partir das duas faixas, sem voz repetida. (áudio, faixa por quadro, outra faixa) ou None."""
        self.bus.status("Juntando microfone e som do PC…")
        try:
            with wave.open(self._internal(mid, "faixas.wav"), "rb") as w:
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2)
            if len(x) < SR:
                return None
            out, who, alt = tracks.clean(*(x[:, i].astype(np.float32) / 32768 for i in (0, 1)))
            diarize.write_wav(wav + ".tmp", out)
            for k in range(20):
                try:
                    os.replace(wav + ".tmp", wav)
                    break
                except PermissionError:  # Windows: o navegador ainda está tocando o arquivo antigo
                    if k == 19:
                        raise
                    time.sleep(0.25)
            return out, who, alt
        except Exception:  # fica a mistura feita ao vivo
            log.error("Faixas: %s", traceback.format_exc())
            return None

    def job_mic(self, device, lang, num=0, system=None):
        """system: alto-falante a gravar junto (reunião online), "auto" para todos, None para só o microfone."""
        mid = f"reuniao_{stamp()}"
        fonte = "reunião online" if system else "microfone"
        self.bus.phase("loading", id=mid)
        tr = core.Transcriber(self.cfg, self.bus.status)
        chunk_q = queue.Queue()
        segs, pending, dur, diar = [], [], 0.0, None
        wav = self.path_for(mid, "gravacao.wav")
        try:
            loop = sysaudio.Loopback(system, self.warn) if system else None
            duo = self._internal(mid, "faixas.wav") if loop and device is not None else None
            self.rec = core.MicRecorder(device, chunk_q.put, self.cfg, wav, loop, self._levels(bool(system)), duo, self.alert)
            self.rec.start()
            self.when[mid] = datetime.datetime.now()
            self.bus.phase("recording", device=tr.device, online=bool(system),
                           rec_started=datetime.datetime.now().isoformat(timespec="seconds"))
            self.bus.status(f"Whisper em {tr.device} · prévia ao vivo, o texto é revisado quando você parar")
            final = self.cfg.get("final_pass", True)
            with open(self.path_for(mid, "transcricao.txt"), "w", encoding="utf-8") as f:
                while True:
                    item = chunk_q.get()
                    if item is None:
                        break
                    audio, off = item
                    backlog = chunk_q.qsize()
                    stopped = self.rec and self.rec.stop_ev.is_set()
                    if stopped and final and not self.cancel.is_set():
                        pending.append(item)  # a revisão final cobre o que ficou na fila
                        continue
                    if stopped:
                        self.bus.status(f"Finalizando transcrição… ({backlog} trechos na fila)")
                    elif backlog > 2:
                        self.bus.status(f"Fila de transcrição: {backlog} trechos")
                    for seg in tr.transcribe_chunk(audio, off):
                        segs.append(seg)
                        self._emit(seg, f)
            dur = self.rec.emitted / SR
            if final:
                self.bus.phase("refining")
            full, who, alt = (self._merge_tracks(mid, wav) if duo else None) or (diarize.read_wav(wav), None, None)
            diar = self._start_diar(wav, num, who)
            if final:
                try:
                    segs, pending = self._transcribe_all(tr, full, "Revisando a transcrição", alt=alt) or segs, []
                except Cancelled:
                    self.cancel.clear()  # "Pular": fica com a transcrição ao vivo
                except Exception as e:
                    log.error("Revisão final: %s", traceback.format_exc())
                    self.bus.publish({"type": "warn", "msg": f"Revisão falhou, mantida a transcrição ao vivo: {e}"})
                for n, (audio, off) in enumerate(pending, 1):
                    self.bus.status(f"Completando a transcrição ao vivo {n}/{len(pending)}…")
                    segs += tr.transcribe_chunk(audio, off)
            lines = self._finish_diar(diar, segs, mid, full, tr, fonte)
        finally:
            if self.rec:
                self.rec.stop()
            self.alert("")
            if diar:
                diar.close()
            tr.close()
            del tr
            gc.collect()
        self.review_or_finish(mid, lines, lang, fonte, dur)

    def stop_mic(self):
        if not self.rec:
            raise HTTPException(409, "Nenhuma gravação em andamento.")
        self.rec.stop()
        self.bus.phase("stopping")
        self.bus.status("Parando… transcrevendo o restante do áudio.")

    # ---- transcrição existente (.txt enviado ou do histórico)
    def job_txt(self, mid, lang, fonte):
        path = self.path_for(mid, "transcricao.txt")
        text = transcripts.read_text(path)
        lines = transcripts.convert(text)  # veio do Teams, Zoom, tl;dv…: passa para o formato do app
        if lines:
            log.info("Transcrição de outro programa: %d falas, %d pessoas", len(lines), len({ln.split("] [", 2)[2].split("]")[0] for ln in lines}))
            self._write(path, "".join(ln + "\n" for ln in lines))
        lines = lines or [ln.strip() for ln in text.splitlines() if ln.strip()]
        self.bus.phase("loaded", id=mid)
        data = self._load_speakers(mid)
        self.bus.publish({"type": "lines", "lines": lines, "speakers": self._public(data) if data else []})
        m = LINE_RE.match(lines[-1]) if lines else None
        dur = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]) if m else 0
        self.finish(mid, lines, lang, fonte, dur)

    # ---- ata
    def review_or_finish(self, mid, lines, lang, fonte, dur):
        """Com gente sem nome, para aqui: a ata sai melhor com os nomes certos. "Gerar ata" continua."""
        lines = self._polish_zh(mid, lines)

        def ask():
            data = self._load_speakers(mid) or {"speakers": []}
            return bool(lines) and mid not in self.go and any(not sp["name"] for sp in data["speakers"])
        if self.cfg.get("review_speakers", True) and ask():
            core.unload_llm(self.cfg)  # pode demorar até gerar a ata; devolve a VRAM
            with self.names_lock:  # os nomes podem ter sido salvos enquanto isso
                if ask():
                    self.bus.status("Confira quem falou e gere a ata. A transcrição já está salva.")
                    self.bus.phase("review")
                    return
        with self.names_lock:
            data = self._load_speakers(mid)
            if lines and data:
                lines = self._lines(data)  # com os nomes salvos durante a revisão
        self.finish(mid, lines, self.go.get(mid, lang), fonte, dur)

    def _polish_zh(self, mid, lines):
        """Corrige homófonos nas falas em chinês (超市 -> 超时). Opcional: qualquer falha mantém o original."""
        rx = re.compile(r"^(\[[\d:]+\] \[zh\] (?:\[[^\]]+\] )?)(.+)$")
        hits = [(i, m) for i, m in enumerate(map(rx.match, lines)) if m]
        if not hits or not self.cfg.get("fix_zh", True) or self.cancel.is_set() or not core.ollama_check(self.cfg)[0]:
            return lines
        self.bus.status("Revisando as falas em chinês…")
        try:
            fixed = core.fix_zh(self.cfg, [m[2] for _, m in hits])
        except Exception as e:
            log.warning("Revisão do chinês falhou: %s", e)
            return lines
        if not fixed:
            return lines
        lines = list(lines)
        with self.names_lock:
            data = self._load_speakers(mid)
            for k, text in fixed.items():
                i, m = hits[k]
                lines[i] = m[1] + text
                if data:
                    data["segs"][i].update(text=text, asr=m[2])  # asr = como o Whisper ouviu
            if data:
                self._save_speakers(mid, data)
                lines = self._lines(data)
            else:
                self._write(self.path_for(mid, "transcricao.txt"), "".join(ln + "\n" for ln in lines))
        self.bus.publish({"type": "lines", "lines": lines, "speakers": self._public(data) if data else []})
        return lines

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
        self.ata_mid = mid
        try:
            self._generate(mid, lines, lang, fonte, dur)
        finally:
            self.ata_mid = None
        self._translate(mid)
        self.bus.status("Arquivos salvos na pasta das atas.", progress=1.0)
        self.bus.phase("done")

    # ---- a mesma ata nos outros idiomas
    def _translate(self, mid, langs=None, force=False):
        """Traduz a ata principal. Uma falha aqui não estraga nada: a principal já está salva.
        force: refaz também a tradução que foi editada à mão."""
        main = self._main(mid)
        langs = [l for l in langs or self.cfg.get("ata_versions") or [] if l in CODES and main and l != main["meta"].get("idioma", "português")]
        if not langs:
            return
        self.bus.phase("translate")
        failed = []
        try:
            for k, lang in enumerate(langs):
                self._translate_one(mid, lang, force, f"{k + 1}/{len(langs)} · " if len(langs) > 1 else "", failed)
        except InterruptedError:
            self.cancel.clear()
            self.bus.publish({"type": "note", "msg": "Tradução parada. Para fazer depois, abra a ata e escolha o idioma."})
        except Exception as e:
            log.error("Tradução: %s", traceback.format_exc())
            self.warn(f"A ata está salva, mas a tradução falhou: {e}")
        if failed:
            self.warn(f"{len(failed)} {'frase ficou' if len(failed) == 1 else 'frases ficaram'} sem tradução, porque o modelo trocava número, dia ou nome. Confira.")

    def _translate_one(self, mid, lang, force, tag, failed):
        name = {"português": "português", "English": "inglês", "中文": "chinês"}[lang]
        for _ in range(3):  # a principal pode ser editada enquanto a LLM trabalha
            with self.names_lock:
                main = self._main(mid)
                old = self._versions(mid, main).get(lang) if main else None
            if not main or (old and not force and (old.get("base") == translate.digest(main) or old["meta"].get("editada"))):
                return
            src = main["meta"].get("idioma", "português")
            people = [*main["meta"].get("participantes", []), *(a["responsavel"] for a in main["acoes"])]
            undef = {v for l in LABELS.values() for v in (l["nd"], l["ni"])}
            tr = translate.Translator(self.cfg, src, lang, list(dict.fromkeys(p for p in people if p not in undef)), (old or {}).get("memoria"),
                                      lambda done, tot: self.bus.status(f"Traduzindo a ata para {name}…", (done / tot) if tot else None), self.cancel.is_set)
            new = tr.ata(core.normalize_ata(main))
            with self.names_lock:
                if translate.digest(self._main(mid) or {**main, "titulo": None}) != translate.digest(main):
                    continue
                meta = {**main["meta"], "idioma": lang, "traduzida_de": src, "editada": False}
                full = {"meta": meta, **new, "base": translate.digest(main), "memoria": tr.memory}
                self._save_ata(mid, full, lang)
                failed += tr.failed
                self.bus.publish({"type": "version", "id": mid, "lang": lang, "version": self._show(full, main)})
            return

    def job_translate(self, mid, langs=None, force=False):
        """Faz ou atualiza as traduções de uma reunião do histórico."""
        main = self._main(mid)
        if not main:
            raise RuntimeError("esta reunião ainda não tem ata")
        ok, msg = core.ollama_check(self.cfg)
        if not ok:
            raise core.LLMError(msg)
        m = self.meeting(mid)
        self.bus.phase("translate", id=mid)
        self.bus.publish({"type": "lines", "lines": m["lines"], "speakers": m["speakers"]})
        self.bus.publish({"type": "ata", "ata": m["ata"], "md": m["md"], "id": mid})
        for lang, v in m["versions"].items():
            if v["prefix"] != "ata":
                self.bus.publish({"type": "version", "id": mid, "lang": lang, "version": v})
        self._translate(mid, langs, force)
        self.bus.status("Arquivos salvos na pasta das atas.", progress=1.0)
        self.bus.phase("done")

    def _labels(self, data):
        return {sp["id"]: self._label(sp) for sp in data["speakers"]} if data else {}

    def _generate(self, mid, lines, lang, fonte, dur):
        """Os nomes podem ser salvos enquanto a LLM trabalha: o que mudou é aplicado antes de gravar."""
        data = self._load_speakers(mid)
        used, rev = self._labels(data), (data or {}).get("rev", 0)
        while True:
            ata = core.generate_ata(lines, self.cfg, lang, self.bus.status)
            with self.names_lock:
                data = self._load_speakers(mid)
                now = self._labels(data)
                changed = {used[k]: now[k] for k in used if now.get(k, used[k]) != used[k]}
                new_rev = (data or {}).get("rev", 0)
                if new_rev == rev and all(LABEL_RE.match(k) for k in changed):
                    for x in ata["acoes"]:  # "Ana (qualidade)" -> "Ana"
                        m = re.match(r"^(.+?)\s*[(（].*[)）]$", x["responsavel"])
                        if m and m[1] in used.values():
                            x["responsavel"] = m[1]
                    return self._store_ata(mid, self._swap_names(ata, changed), data, lang, fonte, dur)
                lines, used, rev = self._lines(data), now, new_rev
            self.bus.status("Os falantes foram corrigidos. Refazendo a ata…")

    def _store_ata(self, mid, ata, data, lang, fonte, dur):
        self.ata_mid = None  # dentro do names_lock: daqui em diante, renomear altera o arquivo
        meta = {"data": self._when(mid), "fonte": fonte, "duracao": hms(dur), "idioma": lang, **((data or {}).get("meta") or {})}
        try:  # regerar a ata não muda a data nem a duração da reunião
            with open(self.path_for(mid, "ata.json"), encoding="utf-8") as f:
                old = json.load(f).get("meta", {})
            meta.update({k: old[k] for k in ("data", "duracao") if old.get(k)})
        except (OSError, ValueError):
            pass
        self._participants(meta, data)
        ata = core.date_ata(ata, meta["data"], lang)  # "até sexta" -> "até sexta (18/12/2026)"
        self._drop_atas(mid)  # as traduções eram da ata anterior
        md = self._save_ata(mid, {"meta": meta, **ata})
        self.bus.publish({"type": "ata", "ata": {"meta": meta, **ata}, "md": md, "id": mid})
        got = core.text_lang(core.ata_text(ata))
        if got not in (None, lang):
            self.bus.publish({"type": "warn", "msg": f"A ata saiu em {got}, não em {lang}. Tente Regerar."})

    # ---- histórico
    def history(self):
        os.makedirs(self.out_dir, exist_ok=True)  # alguém pode ter apagado a pasta com o app aberto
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

    def delete(self, mid):
        """Apaga os arquivos da reunião (transcrição, ata, gravação, trechos de voz). Não mexe em vozes.json."""
        tp = self.path_for(mid, "transcricao.txt")
        if self.busy and self.bus.state["id"] == mid:
            raise HTTPException(409, "Esta reunião ainda está sendo processada.")
        if not os.path.exists(tp):
            raise HTTPException(404, "Reunião não encontrada.")
        # nomes exatos: outra reunião pode ter um id que começa igual
        rx = re.compile(re.escape(mid) + r"_(ata(\.(pt|en|zh))?\.(pdf|md|json)|(gravacao|faixas)\.wav|falantes\.json|falante_\d+\.wav)(\.tmp)?")
        with self.names_lock:
            names = sorted((n for n in os.listdir(self.out_dir) if rx.fullmatch(n)),
                           key=lambda n: not n.endswith(".pdf"))  # o PDF é o que costuma estar aberto
            try:
                for n in names:
                    os.remove(os.path.join(self.out_dir, n))
                os.remove(tp)  # por último: enquanto existir, a reunião continua no histórico
            except PermissionError as e:
                raise HTTPException(409, f"Feche o arquivo {os.path.basename(e.filename or '')} e tente de novo.")
        if self.bus.state["id"] == mid and not self.busy:
            self.bus.publish({"type": "reset", "job": {}})

    def meeting(self, mid):
        tp = self.path_for(mid, "transcricao.txt")
        if not os.path.exists(tp):
            raise HTTPException(404, "Reunião não encontrada.")
        with open(tp, encoding="utf-8") as f:
            lines = [ln.rstrip("\n") for ln in f if ln.strip()]
        ata = self._main(mid)
        shown = {}
        if ata:
            shown = {ata["meta"].get("idioma", "português"): self._show(ata), **{l: self._show(v, ata) for l, v in self._versions(mid, ata).items()}}
        files = [k for k in sorted(FILE_KINDS) if os.path.exists(self.path_for(mid, k))]
        files += [f"{v['prefix']}.pdf" for v in shown.values() if f"{v['prefix']}.pdf" not in files]  # gerado na hora do download
        data = self._load_speakers(mid)
        return {"id": mid, "lines": lines, "ata": ata, "md": next(iter(shown.values()))["md"] if ata else None, "versions": shown,
                "files": files, "speakers": self._public(data) if data else []}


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


def file_date(ms):
    try:
        d = datetime.datetime.fromtimestamp(ms / 1000)
    except (ValueError, OSError, OverflowError):
        return None
    return d if datetime.datetime(2010, 1, 1) < d <= datetime.datetime.now() else None


def speakers_ok(n):
    if not isinstance(n, int) or not 0 <= n <= 20:
        raise HTTPException(400, "Número de participantes inválido.")
    return n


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
    return {"ollama": {"ok": ok, "msg": msg}, "mics": mics, "default_mic": default, "system": sysaudio.status(),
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
async def job_audio(request: Request, name: str, lang: str, speakers: int = 0, modified: float = 0):
    """modified: data do arquivo (ms), que costuma ser a hora em que a gravação terminou."""
    lang_ok(lang)
    speakers_ok(speakers)
    if runner.blocked():
        raise HTTPException(409, "Já existe um processamento em andamento.")
    up_dir = os.path.join(runner.out_dir, "_uploads")
    os.makedirs(up_dir, exist_ok=True)
    display = os.path.basename(name) or "audio"
    dest = os.path.join(up_dir, f"{stamp()}_{safe_name(display)}")
    await save_body(request, dest, 4 * 1024 ** 3)
    await asyncio.to_thread(runner.start, "file", display, runner.job_file, dest, display, lang, speakers, file_date(modified))
    return {"ok": True}


@api.post("/api/jobs/txt")
async def job_txt(request: Request, name: str, lang: str):
    lang_ok(lang)
    if runner.blocked():
        raise HTTPException(409, "Já existe um processamento em andamento.")
    display = os.path.basename(name) or "transcricao.txt"
    stem = re.sub(r"_transcricao$", "", os.path.splitext(display)[0])
    mid = f"{safe_name(stem)}_{stamp()}"
    await save_body(request, runner.path_for(mid, "transcricao.txt"), 50 * 1024 ** 2)
    await asyncio.to_thread(runner.start, "txt", display, runner.job_txt, mid, lang, display)
    return {"ok": True}


@api.post("/api/jobs/mic")
async def job_mic(request: Request):
    body = await request.json()
    lang = lang_ok(body.get("lang", cfg["ata_language"]))
    device, system = body.get("device"), body.get("system")
    if system is not None:
        st = await asyncio.to_thread(sysaudio.status)
        if not st["ok"]:
            raise HTTPException(400, st["msg"])
        if system != sysaudio.AUTO and system not in (s["id"] for s in st["speakers"]):
            raise HTTPException(400, "O alto-falante escolhido não está mais ativo. Recarregue a página.")
    if not isinstance(device, int) and not (system and device is None):
        raise HTTPException(400, "Selecione um microfone.")
    num = speakers_ok(body.get("speakers", 0))
    if recording.locked():
        raise HTTPException(409, "Espere terminar o cadastro de voz.")
    await asyncio.to_thread(runner.start, "mic", "reunião online" if system else "microfone", runner.job_mic, device, lang, num, system)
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
    bus.status("Aguarde, terminando o trecho atual…")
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
    await asyncio.to_thread(runner.start, "regen", fonte, runner.job_txt, mid, lang, fonte)
    return {"ok": True}


@api.post("/api/jobs/redo")
async def job_redo(request: Request):
    body = await request.json()
    mid, lang = body.get("id", ""), lang_ok(body.get("lang", cfg["ata_language"]))
    if not os.path.exists(runner.path_for(mid, "gravacao.wav")):
        raise HTTPException(404, "Esta reunião não tem gravação guardada.")
    if recording.locked():
        raise HTTPException(409, "Espere terminar o cadastro de voz.")
    await asyncio.to_thread(runner.start, "redo", mid, runner.job_redo, mid, lang, speakers_ok(body.get("speakers", 0)))
    return {"ok": True}


@api.post("/api/jobs/translate")
async def job_translate(request: Request):
    body = await request.json()
    mid, lang = body.get("id", ""), body.get("lang")
    main = runner._main(mid)
    if not main:
        raise HTTPException(404, "Esta reunião ainda não tem ata.")
    await asyncio.to_thread(runner.start, "translate", main["meta"].get("fonte") or mid, runner.job_translate, mid, [lang_ok(lang)] if lang else None, bool(body.get("force")))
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
    if kind.endswith(".pdf"):  # sempre a partir da ata atual
        ata = runner._read_json(runner.path_for(mid, kind[:-3] + "json"))
        if not ata:
            raise HTTPException(404, "Esta reunião ainda não tem ata.")
        try:
            runner.make_pdf(mid, ata, kind[:-4])
        except PermissionError:
            raise HTTPException(409, "O PDF está aberto em outro programa. Feche e tente de novo.")
    if not os.path.exists(p):
        raise HTTPException(404, "Arquivo não encontrado.")
    return FileResponse(p, filename=os.path.basename(p))


@api.post("/api/meetings/{mid}/delete")
def meeting_delete(mid: str):
    runner.delete(mid)
    return {"ok": True}


# ---- falantes e vozes
recording = threading.Lock()


@api.post("/api/meetings/{mid}/speakers")
async def name_speakers(mid: str, request: Request):
    body = await request.json()
    names = body.get("names")
    if not isinstance(names, dict):
        raise HTTPException(400, "Nomes inválidos.")
    lang = lang_ok(body["lang"]) if body.get("lang") else None
    regen = await asyncio.to_thread(runner.rename, mid, names, bool(body.get("remember")), lang)
    m = runner.meeting(mid)
    return {**m, "edited": bool(m["ata"] and m["ata"]["meta"].get("editada")), "regen": regen,
            "generating": runner.ata_mid == mid, "queued": runner.busy and mid in runner.go, "busy": runner.busy}


@api.post("/api/meetings/{mid}/line")
async def move_line(mid: str, request: Request):
    body = await request.json()
    i, spk = body.get("index"), body.get("speaker")
    if not isinstance(i, int) or not isinstance(spk, int):
        raise HTTPException(400, "Fala inválida.")
    await asyncio.to_thread(runner.move_line, mid, i, body.get("text"), spk)
    return {**runner.meeting(mid), "generating": runner.ata_mid == mid}


@api.post("/api/meetings/{mid}/text")
async def edit_line(mid: str, request: Request):
    body = await request.json()
    if not isinstance(body.get("index"), int) or not isinstance(body.get("new"), str):
        raise HTTPException(400, "Fala inválida.")
    await asyncio.to_thread(runner.edit_line, mid, body["index"], body.get("text"), body["new"])
    return {**runner.meeting(mid), "generating": runner.ata_mid == mid}


@api.post("/api/meetings/{mid}/ata")
async def edit_ata(mid: str, request: Request):
    body = await request.json()
    ata, when = body.get("ata"), body.get("data")
    if not isinstance(ata, dict):
        raise HTTPException(400, "Ata inválida.")
    if when:
        try:
            when = datetime.datetime.strptime(when, "%Y-%m-%dT%H:%M").strftime("%d/%m/%Y %H:%M")
        except (TypeError, ValueError):
            raise HTTPException(400, "Data inválida.")
    version = lang_ok(body["version"]) if body.get("version") else None
    await asyncio.to_thread(runner.edit_ata, mid, ata, when, version)
    m = runner.meeting(mid)
    # corrigiu a principal: as traduções que ninguém editou acompanham, só nas frases que mudaram
    late = [l for l, v in m["versions"].items() if v["stale"] and not v["ata"]["meta"].get("editada")]
    started = False
    if late and not runner.busy and core.ollama_check(cfg)[0]:
        try:
            runner.start("translate", m["ata"]["meta"].get("fonte") or mid, runner.job_translate, mid, late)
            started = True
        except HTTPException:
            pass
    return {**m, "translating": started}


@api.get("/api/meetings/{mid}/clip/{n}")
def clip(mid: str, n: int):
    p = runner._internal(mid, f"falante_{n}.wav")
    if not os.path.exists(p):
        raise HTTPException(404, "Trecho não encontrado.")
    return FileResponse(p, media_type="audio/wav")


@api.get("/api/voices")
def voices():
    return [{"name": n, "samples": len(v)} for n, v in sorted(runner.voices.load().items())]


@api.post("/api/voices/delete")
async def voice_delete(request: Request):
    if not runner.voices.remove(str((await request.json()).get("name", ""))):
        raise HTTPException(404, "Voz não encontrada.")
    return voices()


@api.post("/api/voices/record")
def voice_record(body: dict):
    """Grava 15 s do microfone e guarda só a assinatura da voz."""
    import sounddevice as sd

    name = re.sub(r"\s+", " ", NAME_BAD.sub(" ", str(body.get("name") or ""))).strip()[:60]
    device = body.get("device")
    if not name or LABEL_RE.match(name):
        raise HTTPException(400, "Informe o nome da pessoa.")
    if not isinstance(device, int):
        raise HTTPException(400, "Selecione um microfone.")
    if runner.busy:
        raise HTTPException(409, "Espere o processamento atual terminar.")
    if not recording.acquire(blocking=False):
        raise HTTPException(409, "Já existe um cadastro de voz em andamento.")
    wav = os.path.join(runner.out_dir, f"_voz_{stamp()}.wav")
    try:
        sr = SR
        try:
            sd.check_input_settings(device=device, channels=1, samplerate=SR)
        except Exception:
            sr = int(sd.query_devices(device, "input")["default_samplerate"])
        audio = sd.rec(int(15 * sr), samplerate=sr, channels=1, dtype="float32", device=device)
        sd.wait()
        return enroll(name, core.to_16k(audio[:, 0], sr), wav)
    except HTTPException:
        raise
    except Exception as e:
        log.error(traceback.format_exc())
        raise HTTPException(500, f"Não deu para cadastrar a voz: {e}")
    finally:
        recording.release()
        if os.path.exists(wav):
            os.remove(wav)


def enroll(name, audio, wav):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=300, speech_pad_ms=100))
    speech = sum(t["end"] - t["start"] for t in ts) / SR
    if speech < 6:
        raise HTTPException(422, f"Só {speech:.0f} s de fala captados. Fale sem parar durante os 15 s, perto do microfone.")
    import numpy as np

    diarize.ensure_models(runner.model_dir)
    diarize.write_wav(wav, np.concatenate([audio[t["start"]:t["end"]] for t in ts]))
    runner.voices.add(name, diarize.Job(wav, runner.model_dir, embed=True).wait()["embedding"])
    return voices()


# ---- glossário
@api.get("/api/glossary")
def glossary_get():
    text = glossary.read_text(core.APP_DIR)
    g = glossary.Glossary(text)
    return {"text": text, "terms": len(g.terms), "used": g.used()}


@api.post("/api/glossary")
async def glossary_set(request: Request):
    text = (await request.json()).get("text")
    if not isinstance(text, str) or len(text) > 20000:
        raise HTTPException(400, "Glossário inválido.")
    glossary.write_text(core.APP_DIR, text)
    return glossary_get()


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
