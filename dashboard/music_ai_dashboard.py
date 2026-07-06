#!/usr/bin/env python3
import html
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

warnings.filterwarnings("ignore", category=DeprecationWarning)
import cgi

def env_int(name: str, default: int, minimum: int = 1, maximum: int | None = None) -> int:
    try:
        value = int(str(os.environ.get(name, default)).strip())
    except Exception:
        return default
    if value < minimum:
        return default
    if maximum is not None and value > maximum:
        return default
    return value


DEFAULT_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("MUSIC_AI_ROOT", DEFAULT_ROOT)).expanduser().resolve()
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
LOG_DIR = ROOT / "logs"
TMP_DIR = ROOT / "tmp"
MODEL_DIR = ROOT / "models" / "audio-separator"
TRASH_DIR = ROOT / "trash"

for p in [INPUT_DIR, OUTPUT_DIR, LOG_DIR, TMP_DIR, MODEL_DIR, TRASH_DIR]:
    p.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_MB = env_int("MUSIC_AI_MAX_UPLOAD_MB", 2048, 1, 10240)
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
ALLOWED_AUDIO_SUFFIXES = {
    ".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus",
    ".aiff", ".aif", ".mp4", ".webm",
}

AUDIO_SEPARATOR = Path(sys.executable).parent / "audio-separator"
if not AUDIO_SEPARATOR.exists():
    AUDIO_SEPARATOR = Path(shutil.which("audio-separator") or "audio-separator")

JOBS = {}
JOBS_LOCK = threading.Lock()

PRESETS = {
    "balanced": {
        "label": "Équilibré — vocals + instrumental",
        "folder": "01_balanced_vocals_instrumental",
        "model": "UVR-MDX-NET-Inst_HQ_3.onnx",
        "args": ["--mdx_batch_size", "1", "--mdx_segment_size", "256"],
    },
    "instrumental_hq": {
        "label": "Instrumental propre — UVR MDX HQ 4",
        "folder": "02_instrumental_hq",
        "model": "UVR-MDX-NET-Inst_HQ_4.onnx",
        "args": ["--mdx_batch_size", "1", "--mdx_segment_size", "256"],
    },
    "roformer_vocals": {
        "label": "Voix ultra propre — MelBand RoFormer",
        "folder": "03_roformer_vocals",
        "model": "vocals_mel_band_roformer.ckpt",
        "args": [],
    },
    "four_stems": {
        "label": "4 stems — vocals / drums / bass / other",
        "folder": "04_four_stems_demucs",
        "model": "htdemucs_ft.yaml",
        "args": [],
    },
}

def safe_name(name: str) -> str:
    raw = Path(str(name or "audio.wav").replace("\x00", "")).name
    raw = raw.replace("\r", "_").replace("\n", "_").replace("\t", "_")
    raw = re.sub(r"[^A-Za-z0-9._ -]+", "_", raw)
    raw = re.sub(r"\s+", " ", raw).strip(" .")
    return raw[:180] or "audio.wav"


def is_allowed_audio_name(name: str) -> bool:
    return Path(str(name or "")).suffix.lower() in ALLOWED_AUDIO_SUFFIXES


def request_content_length(handler) -> int:
    try:
        return int(handler.headers.get("Content-Length", "0") or "0")
    except Exception:
        return 0


def allowed_upload_mime(mime: str, suffix: str) -> bool:
    mime = str(mime or "").split(";", 1)[0].strip().lower()
    suffix = str(suffix or "").lower()
    if not mime:
        return True
    if mime in {"application/octet-stream", "binary/octet-stream"}:
        return True
    if mime.startswith("audio/"):
        return True
    if suffix in {".mp4", ".webm"} and mime.startswith("video/"):
        return True
    return False


def header_filename(name: str) -> str:
    value = safe_name(name)
    return value.replace("\\", "_").replace('"', "_") or "download"

def format_size(n: int) -> str:
    size = float(n)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"

def shell(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True, timeout=8)
    except Exception as e:
        return f"Non disponible: {e}"


# === MUSIC_AI_GPU_PORTABLE_V1_BEGIN ===
def _gpu_run(cmd, timeout=5):
    import subprocess as _subprocess

    try:
        return _subprocess.check_output(
            cmd,
            stderr=_subprocess.STDOUT,
            text=True,
            timeout=timeout,
        ).strip()
    except FileNotFoundError:
        return ""
    except Exception as e:
        return f"Non disponible: {e}"


def gpu_status():
    import shutil as _shutil
    import re as _re

    # 1) NVIDIA / CUDA
    nvidia_smi = _shutil.which("nvidia-smi")
    if nvidia_smi:
        out = _gpu_run([
            nvidia_smi,
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ])

        if out and not out.startswith("Non disponible"):
            entries = []

            for idx, line in enumerate(out.splitlines(), start=1):
                parts = [p.strip() for p in line.split(",")]

                if len(parts) >= 5:
                    name = parts[0]
                    used = parts[1]
                    total = parts[2]
                    util = parts[3]
                    temp = parts[4]
                    driver = parts[5] if len(parts) >= 6 else "inconnu"

                    entries.append(
                        f"NVIDIA GPU {idx}: {name} | VRAM {used}/{total} MiB | "
                        f"Util {util}% | Temp {temp}°C | Driver {driver}"
                    )
                else:
                    entries.append(f"NVIDIA GPU {idx}: {line}")

            return "\n".join(entries)

        return f"NVIDIA détecté, mais nvidia-smi est incomplet: {out or 'aucune sortie'}"

    # 2) AMD / ROCm
    rocm_smi = _shutil.which("rocm-smi")
    if rocm_smi:
        out = _gpu_run([
            rocm_smi,
            "--showproductname",
            "--showmeminfo",
            "vram",
            "--showuse",
            "--showtemp",
        ])

        if out:
            lines = [x for x in out.splitlines() if x.strip()]
            return "AMD/ROCm détecté\n" + "\n".join(lines[:24])

        return "AMD/ROCm détecté, mais rocm-smi ne retourne aucune information exploitable."

    # 3) Fallback Linux PCI : Intel / AMD / NVIDIA sans outils vendor
    lspci = _shutil.which("lspci")
    if lspci:
        out = _gpu_run([lspci])

        if out:
            gpu_lines = [
                line for line in out.splitlines()
                if _re.search(r"\b(VGA|3D|Display)\b", line, _re.I)
            ]

            if gpu_lines:
                return "GPU PCI détecté\n" + "\n".join(gpu_lines[:10])

    # 4) Aucun GPU détectable
    return "Aucun GPU dédié détecté. Fallback CPU probable."
# === MUSIC_AI_GPU_PORTABLE_V1_END ===


def read_tail(path: Path, max_chars=12000) -> str:
    try:
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
    except Exception as e:
        return f"Lecture log impossible: {e}"


# === MUSIC_AI_LOG_STABILITY_V11_HELPER_BEGIN ===
def compact_log_for_ui(text: str) -> str:
    """Compacte les barres tqdm pour éviter le saut visuel dans la page /job.

    Le log disque reste intact. Cette fonction ne modifie que l'affichage HTML/API.
    """
    if not text:
        return ""

    import re as _re

    normalized = str(text).replace("\r", "\n")
    lines = normalized.splitlines()

    tqdm_re = _re.compile(r"^\s*\d{1,3}%\|.*\|\s*\d+/\d+.*(?:it/s|\?it/s).*$")
    compacted = []
    pending_tqdm = None

    for line in lines:
        if tqdm_re.match(line):
            pending_tqdm = line
            continue

        if pending_tqdm is not None:
            compacted.append(pending_tqdm)
            pending_tqdm = None

        compacted.append(line)

    if pending_tqdm is not None:
        compacted.append(pending_tqdm)

    cleaned = "\n".join(compacted)

    # Limite défensive d'affichage : le fichier log complet reste disponible sur disque.
    return cleaned[-9000:]
# === MUSIC_AI_LOG_STABILITY_V11_HELPER_END ===

def infer_progress(job, log_text: str):
    status = job.get("status", "queued")

    if status == "done" or "Separation complete!" in log_text:
        return 100, "Terminé"
    if status == "error" or "ERROR" in log_text or "Error:" in log_text:
        return 100, "Erreur"

    percents = [int(m.group(1)) for m in re.finditer(r"(\d{1,3})%\|", log_text)]
    raw = max(percents) if percents else 0

    if "Saving" in log_text or "Writing output" in log_text:
        return 93, "Écriture des stems"
    if "Starting separation process" in log_text or "Processing file" in log_text:
        return max(35, min(92, 35 + int(raw * 0.55))), "Séparation audio GPU"
    if "Separator initialisation complete" in log_text:
        return 32, "Modèle chargé"
    if "Loading model" in log_text:
        return max(8, min(30, int(raw * 0.30) if raw else 12)), "Chargement / téléchargement modèle"
    if status == "running":
        return 5, "Démarrage"
    return 2, "En attente"

def preset_output_dir(preset_key: str, job_id: str) -> Path:
    preset = PRESETS.get(preset_key, PRESETS["balanced"])
    return OUTPUT_DIR / preset["folder"] / job_id

def all_output_files():
    files = []
    for p in OUTPUT_DIR.rglob("*"):
        if not p.is_file():
            continue
        if "_tmp" in p.parts:
            continue
        if p.suffix.lower() not in ALLOWED_AUDIO_SUFFIXES:
            continue
        files.append(p)
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)

def outputs_for_job(job_id: str):
    if not re.fullmatch(r"\d{8}T\d{6}_[A-Za-z0-9]{8}", str(job_id or "")):
        return []

    files = []
    for p in OUTPUT_DIR.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in ALLOWED_AUDIO_SUFFIXES:
            continue
        if job_id in p.name and "_tmp" not in p.parts:
            files.append(p)
    seen = {str(f): f for f in files}
    items = []
    for f in sorted(seen.values(), key=lambda p: p.stat().st_mtime, reverse=True):
        info = stem_info_from_name(f.name)
        items.append({
            "name": f.name,
            "rel": str(f.relative_to(OUTPUT_DIR)),
            "size": format_size(f.stat().st_size),
            "stem": info["stem"],
            "role": info["role"],
            "advice": info["advice"],
            "cls": info["cls"],
        })
    return items

def classify_existing_file(path: Path):
    s = path.name.lower()
    if "htdemucs" in s or "bass" in s or "drums" in s:
        return "04_four_stems_demucs"
    if "roformer" in s:
        return "03_roformer_vocals"
    if "inst_hq_4" in s or "instrumental" in s:
        return "02_instrumental_hq"
    return "01_balanced_vocals_instrumental"


def stem_info_from_name(name: str):
    n = name.lower()

    # Important : "other" doit être testé avant "vocals",
    # car les modèles RoFormer contiennent souvent "vocals" dans le nom du fichier.
    if "other" in n:
        return {
            "stem": "🧩 Other",
            "role": "Reste / complément",
            "advice": "Tout ce qui n’est pas le stem principal : instruments, ambiance, résidus.",
            "cls": "stemOther",
        }

    if "instrumental" in n or "inst" in n:
        return {
            "stem": "🎼 Instrumental",
            "role": "Musique sans voix",
            "advice": "Version karaoké / backing track, idéale pour chanter ou remixer.",
            "cls": "stemInstrumental",
        }

    if "drums" in n or "drum" in n:
        return {
            "stem": "🥁 Drums",
            "role": "Batterie",
            "advice": "Stem rythmique : utile pour remix, groove, tempo ou nettoyage.",
            "cls": "stemDrums",
        }

    if "bass" in n:
        return {
            "stem": "🎸 Bass",
            "role": "Basse",
            "advice": "Ligne basse isolée : utile pour mix, remix ou analyse musicale.",
            "cls": "stemBass",
        }

    if "vocals" in n or "vocal" in n:
        return {
            "stem": "🎙 Vocals",
            "role": "Voix isolée",
            "advice": "Piste principale : à écouter en priorité pour récupérer l’acapella.",
            "cls": "stemVocals",
        }

    return {
        "stem": "🎧 Audio",
        "role": "Stem audio",
        "advice": "Écoute nécessaire pour confirmer précisément le contenu.",
        "cls": "stemGeneric",
    }

def job_id_from_filename(name: str):
    m = re.match(r"^(\d{8}T\d{6}_[0-9a-f]{8})", name)
    return m.group(1) if m else ""

def resolve_output_file(rel):
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        return None
    target = OUTPUT_DIR / rel_path
    try:
        target.resolve().relative_to(OUTPUT_DIR.resolve())
    except Exception:
        return None
    return target

def move_to_trash(target: Path):
    stamp = time.strftime("%Y%m%dT%H%M%S")
    try:
        rel = target.relative_to(OUTPUT_DIR)
    except Exception:
        rel = Path(target.name)

    dest = TRASH_DIR / stamp / rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists():
        dest = dest.with_name(dest.stem + "_" + uuid.uuid4().hex[:6] + dest.suffix)

    shutil.move(str(target), str(dest))
    return dest

def output_sections_html():
    files = all_output_files()
    if not files:
        return "<p class='muted'>Aucune sortie pour le moment.</p>"

    groups = {}
    for f in files:
        try:
            rel_parts = f.relative_to(OUTPUT_DIR).parts
            group = rel_parts[0] if len(rel_parts) > 1 else classify_existing_file(f)
        except Exception:
            group = classify_existing_file(f)
        groups.setdefault(group, []).append(f)

    order = [
        "01_balanced_vocals_instrumental",
        "02_instrumental_hq",
        "03_roformer_vocals",
        "04_four_stems_demucs",
    ]

    labels = {
        "01_balanced_vocals_instrumental": "Équilibré — vocals + instrumental",
        "02_instrumental_hq": "Instrumental propre",
        "03_roformer_vocals": "Voix ultra propre — RoFormer",
        "04_four_stems_demucs": "4 stems — Demucs",
    }

    blocks = [
        """
        <form method="post" action="/bulk_delete" id="bulkDeleteForm">
          <div class="toolbar">
            <button type="button" class="secondary" onclick="selectAllFiles(true)">Tout sélectionner</button>
            <button type="button" class="secondary" onclick="selectAllFiles(false)">Tout désélectionner</button>
            <button type="submit" class="dangerBtn">Supprimer la sélection</button>
          </div>
        """
    ]

    for group in order + sorted(k for k in groups if k not in order):
        if group not in groups:
            continue

        rows = []
        for f in groups[group][:60]:
            rel = str(f.relative_to(OUTPUT_DIR))
            jid = job_id_from_filename(f.name)
            log_link = f"<a href='/job?job_id={quote(jid)}'>Voir logs</a>" if jid else ""
            info = stem_info_from_name(f.name)
            rows.append(
                "<tr>"
                f"<td><input type='checkbox' class='outcheck' name='file' value='{html.escape(rel)}'></td>"
                f"<td>{html.escape(f.name)}</td>"
                f"<td><span class='stemBadge {html.escape(info['cls'])}'>{html.escape(info['stem'])}</span></td>"
                f"<td><strong>{html.escape(info['role'])}</strong></td>"
                f"<td class='muted'>{html.escape(info['advice'])}</td>"
                f"<td>{format_size(f.stat().st_size)}</td>"
                f"<td class='actions'>"
                f"<a href='/open_folder?file={quote(rel)}'>Ouvrir dossier</a>"
                f"{log_link}"
                f"<a class='danger' href='/delete?file={quote(rel)}' onclick=\"return confirm(window.musicAiPhrase ? window.musicAiPhrase(&quot;moveFileToTrash&quot;) : 'Move this file to trash?')\">Delete</a>"
                f"</td>"
                "</tr>"
            )

        blocks.append(
            f"<h3>{html.escape(labels.get(group, group))}</h3>"
            "<table>"
            "<thead><tr><th></th><th>Fichier</th><th>Stem</th><th>Rôle</th><th>Conseil</th><th>Taille</th><th>Actions</th></tr></thead>"
            "<tbody>" + "\n".join(rows) + "</tbody></table>"
        )

    blocks.append("</form>")
    return "\n".join(blocks)

def active_jobs_html():
    import html as _html
    from urllib.parse import quote as _quote

    jobs = {}

    with JOBS_LOCK:
        for jid, job in JOBS.items():
            if not _v4_job_id_ok(jid):
                continue
            jobs[jid] = {
                "job_id": jid,
                "status": str(job.get("status", "unknown")),
                "preset": _v4_compact_preset(job.get("preset_label") or job.get("preset") or ""),
                "date": _v4_job_date(jid, job.get("created_at")),
                "mtime": float(job.get("created_at") or 0),
            }

    for item in _v4_scan_job_ids_from_disk():
        jid = str(item.get("job_id") or "")
        if not _v4_job_id_ok(jid):
            continue
        existing = jobs.get(jid, {})
        jobs[jid] = {
            "job_id": jid,
            "status": existing.get("status") or item.get("status") or "archived",
            "preset": existing.get("preset") or item.get("preset") or "Projet audio",
            "date": existing.get("date") or item.get("date") or _v4_job_date(jid),
            "mtime": max(float(existing.get("mtime") or 0), float(item.get("mtime") or 0)),
        }

    items = sorted(jobs.values(), key=lambda x: x.get("mtime", 0), reverse=True)[:30]

    if not items:
        return "<p class='muted'>Aucun job récent.</p>"

    cards = []

    for item in items:
        jid = str(item["job_id"])
        status = str(item.get("status") or "unknown")
        preset = str(item.get("preset") or "Projet audio")
        date = str(item.get("date") or "Date inconnue")

        status_cls = "jobStateDone" if status == "done" else ("jobStateError" if status == "error" else "jobStateRun")
        safe_jid_attr = _html.escape(jid, quote=True)
        safe_jid = _html.escape(jid)
        quoted_jid = _quote(jid)

        cards.append(
            "<article class='jobMiniCard'>"
            "<label class='jobPick'>"
            f"<input type='checkbox' class='jobcheck' name='job_id' value='{safe_jid_attr}'>"
            "<span></span>"
            "</label>"
            "<div class='jobMiniMain'>"
            f"<a class='jobMiniId' href='/job?job_id={quoted_jid}'>{safe_jid}</a>"
            f"<div class='jobMiniMeta'><span>{_html.escape(date)}</span><span>{_html.escape(preset)}</span></div>"
            "</div>"
            f"<div class='jobMiniState {status_cls}'>{_html.escape(status)}</div>"
            f"<button class='jobDeleteOne' type='submit' name='job_id' value='{safe_jid_attr}' formmethod='post' formaction='/delete_job' onclick=\"return confirm('Supprimer ce projet et déplacer ses fichiers vers la corbeille ?')\" title='Supprimer ce projet'>🗑</button>"
            "</article>"
        )

    return (
        "<form method='post' action='/bulk_delete_jobs' id='jobsDeleteForm'>"
        "<div class='jobsToolbar'>"
        "<button type='button' class='secondary tinyBtn' onclick='selectAllJobs(true)'>Tout sélectionner</button>"
        "<button type='button' class='secondary tinyBtn' onclick='selectAllJobs(false)'>Tout désélectionner</button>"
        "<button type='submit' class='jobTrashBtn' title='Supprimer les jobs sélectionnés'>🗑 Supprimer</button>"
        "</div>"
        "<div class='recentJobsList'>"
        + "".join(cards)
        + "</div>"
        "</form>"
    )


def run_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS[job_id]
        job["status"] = "running"
        job["started_at"] = time.time()

    log_file = Path(job["log_file"])
    temp_out = Path(job["temp_out"])
    final_out = Path(job["final_out"])
    temp_out.mkdir(parents=True, exist_ok=True)
    final_out.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(AUDIO_SEPARATOR),
        job["input_file"],
        "--model_filename", job["model"],
        "--model_file_dir", str(MODEL_DIR),
        "--output_dir", str(temp_out),
        "--output_format", "WAV",
        "--log_level", "INFO",
    ] + job["args"]

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    try:
        with log_file.open("w", encoding="utf-8") as log:
            log.write("COMMAND: " + " ".join(cmd) + "\n\n")
            log.flush()

            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                cwd=str(ROOT),
                env=env,
            )

            with JOBS_LOCK:
                JOBS[job_id]["pid"] = proc.pid

            returncode = proc.wait()

        moved = []
        if returncode == 0:
            for f in sorted(temp_out.glob("*")):
                if f.is_file():
                    final = final_out / f"{job_id}_{f.name}"
                    if final.exists():
                        final = final_out / f"{job_id}_{uuid.uuid4().hex[:6]}_{f.name}"
                    f.rename(final)
                    moved.append(str(final.relative_to(OUTPUT_DIR)))

            try:
                temp_out.rmdir()
            except Exception:
                pass

            with JOBS_LOCK:
                JOBS[job_id]["status"] = "done"
                JOBS[job_id]["returncode"] = returncode
                JOBS[job_id]["outputs"] = moved
                JOBS[job_id]["ended_at"] = time.time()
        else:
            with JOBS_LOCK:
                JOBS[job_id]["status"] = "error"
                JOBS[job_id]["returncode"] = returncode
                JOBS[job_id]["ended_at"] = time.time()

    except Exception as e:
        with log_file.open("a", encoding="utf-8") as log:
            log.write("\nDASHBOARD_EXCEPTION: " + repr(e) + "\n")
        with JOBS_LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = repr(e)
            JOBS[job_id]["ended_at"] = time.time()


# === MUSIC_AI_PATCH_DESKTOP_FAVICON_BEGIN ===

def dashboard_treble_favicon_svg():
    return r"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
<defs>
<radialGradient id="bg" cx="30%" cy="20%" r="80%">
<stop offset="0%" stop-color="#22d3ee"/>
<stop offset="55%" stop-color="#4f46e5"/>
<stop offset="100%" stop-color="#020617"/>
</radialGradient>
</defs>
<rect width="512" height="512" rx="112" fill="url(#bg)"/>
<text x="256" y="377" text-anchor="middle" font-family="DejaVu Sans, Noto Sans Symbols, Symbola, serif" font-size="335" font-weight="700" fill="#ffffff">𝄞</text>
</svg>"""


def send_dashboard_favicon(handler):
    data = dashboard_treble_favicon_svg().encode("utf-8")
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "image/svg+xml; charset=utf-8")
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        if getattr(handler, "command", "GET") != "HEAD":
            handler.wfile.write(data)
    except BrokenPipeError:
        pass

# === MUSIC_AI_PATCH_DESKTOP_FAVICON_END ===



# === MUSIC_AI_PATCH_SHUTDOWN_BUTTON_BEGIN ===

def dashboard_shutdown_button_html():
    return r"""
<style>
.shutdownDock{
  position:fixed;
  right:18px;
  bottom:18px;
  z-index:9999;
  margin:0;
  padding:0;
}
.shutdownDock button{
  display:inline-flex;
  align-items:center;
  gap:8px;
  border:1px solid rgba(248,113,113,.34);
  border-radius:999px;
  padding:10px 14px;
  color:#fee2e2;
  background:
    radial-gradient(circle at 20% 10%,rgba(248,113,113,.24),transparent 34%),
    linear-gradient(135deg,rgba(15,23,42,.92),rgba(30,41,59,.88));
  box-shadow:
    0 14px 40px rgba(0,0,0,.35),
    inset 0 1px 0 rgba(255,255,255,.10);
  backdrop-filter:blur(16px);
  cursor:pointer;
  font-weight:900;
  letter-spacing:.01em;
  opacity:.74;
  transition:transform .18s ease, opacity .18s ease, border-color .18s ease, box-shadow .18s ease;
}
.shutdownDock button:hover{
  opacity:1;
  transform:translateY(-2px);
  border-color:rgba(248,113,113,.72);
  box-shadow:
    0 18px 48px rgba(0,0,0,.44),
    0 0 28px rgba(248,113,113,.16),
    inset 0 1px 0 rgba(255,255,255,.14);
}
.shutdownDock .shutdownIcon{
  font-size:15px;
  line-height:1;
}
.shutdownDock .shutdownText{
  font-size:13px;
}
@media(max-width:760px){
  .shutdownDock{
    right:12px;
    bottom:12px;
  }
  .shutdownDock .shutdownText{
    display:none;
  }
  .shutdownDock button{
    padding:11px 13px;
  }
}
</style>
<script>
(function(){
  if (window.musicAiShutdownText) return;
  const T = {
    en:{confirm:'Quit MUSIC AI Dashboard and stop the local backend? Current processing will be interrupted.', title:'Quit dashboard and stop backend', quit:'Quit'},
    fr:{confirm:'Quitter MUSIC AI Dashboard et arrêter le backend local ? Les traitements en cours seront interrompus.', title:'Quitter le dashboard et arrêter le backend', quit:'Quitter'},
    he:{confirm:'לצאת מ-MUSIC AI Dashboard ולעצור את השרת המקומי? עיבודים פעילים יופסקו.', title:'יציאה מהדשבורד ועצירת השרת', quit:'יציאה'},
    es:{confirm:'¿Salir de MUSIC AI Dashboard y detener el backend local? Los procesos en curso se interrumpirán.', title:'Salir del dashboard y detener el backend', quit:'Salir'},
    de:{confirm:'MUSIC AI Dashboard beenden und lokales Backend stoppen? Laufende Verarbeitungen werden unterbrochen.', title:'Dashboard beenden und Backend stoppen', quit:'Beenden'},
    it:{confirm:'Uscire da MUSIC AI Dashboard e fermare il backend locale? I processi in corso saranno interrotti.', title:'Uscire dal dashboard e fermare il backend', quit:'Esci'},
    pt:{confirm:'Sair do MUSIC AI Dashboard e parar o backend local? Os processamentos em curso serão interrompidos.', title:'Sair do dashboard e parar o backend', quit:'Sair'},
    ar:{confirm:'هل تريد الخروج من MUSIC AI Dashboard وإيقاف الخادم المحلي؟ ستتوقف المعالجات الجارية.', title:'الخروج من لوحة التحكم وإيقاف الخادم', quit:'خروج'}
  };
  function lang(){
    try {
      const q = new URLSearchParams(location.search || '').get('lang');
      if (q && T[q]) return q;
      const s = localStorage.getItem('music_ai_ui_lang');
      if (s && T[s]) return s;
      const m = document.cookie.match(/(?:^|; )music_ai_ui_lang=([^;]+)/);
      if (m && T[decodeURIComponent(m[1])]) return decodeURIComponent(m[1]);
    } catch(e) {}
    return (document.documentElement.lang && T[document.documentElement.lang]) ? document.documentElement.lang : 'en';
  }
  window.musicAiShutdownText = function(k){ const l = lang(); return (T[l] && T[l][k]) || T.en[k] || k; };
  window.musicAiShutdownConfirm = function(form){
    try {
      const l = lang();
      form.action = '/shutdown?lang=' + encodeURIComponent(l);
    } catch(e) {}
    return confirm(window.musicAiShutdownText('confirm'));
  };
  document.addEventListener('DOMContentLoaded', function(){
    const btn = document.querySelector('[data-music-ai-shutdown-button]');
    const txt = document.querySelector('[data-music-ai-shutdown-text]');
    if (btn) btn.setAttribute('title', window.musicAiShutdownText('title'));
    if (txt) txt.textContent = window.musicAiShutdownText('quit');
  });
})();
</script>
<form class="shutdownDock" method="post" action="/shutdown"
      onsubmit="return window.musicAiShutdownConfirm ? window.musicAiShutdownConfirm(this) : true;">
  <button type="submit" data-music-ai-shutdown-button title="Quit dashboard and stop backend">
    <span class="shutdownIcon">⏻</span>
    <span class="shutdownText" data-music-ai-shutdown-text>Quit</span>
  </button>
</form>
"""


def dashboard_shutdown_page():
    return layout(
        "MUSIC AI — Shutdown",
        """
  <section class="card" style="margin-top:18px;">
    <h2 id="shutdownTitle">Dashboard stopped</h2>
    <p id="shutdownBody">The local MUSIC AI backend is shutting down.</p>
    <p id="shutdownHint" class="muted">You can close this tab. To relaunch, use the desktop button.</p>
  </section>
  <script>
  (function(){
    const T = {
      en:{pageTitle:'MUSIC AI — Shutdown', title:'Dashboard stopped', body:'The local MUSIC AI backend is shutting down.', hint:'You can close this tab. To relaunch, use the desktop button.'},
      fr:{pageTitle:'MUSIC AI — Arrêt', title:'Dashboard arrêté', body:'Le backend local MUSIC AI est en cours d’arrêt.', hint:'Tu peux fermer cet onglet. Pour relancer, utilise le bouton du Bureau.'},
      he:{pageTitle:'MUSIC AI — כיבוי', title:'הדשבורד נעצר', body:'השרת המקומי של MUSIC AI נמצא בתהליך עצירה.', hint:'אפשר לסגור את הלשונית. להפעלה מחדש, השתמש בכפתור שעל שולחן העבודה.'},
      es:{pageTitle:'MUSIC AI — Apagado', title:'Dashboard detenido', body:'El backend local de MUSIC AI se está deteniendo.', hint:'Puedes cerrar esta pestaña. Para relanzar, usa el botón del escritorio.'},
      de:{pageTitle:'MUSIC AI — Beenden', title:'Dashboard beendet', body:'Das lokale MUSIC AI Backend wird beendet.', hint:'Du kannst diesen Tab schließen. Zum Neustart verwende den Desktop-Button.'},
      it:{pageTitle:'MUSIC AI — Arresto', title:'Dashboard arrestato', body:'Il backend locale MUSIC AI si sta arrestando.', hint:'Puoi chiudere questa scheda. Per riavviare, usa il pulsante sul desktop.'},
      pt:{pageTitle:'MUSIC AI — Encerramento', title:'Dashboard parado', body:'O backend local MUSIC AI está sendo encerrado.', hint:'Você pode fechar esta aba. Para relançar, use o botão da Área de trabalho.'},
      ar:{pageTitle:'MUSIC AI — إيقاف', title:'تم إيقاف لوحة التحكم', body:'الخادم المحلي لـ MUSIC AI قيد الإيقاف.', hint:'يمكنك إغلاق هذا التبويب. لإعادة التشغيل، استخدم زر سطح المكتب.'}
    };
    function getLang(){
      try {
        const q = new URLSearchParams(location.search || '').get('lang');
        if (q && T[q]) return q;
        const s = localStorage.getItem('music_ai_ui_lang');
        if (s && T[s]) return s;
        const m = document.cookie.match(/(?:^|; )music_ai_ui_lang=([^;]+)/);
        if (m && T[decodeURIComponent(m[1])]) return decodeURIComponent(m[1]);
      } catch(e) {}
      return 'en';
    }
    const lang = getLang();
    const tr = T[lang] || T.en;
    document.documentElement.lang = lang;
    document.documentElement.dir = (lang === 'he' || lang === 'ar') ? 'rtl' : 'ltr';
    document.title = tr.pageTitle;
    const title = document.getElementById('shutdownTitle');
    const body = document.getElementById('shutdownBody');
    const hint = document.getElementById('shutdownHint');
    if (title) title.textContent = tr.title;
    if (body) body.textContent = tr.body;
    if (hint) hint.textContent = tr.hint;
    setTimeout(function(){
      try { window.close(); } catch(e) {}
    }, 900);
  })();
  </script>
"""
    )


def dashboard_trigger_shutdown(server):
    import os as _os
    import threading as _threading
    import time as _time

    def _shutdown():
        _time.sleep(0.65)
        try:
            server.shutdown()
        except Exception:
            pass
        _time.sleep(0.25)
        _os._exit(0)

    _threading.Thread(target=_shutdown, daemon=True).start()

# === MUSIC_AI_PATCH_SHUTDOWN_BUTTON_END ===



# === MUSIC_AI_PATCH_UX_UI_V4_BEGIN ===

_V4_JOBS_CACHE = {"ts": 0.0, "html": "", "items": []}
_V4_SCAN_MAX_ENTRIES = 2500
_V4_SCAN_MAX_SECONDS = 0.45
_V4_POST_MAX_BYTES = 1024 * 1024



# === MUSIC_AI_GPU_HEALTH_PORTABLE_V1_BEGIN ===
def _gpu_parse_info(gpu_text):
    import re as _re

    raw = str(gpu_text or "").strip()
    low = raw.lower()

    vendor = "Inconnu"

    if any(x in low for x in ["nvidia", "geforce", "rtx", "gtx", "quadro", "tesla", "cuda"]):
        vendor = "NVIDIA"
    elif any(x in low for x in ["amd", "radeon", "rocm"]):
        vendor = "AMD"
    elif any(x in low for x in ["intel", "arc", "iris", "uhd graphics", "xe graphics"]):
        vendor = "Intel"

    vram_mb = 0

    # Format portable produit par gpu_status():
    # VRAM 123/8192 MiB
    m = _re.search(r"VRAM\s+\d+(?:\.\d+)?\s*/\s*(\d+(?:\.\d+)?)\s*(MiB|MB|Mo|GiB|GB|Go)", raw, _re.I)
    if m:
        value = float(m.group(1))
        unit = m.group(2).lower()

        if unit in {"gib", "gb", "go"}:
            vram_mb = int(value * 1024)
        else:
            vram_mb = int(value)

    # Formats génériques : 8 GB, 8192 MiB, etc.
    if not vram_mb:
        matches = _re.findall(r"(\d+(?:\.\d+)?)\s*(GiB|GB|Go|MiB|MB|Mo)", raw, _re.I)

        for value, unit in matches:
            value = float(value)
            unit = unit.lower()

            if unit in {"gib", "gb", "go"}:
                vram_mb = max(vram_mb, int(value * 1024))
            else:
                vram_mb = max(vram_mb, int(value))

    # Fallback pour ancien format CSV :
    # NVIDIA GeForce RTX 3070 Laptop GPU, 15, 8192, 0, 43
    if not vram_mb:
        nums = [int(x) for x in _re.findall(r"(?<!\d)(\d{4,6})(?!\d)", raw)]

        for n in nums:
            if 1024 <= n <= 131072:
                vram_mb = max(vram_mb, n)

    first_line = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    name = first_line or "GPU non détecté"

    return {
        "raw": raw,
        "vendor": vendor,
        "vram_mb": vram_mb,
        "name": name,
    }


def gpu_health_html(gpu_text):
    import html as _html

    info = _gpu_parse_info(gpu_text)

    raw = info["raw"]
    vendor = info["vendor"]
    vram_mb = info["vram_mb"]

    safe_raw = _html.escape(raw or "GPU non détecté")
    vram_txt = f"{vram_mb / 1024:.1f} Go VRAM" if vram_mb else "VRAM inconnue"
    advice_class = "gpuAdvice"

    if raw.lower().startswith("gpu status hidden by local configuration"):
        level = "red"
        label = "GPU non confirmé"
        verdict = "ROUGE"
        advice = "GPU status hidden by local configuration."
        advice_class = "gpuPrivacyNote"

    elif vendor == "NVIDIA" and vram_mb >= 8192:
        level = "green"
        label = "Compatible GPU"
        verdict = "VERT"
        advice = "GPU NVIDIA/CUDA adapté aux jobs MUSIC AI locaux. Évite seulement les traitements lourds en parallèle."

    elif vendor == "NVIDIA" and vram_mb >= 6144:
        level = "orange"
        label = "Compatible avec prudence"
        verdict = "ORANGE"
        advice = "GPU NVIDIA/CUDA utilisable, mais surveille la VRAM et lance les jobs lourds un par un."

    elif vendor == "NVIDIA":
        level = "red"
        label = "GPU NVIDIA détecté, VRAM limitée"
        verdict = "ROUGE"
        advice = "GPU NVIDIA détecté, mais la VRAM semble limitée pour les séparations lourdes."

    elif vendor == "AMD":
        level = "orange"
        label = "GPU AMD détecté"
        verdict = "ORANGE"
        advice = "Détection AMD/ROCm possible. L'accélération réelle dépend des modèles installés et du backend ONNX/PyTorch disponible."

    elif vendor == "Intel":
        level = "red"
        label = "GPU Intel détecté"
        verdict = "ROUGE"
        advice = "GPU Intel détecté. Pour les presets CUDA/NVIDIA, le système risque de basculer en CPU."

    else:
        level = "red"
        label = "GPU non confirmé"
        verdict = "ROUGE"
        advice = "Aucun GPU accélérateur confirmé. Le fallback CPU peut être lent."

    return f"""
<div class="gpuHealth gpuHealth-{level}">
  <div class="gpuHealthTop">
    <span class="gpuLight" aria-hidden="true"></span>
    <div>
      <strong>{_html.escape(label)}</strong>
      <span>{_html.escape(verdict)} · {_html.escape(vram_txt)}</span>
    </div>
  </div>
  <div class="gpuRaw">{safe_raw}</div>
  <p class="{advice_class}">{_html.escape(advice)}</p>
</div>
"""


def gpu_badges_html(gpu_text):
    import html as _html

    info = _gpu_parse_info(gpu_text)

    vendor = info["vendor"]
    vram_mb = info["vram_mb"]

    if vendor == "NVIDIA":
        gpu_badge = "NVIDIA GPU"
        accel_badge = "CUDA détecté"
    elif vendor == "AMD":
        gpu_badge = "AMD GPU"
        accel_badge = "ROCm à vérifier"
    elif vendor == "Intel":
        gpu_badge = "Intel GPU"
        accel_badge = "CPU fallback probable"
    else:
        gpu_badge = "CPU fallback"
        accel_badge = "GPU non confirmé"

    vram_badge = f"{vram_mb / 1024:.1f} Go VRAM" if vram_mb else "VRAM inconnue"

    badges = [
        gpu_badge,
        vram_badge,
        accel_badge,
        "Progression live",
        "Sélection multiple",
    ]

    return "".join(f'<span class="badge">{_html.escape(x)}</span>' for x in badges)
# === MUSIC_AI_GPU_HEALTH_PORTABLE_V1_END ===


def _v4_job_id_ok(job_id):
    import re as _re
    return bool(_re.fullmatch(r"\d{8}T\d{6}_[A-Za-z0-9]{8}", str(job_id or "")))


def _v4_job_date(job_id, created_at=None):
    import time as _time
    import re as _re

    if created_at:
        try:
            return _time.strftime("%d/%m/%Y %H:%M", _time.localtime(float(created_at)))
        except Exception:
            pass

    m = _re.match(r"(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})_", str(job_id or ""))
    if not m:
        return "Date inconnue"

    y, mo, d, h, mi, sec = m.groups()
    return f"{d}/{mo}/{y} {h}:{mi}"


def _v4_compact_preset(label):
    text = str(label or "").strip()
    low = text.lower()

    if "4 stems" in low or "four" in low or "demucs" in low:
        return "4 stems"
    if "roformer" in low:
        return "Voix RoFormer"
    if "instrumental" in low:
        return "Instrumental"
    if "balanced" in low or "équilibr" in low:
        return "Équilibré"

    return text or "Preset"


def _v4_unique_dest(path):
    import time as _time
    from pathlib import Path as _Path

    p = _Path(path)
    if not p.exists():
        return p

    stem = p.stem
    suffix = p.suffix
    parent = p.parent

    for i in range(1, 500):
        candidate = parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            return candidate

    return parent / f"{stem}_{int(_time.time())}{suffix}"


def _v4_is_inside(path, root):
    try:
        path = path.resolve()
        root = root.resolve()
        return path == root or root in path.parents
    except Exception:
        return False


def _v4_safe_move(src, trash_root, errors):
    import shutil as _shutil

    try:
        if not src.exists():
            return 0
        dest = _v4_unique_dest(trash_root / src.name)
        _shutil.move(str(src), str(dest))
        return 1
    except Exception as exc:
        errors.append(f"{src}: {exc}")
        return 0


def delete_job_runtime_files(job_id):
    import time as _time

    job_id = str(job_id or "").strip()

    if not _v4_job_id_ok(job_id):
        return {"moved": 0, "errors": ["job_id invalide"]}

    trash_job_root = TRASH_DIR / f"job_{job_id}_{_time.strftime('%Y%m%dT%H%M%S')}"
    trash_job_root.mkdir(parents=True, exist_ok=True)

    allowed_roots = [INPUT_DIR, OUTPUT_DIR, LOG_DIR]
    candidates = []

    direct_candidates = [
        INPUT_DIR / job_id,
        OUTPUT_DIR / job_id,
        OUTPUT_DIR / "_tmp" / job_id,
        LOG_DIR / f"{job_id}.log",
    ]

    for p in direct_candidates:
        if p.exists() and any(_v4_is_inside(p, root) for root in allowed_roots):
            candidates.append(p)

    if OUTPUT_DIR.exists():
        try:
            for p in OUTPUT_DIR.rglob(f"*{job_id}*"):
                if p.exists() and _v4_is_inside(p, OUTPUT_DIR):
                    candidates.append(p)
        except Exception:
            pass

    if LOG_DIR.exists():
        try:
            for p in LOG_DIR.glob(f"*{job_id}*"):
                if p.exists() and _v4_is_inside(p, LOG_DIR):
                    candidates.append(p)
        except Exception:
            pass

    unique = []
    seen = set()
    for p in candidates:
        try:
            rp = str(p.resolve())
        except Exception:
            rp = str(p)
        if rp not in seen and p.exists():
            seen.add(rp)
            unique.append(p)

    unique.sort(key=lambda x: len(x.parts))

    filtered = []
    moved_roots = []
    for p in unique:
        skip = False
        for root in moved_roots:
            try:
                if p != root and root in p.parents:
                    skip = True
                    break
            except Exception:
                pass
        if not skip:
            filtered.append(p)
            if p.is_dir():
                moved_roots.append(p)

    errors = []
    moved = 0
    for p in filtered:
        if not any(_v4_is_inside(p, root) for root in allowed_roots):
            errors.append(f"refus hors racine autorisée: {p}")
            continue
        moved += _v4_safe_move(p, trash_job_root, errors)

    with JOBS_LOCK:
        JOBS.pop(job_id, None)

    # Évite de laisser un dossier corbeille vide.
    try:
        if not any(trash_job_root.iterdir()):
            trash_job_root.rmdir()
    except Exception:
        pass

    return {"moved": moved, "errors": errors}


def _v4_infer_preset_from_path(path):
    parts = [str(x).lower() for x in getattr(path, "parts", [])]
    joined = "/".join(parts)

    if "demucs" in joined or "4 stems" in joined or "four" in joined:
        return "4 stems"
    if "roformer" in joined:
        return "Voix RoFormer"
    if "instrumental" in joined:
        return "Instrumental"
    return "Projet audio"


def _v4_scan_job_ids_from_disk():
    import os as _os
    import re as _re
    import time as _time
    from pathlib import Path as _Path

    now = _time.monotonic()
    if now - float(_V4_JOBS_CACHE.get("ts") or 0) < 2.0:
        return list(_V4_JOBS_CACHE.get("items") or [])

    pattern = _re.compile(r"\d{8}T\d{6}_[A-Za-z0-9]{8}")
    jobs = {}
    start = _time.monotonic()
    visited = 0

    roots = [OUTPUT_DIR, INPUT_DIR, LOG_DIR]

    for root in roots:
        root = _Path(root)
        if not root.exists():
            continue

        stack = [root]
        while stack:
            if visited >= _V4_SCAN_MAX_ENTRIES:
                break
            if _time.monotonic() - start > _V4_SCAN_MAX_SECONDS:
                break

            cur = stack.pop()
            visited += 1

            try:
                st = cur.stat()
            except Exception:
                continue

            match = pattern.search(str(cur))
            if match:
                jid = match.group(0)
                if _v4_job_id_ok(jid):
                    existing = jobs.get(jid, {})
                    jobs[jid] = {
                        "job_id": jid,
                        "status": existing.get("status", "archived"),
                        "preset": existing.get("preset") or _v4_infer_preset_from_path(cur),
                        "date": existing.get("date") or _v4_job_date(jid),
                        "mtime": max(float(existing.get("mtime") or 0), float(st.st_mtime or 0)),
                    }

            if cur.is_dir():
                try:
                    with _os.scandir(cur) as it:
                        entries = sorted(list(it), key=lambda e: e.name, reverse=True)
                    for entry in entries:
                        try:
                            stack.append(_Path(entry.path))
                        except Exception:
                            pass
                except Exception:
                    continue

        if visited >= _V4_SCAN_MAX_ENTRIES or _time.monotonic() - start > _V4_SCAN_MAX_SECONDS:
            break

    items = sorted(jobs.values(), key=lambda x: x.get("mtime", 0), reverse=True)[:30]
    _V4_JOBS_CACHE["ts"] = now
    _V4_JOBS_CACHE["items"] = items
    return list(items)


def _v4_parse_post_form(handler):
    from urllib.parse import parse_qs as _parse_qs

    try:
        length = int(handler.headers.get("Content-Length", "0") or "0")
    except Exception:
        length = 0

    if length < 0 or length > _V4_POST_MAX_BYTES:
        return {}

    raw = handler.rfile.read(length) if length else b""
    ctype = (handler.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()

    if ctype in ("", "application/x-www-form-urlencoded"):
        return _parse_qs(raw.decode("utf-8", "replace"), keep_blank_values=True)

    return {}


def _v4_first(form, key, default=""):
    vals = form.get(key)
    if not vals:
        return default
    return vals[0]


def _v4_list(form, key):
    vals = form.get(key)
    if not vals:
        return []
    return [str(v) for v in vals]


# === MUSIC_AI_PATCH_UX_UI_V4_END ===


def layout(title, body, script=""):
    try:
        script = str(script or "") + _dashboard_audio_enhancer_script()
    except Exception:
        script = str(script or "")

    gpu_raw = gpu_status()
    gpu = html.escape(gpu_raw)
    gpu_health = gpu_health_html(gpu_raw)
    gpu_badges = gpu_badges_html(gpu_raw)
    return f"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="shortcut icon" href="/favicon.svg" type="image/svg+xml">
<style>
:root {{
  --panel:rgba(15,23,42,.82); --panel2:rgba(2,6,23,.84);
  --text:#e6f1ff; --muted:#9fb0c5; --cyan:#22d3ee; --violet:#8b5cf6;
  --amber:#f59e0b; --green:#22c55e; --red:#ef4444; --line:rgba(148,163,184,.22);
}}
* {{ box-sizing:border-box; }}
body {{
  margin:0; min-height:100vh; font-family:Inter,system-ui,"Segoe UI",sans-serif; color:var(--text);
  background:radial-gradient(circle at 18% 8%,rgba(34,211,238,.18),transparent 28%),
             radial-gradient(circle at 78% 0%,rgba(139,92,246,.20),transparent 34%),
             linear-gradient(135deg,#020617,#07111f 55%,#020617);
}}
.wrap {{ max-width:1280px; margin:0 auto; padding:34px 22px 60px; }}
.hero,.grid {{ display:grid; grid-template-columns:1.35fr .9fr; gap:18px; align-items:stretch; }}
.card {{
  border:1px solid var(--line); background:linear-gradient(180deg,var(--panel),var(--panel2));
  border-radius:24px; padding:24px; box-shadow:0 20px 70px rgba(0,0,0,.36); backdrop-filter:blur(16px);
}}
h1 {{ margin:0 0 10px; font-size:42px; letter-spacing:-.04em; }}
h2 {{ margin:0 0 16px; font-size:20px; }}
h3 {{ margin:22px 0 10px; color:#dbeafe; }}
p {{ color:var(--muted); line-height:1.55; }}
a {{ color:var(--cyan); text-decoration:none; }}
.badges {{ display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }}
.badge {{ padding:9px 12px; border:1px solid var(--line); border-radius:999px; background:rgba(15,23,42,.75); }}
.gpu {{ font-family:ui-monospace,Menlo,monospace; color:#d1fae5; white-space:pre-wrap; background:rgba(2,6,23,.72); border:1px solid rgba(34,211,238,.22); border-radius:16px; padding:14px; }}
form {{ display:grid; gap:14px; }}
input,select {{ width:100%; padding:13px 14px; border-radius:14px; border:1px solid var(--line); background:rgba(15,23,42,.88); color:var(--text); }}
input[type="checkbox"] {{ width:auto; transform:scale(1.15); }}
button {{ border:0; border-radius:16px; padding:12px 16px; font-weight:800; color:#020617; cursor:pointer; background:linear-gradient(90deg,var(--cyan),var(--violet)); }}
button[disabled] {{ opacity:.55; cursor:not-allowed; }}
.secondary {{ color:#e6f1ff; background:rgba(15,23,42,.88); border:1px solid var(--line); }}
.dangerBtn {{ color:#fff; background:linear-gradient(90deg,#ef4444,#f97316); }}
.toolbar {{ display:flex; flex-wrap:wrap; gap:10px; margin:10px 0 18px; }}
table {{ width:100%; border-collapse:collapse; margin-bottom:10px; }}
td,th {{ border-bottom:1px solid var(--line); padding:11px 8px; text-align:left; vertical-align:top; }}
.actions {{ display:flex; gap:12px; flex-wrap:wrap; }}
.danger {{ color:#fecaca; }}
.muted,.footer {{ color:var(--muted); }}
.notice {{ margin:18px 0; padding:14px 16px; border:1px solid rgba(245,158,11,.35); background:rgba(245,158,11,.12); border-radius:16px; color:#fde68a; }}
.progressShell {{ height:34px; border:1px solid rgba(34,211,238,.22); border-radius:999px; overflow:hidden; background:rgba(2,6,23,.72); }}
.progressBar {{ height:100%; width:0%; background:linear-gradient(90deg,var(--cyan),var(--violet)); transition:width .6s ease; }}
pre {{ max-height:380px; overflow:auto; padding:14px; border-radius:16px; background:rgba(2,6,23,.80); border:1px solid var(--line); color:#dbeafe; white-space:pre-wrap; font-size:12px; }}
.statusDone {{ color:var(--green); font-weight:800; }}
.statusError {{ color:var(--red); font-weight:800; }}

body::before {{
  content:"𝄞";
  position:fixed;
  right:4vw;
  top:10vh;
  z-index:0;
  font-size:clamp(150px, 22vw, 360px);
  line-height:1;
  color:rgba(34,211,238,.075);
  text-shadow:0 0 42px rgba(139,92,246,.22);
  pointer-events:none;
  animation:trebleFloat 9s ease-in-out infinite;
}}

body::after {{
  content:"♪  ♫  ♬";
  position:fixed;
  left:5vw;
  bottom:6vh;
  z-index:0;
  font-size:clamp(24px, 4vw, 64px);
  letter-spacing:.35em;
  color:rgba(226,232,240,.075);
  pointer-events:none;
  animation:notesDrift 11s ease-in-out infinite;
}}

.card {{
  position:relative;
  z-index:1;
}}

.stemBadge {{
  display:inline-flex;
  align-items:center;
  gap:6px;
  padding:7px 11px;
  border-radius:999px;
  font-weight:900;
  font-size:13px;
  border:1px solid rgba(255,255,255,.14);
  white-space:nowrap;
  box-shadow:0 0 18px rgba(34,211,238,.05);
}}

.stemVocals {{ color:#fbcfe8; background:linear-gradient(135deg,rgba(236,72,153,.18),rgba(139,92,246,.10)); border-color:rgba(236,72,153,.38); }}
.stemInstrumental {{ color:#bfdbfe; background:linear-gradient(135deg,rgba(59,130,246,.18),rgba(34,211,238,.10)); border-color:rgba(59,130,246,.38); }}
.stemDrums {{ color:#fed7aa; background:linear-gradient(135deg,rgba(249,115,22,.18),rgba(245,158,11,.10)); border-color:rgba(249,115,22,.38); }}
.stemBass {{ color:#bbf7d0; background:linear-gradient(135deg,rgba(34,197,94,.18),rgba(20,184,166,.10)); border-color:rgba(34,197,94,.38); }}
.stemOther {{ color:#ddd6fe; background:linear-gradient(135deg,rgba(139,92,246,.18),rgba(99,102,241,.10)); border-color:rgba(139,92,246,.38); }}
.stemGeneric {{ color:#e5e7eb; background:rgba(148,163,184,.12); border-color:rgba(148,163,184,.28); }}

.musicViz {{
  display:flex;
  align-items:end;
  gap:4px;
  height:30px;
  margin-top:18px;
  opacity:.86;
}}

.musicViz span {{
  width:5px;
  border-radius:999px;
  background:linear-gradient(180deg,var(--cyan),var(--violet));
  animation:musicBars 1.25s ease-in-out infinite;
}}

.musicViz span:nth-child(1) {{ height:10px; animation-delay:.0s; }}
.musicViz span:nth-child(2) {{ height:22px; animation-delay:.1s; }}
.musicViz span:nth-child(3) {{ height:14px; animation-delay:.2s; }}
.musicViz span:nth-child(4) {{ height:28px; animation-delay:.3s; }}
.musicViz span:nth-child(5) {{ height:12px; animation-delay:.4s; }}
.musicViz span:nth-child(6) {{ height:24px; animation-delay:.5s; }}
.musicViz span:nth-child(7) {{ height:17px; animation-delay:.6s; }}
.musicViz span:nth-child(8) {{ height:26px; animation-delay:.7s; }}

@keyframes musicBars {{
  0%,100% {{ transform:scaleY(.45); opacity:.55; }}
  50% {{ transform:scaleY(1); opacity:1; }}
}}

@keyframes trebleFloat {{
  0%,100% {{ transform:translate3d(0,0,0) rotate(-10deg) scale(1); opacity:.72; }}
  50% {{ transform:translate3d(-18px,18px,0) rotate(-6deg) scale(1.04); opacity:1; }}
}}

@keyframes notesDrift {{
  0%,100% {{ transform:translate3d(0,0,0); opacity:.45; }}
  50% {{ transform:translate3d(24px,-18px,0); opacity:.85; }}
}}

@media(max-width:900px) {{ .hero,.grid {{ grid-template-columns:1fr; }} h1 {{ font-size:32px; }} }}
</style>
<!-- === MUSIC_AI_NOTES_FLUID_WAVE_V9_BEGIN === -->
<style>

/* V9 — Notes fluides séparées.
   Objectif : supprimer le mouvement saccadé du bloc texte body::after.
   Fond et clé de sol conservés. Aucun instrument. */

/* Fond conservé */
body{{
  overflow-x:hidden;
  background:
    radial-gradient(circle at 16% 7%,rgba(34,211,238,.34),transparent 29%),
    radial-gradient(circle at 78% 0%,rgba(139,92,246,.34),transparent 35%),
    radial-gradient(circle at 94% 41%,rgba(125,211,252,.20),transparent 26%),
    radial-gradient(circle at 7% 88%,rgba(103,232,249,.16),transparent 31%),
    linear-gradient(135deg,#020617 0%,#071827 48%,#120f34 79%,#020617 100%) !important;
}}

/* Onde lumineuse diffuse légère, sans lignes ni pictos */
.wrap{{
  position:relative;
  isolation:isolate;
}}

.wrap::before{{
  content:"";
  position:fixed;
  inset:-16%;
  z-index:0;
  pointer-events:none;
  opacity:.26;
  background:
    radial-gradient(ellipse at 17% 24%,rgba(103,232,249,.16),transparent 36%),
    radial-gradient(ellipse at 78% 19%,rgba(167,139,250,.16),transparent 39%),
    radial-gradient(ellipse at 54% 76%,rgba(34,211,238,.08),transparent 42%);
  filter:blur(36px);
  mix-blend-mode:screen;
  animation:ambientWaveV9 26s ease-in-out infinite;
}}

.wrap::after{{
  content:"";
  position:fixed;
  left:-18vw;
  right:-18vw;
  top:16vh;
  height:70vh;
  z-index:0;
  pointer-events:none;
  opacity:.13;
  background:
    radial-gradient(ellipse at 24% 50%,rgba(125,211,252,.14),transparent 43%),
    radial-gradient(ellipse at 78% 45%,rgba(139,92,246,.13),transparent 46%);
  filter:blur(46px);
  mix-blend-mode:screen;
  transform:rotate(-6deg);
  animation:ambientWaveDriftV9 34s ease-in-out infinite;
}}

/* Clé de sol conservée */
body::before{{
  content:"𝄞" !important;
  position:fixed !important;
  right:3vw !important;
  top:6.5vh !important;
  z-index:0 !important;
  font-size:clamp(195px,22.5vw,420px) !important;
  line-height:1 !important;
  color:rgba(125,211,252,.225) !important;
  opacity:1 !important;
  text-shadow:
    0 0 12px rgba(236,254,255,.34),
    0 0 34px rgba(125,211,252,.50),
    0 0 82px rgba(34,211,238,.40),
    0 0 152px rgba(167,139,250,.32) !important;
  filter:
    drop-shadow(0 0 18px rgba(34,211,238,.25))
    drop-shadow(0 0 44px rgba(139,92,246,.20));
  mix-blend-mode:screen;
  pointer-events:none !important;
  animation:trebleFloatV9 14s linear infinite !important;
}}

/* On désactive les anciennes notes en bloc */
body::after{{
  content:"" !important;
  display:none !important;
}}

/* Nouveau système : 3 notes indépendantes, vrai mouvement vague */
.waveNotesV9{{
  position:fixed;
  left:5vw;
  bottom:6vh;
  z-index:0;
  width:min(360px,32vw);
  height:110px;
  pointer-events:none;
  contain:layout style paint;
  transform:translateZ(0);
}}

.waveNoteV9{{
  position:absolute;
  display:block;
  color:rgba(236,254,255,.23);
  font-size:clamp(30px,4vw,66px);
  line-height:1;
  will-change:transform, opacity, filter;
  backface-visibility:hidden;
  transform:translate3d(0,0,0);
  text-shadow:
    0 0 6px rgba(236,254,255,.28),
    0 0 18px rgba(125,211,252,.34),
    0 0 40px rgba(34,211,238,.22),
    0 0 70px rgba(167,139,250,.16);
  filter:drop-shadow(0 0 8px rgba(125,211,252,.14));
  mix-blend-mode:screen;
}}

.noteA{{
  left:0%;
  top:42px;
  animation:noteWaveA9 11.8s linear infinite;
}}

.noteB{{
  left:33%;
  top:22px;
  animation:noteWaveB9 12.6s linear infinite;
}}

.noteC{{
  left:66%;
  top:31px;
  animation:noteWaveC9 13.4s linear infinite;
}}

/* Cartes conservées */
.card{{
  position:relative;
  z-index:1;
  border-color:rgba(148,163,184,.30) !important;
  background:
    radial-gradient(circle at 12% 0%,rgba(125,211,252,.055),transparent 32%),
    radial-gradient(circle at 95% 10%,rgba(167,139,250,.060),transparent 36%),
    linear-gradient(180deg,rgba(15,23,42,.86),rgba(2,6,23,.84)) !important;
  box-shadow:
    0 24px 80px rgba(0,0,0,.42),
    0 0 0 1px rgba(255,255,255,.035),
    0 0 42px rgba(34,211,238,.080),
    0 0 82px rgba(139,92,246,.045) !important;
}}

.card::after{{
  background:
    radial-gradient(circle at 11% 0%,rgba(125,211,252,.120),transparent 30%),
    radial-gradient(circle at 94% 14%,rgba(167,139,250,.105),transparent 35%),
    linear-gradient(180deg,rgba(255,255,255,.026),transparent 42%) !important;
  opacity:.96 !important;
}}

.pianoNotes{{
  color:#ecfeff !important;
  text-shadow:
    0 0 7px rgba(236,254,255,.72),
    0 0 22px rgba(125,211,252,.62),
    0 0 48px rgba(34,211,238,.46),
    0 0 82px rgba(167,139,250,.32) !important;
  animation:pianoHeaderWaveV9 5.4s linear infinite !important;
}}

/* Animations lentes avec beaucoup de points : moins de saccade visuelle */
@keyframes noteWaveA9{{
  0%,100%{{transform:translate3d(0px,0px,0) rotate(-2deg) scale(1);opacity:.50;}}
  10%{{transform:translate3d(6px,-6px,0) rotate(.5deg) scale(1.01);opacity:.58;}}
  20%{{transform:translate3d(15px,-13px,0) rotate(2deg) scale(1.025);opacity:.70;}}
  30%{{transform:translate3d(25px,-17px,0) rotate(.5deg) scale(1.04);opacity:.82;}}
  40%{{transform:translate3d(35px,-12px,0) rotate(-1.5deg) scale(1.03);opacity:.92;}}
  50%{{transform:translate3d(42px,-3px,0) rotate(-2.5deg) scale(1.015);opacity:.80;}}
  60%{{transform:translate3d(37px,5px,0) rotate(-.5deg) scale(1.00);opacity:.68;}}
  70%{{transform:translate3d(28px,9px,0) rotate(1.2deg) scale(.99);opacity:.60;}}
  80%{{transform:translate3d(17px,6px,0) rotate(1.8deg) scale(.995);opacity:.55;}}
  90%{{transform:translate3d(7px,1px,0) rotate(.2deg) scale(1);opacity:.52;}}
}}

@keyframes noteWaveB9{{
  0%,100%{{transform:translate3d(0px,0px,0) rotate(1deg) scale(1.02);opacity:.62;}}
  10%{{transform:translate3d(7px,5px,0) rotate(-.5deg) scale(1.01);opacity:.56;}}
  20%{{transform:translate3d(18px,8px,0) rotate(-2deg) scale(1);opacity:.52;}}
  30%{{transform:translate3d(30px,4px,0) rotate(-1deg) scale(1.01);opacity:.60;}}
  40%{{transform:translate3d(39px,-5px,0) rotate(1deg) scale(1.03);opacity:.76;}}
  50%{{transform:translate3d(45px,-14px,0) rotate(2.5deg) scale(1.05);opacity:.92;}}
  60%{{transform:translate3d(40px,-20px,0) rotate(1.2deg) scale(1.04);opacity:.86;}}
  70%{{transform:translate3d(30px,-17px,0) rotate(-.5deg) scale(1.025);opacity:.74;}}
  80%{{transform:translate3d(18px,-10px,0) rotate(-1.5deg) scale(1.015);opacity:.66;}}
  90%{{transform:translate3d(7px,-3px,0) rotate(-.2deg) scale(1.02);opacity:.63;}}
}}

@keyframes noteWaveC9{{
  0%,100%{{transform:translate3d(0px,0px,0) rotate(-1deg) scale(.99);opacity:.52;}}
  10%{{transform:translate3d(5px,-8px,0) rotate(1deg) scale(1.005);opacity:.64;}}
  20%{{transform:translate3d(13px,-18px,0) rotate(2.4deg) scale(1.025);opacity:.82;}}
  30%{{transform:translate3d(25px,-23px,0) rotate(1.1deg) scale(1.045);opacity:.96;}}
  40%{{transform:translate3d(37px,-19px,0) rotate(-1deg) scale(1.035);opacity:.88;}}
  50%{{transform:translate3d(47px,-9px,0) rotate(-2.4deg) scale(1.015);opacity:.74;}}
  60%{{transform:translate3d(43px,2px,0) rotate(-1.2deg) scale(1);opacity:.64;}}
  70%{{transform:translate3d(32px,8px,0) rotate(.8deg) scale(.99);opacity:.58;}}
  80%{{transform:translate3d(19px,7px,0) rotate(1.7deg) scale(.995);opacity:.54;}}
  90%{{transform:translate3d(8px,2px,0) rotate(.4deg) scale(.99);opacity:.52;}}
}}

@keyframes ambientWaveV9{{
  0%,100%{{transform:translate3d(0,0,0) rotate(0deg) scale(1);opacity:.22;}}
  50%{{transform:translate3d(18px,-12px,0) rotate(3deg) scale(1.045);opacity:.31;}}
}}

@keyframes ambientWaveDriftV9{{
  0%,100%{{transform:translate3d(0,0,0) rotate(-6deg) scale(1);opacity:.10;}}
  50%{{transform:translate3d(-22px,14px,0) rotate(-4deg) scale(1.055);opacity:.17;}}
}}

@keyframes trebleFloatV9{{
  0%,100%{{transform:translate3d(0,0,0) rotate(-10deg) scale(1);opacity:.82;}}
  50%{{transform:translate3d(-18px,18px,0) rotate(-6deg) scale(1.05);opacity:1;}}
}}

@keyframes pianoHeaderWaveV9{{
  0%,100%{{transform:translate3d(0,0,0) rotate(0deg) scale(1);opacity:.80;}}
  50%{{transform:translate3d(2px,-5px,0) rotate(1.2deg) scale(1.035);opacity:1;}}
}}

@media (prefers-reduced-motion: reduce){{
  .wrap::before,
  .wrap::after,
  body::before,
  .waveNoteV9,
  .pianoNotes{{
    animation:none !important;
  }}
}}

@media(max-width:900px){{
  body::before{{
    right:-7vw !important;
    opacity:.58 !important;
  }}

  .waveNotesV9{{
    left:4vw;
    bottom:6vh;
    width:260px;
    height:90px;
    opacity:.62;
  }}

  .waveNoteV9{{
    font-size:42px;
  }}
}}

</style>
<!-- === MUSIC_AI_NOTES_FLUID_WAVE_V9_END === -->





</head>
<body>




<div class="waveNotesV9" aria-hidden="true">
  <span class="waveNoteV9 noteA">♪</span>
  <span class="waveNoteV9 noteB">♫</span>
  <span class="waveNoteV9 noteC">♬</span>
</div>

<div class="wrap">
  <div class="hero">
    <section class="card">
      <h1 class="brandTitle">MUSIC AI Local Studio <span class="brandPiano" aria-hidden="true"><span class="pianoKeys"><i></i><i></i><i></i><i></i><i></i></span><span class="pianoNotes">♪ ♫ ♬</span></span></h1>
      <p>Studio local de séparation musicale : stems, écoute synchronisée, suivi live et workflow propre.</p>
      <div class="badges">
        {gpu_badges}
        <span class="badge">Progression live</span><span class="badge">Sélection multiple</span>
      </div>
    </section>
    <section class="card">
      <h2>GPU</h2>
      <div id="gpuHealthLive" class="gpuHealthLive">
        {gpu_health}
      </div>
    </section>
  </div>
  {body}
</div>
{dashboard_shutdown_button_html()}
{script}
<!-- MUSIC_AI_I18N_V18_1B_BEGIN -->
<div id="musicAiLangSwitch" data-v18-1b="1" aria-label="Language selector"></div>
<script id="music-ai-i18n-v18-1b-script">eval(new TextDecoder().decode(Uint8Array.from(atob('CihmdW5jdGlvbigpewondXNlIHN0cmljdCc7CmlmKHdpbmRvdy5fX01VU0lDX0FJX0kxOE5fVjE4XzFCX18pIHJldHVybjsKd2luZG93Ll9fTVVTSUNfQUlfSTE4Tl9WMThfMUJfXyA9IHRydWU7Cgpjb25zdCBMQU5HUyA9IHsKICBlbjp7ZmxhZzon8J+HrPCfh6cnLG5hbWU6J0VuZ2xpc2gnLGRpcjonbHRyJ30sCiAgZnI6e2ZsYWc6J/Cfh6vwn4e3JyxuYW1lOidGcmFuw6dhaXMnLGRpcjonbHRyJ30sCiAgaGU6e2ZsYWc6J/Cfh67wn4exJyxuYW1lOifXoteR16jXmdeqJyxkaXI6J3J0bCd9LAogIGVzOntmbGFnOifwn4eq8J+HuCcsbmFtZTonRXNwYcOxb2wnLGRpcjonbHRyJ30sCiAgZGU6e2ZsYWc6J/Cfh6nwn4eqJyxuYW1lOidEZXV0c2NoJyxkaXI6J2x0cid9LAogIGl0OntmbGFnOifwn4eu8J+HuScsbmFtZTonSXRhbGlhbm8nLGRpcjonbHRyJ30sCiAgcHQ6e2ZsYWc6J/Cfh7Xwn4e5JyxuYW1lOidQb3J0dWd1w6pzJyxkaXI6J2x0cid9LAogIGFyOntmbGFnOifwn4e48J+HpicsbmFtZTon2KfZhNi52LHYqNmK2KknLGRpcjoncnRsJ30KfTsKCmNvbnN0IEkxOE4gPSB7CmVuOnsKJ2FwcC50aXRsZSc6J01VU0lDIEFJIExvY2FsIFN0dWRpbycsJ2FwcC5zdWJ0aXRsZSc6J0xvY2FsIEdQVSBhdWRpbyBzZXBhcmF0aW9uIHN0dWRpbzogc3RlbXMsIHN5bmNocm9uaXplZCBsaXN0ZW5pbmcsIGxpdmUgdHJhY2tpbmcgYW5kIGNsZWFuIHdvcmtmbG93LicsCidncHUuY29tcGF0aWJsZSc6J0NvbXBhdGlibGUgR1BVJywnZ3B1LmN1ZGFEZXRlY3RlZCc6J0NVREEgZGV0ZWN0ZWQnLCdncHUubGl2ZVVwZGF0ZWQnOidHUFUgbGl2ZSB1cGRhdGVkJywnZ3B1LmxpdmVBY3RpdmUnOidHUFUgbGl2ZSBhY3RpdmUnLCdncHUubGl2ZVVuYXZhaWxhYmxlJzonR1BVIGxpdmUgdW5hdmFpbGFibGUnLCdncHUubGl2ZUh0dHBFcnJvcic6J0dQVSBsaXZlIEhUVFAgZXJyb3InLCdncHUubGl2ZUludmFsaWQnOidJbnZhbGlkIEdQVSBsaXZlIHJlc3BvbnNlJywKJ2Zvcm0uc2VwYXJhdGVGaWxlJzonU2VwYXJhdGUgYSBmaWxlJywnZm9ybS5hdWRpb0ZpbGUnOidBdWRpbyBmaWxlJywnZm9ybS5jaG9vc2VGaWxlJzonQ2hvb3NlIGZpbGUnLCdmb3JtLm5vRmlsZVNlbGVjdGVkJzonTm8gZmlsZSBzZWxlY3RlZCcsJ2Zvcm0ucHJlc2V0JzonUHJlc2V0JywnZm9ybS5zdGFydFNlcGFyYXRpb24nOidTdGFydCBzZXBhcmF0aW9uJywnZm9ybS5qb2JTdGFydHMnOidUaGUgam9iIHN0YXJ0cyBpbiB0aGUgYmFja2dyb3VuZCB3aXRoIGEgdHJhY2tpbmcgcGFnZS4nLAonam9icy5yZWNlbnQnOidSZWNlbnQgam9icycsJ2pvYnMubm9uZSc6J05vIHJlY2VudCBqb2IuJywnam9icy5kZWxldGVTZWxlY3RlZCc6J0RlbGV0ZSBzZWxlY3RlZCBqb2JzJywnam9icy5kZWxldGVUaGlzUHJvamVjdCc6J0RlbGV0ZSB0aGlzIHByb2plY3QnLAonb3V0cHV0cy5nZW5lcmF0ZWQnOidHZW5lcmF0ZWQgb3V0cHV0cycsJ291dHB1dHMubm9uZSc6J05vIG91dHB1dCB5ZXQuJywnb3V0cHV0cy5zZWxlY3RBbGwnOidTZWxlY3QgYWxsJywnb3V0cHV0cy5kZXNlbGVjdEFsbCc6J0Rlc2VsZWN0IGFsbCcsJ291dHB1dHMuZGVsZXRlU2VsZWN0aW9uJzonRGVsZXRlIHNlbGVjdGlvbicsCid0YWJsZS5maWxlJzonRmlsZScsJ3RhYmxlLnN0ZW0nOidTdGVtJywndGFibGUucm9sZSc6J1JvbGUnLCd0YWJsZS50aXAnOidUaXAnLCd0YWJsZS5zaXplJzonU2l6ZScsJ3RhYmxlLmFjdGlvbnMnOidBY3Rpb25zJywKJ2FjdGlvbnMubGlzdGVuJzonTGlzdGVuJywnYWN0aW9ucy5saXN0ZW5TZWVrJzonTGlzdGVuIC8gc2VlayBhdWRpbycsJ2FjdGlvbnMuZG93bmxvYWQnOidEb3dubG9hZCcsJ2FjdGlvbnMub3BlbkZvbGRlcic6J09wZW4gZm9sZGVyJywnYWN0aW9ucy52aWV3TG9ncyc6J1ZpZXcgbG9ncycsJ2FjdGlvbnMuZGVsZXRlJzonRGVsZXRlJywnYWN0aW9ucy5xdWl0JzonUXVpdCcsJ2FjdGlvbnMuYmFja0Rhc2hib2FyZCc6J0JhY2sgdG8gZGFzaGJvYXJkJywKJ2pvYi50cmFja2luZyc6J0pvYiB0cmFja2luZycsJ2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnOidHUFUgYXVkaW8gc2VwYXJhdGlvbicsJ2pvYi5zdGFydGluZyc6J1N0YXJ0aW5nJywnam9iLnBlbmRpbmcnOidQZW5kaW5nJywnam9iLnJ1bm5pbmcnOidSdW5uaW5nJywnam9iLmRvbmUnOidEb25lJywnam9iLmVycm9yJzonRXJyb3InLCdqb2IuY29tcGxldGVkJzonQ29tcGxldGVkJywnam9iLndyaXRpbmdTdGVtcyc6J1dyaXRpbmcgc3RlbXMnLCdqb2IubW9kZWxMb2FkZWQnOidNb2RlbCBsb2FkZWQnLCdqb2IubG9hZGluZ01vZGVsJzonTG9hZGluZyAvIGRvd25sb2FkaW5nIG1vZGVsJywnam9iLmxpdmVTeW5jSW5pdCc6J0xpdmUgc3luYyBpbml0aWFsaXplZC4nLCdqb2IubGFzdFN5bmNQcmVmaXgnOidMYXN0IHN5bmNocm9uaXphdGlvbiBWMy4xOicsJ2pvYi5zeW5jV2FpdGluZyc6J0xpdmUgc3luYyBwZW5kaW5nLi4uJywnam9iLmxpdmVFcnJvclByZWZpeCc6J0xpdmUgZXJyb3IgVjMuMSAjJywnam9iLmxpdmVMb2cnOidMaXZlIGxvZycsJ2pvYi5sb2dXYWl0aW5nJzonV2FpdGluZyBmb3IgbG9nLi4uJywnam9iLm5vR2VuZXJhdGVkRmlsZSc6J05vIGdlbmVyYXRlZCBmaWxlIGRldGVjdGVkIGZvciB0aGlzIGpvYi4nLAonbWl4LnBsYXlTZWxlY3Rpb24nOidQbGF5IHNlbGVjdGlvbicsJ21peC5ub1N0ZW1TZWxlY3RlZCc6J05vIHN0ZW0gc2VsZWN0ZWQnLCdtaXguc3RlbXNTZWxlY3RlZCc6J3N0ZW0ocykgc2VsZWN0ZWQnLCdtaXguc3RlbXNQbGF5aW5nJzonc3RlbShzKSBwbGF5aW5nIGluIHN5bmMnLCdtaXguc2VsZWN0U3RlbVRvUGxheSc6J1NlbGVjdCBhdCBsZWFzdCBvbmUgc3RlbSB0byBwbGF5LicsJ21peC5wbGF5YmFja1BhdXNlZCc6J1BsYXliYWNrIHBhdXNlZCcsJ21peC5wbGF5YmFja1N0b3BwZWQnOidQbGF5YmFjayBzdG9wcGVkJywKJ3N0ZW1zLmluc3RydW1lbnRhbCc6J0luc3RydW1lbnRhbCcsJ3N0ZW1zLnZvY2Fscyc6J1ZvY2FscycsJ3N0ZW1zLm90aGVyJzonT3RoZXInLCdzdGVtcy5kcnVtcyc6J0RydW1zJywnc3RlbXMuYmFzcyc6J0Jhc3MnLAoncm9sZXMubXVzaWNXaXRob3V0Vm9jYWxzJzonTXVzaWMgd2l0aG91dCB2b2NhbHMnLCdyb2xlcy5pc29sYXRlZFZvY2Fscyc6J0lzb2xhdGVkIHZvY2FscycsJ3JvbGVzLm90aGVyQ29tcGxlbWVudCc6J090aGVyIC8gY29tcGxlbWVudCcsJ3JvbGVzLmRydW1zJzonRHJ1bXMnLCdyb2xlcy5iYXNzJzonQmFzcycsCidhZHZpY2Uua2FyYW9rZSc6J0thcmFva2UgLyBiYWNraW5nIHRyYWNrIHZlcnNpb24sIGlkZWFsIGZvciBzaW5naW5nIG9yIHJlbWl4aW5nLicsJ2FkdmljZS5hY2FwZWxsYSc6J01haW4gdHJhY2s6IGxpc3RlbiBmaXJzdCB0byByZWNvdmVyIHRoZSBhY2FwZWxsYS4nLCdhZHZpY2Uub3RoZXInOidFdmVyeXRoaW5nIHRoYXQgaXMgbm90IHRoZSBtYWluIHN0ZW06IGluc3RydW1lbnRzLCBhbWJpZW5jZSwgcmVzaWR1ZS4nLCdhZHZpY2UuZHJ1bXMnOidSaHl0aG0gc3RlbTogdXNlZnVsIGZvciByZW1peCwgZ3Jvb3ZlLCB0ZW1wbyBvciBjbGVhbnVwLicsJ2FkdmljZS5iYXNzJzonSXNvbGF0ZWQgYmFzcyBsaW5lOiB1c2VmdWwgZm9yIG1peCwgcmVtaXggb3IgbXVzaWNhbCBhbmFseXNpcy4nLAonY29uZmlybXMubW92ZUZpbGVUb1RyYXNoJzonTW92ZSB0aGlzIGZpbGUgdG8gdHJhc2g/JywnY29uZmlybXMubW92ZUZpbGVzVG9UcmFzaCc6J01vdmUgc2VsZWN0ZWQgZmlsZShzKSB0byB0cmFzaD8nLCdjb25maXJtcy5kZWxldGVKb2JzJzonRGVsZXRlIHNlbGVjdGVkIGpvYihzKT8nLAonYWxlcnRzLm5vRmlsZVNlbGVjdGVkJzonTm8gZmlsZSBzZWxlY3RlZC4nLCdhbGVydHMubm9Kb2JTZWxlY3RlZCc6J05vIGpvYiBzZWxlY3RlZC4nCn0sCmZyOnsKJ2FwcC50aXRsZSc6J01VU0lDIEFJIExvY2FsIFN0dWRpbycsJ2FwcC5zdWJ0aXRsZSc6J1N0dWRpbyBsb2NhbCBkZSBzw6lwYXJhdGlvbiBtdXNpY2FsZSA6IHN0ZW1zLCDDqWNvdXRlIHN5bmNocm9uaXPDqWUsIHN1aXZpIGxpdmUgZXQgd29ya2Zsb3cgcHJvcHJlLicsCidncHUuY29tcGF0aWJsZSc6J0NvbXBhdGlibGUgR1BVJywnZ3B1LmN1ZGFEZXRlY3RlZCc6J0NVREEgZMOpdGVjdMOpJywnZ3B1LmxpdmVVcGRhdGVkJzonR1BVIGxpdmUgbWlzIMOgIGpvdXInLCdncHUubGl2ZUFjdGl2ZSc6J0dQVSBsaXZlIGFjdGlmJywnZ3B1LmxpdmVVbmF2YWlsYWJsZSc6J0dQVSBsaXZlIGluZGlzcG9uaWJsZScsJ2dwdS5saXZlSHR0cEVycm9yJzonRXJyZXVyIEhUVFAgR1BVIGxpdmUnLCdncHUubGl2ZUludmFsaWQnOidSw6lwb25zZSBHUFUgbGl2ZSBpbnZhbGlkZScsCidmb3JtLnNlcGFyYXRlRmlsZSc6J1PDqXBhcmVyIHVuIGZpY2hpZXInLCdmb3JtLmF1ZGlvRmlsZSc6J0ZpY2hpZXIgYXVkaW8nLCdmb3JtLmNob29zZUZpbGUnOidDaG9pc2lyIHVuIGZpY2hpZXInLCdmb3JtLm5vRmlsZVNlbGVjdGVkJzonQXVjdW4gZmljaGllciBzw6lsZWN0aW9ubsOpJywnZm9ybS5wcmVzZXQnOidQcmVzZXQnLCdmb3JtLnN0YXJ0U2VwYXJhdGlvbic6J0xhbmNlciBsYSBzw6lwYXJhdGlvbicsJ2Zvcm0uam9iU3RhcnRzJzonTGUgam9iIGTDqW1hcnJlIGVuIGFycmnDqHJlLXBsYW4gYXZlYyBwYWdlIGRlIHN1aXZpLicsCidqb2JzLnJlY2VudCc6J0pvYnMgcsOpY2VudHMnLCdqb2JzLm5vbmUnOidBdWN1biBqb2IgcsOpY2VudC4nLCdqb2JzLmRlbGV0ZVNlbGVjdGVkJzonU3VwcHJpbWVyIGxlcyBqb2JzIHPDqWxlY3Rpb25uw6lzJywnam9icy5kZWxldGVUaGlzUHJvamVjdCc6J1N1cHByaW1lciBjZSBwcm9qZXQnLAonb3V0cHV0cy5nZW5lcmF0ZWQnOidTb3J0aWVzIGfDqW7DqXLDqWVzJywnb3V0cHV0cy5ub25lJzonQXVjdW5lIHNvcnRpZSBwb3VyIGxlIG1vbWVudC4nLCdvdXRwdXRzLnNlbGVjdEFsbCc6J1RvdXQgc8OpbGVjdGlvbm5lcicsJ291dHB1dHMuZGVzZWxlY3RBbGwnOidUb3V0IGTDqXPDqWxlY3Rpb25uZXInLCdvdXRwdXRzLmRlbGV0ZVNlbGVjdGlvbic6J1N1cHByaW1lciBsYSBzw6lsZWN0aW9uJywKJ3RhYmxlLmZpbGUnOidGaWNoaWVyJywndGFibGUuc3RlbSc6J1N0ZW0nLCd0YWJsZS5yb2xlJzonUsO0bGUnLCd0YWJsZS50aXAnOidDb25zZWlsJywndGFibGUuc2l6ZSc6J1RhaWxsZScsJ3RhYmxlLmFjdGlvbnMnOidBY3Rpb25zJywKJ2FjdGlvbnMubGlzdGVuJzonw4ljb3V0ZXInLCdhY3Rpb25zLmxpc3RlblNlZWsnOifDiWNvdXRlciAvIGF2YW5jZXIgZGFucyBs4oCZYXVkaW8nLCdhY3Rpb25zLmRvd25sb2FkJzonVMOpbMOpY2hhcmdlcicsJ2FjdGlvbnMub3BlbkZvbGRlcic6J091dnJpciBkb3NzaWVyJywnYWN0aW9ucy52aWV3TG9ncyc6J1ZvaXIgbG9ncycsJ2FjdGlvbnMuZGVsZXRlJzonU3VwcHJpbWVyJywnYWN0aW9ucy5xdWl0JzonUXVpdHRlcicsJ2FjdGlvbnMuYmFja0Rhc2hib2FyZCc6J1JldG91ciBkYXNoYm9hcmQnLAonam9iLnRyYWNraW5nJzonU3VpdmkgZHUgam9iJywnam9iLmF1ZGlvU2VwYXJhdGlvbkdwdSc6J1PDqXBhcmF0aW9uIGF1ZGlvIEdQVScsJ2pvYi5zdGFydGluZyc6J0TDqW1hcnJhZ2UnLCdqb2IucGVuZGluZyc6J0VuIGF0dGVudGUnLCdqb2IucnVubmluZyc6J0VuIGNvdXJzJywnam9iLmRvbmUnOidUZXJtaW7DqScsJ2pvYi5lcnJvcic6J0VycmV1cicsJ2pvYi5jb21wbGV0ZWQnOidUZXJtaW7DqScsJ2pvYi53cml0aW5nU3RlbXMnOifDiWNyaXR1cmUgZGVzIHN0ZW1zJywnam9iLm1vZGVsTG9hZGVkJzonTW9kw6hsZSBjaGFyZ8OpJywnam9iLmxvYWRpbmdNb2RlbCc6J0NoYXJnZW1lbnQgLyB0w6lsw6ljaGFyZ2VtZW50IG1vZMOobGUnLCdqb2IubGl2ZVN5bmNJbml0JzonU3luY2hyb25pc2F0aW9uIGxpdmUgaW5pdGlhbGlzw6llLicsJ2pvYi5sYXN0U3luY1ByZWZpeCc6J0Rlcm5pw6hyZSBzeW5jaHJvbmlzYXRpb24gVjMuMSA6Jywnam9iLnN5bmNXYWl0aW5nJzonU3luY2hyb25pc2F0aW9uIGxpdmUgZW4gYXR0ZW50ZS4uLicsJ2pvYi5saXZlRXJyb3JQcmVmaXgnOidFcnJldXIgbGl2ZSBWMy4xICMnLCdqb2IubGl2ZUxvZyc6J0xvZyBsaXZlJywnam9iLmxvZ1dhaXRpbmcnOidMb2cgZW4gYXR0ZW50ZS4uLicsJ2pvYi5ub0dlbmVyYXRlZEZpbGUnOidBdWN1biBmaWNoaWVyIGfDqW7DqXLDqSBkw6l0ZWN0w6kgcG91ciBjZSBqb2IuJywKJ21peC5wbGF5U2VsZWN0aW9uJzonTGlyZSBsYSBzw6lsZWN0aW9uJywnbWl4Lm5vU3RlbVNlbGVjdGVkJzonQXVjdW4gc3RlbSBzw6lsZWN0aW9ubsOpJywnbWl4LnN0ZW1zU2VsZWN0ZWQnOidzdGVtKHMpIHPDqWxlY3Rpb25uw6kocyknLCdtaXguc3RlbXNQbGF5aW5nJzonc3RlbShzKSBlbiBsZWN0dXJlIHN5bmNocm9uaXPDqWUnLCdtaXguc2VsZWN0U3RlbVRvUGxheSc6J1PDqWxlY3Rpb25uZSBhdSBtb2lucyB1biBzdGVtIMOgIGxpcmUuJywnbWl4LnBsYXliYWNrUGF1c2VkJzonTGVjdHVyZSBlbiBwYXVzZScsJ21peC5wbGF5YmFja1N0b3BwZWQnOidMZWN0dXJlIGFycsOqdMOpZScsCidzdGVtcy5pbnN0cnVtZW50YWwnOidJbnN0cnVtZW50YWwnLCdzdGVtcy52b2NhbHMnOidWb2l4Jywnc3RlbXMub3RoZXInOidBdXRyZScsJ3N0ZW1zLmRydW1zJzonQmF0dGVyaWUnLCdzdGVtcy5iYXNzJzonQmFzc2UnLAoncm9sZXMubXVzaWNXaXRob3V0Vm9jYWxzJzonTXVzaXF1ZSBzYW5zIHZvaXgnLCdyb2xlcy5pc29sYXRlZFZvY2Fscyc6J1ZvaXggaXNvbMOpZScsJ3JvbGVzLm90aGVyQ29tcGxlbWVudCc6J1Jlc3RlIC8gY29tcGzDqW1lbnQnLCdyb2xlcy5kcnVtcyc6J0JhdHRlcmllJywncm9sZXMuYmFzcyc6J0Jhc3NlJywKJ2FkdmljZS5rYXJhb2tlJzonVmVyc2lvbiBrYXJhb2vDqSAvIGJhY2tpbmcgdHJhY2ssIGlkw6lhbGUgcG91ciBjaGFudGVyIG91IHJlbWl4ZXIuJywnYWR2aWNlLmFjYXBlbGxhJzonUGlzdGUgcHJpbmNpcGFsZSA6IMOgIMOpY291dGVyIGVuIHByaW9yaXTDqSBwb3VyIHLDqWN1cMOpcmVyIGzigJlhY2FwZWxsYS4nLCdhZHZpY2Uub3RoZXInOidUb3V0IGNlIHF1aSBu4oCZZXN0IHBhcyBsZSBzdGVtIHByaW5jaXBhbCA6IGluc3RydW1lbnRzLCBhbWJpYW5jZSwgcsOpc2lkdXMuJywnYWR2aWNlLmRydW1zJzonU3RlbSByeXRobWlxdWUgOiB1dGlsZSBwb3VyIHJlbWl4LCBncm9vdmUsIHRlbXBvIG91IG5ldHRveWFnZS4nLCdhZHZpY2UuYmFzcyc6J0xpZ25lIGJhc3NlIGlzb2zDqWUgOiB1dGlsZSBwb3VyIG1peCwgcmVtaXggb3UgYW5hbHlzZSBtdXNpY2FsZS4nLAonY29uZmlybXMubW92ZUZpbGVUb1RyYXNoJzonRMOpcGxhY2VyIGNlIGZpY2hpZXIgdmVycyBsYSBjb3JiZWlsbGUgPycsJ2NvbmZpcm1zLm1vdmVGaWxlc1RvVHJhc2gnOidEw6lwbGFjZXIgbGVzIGZpY2hpZXJzIHPDqWxlY3Rpb25uw6lzIHZlcnMgbGEgY29yYmVpbGxlID8nLCdjb25maXJtcy5kZWxldGVKb2JzJzonU3VwcHJpbWVyIGxlcyBqb2JzIHPDqWxlY3Rpb25uw6lzID8nLAonYWxlcnRzLm5vRmlsZVNlbGVjdGVkJzonQXVjdW4gZmljaGllciBzw6lsZWN0aW9ubsOpLicsJ2FsZXJ0cy5ub0pvYlNlbGVjdGVkJzonQXVjdW4gam9iIHPDqWxlY3Rpb25uw6kuJwp9LApoZTp7CidhcHAudGl0bGUnOidNVVNJQyBBSSDXodeY15XXk9eZ15Ug157Xp9eV157XmScsJ2FwcC5zdWJ0aXRsZSc6J9eQ15XXnNek158g157Xp9eV157XmSDXnNeU16TXqNeT16og157XldeW15nXp9eUOiDXoteo15XXpteZ150sINeU15DXlteg15Qg157XodeV16DXm9eo16DXqiwg157Xoten15Eg15fXmSDXldeW16jXmdee16og16LXkdeV15PXlCDXoNen15nXmdeULicsCidncHUuY29tcGF0aWJsZSc6J0dQVSDXqteV15DXnScsJ2dwdS5jdWRhRGV0ZWN0ZWQnOidDVURBINeW15XXlNeUJywnZ3B1LmxpdmVVcGRhdGVkJzonR1BVINeX15kg16LXldeT15vXnycsJ2dwdS5saXZlQWN0aXZlJzonR1BVINeX15kg16TXoteZ15wnLCdncHUubGl2ZVVuYXZhaWxhYmxlJzonR1BVINeX15kg15zXkCDXltee15nXnycsJ2dwdS5saXZlSHR0cEVycm9yJzon16nXkteZ15DXqiBIVFRQINeRLUdQVSDXl9eZJywnZ3B1LmxpdmVJbnZhbGlkJzon16rXkteV15HXlCDXnNeQINeq16fXmdeg15Qg154tR1BVINeX15knLAonZm9ybS5zZXBhcmF0ZUZpbGUnOifXlNek16jXk9eqINen15XXkdelJywnZm9ybS5hdWRpb0ZpbGUnOifXp9eV15HXpSDXkNeV15PXmdeVJywnZm9ybS5jaG9vc2VGaWxlJzon15HXl9eZ16jXqiDXp9eV15HXpScsJ2Zvcm0ubm9GaWxlU2VsZWN0ZWQnOifXnNeQINeg15HXl9eoINen15XXkdelJywnZm9ybS5wcmVzZXQnOidQcmVzZXQnLCdmb3JtLnN0YXJ0U2VwYXJhdGlvbic6J9eU16rXl9ecINeU16TXqNeT15QnLCdmb3JtLmpvYlN0YXJ0cyc6J9eU157XqdeZ157XlCDXnteq15fXmdec15Qg15HXqNen16Ig16LXnSDXk9ejINee16LXp9eRLicsCidqb2JzLnJlY2VudCc6J9ee16nXmdee15XXqiDXkNeX16jXldeg15XXqicsJ2pvYnMubm9uZSc6J9eQ15nXnyDXntep15nXnteUINeQ15fXqNeV16DXlC4nLCdqb2JzLmRlbGV0ZVNlbGVjdGVkJzon157Xl9enINee16nXmdee15XXqiDXoNeR15fXqNeV16onLCdqb2JzLmRlbGV0ZVRoaXNQcm9qZWN0Jzon157Xl9enINek16jXldeZ16fXmCDXlteUJywKJ291dHB1dHMuZ2VuZXJhdGVkJzon16TXnNeY15nXnSDXqdeg15XXpteo15UnLCdvdXRwdXRzLm5vbmUnOifXkNeZ158g16TXnNeYINeb16jXkteiLicsJ291dHB1dHMuc2VsZWN0QWxsJzon15HXl9eoINeU15vXnCcsJ291dHB1dHMuZGVzZWxlY3RBbGwnOifXkdeY15wg15HXl9eZ16jXlCcsJ291dHB1dHMuZGVsZXRlU2VsZWN0aW9uJzon157Xl9enINeR15fXmdeo15QnLAondGFibGUuZmlsZSc6J9en15XXkdelJywndGFibGUuc3RlbSc6J1N0ZW0nLCd0YWJsZS5yb2xlJzon16rXpNen15nXkycsJ3RhYmxlLnRpcCc6J9eY15nXpCcsJ3RhYmxlLnNpemUnOifXkteV15PXnCcsJ3RhYmxlLmFjdGlvbnMnOifXpNei15XXnNeV16onLAonYWN0aW9ucy5saXN0ZW4nOifXlNeQ15bXoNeUJywnYWN0aW9ucy5saXN0ZW5TZWVrJzon15TXkNeW16DXlCAvINeT15nXnNeV15Ig15HXkNeV15PXmdeVJywnYWN0aW9ucy5kb3dubG9hZCc6J9eU15XXqNeT15QnLCdhY3Rpb25zLm9wZW5Gb2xkZXInOifXpNeq15cg16rXmden15nXmdeUJywnYWN0aW9ucy52aWV3TG9ncyc6J9eU16bXkiDXnNeV15LXmdedJywnYWN0aW9ucy5kZWxldGUnOifXnteX16cnLCdhY3Rpb25zLnF1aXQnOifXmdem15nXkNeUJywnYWN0aW9ucy5iYWNrRGFzaGJvYXJkJzon15fXlteo15Qg15zXk9ep15HXldeo15MnLAonam9iLnRyYWNraW5nJzon157Xoten15Eg157XqdeZ157XlCcsJ2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnOifXlNek16jXk9eqINeQ15XXk9eZ15UgR1BVJywnam9iLnN0YXJ0aW5nJzon157XqteX15nXnCcsJ2pvYi5wZW5kaW5nJzon15HXlNee16rXoNeUJywnam9iLnJ1bm5pbmcnOifXqNelJywnam9iLmRvbmUnOifXlNeV16nXnNedJywnam9iLmVycm9yJzon16nXkteZ15DXlCcsJ2pvYi5jb21wbGV0ZWQnOifXlNeV16nXnNedJywnam9iLndyaXRpbmdTdGVtcyc6J9eb15XXqteRIHN0ZW1zJywnam9iLm1vZGVsTG9hZGVkJzon15TXnteV15PXnCDXoNeY16LXnycsJ2pvYi5sb2FkaW5nTW9kZWwnOifXmNei15nXoNeUIC8g15TXldeo15PXqiDXnteV15PXnCcsJ2pvYi5saXZlU3luY0luaXQnOifXodeg15vXqNeV158g15fXmSDXkNeV16rXl9ecLicsJ2pvYi5sYXN0U3luY1ByZWZpeCc6J9eh16DXm9eo15XXnyDXkNeX16jXldefIFYzLjE6Jywnam9iLnN5bmNXYWl0aW5nJzon16HXoNeb16jXldefINeX15kg15HXlNee16rXoNeULi4uJywnam9iLmxpdmVFcnJvclByZWZpeCc6J9ep15LXmdeQ15Qg15fXmdeUIFYzLjEgIycsJ2pvYi5saXZlTG9nJzon15zXldeSINeX15knLCdqb2IubG9nV2FpdGluZyc6J9ee157XqteZ158g15zXnNeV15IuLi4nLCdqb2Iubm9HZW5lcmF0ZWRGaWxlJzon15zXkCDXlteV15TXlCDXp9eV15HXpSDXqdeg15XXpteoINei15HXldeoINee16nXmdee15Qg15bXlS4nLAonbWl4LnBsYXlTZWxlY3Rpb24nOifXoNeS158g15HXl9eZ16jXlCcsJ21peC5ub1N0ZW1TZWxlY3RlZCc6J9ec15Ag16DXkdeX16ggc3RlbScsJ21peC5zdGVtc1NlbGVjdGVkJzonc3RlbShzKSDXoNeR15fXqNeVJywnbWl4LnN0ZW1zUGxheWluZyc6J3N0ZW0ocykg157Xqteg15LXoNeZ150g15HXodeg15vXqNeV158nLCdtaXguc2VsZWN0U3RlbVRvUGxheSc6J9eR15fXqCDXnNek15fXldeqIHN0ZW0g15DXl9eTINec16DXmdeS15XXny4nLCdtaXgucGxheWJhY2tQYXVzZWQnOifXlNeU16nXntei15Qg157Xldep15TXmdeqJywnbWl4LnBsYXliYWNrU3RvcHBlZCc6J9eU15TXqdee16LXlCDXoNei16bXqNeUJywKJ3N0ZW1zLmluc3RydW1lbnRhbCc6J9eQ15nXoNeh15jXqNeV157XoNeY15zXmScsJ3N0ZW1zLnZvY2Fscyc6J9ep15nXqNeUJywnc3RlbXMub3RoZXInOifXkNeX16gnLCdzdGVtcy5kcnVtcyc6J9eq15XXpNeZ150nLCdzdGVtcy5iYXNzJzon15HXoScsCidyb2xlcy5tdXNpY1dpdGhvdXRWb2NhbHMnOifXnteV15bXmden15Qg15zXnNeQINep15nXqNeUJywncm9sZXMuaXNvbGF0ZWRWb2NhbHMnOifXqdeZ16jXlCDXnteR15XXk9eT16onLCdyb2xlcy5vdGhlckNvbXBsZW1lbnQnOifXqdeQ16ggLyDXlNep15zXnteUJywncm9sZXMuZHJ1bXMnOifXqteV16TXmdedJywncm9sZXMuYmFzcyc6J9eR16EnLAonYWR2aWNlLmthcmFva2UnOifXkteo16HXqiDXp9eo15nXlden15kgLyDXpNec15nXmdeR16csINeQ15nXk9eZ15DXnNeZ16og15zXqdeZ16jXlCDXkNeVINec16jXnteZ16fXoS4nLCdhZHZpY2UuYWNhcGVsbGEnOifXoteo15XXpSDXqNeQ16nXmTog15zXlNeQ15bXmdefINen15XXk9edINeb15PXmSDXnNep15fXlteoINeQ16og15TXkNen16TXnNeULicsJ2FkdmljZS5vdGhlcic6J9eb15wg157XlCDXqdeQ15nXoNeVINeULXN0ZW0g15TXqNeQ16nXmTog15vXnNeZ150sINeQ15XXldeZ16jXlCwg16nXkNeo15nXldeqLicsJ2FkdmljZS5kcnVtcyc6J1N0ZW0g16fXpteR15k6INep15nXnteV16nXmSDXnNeo157Xmden16EsINeS16jXldeRLCDXmNee16TXlSDXkNeVINeg15nXp9eV15kuJywnYWR2aWNlLmJhc3MnOifXp9eVINeR16Eg157XkdeV15PXkzog16nXmdee15XXqdeZINec157Xmden16EsINeo157Xmden16Eg15DXlSDXoNeZ16rXldeXINee15XXlteZ16fXnNeZLicsCidjb25maXJtcy5tb3ZlRmlsZVRvVHJhc2gnOifXnNeU16LXkdeZ16gg15DXqiDXlNen15XXkdelINeU15bXlCDXnNek15c/JywnY29uZmlybXMubW92ZUZpbGVzVG9UcmFzaCc6J9ec15TXoteR15nXqCDXkNeqINeU16fXkdem15nXnSDXqdeg15HXl9eo15Ug15zXpNeXPycsJ2NvbmZpcm1zLmRlbGV0ZUpvYnMnOifXnNee15fXldenINeQ16og15TXntep15nXnteV16og16nXoNeR15fXqNeVPycsCidhbGVydHMubm9GaWxlU2VsZWN0ZWQnOifXnNeQINeg15HXl9eoINen15XXkdelLicsJ2FsZXJ0cy5ub0pvYlNlbGVjdGVkJzon15zXkCDXoNeR15fXqNeUINee16nXmdee15QuJwp9LAplczp7CidhcHAudGl0bGUnOidNVVNJQyBBSSBFc3R1ZGlvIGxvY2FsJywnYXBwLnN1YnRpdGxlJzonRXN0dWRpbyBsb2NhbCBkZSBzZXBhcmFjacOzbiBtdXNpY2FsOiBzdGVtcywgZXNjdWNoYSBzaW5jcm9uaXphZGEsIHNlZ3VpbWllbnRvIGVuIHZpdm8geSBmbHVqbyBsaW1waW8uJywKJ2dwdS5jb21wYXRpYmxlJzonR1BVIGNvbXBhdGlibGUnLCdncHUuY3VkYURldGVjdGVkJzonQ1VEQSBkZXRlY3RhZG8nLCdncHUubGl2ZVVwZGF0ZWQnOidHUFUgZW4gdml2byBhY3R1YWxpemFkbycsJ2dwdS5saXZlQWN0aXZlJzonR1BVIGVuIHZpdm8gYWN0aXZvJywnZ3B1LmxpdmVVbmF2YWlsYWJsZSc6J0dQVSBlbiB2aXZvIG5vIGRpc3BvbmlibGUnLCdncHUubGl2ZUh0dHBFcnJvcic6J0Vycm9yIEhUVFAgR1BVIGVuIHZpdm8nLCdncHUubGl2ZUludmFsaWQnOidSZXNwdWVzdGEgR1BVIGVuIHZpdm8gaW52w6FsaWRhJywKJ2Zvcm0uc2VwYXJhdGVGaWxlJzonU2VwYXJhciB1biBhcmNoaXZvJywnZm9ybS5hdWRpb0ZpbGUnOidBcmNoaXZvIGRlIGF1ZGlvJywnZm9ybS5jaG9vc2VGaWxlJzonRWxlZ2lyIGFyY2hpdm8nLCdmb3JtLm5vRmlsZVNlbGVjdGVkJzonTmluZ8O6biBhcmNoaXZvIHNlbGVjY2lvbmFkbycsJ2Zvcm0ucHJlc2V0JzonUHJlc2V0JywnZm9ybS5zdGFydFNlcGFyYXRpb24nOidJbmljaWFyIHNlcGFyYWNpw7NuJywnZm9ybS5qb2JTdGFydHMnOidFbCBqb2Igc2UgaW5pY2lhIGVuIHNlZ3VuZG8gcGxhbm8gY29uIHDDoWdpbmEgZGUgc2VndWltaWVudG8uJywKJ2pvYnMucmVjZW50JzonSm9icyByZWNpZW50ZXMnLCdqb2JzLm5vbmUnOidObyBoYXkgam9icyByZWNpZW50ZXMuJywnam9icy5kZWxldGVTZWxlY3RlZCc6J0VsaW1pbmFyIGpvYnMgc2VsZWNjaW9uYWRvcycsJ2pvYnMuZGVsZXRlVGhpc1Byb2plY3QnOidFbGltaW5hciBlc3RlIHByb3llY3RvJywKJ291dHB1dHMuZ2VuZXJhdGVkJzonU2FsaWRhcyBnZW5lcmFkYXMnLCdvdXRwdXRzLm5vbmUnOidTaW4gc2FsaWRhIHBvciBhaG9yYS4nLCdvdXRwdXRzLnNlbGVjdEFsbCc6J1NlbGVjY2lvbmFyIHRvZG8nLCdvdXRwdXRzLmRlc2VsZWN0QWxsJzonRGVzZWxlY2Npb25hciB0b2RvJywnb3V0cHV0cy5kZWxldGVTZWxlY3Rpb24nOidFbGltaW5hciBzZWxlY2Npw7NuJywKJ3RhYmxlLmZpbGUnOidBcmNoaXZvJywndGFibGUuc3RlbSc6J1N0ZW0nLCd0YWJsZS5yb2xlJzonUm9sJywndGFibGUudGlwJzonQ29uc2VqbycsJ3RhYmxlLnNpemUnOidUYW1hw7FvJywndGFibGUuYWN0aW9ucyc6J0FjY2lvbmVzJywKJ2FjdGlvbnMubGlzdGVuJzonRXNjdWNoYXInLCdhY3Rpb25zLmxpc3RlblNlZWsnOidFc2N1Y2hhciAvIGF2YW56YXIgYXVkaW8nLCdhY3Rpb25zLmRvd25sb2FkJzonRGVzY2FyZ2FyJywnYWN0aW9ucy5vcGVuRm9sZGVyJzonQWJyaXIgY2FycGV0YScsJ2FjdGlvbnMudmlld0xvZ3MnOidWZXIgbG9ncycsJ2FjdGlvbnMuZGVsZXRlJzonRWxpbWluYXInLCdhY3Rpb25zLnF1aXQnOidTYWxpcicsJ2FjdGlvbnMuYmFja0Rhc2hib2FyZCc6J1ZvbHZlciBhbCBkYXNoYm9hcmQnLAonam9iLnRyYWNraW5nJzonU2VndWltaWVudG8gZGVsIGpvYicsJ2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnOidTZXBhcmFjacOzbiBkZSBhdWRpbyBHUFUnLCdqb2Iuc3RhcnRpbmcnOidJbmljaWFuZG8nLCdqb2IucGVuZGluZyc6J0VuIGVzcGVyYScsJ2pvYi5ydW5uaW5nJzonRW4gZWplY3VjacOzbicsJ2pvYi5kb25lJzonVGVybWluYWRvJywnam9iLmVycm9yJzonRXJyb3InLCdqb2IuY29tcGxldGVkJzonQ29tcGxldGFkbycsJ2pvYi53cml0aW5nU3RlbXMnOidFc2NyaWJpZW5kbyBzdGVtcycsJ2pvYi5tb2RlbExvYWRlZCc6J01vZGVsbyBjYXJnYWRvJywnam9iLmxvYWRpbmdNb2RlbCc6J0NhcmdhbmRvIC8gZGVzY2FyZ2FuZG8gbW9kZWxvJywnam9iLmxpdmVTeW5jSW5pdCc6J1NpbmNyb25pemFjacOzbiBlbiB2aXZvIGluaWNpYWxpemFkYS4nLCdqb2IubGFzdFN5bmNQcmVmaXgnOifDmmx0aW1hIHNpbmNyb25pemFjacOzbiBWMy4xOicsJ2pvYi5zeW5jV2FpdGluZyc6J1NpbmNyb25pemFjacOzbiBlbiB2aXZvIHBlbmRpZW50ZS4uLicsJ2pvYi5saXZlRXJyb3JQcmVmaXgnOidFcnJvciBlbiB2aXZvIFYzLjEgIycsJ2pvYi5saXZlTG9nJzonTG9nIGVuIHZpdm8nLCdqb2IubG9nV2FpdGluZyc6J0VzcGVyYW5kbyBsb2cuLi4nLCdqb2Iubm9HZW5lcmF0ZWRGaWxlJzonTm8gc2UgZGV0ZWN0w7MgbmluZ8O6biBhcmNoaXZvIGdlbmVyYWRvIHBhcmEgZXN0ZSBqb2IuJywKJ21peC5wbGF5U2VsZWN0aW9uJzonUmVwcm9kdWNpciBzZWxlY2Npw7NuJywnbWl4Lm5vU3RlbVNlbGVjdGVkJzonTmluZ8O6biBzdGVtIHNlbGVjY2lvbmFkbycsJ21peC5zdGVtc1NlbGVjdGVkJzonc3RlbShzKSBzZWxlY2Npb25hZG9zJywnbWl4LnN0ZW1zUGxheWluZyc6J3N0ZW0ocykgZW4gcmVwcm9kdWNjacOzbiBzaW5jcm9uaXphZGEnLCdtaXguc2VsZWN0U3RlbVRvUGxheSc6J1NlbGVjY2lvbmEgYWwgbWVub3MgdW4gc3RlbSBwYXJhIHJlcHJvZHVjaXIuJywnbWl4LnBsYXliYWNrUGF1c2VkJzonUmVwcm9kdWNjacOzbiBlbiBwYXVzYScsJ21peC5wbGF5YmFja1N0b3BwZWQnOidSZXByb2R1Y2Npw7NuIGRldGVuaWRhJywKJ3N0ZW1zLmluc3RydW1lbnRhbCc6J0luc3RydW1lbnRhbCcsJ3N0ZW1zLnZvY2Fscyc6J1ZvY2VzJywnc3RlbXMub3RoZXInOidPdHJvJywnc3RlbXMuZHJ1bXMnOidCYXRlcsOtYScsJ3N0ZW1zLmJhc3MnOidCYWpvJywKJ3JvbGVzLm11c2ljV2l0aG91dFZvY2Fscyc6J03DunNpY2Egc2luIHZvY2VzJywncm9sZXMuaXNvbGF0ZWRWb2NhbHMnOidWb2NlcyBhaXNsYWRhcycsJ3JvbGVzLm90aGVyQ29tcGxlbWVudCc6J1Jlc3RvIC8gY29tcGxlbWVudG8nLCdyb2xlcy5kcnVtcyc6J0JhdGVyw61hJywncm9sZXMuYmFzcyc6J0Jham8nLAonYWR2aWNlLmthcmFva2UnOidWZXJzacOzbiBrYXJhb2tlIC8gYmFja2luZyB0cmFjaywgaWRlYWwgcGFyYSBjYW50YXIgbyByZW1lemNsYXIuJywnYWR2aWNlLmFjYXBlbGxhJzonUGlzdGEgcHJpbmNpcGFsOiBlc2N1Y2hhciBwcmltZXJvIHBhcmEgcmVjdXBlcmFyIGxhIGFjYXBlbGxhLicsJ2FkdmljZS5vdGhlcic6J1RvZG8gbG8gcXVlIG5vIGVzIGVsIHN0ZW0gcHJpbmNpcGFsOiBpbnN0cnVtZW50b3MsIGFtYmllbnRlLCByZXNpZHVvcy4nLCdhZHZpY2UuZHJ1bXMnOidTdGVtIHLDrXRtaWNvOiDDunRpbCBwYXJhIHJlbWl4LCBncm9vdmUsIHRlbXBvIG8gbGltcGllemEuJywnYWR2aWNlLmJhc3MnOidMw61uZWEgZGUgYmFqbyBhaXNsYWRhOiDDunRpbCBwYXJhIG1lemNsYSwgcmVtaXggbyBhbsOhbGlzaXMgbXVzaWNhbC4nLAonY29uZmlybXMubW92ZUZpbGVUb1RyYXNoJzonwr9Nb3ZlciBlc3RlIGFyY2hpdm8gYSBsYSBwYXBlbGVyYT8nLCdjb25maXJtcy5tb3ZlRmlsZXNUb1RyYXNoJzonwr9Nb3ZlciBsb3MgYXJjaGl2b3Mgc2VsZWNjaW9uYWRvcyBhIGxhIHBhcGVsZXJhPycsJ2NvbmZpcm1zLmRlbGV0ZUpvYnMnOifCv0VsaW1pbmFyIGxvcyBqb2JzIHNlbGVjY2lvbmFkb3M/JywKJ2FsZXJ0cy5ub0ZpbGVTZWxlY3RlZCc6J05pbmfDum4gYXJjaGl2byBzZWxlY2Npb25hZG8uJywnYWxlcnRzLm5vSm9iU2VsZWN0ZWQnOidOaW5nw7puIGpvYiBzZWxlY2Npb25hZG8uJwp9LApkZTp7CidhcHAudGl0bGUnOidNVVNJQyBBSSBMb2thbGVzIFN0dWRpbycsJ2FwcC5zdWJ0aXRsZSc6J0xva2FsZXMgU3R1ZGlvIGbDvHIgTXVzaWt0cmVubnVuZzogU3RlbXMsIHN5bmNocm9uZXMgQWJow7ZyZW4sIExpdmUtVHJhY2tpbmcgdW5kIHNhdWJlcmVyIFdvcmtmbG93LicsCidncHUuY29tcGF0aWJsZSc6J0tvbXBhdGlibGUgR1BVJywnZ3B1LmN1ZGFEZXRlY3RlZCc6J0NVREEgZXJrYW5udCcsJ2dwdS5saXZlVXBkYXRlZCc6J0dQVSBsaXZlIGFrdHVhbGlzaWVydCcsJ2dwdS5saXZlQWN0aXZlJzonR1BVIGxpdmUgYWt0aXYnLCdncHUubGl2ZVVuYXZhaWxhYmxlJzonR1BVIGxpdmUgbmljaHQgdmVyZsO8Z2JhcicsJ2dwdS5saXZlSHR0cEVycm9yJzonR1BVIGxpdmUgSFRUUC1GZWhsZXInLCdncHUubGl2ZUludmFsaWQnOidVbmfDvGx0aWdlIEdQVS1saXZlLUFudHdvcnQnLAonZm9ybS5zZXBhcmF0ZUZpbGUnOidEYXRlaSB0cmVubmVuJywnZm9ybS5hdWRpb0ZpbGUnOidBdWRpb2RhdGVpJywnZm9ybS5jaG9vc2VGaWxlJzonRGF0ZWkgYXVzd8OkaGxlbicsJ2Zvcm0ubm9GaWxlU2VsZWN0ZWQnOidLZWluZSBEYXRlaSBhdXNnZXfDpGhsdCcsJ2Zvcm0ucHJlc2V0JzonUHJlc2V0JywnZm9ybS5zdGFydFNlcGFyYXRpb24nOidUcmVubnVuZyBzdGFydGVuJywnZm9ybS5qb2JTdGFydHMnOidEZXIgSm9iIHN0YXJ0ZXQgaW0gSGludGVyZ3J1bmQgbWl0IFRyYWNraW5nLVNlaXRlLicsCidqb2JzLnJlY2VudCc6J0FrdHVlbGxlIEpvYnMnLCdqb2JzLm5vbmUnOidLZWluZSBha3R1ZWxsZW4gSm9icy4nLCdqb2JzLmRlbGV0ZVNlbGVjdGVkJzonQXVzZ2V3w6RobHRlIEpvYnMgbMO2c2NoZW4nLCdqb2JzLmRlbGV0ZVRoaXNQcm9qZWN0JzonRGllc2VzIFByb2pla3QgbMO2c2NoZW4nLAonb3V0cHV0cy5nZW5lcmF0ZWQnOidFcnpldWd0ZSBBdXNnYWJlbicsJ291dHB1dHMubm9uZSc6J05vY2gga2VpbmUgQXVzZ2FiZS4nLCdvdXRwdXRzLnNlbGVjdEFsbCc6J0FsbGUgYXVzd8OkaGxlbicsJ291dHB1dHMuZGVzZWxlY3RBbGwnOidBbGxlIGFid8OkaGxlbicsJ291dHB1dHMuZGVsZXRlU2VsZWN0aW9uJzonQXVzd2FobCBsw7ZzY2hlbicsCid0YWJsZS5maWxlJzonRGF0ZWknLCd0YWJsZS5zdGVtJzonU3RlbScsJ3RhYmxlLnJvbGUnOidSb2xsZScsJ3RhYmxlLnRpcCc6J1RpcHAnLCd0YWJsZS5zaXplJzonR3LDtsOfZScsJ3RhYmxlLmFjdGlvbnMnOidBa3Rpb25lbicsCidhY3Rpb25zLmxpc3Rlbic6J0FuaMO2cmVuJywnYWN0aW9ucy5saXN0ZW5TZWVrJzonQW5ow7ZyZW4gLyBpbSBBdWRpbyBzcHJpbmdlbicsJ2FjdGlvbnMuZG93bmxvYWQnOidIZXJ1bnRlcmxhZGVuJywnYWN0aW9ucy5vcGVuRm9sZGVyJzonT3JkbmVyIMO2ZmZuZW4nLCdhY3Rpb25zLnZpZXdMb2dzJzonTG9ncyBhbnplaWdlbicsJ2FjdGlvbnMuZGVsZXRlJzonTMO2c2NoZW4nLCdhY3Rpb25zLnF1aXQnOidCZWVuZGVuJywnYWN0aW9ucy5iYWNrRGFzaGJvYXJkJzonWnVyw7xjayB6dW0gRGFzaGJvYXJkJywKJ2pvYi50cmFja2luZyc6J0pvYi1UcmFja2luZycsJ2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnOidHUFUtQXVkaW90cmVubnVuZycsJ2pvYi5zdGFydGluZyc6J1N0YXJ0Jywnam9iLnBlbmRpbmcnOidXYXJ0ZW5kJywnam9iLnJ1bm5pbmcnOidMw6R1ZnQnLCdqb2IuZG9uZSc6J0ZlcnRpZycsJ2pvYi5lcnJvcic6J0ZlaGxlcicsJ2pvYi5jb21wbGV0ZWQnOidBYmdlc2NobG9zc2VuJywnam9iLndyaXRpbmdTdGVtcyc6J1N0ZW1zIHdlcmRlbiBnZXNjaHJpZWJlbicsJ2pvYi5tb2RlbExvYWRlZCc6J01vZGVsbCBnZWxhZGVuJywnam9iLmxvYWRpbmdNb2RlbCc6J01vZGVsbCBsYWRlbiAvIGhlcnVudGVybGFkZW4nLCdqb2IubGl2ZVN5bmNJbml0JzonTGl2ZS1TeW5jaHJvbmlzaWVydW5nIGluaXRpYWxpc2llcnQuJywnam9iLmxhc3RTeW5jUHJlZml4JzonTGV0enRlIFN5bmNocm9uaXNpZXJ1bmcgVjMuMTonLCdqb2Iuc3luY1dhaXRpbmcnOidMaXZlLVN5bmNocm9uaXNpZXJ1bmcgd2FydGV0Li4uJywnam9iLmxpdmVFcnJvclByZWZpeCc6J0xpdmUtRmVobGVyIFYzLjEgIycsJ2pvYi5saXZlTG9nJzonTGl2ZS1Mb2cnLCdqb2IubG9nV2FpdGluZyc6J1dhcnRlIGF1ZiBMb2cuLi4nLCdqb2Iubm9HZW5lcmF0ZWRGaWxlJzonS2VpbmUgZXJ6ZXVndGUgRGF0ZWkgZsO8ciBkaWVzZW4gSm9iIGVya2FubnQuJywKJ21peC5wbGF5U2VsZWN0aW9uJzonQXVzd2FobCBhYnNwaWVsZW4nLCdtaXgubm9TdGVtU2VsZWN0ZWQnOidLZWluIFN0ZW0gYXVzZ2V3w6RobHQnLCdtaXguc3RlbXNTZWxlY3RlZCc6J1N0ZW0ocykgYXVzZ2V3w6RobHQnLCdtaXguc3RlbXNQbGF5aW5nJzonU3RlbShzKSBzeW5jaHJvbiB3aWVkZXJnZWdlYmVuJywnbWl4LnNlbGVjdFN0ZW1Ub1BsYXknOidXw6RobGUgbWluZGVzdGVucyBlaW5lbiBTdGVtIHp1bSBBYnNwaWVsZW4uJywnbWl4LnBsYXliYWNrUGF1c2VkJzonV2llZGVyZ2FiZSBwYXVzaWVydCcsJ21peC5wbGF5YmFja1N0b3BwZWQnOidXaWVkZXJnYWJlIGdlc3RvcHB0JywKJ3N0ZW1zLmluc3RydW1lbnRhbCc6J0luc3RydW1lbnRhbCcsJ3N0ZW1zLnZvY2Fscyc6J0dlc2FuZycsJ3N0ZW1zLm90aGVyJzonQW5kZXJlJywnc3RlbXMuZHJ1bXMnOidTY2hsYWd6ZXVnJywnc3RlbXMuYmFzcyc6J0Jhc3MnLAoncm9sZXMubXVzaWNXaXRob3V0Vm9jYWxzJzonTXVzaWsgb2huZSBHZXNhbmcnLCdyb2xlcy5pc29sYXRlZFZvY2Fscyc6J0lzb2xpZXJ0ZSBWb2NhbHMnLCdyb2xlcy5vdGhlckNvbXBsZW1lbnQnOidSZXN0ZSAvIEVyZ8Okbnp1bmcnLCdyb2xlcy5kcnVtcyc6J1NjaGxhZ3pldWcnLCdyb2xlcy5iYXNzJzonQmFzcycsCidhZHZpY2Uua2FyYW9rZSc6J0thcmFva2UtL0JhY2tpbmctVHJhY2stVmVyc2lvbiwgaWRlYWwgenVtIFNpbmdlbiBvZGVyIFJlbWl4ZW4uJywnYWR2aWNlLmFjYXBlbGxhJzonSGF1cHRzcHVyOiB6dWVyc3QgYW5ow7ZyZW4sIHVtIGRpZSBBY2FwZWxsYSB6dSBleHRyYWhpZXJlbi4nLCdhZHZpY2Uub3RoZXInOidBbGxlcywgd2FzIG5pY2h0IGRlciBIYXVwdC1TdGVtIGlzdDogSW5zdHJ1bWVudGUsIEF0bW9zcGjDpHJlLCBSZXN0ZS4nLCdhZHZpY2UuZHJ1bXMnOidSaHl0aG11cy1TdGVtOiBuw7x0emxpY2ggZsO8ciBSZW1peCwgR3Jvb3ZlLCBUZW1wbyBvZGVyIEJlcmVpbmlndW5nLicsJ2FkdmljZS5iYXNzJzonSXNvbGllcnRlIEJhc3NsaW5pZTogbsO8dHpsaWNoIGbDvHIgTWl4LCBSZW1peCBvZGVyIG11c2lrYWxpc2NoZSBBbmFseXNlLicsCidjb25maXJtcy5tb3ZlRmlsZVRvVHJhc2gnOidEaWVzZSBEYXRlaSBpbiBkZW4gUGFwaWVya29yYiB2ZXJzY2hpZWJlbj8nLCdjb25maXJtcy5tb3ZlRmlsZXNUb1RyYXNoJzonQXVzZ2V3w6RobHRlIERhdGVpZW4gaW4gZGVuIFBhcGllcmtvcmIgdmVyc2NoaWViZW4/JywnY29uZmlybXMuZGVsZXRlSm9icyc6J0F1c2dld8OkaGx0ZSBKb2JzIGzDtnNjaGVuPycsCidhbGVydHMubm9GaWxlU2VsZWN0ZWQnOidLZWluZSBEYXRlaSBhdXNnZXfDpGhsdC4nLCdhbGVydHMubm9Kb2JTZWxlY3RlZCc6J0tlaW4gSm9iIGF1c2dld8OkaGx0LicKfSwKaXQ6ewonYXBwLnRpdGxlJzonTVVTSUMgQUkgU3R1ZGlvIGxvY2FsZScsJ2FwcC5zdWJ0aXRsZSc6J1N0dWRpbyBsb2NhbGUgcGVyIHNlcGFyYXppb25lIG11c2ljYWxlOiBzdGVtLCBhc2NvbHRvIHNpbmNyb25penphdG8sIG1vbml0b3JhZ2dpbyBsaXZlIGUgd29ya2Zsb3cgcHVsaXRvLicsCidncHUuY29tcGF0aWJsZSc6J0dQVSBjb21wYXRpYmlsZScsJ2dwdS5jdWRhRGV0ZWN0ZWQnOidDVURBIHJpbGV2YXRvJywnZ3B1LmxpdmVVcGRhdGVkJzonR1BVIGxpdmUgYWdnaW9ybmF0YScsJ2dwdS5saXZlQWN0aXZlJzonR1BVIGxpdmUgYXR0aXZhJywnZ3B1LmxpdmVVbmF2YWlsYWJsZSc6J0dQVSBsaXZlIG5vbiBkaXNwb25pYmlsZScsJ2dwdS5saXZlSHR0cEVycm9yJzonRXJyb3JlIEhUVFAgR1BVIGxpdmUnLCdncHUubGl2ZUludmFsaWQnOidSaXNwb3N0YSBHUFUgbGl2ZSBub24gdmFsaWRhJywKJ2Zvcm0uc2VwYXJhdGVGaWxlJzonU2VwYXJhcmUgdW4gZmlsZScsJ2Zvcm0uYXVkaW9GaWxlJzonRmlsZSBhdWRpbycsJ2Zvcm0uY2hvb3NlRmlsZSc6J1NjZWdsaSBmaWxlJywnZm9ybS5ub0ZpbGVTZWxlY3RlZCc6J05lc3N1biBmaWxlIHNlbGV6aW9uYXRvJywnZm9ybS5wcmVzZXQnOidQcmVzZXQnLCdmb3JtLnN0YXJ0U2VwYXJhdGlvbic6J0F2dmlhIHNlcGFyYXppb25lJywnZm9ybS5qb2JTdGFydHMnOidJbCBqb2IgcGFydGUgaW4gYmFja2dyb3VuZCBjb24gcGFnaW5hIGRpIG1vbml0b3JhZ2dpby4nLAonam9icy5yZWNlbnQnOidKb2IgcmVjZW50aScsJ2pvYnMubm9uZSc6J05lc3N1biBqb2IgcmVjZW50ZS4nLCdqb2JzLmRlbGV0ZVNlbGVjdGVkJzonRWxpbWluYSBqb2Igc2VsZXppb25hdGknLCdqb2JzLmRlbGV0ZVRoaXNQcm9qZWN0JzonRWxpbWluYSBxdWVzdG8gcHJvZ2V0dG8nLAonb3V0cHV0cy5nZW5lcmF0ZWQnOidPdXRwdXQgZ2VuZXJhdGknLCdvdXRwdXRzLm5vbmUnOidOZXNzdW4gb3V0cHV0IHBlciBvcmEuJywnb3V0cHV0cy5zZWxlY3RBbGwnOidTZWxlemlvbmEgdHV0dG8nLCdvdXRwdXRzLmRlc2VsZWN0QWxsJzonRGVzZWxlemlvbmEgdHV0dG8nLCdvdXRwdXRzLmRlbGV0ZVNlbGVjdGlvbic6J0VsaW1pbmEgc2VsZXppb25lJywKJ3RhYmxlLmZpbGUnOidGaWxlJywndGFibGUuc3RlbSc6J1N0ZW0nLCd0YWJsZS5yb2xlJzonUnVvbG8nLCd0YWJsZS50aXAnOidDb25zaWdsaW8nLCd0YWJsZS5zaXplJzonRGltZW5zaW9uZScsJ3RhYmxlLmFjdGlvbnMnOidBemlvbmknLAonYWN0aW9ucy5saXN0ZW4nOidBc2NvbHRhJywnYWN0aW9ucy5saXN0ZW5TZWVrJzonQXNjb2x0YSAvIGF2YW56YSBhdWRpbycsJ2FjdGlvbnMuZG93bmxvYWQnOidTY2FyaWNhJywnYWN0aW9ucy5vcGVuRm9sZGVyJzonQXByaSBjYXJ0ZWxsYScsJ2FjdGlvbnMudmlld0xvZ3MnOidWZWRpIGxvZycsJ2FjdGlvbnMuZGVsZXRlJzonRWxpbWluYScsJ2FjdGlvbnMucXVpdCc6J0VzY2knLCdhY3Rpb25zLmJhY2tEYXNoYm9hcmQnOidUb3JuYSBhbGxhIGRhc2hib2FyZCcsCidqb2IudHJhY2tpbmcnOidNb25pdG9yYWdnaW8gam9iJywnam9iLmF1ZGlvU2VwYXJhdGlvbkdwdSc6J1NlcGFyYXppb25lIGF1ZGlvIEdQVScsJ2pvYi5zdGFydGluZyc6J0F2dmlvJywnam9iLnBlbmRpbmcnOidJbiBhdHRlc2EnLCdqb2IucnVubmluZyc6J0luIGVzZWN1emlvbmUnLCdqb2IuZG9uZSc6J0NvbXBsZXRhdG8nLCdqb2IuZXJyb3InOidFcnJvcmUnLCdqb2IuY29tcGxldGVkJzonQ29tcGxldGF0bycsJ2pvYi53cml0aW5nU3RlbXMnOidTY3JpdHR1cmEgZGVnbGkgc3RlbScsJ2pvYi5tb2RlbExvYWRlZCc6J01vZGVsbG8gY2FyaWNhdG8nLCdqb2IubG9hZGluZ01vZGVsJzonQ2FyaWNhbWVudG8gLyBkb3dubG9hZCBtb2RlbGxvJywnam9iLmxpdmVTeW5jSW5pdCc6J1NpbmNyb25penphemlvbmUgbGl2ZSBpbml6aWFsaXp6YXRhLicsJ2pvYi5sYXN0U3luY1ByZWZpeCc6J1VsdGltYSBzaW5jcm9uaXp6YXppb25lIFYzLjE6Jywnam9iLnN5bmNXYWl0aW5nJzonU2luY3Jvbml6emF6aW9uZSBsaXZlIGluIGF0dGVzYS4uLicsJ2pvYi5saXZlRXJyb3JQcmVmaXgnOidFcnJvcmUgbGl2ZSBWMy4xICMnLCdqb2IubGl2ZUxvZyc6J0xvZyBsaXZlJywnam9iLmxvZ1dhaXRpbmcnOidMb2cgaW4gYXR0ZXNhLi4uJywnam9iLm5vR2VuZXJhdGVkRmlsZSc6J05lc3N1biBmaWxlIGdlbmVyYXRvIHJpbGV2YXRvIHBlciBxdWVzdG8gam9iLicsCidtaXgucGxheVNlbGVjdGlvbic6J1JpcHJvZHVjaSBzZWxlemlvbmUnLCdtaXgubm9TdGVtU2VsZWN0ZWQnOidOZXNzdW5vIHN0ZW0gc2VsZXppb25hdG8nLCdtaXguc3RlbXNTZWxlY3RlZCc6J3N0ZW0gc2VsZXppb25hdGknLCdtaXguc3RlbXNQbGF5aW5nJzonc3RlbSBpbiByaXByb2R1emlvbmUgc2luY3Jvbml6emF0YScsJ21peC5zZWxlY3RTdGVtVG9QbGF5JzonU2VsZXppb25hIGFsbWVubyB1bm8gc3RlbSBkYSByaXByb2R1cnJlLicsJ21peC5wbGF5YmFja1BhdXNlZCc6J1JpcHJvZHV6aW9uZSBpbiBwYXVzYScsJ21peC5wbGF5YmFja1N0b3BwZWQnOidSaXByb2R1emlvbmUgZmVybWF0YScsCidzdGVtcy5pbnN0cnVtZW50YWwnOidTdHJ1bWVudGFsZScsJ3N0ZW1zLnZvY2Fscyc6J1ZvY2UnLCdzdGVtcy5vdGhlcic6J0FsdHJvJywnc3RlbXMuZHJ1bXMnOidCYXR0ZXJpYScsJ3N0ZW1zLmJhc3MnOidCYXNzbycsCidyb2xlcy5tdXNpY1dpdGhvdXRWb2NhbHMnOidNdXNpY2Egc2VuemEgdm9jZScsJ3JvbGVzLmlzb2xhdGVkVm9jYWxzJzonVm9jZSBpc29sYXRhJywncm9sZXMub3RoZXJDb21wbGVtZW50JzonUmVzdG8gLyBjb21wbGVtZW50bycsJ3JvbGVzLmRydW1zJzonQmF0dGVyaWEnLCdyb2xlcy5iYXNzJzonQmFzc28nLAonYWR2aWNlLmthcmFva2UnOidWZXJzaW9uZSBrYXJhb2tlIC8gYmFja2luZyB0cmFjaywgaWRlYWxlIHBlciBjYW50YXJlIG8gcmVtaXhhcmUuJywnYWR2aWNlLmFjYXBlbGxhJzonVHJhY2NpYSBwcmluY2lwYWxlOiBhc2NvbHRhIHByaW1hIHBlciByZWN1cGVyYXJlIGzigJlhY2FwZWxsYS4nLCdhZHZpY2Uub3RoZXInOidUdXR0byBjacOyIGNoZSBub24gw6ggbG8gc3RlbSBwcmluY2lwYWxlOiBzdHJ1bWVudGksIGFtYmllbnRlLCByZXNpZHVpLicsJ2FkdmljZS5kcnVtcyc6J1N0ZW0gcml0bWljbzogdXRpbGUgcGVyIHJlbWl4LCBncm9vdmUsIHRlbXBvIG8gcHVsaXppYS4nLCdhZHZpY2UuYmFzcyc6J0xpbmVhIGRpIGJhc3NvIGlzb2xhdGE6IHV0aWxlIHBlciBtaXgsIHJlbWl4IG8gYW5hbGlzaSBtdXNpY2FsZS4nLAonY29uZmlybXMubW92ZUZpbGVUb1RyYXNoJzonU3Bvc3RhcmUgcXVlc3RvIGZpbGUgbmVsIGNlc3Rpbm8/JywnY29uZmlybXMubW92ZUZpbGVzVG9UcmFzaCc6J1Nwb3N0YXJlIGkgZmlsZSBzZWxlemlvbmF0aSBuZWwgY2VzdGlubz8nLCdjb25maXJtcy5kZWxldGVKb2JzJzonRWxpbWluYXJlIGkgam9iIHNlbGV6aW9uYXRpPycsCidhbGVydHMubm9GaWxlU2VsZWN0ZWQnOidOZXNzdW4gZmlsZSBzZWxlemlvbmF0by4nLCdhbGVydHMubm9Kb2JTZWxlY3RlZCc6J05lc3N1biBqb2Igc2VsZXppb25hdG8uJwp9LApwdDp7CidhcHAudGl0bGUnOidNVVNJQyBBSSBFc3TDumRpbyBsb2NhbCcsJ2FwcC5zdWJ0aXRsZSc6J0VzdMO6ZGlvIGxvY2FsIGRlIHNlcGFyYcOnw6NvIG11c2ljYWw6IHN0ZW1zLCBlc2N1dGEgc2luY3Jvbml6YWRhLCBhY29tcGFuaGFtZW50byBhbyB2aXZvIGUgZmx1eG8gbGltcG8uJywKJ2dwdS5jb21wYXRpYmxlJzonR1BVIGNvbXBhdMOtdmVsJywnZ3B1LmN1ZGFEZXRlY3RlZCc6J0NVREEgZGV0ZWN0YWRvJywnZ3B1LmxpdmVVcGRhdGVkJzonR1BVIGFvIHZpdm8gYXR1YWxpemFkbycsJ2dwdS5saXZlQWN0aXZlJzonR1BVIGFvIHZpdm8gYXRpdm8nLCdncHUubGl2ZVVuYXZhaWxhYmxlJzonR1BVIGFvIHZpdm8gaW5kaXNwb27DrXZlbCcsJ2dwdS5saXZlSHR0cEVycm9yJzonRXJybyBIVFRQIEdQVSBhbyB2aXZvJywnZ3B1LmxpdmVJbnZhbGlkJzonUmVzcG9zdGEgR1BVIGFvIHZpdm8gaW52w6FsaWRhJywKJ2Zvcm0uc2VwYXJhdGVGaWxlJzonU2VwYXJhciB1bSBhcnF1aXZvJywnZm9ybS5hdWRpb0ZpbGUnOidBcnF1aXZvIGRlIMOhdWRpbycsJ2Zvcm0uY2hvb3NlRmlsZSc6J0VzY29saGVyIGFycXVpdm8nLCdmb3JtLm5vRmlsZVNlbGVjdGVkJzonTmVuaHVtIGFycXVpdm8gc2VsZWNpb25hZG8nLCdmb3JtLnByZXNldCc6J1ByZXNldCcsJ2Zvcm0uc3RhcnRTZXBhcmF0aW9uJzonSW5pY2lhciBzZXBhcmHDp8OjbycsJ2Zvcm0uam9iU3RhcnRzJzonTyBqb2IgaW5pY2lhIGVtIHNlZ3VuZG8gcGxhbm8gY29tIHDDoWdpbmEgZGUgYWNvbXBhbmhhbWVudG8uJywKJ2pvYnMucmVjZW50JzonSm9icyByZWNlbnRlcycsJ2pvYnMubm9uZSc6J05lbmh1bSBqb2IgcmVjZW50ZS4nLCdqb2JzLmRlbGV0ZVNlbGVjdGVkJzonRXhjbHVpciBqb2JzIHNlbGVjaW9uYWRvcycsJ2pvYnMuZGVsZXRlVGhpc1Byb2plY3QnOidFeGNsdWlyIGVzdGUgcHJvamV0bycsCidvdXRwdXRzLmdlbmVyYXRlZCc6J1Nhw61kYXMgZ2VyYWRhcycsJ291dHB1dHMubm9uZSc6J05lbmh1bWEgc2HDrWRhIHBvciBlbnF1YW50by4nLCdvdXRwdXRzLnNlbGVjdEFsbCc6J1NlbGVjaW9uYXIgdHVkbycsJ291dHB1dHMuZGVzZWxlY3RBbGwnOidEZXNtYXJjYXIgdHVkbycsJ291dHB1dHMuZGVsZXRlU2VsZWN0aW9uJzonRXhjbHVpciBzZWxlw6fDo28nLAondGFibGUuZmlsZSc6J0FycXVpdm8nLCd0YWJsZS5zdGVtJzonU3RlbScsJ3RhYmxlLnJvbGUnOidGdW7Dp8OjbycsJ3RhYmxlLnRpcCc6J0RpY2EnLCd0YWJsZS5zaXplJzonVGFtYW5obycsJ3RhYmxlLmFjdGlvbnMnOidBw6fDtWVzJywKJ2FjdGlvbnMubGlzdGVuJzonT3V2aXInLCdhY3Rpb25zLmxpc3RlblNlZWsnOidPdXZpciAvIGF2YW7Dp2FyIG5vIMOhdWRpbycsJ2FjdGlvbnMuZG93bmxvYWQnOidCYWl4YXInLCdhY3Rpb25zLm9wZW5Gb2xkZXInOidBYnJpciBwYXN0YScsJ2FjdGlvbnMudmlld0xvZ3MnOidWZXIgbG9ncycsJ2FjdGlvbnMuZGVsZXRlJzonRXhjbHVpcicsJ2FjdGlvbnMucXVpdCc6J1NhaXInLCdhY3Rpb25zLmJhY2tEYXNoYm9hcmQnOidWb2x0YXIgYW8gZGFzaGJvYXJkJywKJ2pvYi50cmFja2luZyc6J0Fjb21wYW5oYW1lbnRvIGRvIGpvYicsJ2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnOidTZXBhcmHDp8OjbyBkZSDDoXVkaW8gR1BVJywnam9iLnN0YXJ0aW5nJzonSW5pY2lhbmRvJywnam9iLnBlbmRpbmcnOidFbSBlc3BlcmEnLCdqb2IucnVubmluZyc6J0VtIGV4ZWN1w6fDo28nLCdqb2IuZG9uZSc6J0NvbmNsdcOtZG8nLCdqb2IuZXJyb3InOidFcnJvJywnam9iLmNvbXBsZXRlZCc6J0NvbmNsdcOtZG8nLCdqb2Iud3JpdGluZ1N0ZW1zJzonR3JhdmFuZG8gc3RlbXMnLCdqb2IubW9kZWxMb2FkZWQnOidNb2RlbG8gY2FycmVnYWRvJywnam9iLmxvYWRpbmdNb2RlbCc6J0NhcnJlZ2FuZG8gLyBiYWl4YW5kbyBtb2RlbG8nLCdqb2IubGl2ZVN5bmNJbml0JzonU2luY3Jvbml6YcOnw6NvIGFvIHZpdm8gaW5pY2lhbGl6YWRhLicsJ2pvYi5sYXN0U3luY1ByZWZpeCc6J8OabHRpbWEgc2luY3Jvbml6YcOnw6NvIFYzLjE6Jywnam9iLnN5bmNXYWl0aW5nJzonU2luY3Jvbml6YcOnw6NvIGFvIHZpdm8gZW0gZXNwZXJhLi4uJywnam9iLmxpdmVFcnJvclByZWZpeCc6J0Vycm8gYW8gdml2byBWMy4xICMnLCdqb2IubGl2ZUxvZyc6J0xvZyBhbyB2aXZvJywnam9iLmxvZ1dhaXRpbmcnOidBZ3VhcmRhbmRvIGxvZy4uLicsJ2pvYi5ub0dlbmVyYXRlZEZpbGUnOidOZW5odW0gYXJxdWl2byBnZXJhZG8gZGV0ZWN0YWRvIHBhcmEgZXN0ZSBqb2IuJywKJ21peC5wbGF5U2VsZWN0aW9uJzonUmVwcm9kdXppciBzZWxlw6fDo28nLCdtaXgubm9TdGVtU2VsZWN0ZWQnOidOZW5odW0gc3RlbSBzZWxlY2lvbmFkbycsJ21peC5zdGVtc1NlbGVjdGVkJzonc3RlbShzKSBzZWxlY2lvbmFkbyhzKScsJ21peC5zdGVtc1BsYXlpbmcnOidzdGVtKHMpIGVtIHJlcHJvZHXDp8OjbyBzaW5jcm9uaXphZGEnLCdtaXguc2VsZWN0U3RlbVRvUGxheSc6J1NlbGVjaW9uZSBwZWxvIG1lbm9zIHVtIHN0ZW0gcGFyYSByZXByb2R1emlyLicsJ21peC5wbGF5YmFja1BhdXNlZCc6J1JlcHJvZHXDp8OjbyBwYXVzYWRhJywnbWl4LnBsYXliYWNrU3RvcHBlZCc6J1JlcHJvZHXDp8OjbyBwYXJhZGEnLAonc3RlbXMuaW5zdHJ1bWVudGFsJzonSW5zdHJ1bWVudGFsJywnc3RlbXMudm9jYWxzJzonVm9jYWlzJywnc3RlbXMub3RoZXInOidPdXRybycsJ3N0ZW1zLmRydW1zJzonQmF0ZXJpYScsJ3N0ZW1zLmJhc3MnOidCYWl4bycsCidyb2xlcy5tdXNpY1dpdGhvdXRWb2NhbHMnOidNw7pzaWNhIHNlbSB2b2NhaXMnLCdyb2xlcy5pc29sYXRlZFZvY2Fscyc6J1ZvY2FpcyBpc29sYWRvcycsJ3JvbGVzLm90aGVyQ29tcGxlbWVudCc6J1Jlc3RhbnRlIC8gY29tcGxlbWVudG8nLCdyb2xlcy5kcnVtcyc6J0JhdGVyaWEnLCdyb2xlcy5iYXNzJzonQmFpeG8nLAonYWR2aWNlLmthcmFva2UnOidWZXJzw6NvIGthcmFva8OqIC8gYmFja2luZyB0cmFjaywgaWRlYWwgcGFyYSBjYW50YXIgb3UgcmVtaXhhci4nLCdhZHZpY2UuYWNhcGVsbGEnOidGYWl4YSBwcmluY2lwYWw6IG91dmlyIHByaW1laXJvIHBhcmEgcmVjdXBlcmFyIGEgYWNhcGVsbGEuJywnYWR2aWNlLm90aGVyJzonVHVkbyBxdWUgbsOjbyDDqSBvIHN0ZW0gcHJpbmNpcGFsOiBpbnN0cnVtZW50b3MsIGFtYmllbnRlLCByZXPDrWR1b3MuJywnYWR2aWNlLmRydW1zJzonU3RlbSByw610bWljbzogw7p0aWwgcGFyYSByZW1peCwgZ3Jvb3ZlLCB0ZW1wbyBvdSBsaW1wZXphLicsJ2FkdmljZS5iYXNzJzonTGluaGEgZGUgYmFpeG8gaXNvbGFkYTogw7p0aWwgcGFyYSBtaXgsIHJlbWl4IG91IGFuw6FsaXNlIG11c2ljYWwuJywKJ2NvbmZpcm1zLm1vdmVGaWxlVG9UcmFzaCc6J01vdmVyIGVzdGUgYXJxdWl2byBwYXJhIGEgbGl4ZWlyYT8nLCdjb25maXJtcy5tb3ZlRmlsZXNUb1RyYXNoJzonTW92ZXIgb3MgYXJxdWl2b3Mgc2VsZWNpb25hZG9zIHBhcmEgYSBsaXhlaXJhPycsJ2NvbmZpcm1zLmRlbGV0ZUpvYnMnOidFeGNsdWlyIG9zIGpvYnMgc2VsZWNpb25hZG9zPycsCidhbGVydHMubm9GaWxlU2VsZWN0ZWQnOidOZW5odW0gYXJxdWl2byBzZWxlY2lvbmFkby4nLCdhbGVydHMubm9Kb2JTZWxlY3RlZCc6J05lbmh1bSBqb2Igc2VsZWNpb25hZG8uJwp9LAphcjp7CidhcHAudGl0bGUnOifYp9iz2KrZiNiv2YrZiCBNVVNJQyBBSSDYp9mE2YXYrdmE2YonLCdhcHAuc3VidGl0bGUnOifYp9iz2KrZiNiv2YrZiCDZhdit2YTZiiDZhNmB2LXZhCDYp9mE2YXZiNiz2YrZgtmJOiDZhdiz2KfYsdin2KrYjCDYp9iz2KrZhdin2Lkg2YXYqtiy2KfZhdmG2Iwg2YXYqtin2KjYudipINmF2KjYp9i02LHYqSDZiNiz2YrYsSDYudmF2YQg2YbYuNmK2YEuJywKJ2dwdS5jb21wYXRpYmxlJzonR1BVINmF2KrZiNin2YHZgicsJ2dwdS5jdWRhRGV0ZWN0ZWQnOifYqtmFINin2YPYqti02KfZgSBDVURBJywnZ3B1LmxpdmVVcGRhdGVkJzon2KrZhSDYqtit2K/ZitirIEdQVSDYp9mE2YXYqNin2LTYsScsJ2dwdS5saXZlQWN0aXZlJzonR1BVINin2YTZhdio2KfYtNixINmG2LTYtycsJ2dwdS5saXZlVW5hdmFpbGFibGUnOidHUFUg2KfZhNmF2KjYp9i02LEg2LrZitixINmF2KrYp9itJywnZ3B1LmxpdmVIdHRwRXJyb3InOifYrti32KMgSFRUUCDZgdmKIEdQVSDYp9mE2YXYqNin2LTYsScsJ2dwdS5saXZlSW52YWxpZCc6J9in2LPYqtis2KfYqNipIEdQVSDYp9mE2YXYqNin2LTYsSDYutmK2LEg2LXYp9mE2K3YqScsCidmb3JtLnNlcGFyYXRlRmlsZSc6J9mB2LXZhCDZhdmE2YEnLCdmb3JtLmF1ZGlvRmlsZSc6J9mF2YTZgSDYtdmI2KrZiicsJ2Zvcm0uY2hvb3NlRmlsZSc6J9in2K7YqtmK2KfYsSDZhdmE2YEnLCdmb3JtLm5vRmlsZVNlbGVjdGVkJzon2YTZhSDZitiq2YUg2KfYrtiq2YrYp9ixINmF2YTZgScsJ2Zvcm0ucHJlc2V0JzonUHJlc2V0JywnZm9ybS5zdGFydFNlcGFyYXRpb24nOifYqNiv2KEg2KfZhNmB2LXZhCcsJ2Zvcm0uam9iU3RhcnRzJzon2KrYqNiv2KMg2KfZhNmF2YfZhdipINmB2Yog2KfZhNiu2YTZgdmK2Kkg2YXYuSDYtdmB2K3YqSDZhdiq2KfYqNi52KkuJywKJ2pvYnMucmVjZW50Jzon2KfZhNmF2YfYp9mFINin2YTYo9iu2YrYsdipJywnam9icy5ub25lJzon2YTYpyDYqtmI2KzYryDZhdmH2YXYqSDYrdiv2YrYq9ipLicsJ2pvYnMuZGVsZXRlU2VsZWN0ZWQnOifYrdiw2YEg2KfZhNmF2YfYp9mFINin2YTZhdit2K/Yr9ipJywnam9icy5kZWxldGVUaGlzUHJvamVjdCc6J9it2LDZgSDZh9iw2Kcg2KfZhNmF2LTYsdmI2LknLAonb3V0cHV0cy5nZW5lcmF0ZWQnOifYp9mE2YXYrtix2KzYp9iqINin2YTZhdmG2LTYo9ipJywnb3V0cHV0cy5ub25lJzon2YTYpyDYqtmI2KzYryDZhdiu2LHYrNin2Kog2K3YqtmJINin2YTYotmGLicsJ291dHB1dHMuc2VsZWN0QWxsJzon2KrYrdiv2YrYryDYp9mE2YPZhCcsJ291dHB1dHMuZGVzZWxlY3RBbGwnOifYpdmE2LrYp9ihINiq2K3Yr9mK2K8g2KfZhNmD2YQnLCdvdXRwdXRzLmRlbGV0ZVNlbGVjdGlvbic6J9it2LDZgSDYp9mE2KrYrdiv2YrYrycsCid0YWJsZS5maWxlJzon2YXZhNmBJywndGFibGUuc3RlbSc6J1N0ZW0nLCd0YWJsZS5yb2xlJzon2KfZhNiv2YjYsScsJ3RhYmxlLnRpcCc6J9mG2LXZitit2KknLCd0YWJsZS5zaXplJzon2KfZhNit2KzZhScsJ3RhYmxlLmFjdGlvbnMnOifYpdis2LHYp9ih2KfYqicsCidhY3Rpb25zLmxpc3Rlbic6J9in2LPYqtmF2KfYuScsJ2FjdGlvbnMubGlzdGVuU2Vlayc6J9in2LPYqtmF2KfYuSAvINiq2YLYr9mK2YUg2KfZhNi12YjYqicsJ2FjdGlvbnMuZG93bmxvYWQnOifYqtmG2LLZitmEJywnYWN0aW9ucy5vcGVuRm9sZGVyJzon2YHYqtitINin2YTZhdis2YTYrycsJ2FjdGlvbnMudmlld0xvZ3MnOifYudix2LYg2KfZhNiz2KzZhNin2KonLCdhY3Rpb25zLmRlbGV0ZSc6J9it2LDZgScsJ2FjdGlvbnMucXVpdCc6J9iu2LHZiNisJywnYWN0aW9ucy5iYWNrRGFzaGJvYXJkJzon2KfZhNi52YjYr9ipINil2YTZiSDZhNmI2K3YqSDYp9mE2KrYrdmD2YUnLAonam9iLnRyYWNraW5nJzon2YXYqtin2KjYudipINin2YTZhdmH2YXYqScsJ2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnOifZgdi12YQg2KfZhNi12YjYqiDYudio2LEgR1BVJywnam9iLnN0YXJ0aW5nJzon2KjYr9ihINin2YTYqti02LrZitmEJywnam9iLnBlbmRpbmcnOifZgdmKINin2YTYp9mG2KrYuNin2LEnLCdqb2IucnVubmluZyc6J9mC2YrYryDYp9mE2KrYtNi62YrZhCcsJ2pvYi5kb25lJzon2KrZhScsJ2pvYi5lcnJvcic6J9iu2LfYoycsJ2pvYi5jb21wbGV0ZWQnOifYp9mD2KrZhdmEJywnam9iLndyaXRpbmdTdGVtcyc6J9mD2KrYp9io2Kkg2KfZhNmF2LPYp9ix2KfYqicsJ2pvYi5tb2RlbExvYWRlZCc6J9iq2YUg2KrYrdmF2YrZhCDYp9mE2YbZhdmI2LDYrCcsJ2pvYi5sb2FkaW5nTW9kZWwnOifYqtit2YXZitmEIC8g2KrZhtiy2YrZhCDYp9mE2YbZhdmI2LDYrCcsJ2pvYi5saXZlU3luY0luaXQnOifYqtmF2Kog2KrZh9mK2KbYqSDYp9mE2YXYstin2YXZhtipINin2YTZhdio2KfYtNix2KkuJywnam9iLmxhc3RTeW5jUHJlZml4Jzon2KLYrtixINmF2LLYp9mF2YbYqSBWMy4xOicsJ2pvYi5zeW5jV2FpdGluZyc6J9in2YTZhdiy2KfZhdmG2Kkg2KfZhNmF2KjYp9i02LHYqSDZgdmKINin2YTYp9mG2KrYuNin2LEuLi4nLCdqb2IubGl2ZUVycm9yUHJlZml4Jzon2K7Yt9ijINmF2KjYp9i02LEgVjMuMSAjJywnam9iLmxpdmVMb2cnOifYs9is2YQg2YXYqNin2LTYsScsJ2pvYi5sb2dXYWl0aW5nJzon2KjYp9mG2KrYuNin2LEg2KfZhNiz2KzZhC4uLicsJ2pvYi5ub0dlbmVyYXRlZEZpbGUnOifZhNmFINmK2KrZhSDYp9mD2KrYtNin2YEg2KPZiiDZhdmE2YEg2KrZhSDYpdmG2LTYp9ik2Ycg2YTZh9iw2Ycg2KfZhNmF2YfZhdipLicsCidtaXgucGxheVNlbGVjdGlvbic6J9iq2LTYutmK2YQg2KfZhNiq2K3Yr9mK2K8nLCdtaXgubm9TdGVtU2VsZWN0ZWQnOifZhNmFINmK2KrZhSDYqtit2K/ZitivINij2Yogc3RlbScsJ21peC5zdGVtc1NlbGVjdGVkJzon2KrZhSDYqtit2K/ZitivIHN0ZW0nLCdtaXguc3RlbXNQbGF5aW5nJzon2KrYtNi62YrZhCBzdGVtINio2LTZg9mEINmF2KrYstin2YXZhicsJ21peC5zZWxlY3RTdGVtVG9QbGF5Jzon2K3Yr9ivIHN0ZW0g2YjYp9it2K/Zi9inINi52YTZiSDYp9mE2KPZgtmEINmE2YTYqti02LrZitmELicsJ21peC5wbGF5YmFja1BhdXNlZCc6J9iq2YUg2KXZitmC2KfZgSDYp9mE2KrYtNi62YrZhCDZhdik2YLYqtmL2KcnLCdtaXgucGxheWJhY2tTdG9wcGVkJzon2KrZhSDYpdmK2YLYp9mBINin2YTYqti02LrZitmEJywKJ3N0ZW1zLmluc3RydW1lbnRhbCc6J9mF2YjYs9mK2YLZiSDZgdmC2LcnLCdzdGVtcy52b2NhbHMnOifYutmG2KfYoScsJ3N0ZW1zLm90aGVyJzon2KLYrtixJywnc3RlbXMuZHJ1bXMnOifYt9io2YjZhCcsJ3N0ZW1zLmJhc3MnOifYqNin2LMnLAoncm9sZXMubXVzaWNXaXRob3V0Vm9jYWxzJzon2YXZiNiz2YrZgtmJINio2K/ZiNmGINi62YbYp9ihJywncm9sZXMuaXNvbGF0ZWRWb2NhbHMnOifYutmG2KfYoSDZhdi52LLZiNmEJywncm9sZXMub3RoZXJDb21wbGVtZW50Jzon2KjYp9mC2YogLyDYqtmD2YXZhNipJywncm9sZXMuZHJ1bXMnOifYt9io2YjZhCcsJ3JvbGVzLmJhc3MnOifYqNin2LMnLAonYWR2aWNlLmthcmFva2UnOifZhtiz2K7YqSDZg9in2LHZitmI2YPZiiAvINmF2LPYp9ixINiu2YTZgdmK2Iwg2YXYq9in2YTZitipINmE2YTYutmG2KfYoSDYo9mIINin2YTYsdmK2YXZg9izLicsJ2FkdmljZS5hY2FwZWxsYSc6J9in2YTZhdiz2KfYsSDYp9mE2LHYptmK2LPZijog2KfYs9iq2YXYuSDYo9mI2YTYp9mLINmE2KfYs9iq2K7Ysdin2Kwg2KfZhNij2YPYp9io2YrZhNinLicsJ2FkdmljZS5vdGhlcic6J9mD2YQg2YXYpyDZhNmK2LMg2KfZhNmF2LPYp9ixINin2YTYsdim2YrYs9mKOiDYotmE2KfYqtiMINij2KzZiNin2KHYjCDYqNmC2KfZitinLicsJ2FkdmljZS5kcnVtcyc6J9mF2LPYp9ixINil2YrZgtin2LnZijog2YXZgdmK2K8g2YTZhNix2YrZhdmD2LMg2KPZiCDYp9mE2KXZitmC2KfYuSDYo9mIINin2YTYqtmG2LjZitmBLicsJ2FkdmljZS5iYXNzJzon2K7YtyDYqNin2LMg2YXYudiy2YjZhDog2YXZgdmK2K8g2YTZhNmF2YPYsyDYo9mIINin2YTYsdmK2YXZg9izINij2Ygg2KfZhNiq2K3ZhNmK2YQg2KfZhNmF2YjYs9mK2YLZii4nLAonY29uZmlybXMubW92ZUZpbGVUb1RyYXNoJzon2YbZgtmEINmH2LDYpyDYp9mE2YXZhNmBINil2YTZiSDYs9mE2Kkg2KfZhNmF2YfZhdmE2KfYqtifJywnY29uZmlybXMubW92ZUZpbGVzVG9UcmFzaCc6J9mG2YLZhCDYp9mE2YXZhNmB2KfYqiDYp9mE2YXYrdiv2K/YqSDYpdmE2Ykg2LPZhNipINin2YTZhdmH2YXZhNin2KrYnycsJ2NvbmZpcm1zLmRlbGV0ZUpvYnMnOifYrdiw2YEg2KfZhNmF2YfYp9mFINin2YTZhdit2K/Yr9ip2J8nLAonYWxlcnRzLm5vRmlsZVNlbGVjdGVkJzon2YTZhSDZitiq2YUg2KfYrtiq2YrYp9ixINmF2YTZgS4nLCdhbGVydHMubm9Kb2JTZWxlY3RlZCc6J9mE2YUg2YrYqtmFINiq2K3Yr9mK2K8g2KPZiiDZhdmH2YXYqS4nCn0KfTsKCmNvbnN0IFBIUkFTRVMgPSB7CmpvYkxhdW5jaGVkOidqb2Iuc3RhcnRpbmcnLApub0ZpbGVTZWxlY3RlZDonYWxlcnRzLm5vRmlsZVNlbGVjdGVkJywKbW92ZUZpbGVzVG9UcmFzaDonY29uZmlybXMubW92ZUZpbGVzVG9UcmFzaCcsCm1vdmVGaWxlVG9UcmFzaDonY29uZmlybXMubW92ZUZpbGVUb1RyYXNoJywKbm9Kb2JTZWxlY3RlZDonYWxlcnRzLm5vSm9iU2VsZWN0ZWQnLApkZWxldGVKb2JzQ29uZmlybTonY29uZmlybXMuZGVsZXRlSm9icycsCmxpc3RlblNlZWs6J2FjdGlvbnMubGlzdGVuU2VlaycsCnN0ZW1zU2VsZWN0ZWQ6J21peC5zdGVtc1NlbGVjdGVkJywKbm9TdGVtU2VsZWN0ZWQ6J21peC5ub1N0ZW1TZWxlY3RlZCcsCnNlbGVjdFN0ZW1Ub1BsYXk6J21peC5zZWxlY3RTdGVtVG9QbGF5JywKc3RlbXNQbGF5aW5nOidtaXguc3RlbXNQbGF5aW5nJywKcGxheWJhY2tQYXVzZWQ6J21peC5wbGF5YmFja1BhdXNlZCcsCnBsYXliYWNrU3RvcHBlZDonbWl4LnBsYXliYWNrU3RvcHBlZCcsCm5vR2VuZXJhdGVkRmlsZTonam9iLm5vR2VuZXJhdGVkRmlsZScsCmdlbmVyYXRlZEZpbGVzOidvdXRwdXRzLmdlbmVyYXRlZCcsCmxhc3RTeW5jUHJlZml4Oidqb2IubGFzdFN5bmNQcmVmaXgnLApzeW5jV2FpdGluZzonam9iLnN5bmNXYWl0aW5nJywKbGl2ZUVycm9yUHJlZml4Oidqb2IubGl2ZUVycm9yUHJlZml4Jwp9OwoKY29uc3QgQUxJQVNFUyA9IHsKJ01VU0lDIEFJIExvY2FsIFN0dWRpbyc6J2FwcC50aXRsZScsCidTdHVkaW8gbG9jYWwgZGUgc8OpcGFyYXRpb24gbXVzaWNhbGUgOiBzdGVtcywgw6ljb3V0ZSBzeW5jaHJvbmlzw6llLCBzdWl2aSBsaXZlIGV0IHdvcmtmbG93IHByb3ByZS4nOidhcHAuc3VidGl0bGUnLAonTG9jYWwgbXVzaWMgc2VwYXJhdGlvbiBzdHVkaW86IHN0ZW1zLCBzeW5jaHJvbml6ZWQgbGlzdGVuaW5nLCBsaXZlIHRyYWNraW5nIGFuZCBjbGVhbiB3b3JrZmxvdy4nOidhcHAuc3VidGl0bGUnLAonQ29tcGF0aWJsZSBHUFUnOidncHUuY29tcGF0aWJsZScsCidDVURBIGTDqXRlY3TDqSc6J2dwdS5jdWRhRGV0ZWN0ZWQnLAonQ1VEQSBkZXRlY3RlZCc6J2dwdS5jdWRhRGV0ZWN0ZWQnLAonU8OpbGVjdGlvbiBtdWx0aXBsZSc6J291dHB1dHMuc2VsZWN0QWxsJywKJ1Byb2dyZXNzaW9uIGxpdmUnOidncHUubGl2ZVVwZGF0ZWQnLAonR1BVIGxpdmUgbWlzIMOgIGpvdXInOidncHUubGl2ZVVwZGF0ZWQnLAonR1BVIGxpdmUgYWN0aWYnOidncHUubGl2ZUFjdGl2ZScsCidHUFUgbGl2ZSA6IGVycmV1ciBIVFRQJzonZ3B1LmxpdmVIdHRwRXJyb3InLAonR1BVIGxpdmUgOiByw6lwb25zZSBpbnZhbGlkZSc6J2dwdS5saXZlSW52YWxpZCcsCidHUFUgbGl2ZSA6IGluZGlzcG9uaWJsZSc6J2dwdS5saXZlVW5hdmFpbGFibGUnLAonU8OpcGFyZXIgdW4gZmljaGllcic6J2Zvcm0uc2VwYXJhdGVGaWxlJywKJ1NlcGFyYXRlIGEgZmlsZSc6J2Zvcm0uc2VwYXJhdGVGaWxlJywKJ0ZpY2hpZXIgYXVkaW8nOidmb3JtLmF1ZGlvRmlsZScsCidBdWRpbyBmaWxlJzonZm9ybS5hdWRpb0ZpbGUnLAonQ2hvaXNpciB1biBmaWNoaWVyJzonZm9ybS5jaG9vc2VGaWxlJywKJ0Nob29zZSBmaWxlJzonZm9ybS5jaG9vc2VGaWxlJywKJ0F1Y3VuIGZpY2hpZXIgY2hvaXNpJzonZm9ybS5ub0ZpbGVTZWxlY3RlZCcsCidObyBmaWxlIHNlbGVjdGVkJzonZm9ybS5ub0ZpbGVTZWxlY3RlZCcsCidBdWN1biBmaWNoaWVyIHPDqWxlY3Rpb25uw6knOidmb3JtLm5vRmlsZVNlbGVjdGVkJywKJ1ByZXNldCc6J2Zvcm0ucHJlc2V0JywKJ0xhbmNlciBsYSBzw6lwYXJhdGlvbic6J2Zvcm0uc3RhcnRTZXBhcmF0aW9uJywKJ1N0YXJ0IHNlcGFyYXRpb24nOidmb3JtLnN0YXJ0U2VwYXJhdGlvbicsCidMZSBqb2IgZMOpbWFycmUgZW4gYXJyacOocmUtcGxhbiBhdmVjIHBhZ2UgZGUgc3VpdmkuJzonZm9ybS5qb2JTdGFydHMnLAonSm9icyByw6ljZW50cyc6J2pvYnMucmVjZW50JywKJ1JlY2VudCBqb2JzJzonam9icy5yZWNlbnQnLAonQXVjdW4gam9iIHLDqWNlbnQuJzonam9icy5ub25lJywKJ1NvcnRpZXMgZ8OpbsOpcsOpZXMnOidvdXRwdXRzLmdlbmVyYXRlZCcsCidHZW5lcmF0ZWQgb3V0cHV0cyc6J291dHB1dHMuZ2VuZXJhdGVkJywKJ0ZpY2hpZXJzIGfDqW7DqXLDqXMnOidvdXRwdXRzLmdlbmVyYXRlZCcsCidHZW5lcmF0ZWQgZmlsZXMnOidvdXRwdXRzLmdlbmVyYXRlZCcsCidBdWN1bmUgc29ydGllIHBvdXIgbGUgbW9tZW50Lic6J291dHB1dHMubm9uZScsCidObyBvdXRwdXQgeWV0Lic6J291dHB1dHMubm9uZScsCidUb3V0IHPDqWxlY3Rpb25uZXInOidvdXRwdXRzLnNlbGVjdEFsbCcsCidTZWxlY3QgYWxsJzonb3V0cHV0cy5zZWxlY3RBbGwnLAonVG91dCBkw6lzw6lsZWN0aW9ubmVyJzonb3V0cHV0cy5kZXNlbGVjdEFsbCcsCidEZXNlbGVjdCBhbGwnOidvdXRwdXRzLmRlc2VsZWN0QWxsJywKJ1N1cHByaW1lciBsYSBzw6lsZWN0aW9uJzonb3V0cHV0cy5kZWxldGVTZWxlY3Rpb24nLAonRGVsZXRlIHNlbGVjdGlvbic6J291dHB1dHMuZGVsZXRlU2VsZWN0aW9uJywKJ1N1cHByaW1lciBsZXMgam9icyBzw6lsZWN0aW9ubsOpcyc6J2pvYnMuZGVsZXRlU2VsZWN0ZWQnLAonRGVsZXRlIHNlbGVjdGVkIGpvYnMnOidqb2JzLmRlbGV0ZVNlbGVjdGVkJywKJ1N1cHByaW1lciBjZSBwcm9qZXQnOidqb2JzLmRlbGV0ZVRoaXNQcm9qZWN0JywKJ0RlbGV0ZSB0aGlzIHByb2plY3QnOidqb2JzLmRlbGV0ZVRoaXNQcm9qZWN0JywKJ0ZpY2hpZXInOid0YWJsZS5maWxlJywKJ0ZpbGUnOid0YWJsZS5maWxlJywKJ1N0ZW0nOid0YWJsZS5zdGVtJywKJ1LDtGxlJzondGFibGUucm9sZScsCidSb2xlJzondGFibGUucm9sZScsCidDb25zZWlsJzondGFibGUudGlwJywKJ1RpcCc6J3RhYmxlLnRpcCcsCidUYWlsbGUnOid0YWJsZS5zaXplJywKJ1NpemUnOid0YWJsZS5zaXplJywKJ0FjdGlvbnMnOid0YWJsZS5hY3Rpb25zJywKJ8OJY291dGVyJzonYWN0aW9ucy5saXN0ZW4nLAonTGlzdGVuJzonYWN0aW9ucy5saXN0ZW4nLAonw4ljb3V0ZXIgLyBhdmFuY2VyIGRhbnMgbOKAmWF1ZGlvJzonYWN0aW9ucy5saXN0ZW5TZWVrJywKJ0xpc3RlbiAvIHNlZWsgYXVkaW8nOidhY3Rpb25zLmxpc3RlblNlZWsnLAonVMOpbMOpY2hhcmdlcic6J2FjdGlvbnMuZG93bmxvYWQnLAonRG93bmxvYWQnOidhY3Rpb25zLmRvd25sb2FkJywKJ091dnJpciBkb3NzaWVyJzonYWN0aW9ucy5vcGVuRm9sZGVyJywKJ09wZW4gZm9sZGVyJzonYWN0aW9ucy5vcGVuRm9sZGVyJywKJ1ZvaXIgbG9ncyc6J2FjdGlvbnMudmlld0xvZ3MnLAonVmlldyBsb2dzJzonYWN0aW9ucy52aWV3TG9ncycsCidTdXBwcmltZXInOidhY3Rpb25zLmRlbGV0ZScsCidEZWxldGUnOidhY3Rpb25zLmRlbGV0ZScsCifwn5eRIFN1cHByaW1lcic6J2FjdGlvbnMuZGVsZXRlJywKJ1F1aXR0ZXInOidhY3Rpb25zLnF1aXQnLAonUXVpdCc6J2FjdGlvbnMucXVpdCcsCidSZXRvdXIgZGFzaGJvYXJkJzonYWN0aW9ucy5iYWNrRGFzaGJvYXJkJywKJ0JhY2sgdG8gZGFzaGJvYXJkJzonYWN0aW9ucy5iYWNrRGFzaGJvYXJkJywKJ+KGkCBSZXRvdXIgZGFzaGJvYXJkJzonYWN0aW9ucy5iYWNrRGFzaGJvYXJkJywKJ1N1aXZpIGR1IGpvYic6J2pvYi50cmFja2luZycsCidKb2IgdHJhY2tpbmcnOidqb2IudHJhY2tpbmcnLAonU8OpcGFyYXRpb24gYXVkaW8gR1BVJzonam9iLmF1ZGlvU2VwYXJhdGlvbkdwdScsCidHUFUgYXVkaW8gc2VwYXJhdGlvbic6J2pvYi5hdWRpb1NlcGFyYXRpb25HcHUnLAonRMOpbWFycmFnZSc6J2pvYi5zdGFydGluZycsCidTdGFydGluZyc6J2pvYi5zdGFydGluZycsCidFbiBhdHRlbnRlJzonam9iLnBlbmRpbmcnLAonUGVuZGluZyc6J2pvYi5wZW5kaW5nJywKJ0VuIGNvdXJzJzonam9iLnJ1bm5pbmcnLAonUnVubmluZyc6J2pvYi5ydW5uaW5nJywKJ3J1bm5pbmcnOidqb2IucnVubmluZycsCidkb25lJzonam9iLmRvbmUnLAonRG9uZSc6J2pvYi5kb25lJywKJ1Rlcm1pbsOpJzonam9iLmNvbXBsZXRlZCcsCidDb21wbGV0ZWQnOidqb2IuY29tcGxldGVkJywKJ0VycmV1cic6J2pvYi5lcnJvcicsCidFcnJvcic6J2pvYi5lcnJvcicsCifDiWNyaXR1cmUgZGVzIHN0ZW1zJzonam9iLndyaXRpbmdTdGVtcycsCidXcml0aW5nIHN0ZW1zJzonam9iLndyaXRpbmdTdGVtcycsCidNb2TDqGxlIGNoYXJnw6knOidqb2IubW9kZWxMb2FkZWQnLAonTW9kZWwgbG9hZGVkJzonam9iLm1vZGVsTG9hZGVkJywKJ0NoYXJnZW1lbnQgLyB0w6lsw6ljaGFyZ2VtZW50IG1vZMOobGUnOidqb2IubG9hZGluZ01vZGVsJywKJ0xvYWRpbmcgLyBkb3dubG9hZGluZyBtb2RlbCc6J2pvYi5sb2FkaW5nTW9kZWwnLAonU3luY2hyb25pc2F0aW9uIGxpdmUgVjMuMSBpbml0aWFsaXPDqWUuJzonam9iLmxpdmVTeW5jSW5pdCcsCidMaXZlIHN5bmMgaW5pdGlhbGl6ZWQuJzonam9iLmxpdmVTeW5jSW5pdCcsCidGcm9udCBsaXZlIDogVjMuMSc6J2pvYi5saXZlU3luY0luaXQnLAonTG9nIGxpdmUnOidqb2IubGl2ZUxvZycsCidMaXZlIGxvZyc6J2pvYi5saXZlTG9nJywKJ0xvZyBlbiBhdHRlbnRlLi4uJzonam9iLmxvZ1dhaXRpbmcnLAonV2FpdGluZyBmb3IgbG9nLi4uJzonam9iLmxvZ1dhaXRpbmcnLAonQXVjdW4gZmljaGllciBnw6luw6lyw6kgZMOpdGVjdMOpIHBvdXIgY2Ugam9iLic6J2pvYi5ub0dlbmVyYXRlZEZpbGUnLAonTm8gZ2VuZXJhdGVkIGZpbGUgZGV0ZWN0ZWQgZm9yIHRoaXMgam9iLic6J2pvYi5ub0dlbmVyYXRlZEZpbGUnLAonTGlyZSBsYSBzw6lsZWN0aW9uJzonbWl4LnBsYXlTZWxlY3Rpb24nLAonUGxheSBzZWxlY3Rpb24nOidtaXgucGxheVNlbGVjdGlvbicsCidBdWN1biBzdGVtIHPDqWxlY3Rpb25uw6knOidtaXgubm9TdGVtU2VsZWN0ZWQnLAonTm8gc3RlbSBzZWxlY3RlZCc6J21peC5ub1N0ZW1TZWxlY3RlZCcsCidTw6lsZWN0aW9ubmUgYXUgbW9pbnMgdW4gc3RlbSDDoCBsaXJlLic6J21peC5zZWxlY3RTdGVtVG9QbGF5JywKJ1NlbGVjdCBhdCBsZWFzdCBvbmUgc3RlbSB0byBwbGF5Lic6J21peC5zZWxlY3RTdGVtVG9QbGF5JywKJ0xlY3R1cmUgZW4gcGF1c2UnOidtaXgucGxheWJhY2tQYXVzZWQnLAonUGxheWJhY2sgcGF1c2VkJzonbWl4LnBsYXliYWNrUGF1c2VkJywKJ0xlY3R1cmUgYXJyw6p0w6llJzonbWl4LnBsYXliYWNrU3RvcHBlZCcsCidQbGF5YmFjayBzdG9wcGVkJzonbWl4LnBsYXliYWNrU3RvcHBlZCcsCidJbnN0cnVtZW50YWwnOidzdGVtcy5pbnN0cnVtZW50YWwnLAonVm9jYWxzJzonc3RlbXMudm9jYWxzJywKJ1ZvaXgnOidzdGVtcy52b2NhbHMnLAonT3RoZXInOidzdGVtcy5vdGhlcicsCidCYXR0ZXJpZSc6J3N0ZW1zLmRydW1zJywKJ0Jhc3NlJzonc3RlbXMuYmFzcycsCidNdXNpcXVlIHNhbnMgdm9peCc6J3JvbGVzLm11c2ljV2l0aG91dFZvY2FscycsCidNdXNpYyB3aXRob3V0IHZvY2Fscyc6J3JvbGVzLm11c2ljV2l0aG91dFZvY2FscycsCidWb2l4IGlzb2zDqWUnOidyb2xlcy5pc29sYXRlZFZvY2FscycsCidJc29sYXRlZCB2b2NhbHMnOidyb2xlcy5pc29sYXRlZFZvY2FscycsCidSZXN0ZSAvIGNvbXBsw6ltZW50Jzoncm9sZXMub3RoZXJDb21wbGVtZW50JywKJ090aGVyIC8gY29tcGxlbWVudCc6J3JvbGVzLm90aGVyQ29tcGxlbWVudCcsCidWZXJzaW9uIGthcmFva8OpIC8gYmFja2luZyB0cmFjaywgaWTDqWFsZSBwb3VyIGNoYW50ZXIgb3UgcmVtaXhlci4nOidhZHZpY2Uua2FyYW9rZScsCidLYXJhb2tlIC8gYmFja2luZyB0cmFjayB2ZXJzaW9uLCBpZGVhbCBmb3Igc2luZ2luZyBvciByZW1peGluZy4nOidhZHZpY2Uua2FyYW9rZScsCidQaXN0ZSBwcmluY2lwYWxlIDogw6Agw6ljb3V0ZXIgZW4gcHJpb3JpdMOpIHBvdXIgcsOpY3Vww6lyZXIgbOKAmWFjYXBlbGxhLic6J2FkdmljZS5hY2FwZWxsYScsCidNYWluIHRyYWNrOiBsaXN0ZW4gZmlyc3QgdG8gcmVjb3ZlciB0aGUgYWNhcGVsbGEuJzonYWR2aWNlLmFjYXBlbGxhJywKJ1RvdXQgY2UgcXVpIG7igJllc3QgcGFzIGxlIHN0ZW0gcHJpbmNpcGFsIDogaW5zdHJ1bWVudHMsIGFtYmlhbmNlLCByw6lzaWR1cy4nOidhZHZpY2Uub3RoZXInLAonRXZlcnl0aGluZyB0aGF0IGlzIG5vdCB0aGUgbWFpbiBzdGVtOiBpbnN0cnVtZW50cywgYW1iaWVuY2UsIHJlc2lkdWUuJzonYWR2aWNlLm90aGVyJywKJ1N0ZW0gcnl0aG1pcXVlIDogdXRpbGUgcG91ciByZW1peCwgZ3Jvb3ZlLCB0ZW1wbyBvdSBuZXR0b3lhZ2UuJzonYWR2aWNlLmRydW1zJywKJ1JoeXRobSBzdGVtOiB1c2VmdWwgZm9yIHJlbWl4LCBncm9vdmUsIHRlbXBvIG9yIGNsZWFudXAuJzonYWR2aWNlLmRydW1zJywKJ0xpZ25lIGJhc3NlIGlzb2zDqWUgOiB1dGlsZSBwb3VyIG1peCwgcmVtaXggb3UgYW5hbHlzZSBtdXNpY2FsZS4nOidhZHZpY2UuYmFzcycsCidJc29sYXRlZCBiYXNzIGxpbmU6IHVzZWZ1bCBmb3IgbWl4LCByZW1peCBvciBtdXNpY2FsIGFuYWx5c2lzLic6J2FkdmljZS5iYXNzJwp9OwoKZnVuY3Rpb24gbm9ybShzKXtyZXR1cm4gU3RyaW5nKHN8fCcnKS5yZXBsYWNlKC9ccysvZywnICcpLnRyaW0oKTt9CmZ1bmN0aW9uIGhhc0xhbmcobCl7cmV0dXJuIE9iamVjdC5wcm90b3R5cGUuaGFzT3duUHJvcGVydHkuY2FsbChMQU5HUyxsKTt9CmZ1bmN0aW9uIHF1ZXJ5TGFuZygpe3RyeXtyZXR1cm4gbmV3IFVSTFNlYXJjaFBhcmFtcyhsb2NhdGlvbi5zZWFyY2gpLmdldCgnbGFuZycpfHwnJzt9Y2F0Y2goZSl7cmV0dXJuICcnO319CmZ1bmN0aW9uIG9sZFZlcnNpb24oKXt0cnl7cmV0dXJuIGxvY2FsU3RvcmFnZS5nZXRJdGVtKCdtdXNpY19haV9pMThuX3ZlcnNpb24nKXx8Jyc7fWNhdGNoKGUpe3JldHVybiAnJzt9fQpmdW5jdGlvbiBnZXRTdG9yZWQoKXt0cnl7cmV0dXJuIGxvY2FsU3RvcmFnZS5nZXRJdGVtKCdtdXNpY19haV91aV9sYW5nJyl8fCcnO31jYXRjaChlKXtyZXR1cm4gJyc7fX0KZnVuY3Rpb24gcGVyc2lzdChsKXsKICB0cnl7bG9jYWxTdG9yYWdlLnNldEl0ZW0oJ211c2ljX2FpX3VpX2xhbmcnLGwpO2xvY2FsU3RvcmFnZS5zZXRJdGVtKCdtdXNpY19haV9pMThuX3ZlcnNpb24nLCcxOC4xQicpO31jYXRjaChlKXt9CiAgdHJ5e2RvY3VtZW50LmNvb2tpZT0nbXVzaWNfYWlfdWlfbGFuZz0nK2VuY29kZVVSSUNvbXBvbmVudChsKSsnOyBNYXgtQWdlPTMxNTM2MDAwOyBQYXRoPS87IFNhbWVTaXRlPUxheCc7fWNhdGNoKGUpe30KfQpmdW5jdGlvbiBnZXRMYW5nKCl7CiAgY29uc3QgcT1xdWVyeUxhbmcoKTsKICBpZihoYXNMYW5nKHEpKXtwZXJzaXN0KHEpO3JldHVybiBxO30KICBjb25zdCBzdG9yZWQ9Z2V0U3RvcmVkKCk7CiAgaWYob2xkVmVyc2lvbigpIT09JzE4LjFCJyl7cGVyc2lzdCgnZW4nKTtyZXR1cm4gJ2VuJzt9CiAgaWYoaGFzTGFuZyhzdG9yZWQpKXJldHVybiBzdG9yZWQ7CiAgcGVyc2lzdCgnZW4nKTtyZXR1cm4gJ2VuJzsKfQpmdW5jdGlvbiB0KGspewogIGNvbnN0IGw9Z2V0TGFuZygpOwogIHJldHVybiAoSTE4TltsXSYmSTE4TltsXVtrXSkgfHwgKEkxOE4uZW4mJkkxOE4uZW5ba10pIHx8IGs7Cn0KZnVuY3Rpb24gcGhyYXNlKGssdmFsdWUpewogIGNvbnN0IGtleT1QSFJBU0VTW2tdfHxrOwogIGxldCBzPXQoa2V5KTsKICBpZih2YWx1ZSE9PXVuZGVmaW5lZCAmJiB2YWx1ZSE9PW51bGwpewogICAgaWYoaz09PSdzdGVtc1NlbGVjdGVkJ3x8az09PSdzdGVtc1BsYXlpbmcnKSByZXR1cm4gU3RyaW5nKHZhbHVlKSsnICcrczsKICAgIHM9cy5yZXBsYWNlQWxsKCd7Y291bnR9JyxTdHJpbmcodmFsdWUpKTsKICB9CiAgcmV0dXJuIHM7Cn0KZnVuY3Rpb24gdGV4dFRvS2V5KHR4dCl7CiAgY29uc3Qgbj1ub3JtKHR4dCk7CiAgaWYoQUxJQVNFU1tuXSlyZXR1cm4gQUxJQVNFU1tuXTsKICBmb3IoY29uc3QgbCBvZiBPYmplY3Qua2V5cyhJMThOKSl7CiAgICBmb3IoY29uc3QgayBvZiBPYmplY3Qua2V5cyhJMThOW2xdKSl7CiAgICAgIGlmKG5vcm0oSTE4TltsXVtrXSk9PT1uKXJldHVybiBrOwogICAgfQogIH0KICByZXR1cm4gJyc7Cn0KZnVuY3Rpb24gc2hvdWxkU2tpcChub2RlKXsKICBsZXQgZT1ub2RlJiYobm9kZS5ub2RlVHlwZT09PTE/bm9kZTpub2RlLnBhcmVudEVsZW1lbnQpOwogIHdoaWxlKGUpewogICAgY29uc3QgdGFnPWUudGFnTmFtZTsKICAgIGlmKFsnU0NSSVBUJywnU1RZTEUnLCdOT1NDUklQVCcsJ1BSRScsJ0NPREUnLCdLQkQnLCdTQU1QJywnVEVYVEFSRUEnLCdTVkcnLCdBVURJTycsJ1ZJREVPJywnU09VUkNFJ10uaW5jbHVkZXModGFnKSlyZXR1cm4gdHJ1ZTsKICAgIGlmKGUuaWQ9PT0nbG9nJ3x8ZS5pZD09PSdtdXNpY0FpTGFuZ1N3aXRjaCd8fChlLmNsb3Nlc3QmJmUuY2xvc2VzdCgnI211c2ljQWlMYW5nU3dpdGNoJykpKXJldHVybiB0cnVlOwogICAgaWYoZS5tYXRjaGVzJiZlLm1hdGNoZXMoJ2FbaHJlZl49Ii9kb3dubG9hZCJdLGFbaHJlZl49Ii9hdWRpbyJdLGFbaHJlZl49Ii9tZWRpYSJdLGFbaHJlZl49Ii9saXN0ZW4iXSwuam9iTWluaUlkLC5maWxlTmFtZSwuZmlsZVBhdGgsLnBhdGgsW2RhdGEtZmlsZV0sW2RhdGEtcGF0aF0nKSlyZXR1cm4gdHJ1ZTsKICAgIGlmKGUuaGFzQXR0cmlidXRlJiYoZS5oYXNBdHRyaWJ1dGUoJ2RhdGEtbm8taTE4bicpfHxlLmhhc0F0dHJpYnV0ZSgnZGF0YS1uby10cmFuc2xhdGUnKSkpcmV0dXJuIHRydWU7CiAgICBlPWUucGFyZW50RWxlbWVudDsKICB9CiAgcmV0dXJuIGZhbHNlOwp9CmZ1bmN0aW9uIHRyVGV4dChyYXcpewogIGNvbnN0IGtleT10ZXh0VG9LZXkocmF3KTsKICByZXR1cm4ga2V5P3Qoa2V5KTpTdHJpbmcocmF3fHwnJyk7Cn0KZnVuY3Rpb24gc2FmZVRleHRUcmFuc2xhdGUocm9vdCl7CiAgcm9vdD1yb290fHxkb2N1bWVudC5ib2R5OwogIGNvbnN0IHc9ZG9jdW1lbnQuY3JlYXRlVHJlZVdhbGtlcihyb290LE5vZGVGaWx0ZXIuU0hPV19URVhUKTsKICBjb25zdCBub2Rlcz1bXTsKICB3aGlsZSh3Lm5leHROb2RlKCkpbm9kZXMucHVzaCh3LmN1cnJlbnROb2RlKTsKICBub2Rlcy5mb3JFYWNoKG49PnsKICAgIGlmKHNob3VsZFNraXAobikpcmV0dXJuOwogICAgY29uc3QgcmF3PW4ubm9kZVZhbHVlfHwnJzsKICAgIGNvbnN0IGtleT10ZXh0VG9LZXkocmF3KTsKICAgIGlmKGtleSluLm5vZGVWYWx1ZT1yYXcucmVwbGFjZShyYXcudHJpbSgpLHQoa2V5KSk7CiAgfSk7Cn0KZnVuY3Rpb24gYXBwbHlJMThuKHJvb3QpewogIHJvb3Q9cm9vdHx8ZG9jdW1lbnQuYm9keTsKICBjb25zdCBsPWdldExhbmcoKTsKICBkb2N1bWVudC5kb2N1bWVudEVsZW1lbnQubGFuZz1sOwogIGRvY3VtZW50LmRvY3VtZW50RWxlbWVudC5kaXI9TEFOR1NbbF0uZGlyOwogIGRvY3VtZW50LnRpdGxlPXQoJ2FwcC50aXRsZScpOwogIGlmKHJvb3QucXVlcnlTZWxlY3RvckFsbCl7CiAgICByb290LnF1ZXJ5U2VsZWN0b3JBbGwoJ1tkYXRhLWkxOG5dJykuZm9yRWFjaChlPT57aWYoIXNob3VsZFNraXAoZSkpZS50ZXh0Q29udGVudD10KGUuZ2V0QXR0cmlidXRlKCdkYXRhLWkxOG4nKSk7fSk7CiAgICByb290LnF1ZXJ5U2VsZWN0b3JBbGwoJ1tkYXRhLWkxOG4tdGl0bGVdJykuZm9yRWFjaChlPT5lLnNldEF0dHJpYnV0ZSgndGl0bGUnLHQoZS5nZXRBdHRyaWJ1dGUoJ2RhdGEtaTE4bi10aXRsZScpKSkpOwogICAgcm9vdC5xdWVyeVNlbGVjdG9yQWxsKCdbZGF0YS1pMThuLWFyaWFdJykuZm9yRWFjaChlPT5lLnNldEF0dHJpYnV0ZSgnYXJpYS1sYWJlbCcsdChlLmdldEF0dHJpYnV0ZSgnZGF0YS1pMThuLWFyaWEnKSkpKTsKICAgIHJvb3QucXVlcnlTZWxlY3RvckFsbCgnW2RhdGEtaTE4bi1wbGFjZWhvbGRlcl0nKS5mb3JFYWNoKGU9PmUuc2V0QXR0cmlidXRlKCdwbGFjZWhvbGRlcicsdChlLmdldEF0dHJpYnV0ZSgnZGF0YS1pMThuLXBsYWNlaG9sZGVyJykpKSk7CiAgfQogIHNhZmVUZXh0VHJhbnNsYXRlKHJvb3QpOwogIHJlbmRlckxhbmdTd2l0Y2goKTsKICBlbmhhbmNlRmlsZUlucHV0cyhyb290KTsKfQpmdW5jdGlvbiBzZXRMYW5nKGwpewogIGlmKCFoYXNMYW5nKGwpKWw9J2VuJzsKICBwZXJzaXN0KGwpOwogIGNvbnN0IHU9bmV3IFVSTChsb2NhdGlvbi5ocmVmKTsKICB1LnNlYXJjaFBhcmFtcy5zZXQoJ2xhbmcnLGwpOwogIGxvY2F0aW9uLmFzc2lnbih1LnRvU3RyaW5nKCkpOwp9CmZ1bmN0aW9uIHJlbmRlckxhbmdTd2l0Y2goKXsKICBsZXQgYm94PWRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdtdXNpY0FpTGFuZ1N3aXRjaCcpOwogIGlmKCFib3gpewogICAgYm94PWRvY3VtZW50LmNyZWF0ZUVsZW1lbnQoJ2RpdicpOwogICAgYm94LmlkPSdtdXNpY0FpTGFuZ1N3aXRjaCc7CiAgICBkb2N1bWVudC5ib2R5LmFwcGVuZENoaWxkKGJveCk7CiAgfQogIGJveC5zZXRBdHRyaWJ1dGUoJ2FyaWEtbGFiZWwnLCdMYW5ndWFnZSBzZWxlY3RvcicpOwogIGJveC5zdHlsZS5jc3NUZXh0PSdwb3NpdGlvbjpmaXhlZDt0b3A6MTRweDtyaWdodDoxNHB4O3otaW5kZXg6OTk5OTk7ZGlzcGxheTpmbGV4O2dhcDo2cHg7YWxpZ24taXRlbXM6Y2VudGVyO3BhZGRpbmc6N3B4IDhweDtib3JkZXI6MXB4IHNvbGlkIHJnYmEoMTIwLDIyMCwyNTUsLjMyKTtib3JkZXItcmFkaXVzOjk5OXB4O2JhY2tncm91bmQ6cmdiYSg1LDEwLDI0LC43Mik7YmFja2Ryb3AtZmlsdGVyOmJsdXIoMTJweCk7Ym94LXNoYWRvdzowIDAgMjJweCByZ2JhKDAsMjAwLDI1NSwuMTgpO2RpcmVjdGlvbjpsdHInOwogIGlmKGRvY3VtZW50LmRvY3VtZW50RWxlbWVudC5kaXI9PT0ncnRsJyl7Ym94LnN0eWxlLmxlZnQ9JzE0cHgnO2JveC5zdHlsZS5yaWdodD0nYXV0byc7fQogIGlmKCFib3guZGF0YXNldC5yZWFkeSl7CiAgICBib3guaW5uZXJIVE1MPScnOwogICAgT2JqZWN0LmtleXMoTEFOR1MpLmZvckVhY2goY29kZT0+ewogICAgICBjb25zdCBiPWRvY3VtZW50LmNyZWF0ZUVsZW1lbnQoJ2J1dHRvbicpOwogICAgICBiLnR5cGU9J2J1dHRvbic7CiAgICAgIGIuZGF0YXNldC5sYW5nPWNvZGU7CiAgICAgIGIudGV4dENvbnRlbnQ9TEFOR1NbY29kZV0uZmxhZzsKICAgICAgYi50aXRsZT1MQU5HU1tjb2RlXS5uYW1lKycgKCcrY29kZS50b1VwcGVyQ2FzZSgpKycpJzsKICAgICAgYi5zZXRBdHRyaWJ1dGUoJ2FyaWEtbGFiZWwnLExBTkdTW2NvZGVdLm5hbWUpOwogICAgICBiLnN0eWxlLmNzc1RleHQ9J2JvcmRlcjowO2JhY2tncm91bmQ6dHJhbnNwYXJlbnQ7Y29sb3I6I2RmZjhmZjtib3JkZXItcmFkaXVzOjk5OXB4O3BhZGRpbmc6NHB4IDZweDtjdXJzb3I6cG9pbnRlcjtmb250LXNpemU6MTVweDtsaW5lLWhlaWdodDoxO29wYWNpdHk6LjcyJzsKICAgICAgYi5hZGRFdmVudExpc3RlbmVyKCdjbGljaycsKCk9PnNldExhbmcoY29kZSkpOwogICAgICBib3guYXBwZW5kQ2hpbGQoYik7CiAgICB9KTsKICAgIGJveC5kYXRhc2V0LnJlYWR5PScxJzsKICB9CiAgY29uc3QgbD1nZXRMYW5nKCk7CiAgYm94LnF1ZXJ5U2VsZWN0b3JBbGwoJ2J1dHRvbicpLmZvckVhY2goYj0+ewogICAgYi5zZXRBdHRyaWJ1dGUoJ2FyaWEtY3VycmVudCcsYi5kYXRhc2V0Lmxhbmc9PT1sPyd0cnVlJzonZmFsc2UnKTsKICAgIGIuc3R5bGUub3BhY2l0eT1iLmRhdGFzZXQubGFuZz09PWw/JzEnOicuNzInOwogICAgYi5zdHlsZS5iYWNrZ3JvdW5kPWIuZGF0YXNldC5sYW5nPT09bD8ncmdiYSgwLDIyMCwyNTUsLjE0KSc6J3RyYW5zcGFyZW50JzsKICB9KTsKfQpmdW5jdGlvbiBlbmhhbmNlRmlsZUlucHV0cyhyb290KXsKICByb290PXJvb3R8fGRvY3VtZW50OwogIGlmKCFyb290LnF1ZXJ5U2VsZWN0b3JBbGwpcmV0dXJuOwogIHJvb3QucXVlcnlTZWxlY3RvckFsbCgnaW5wdXRbdHlwZT0iZmlsZSJdJykuZm9yRWFjaCgoaW5wdXQsaSk9PnsKICAgIGlmKGlucHV0LmRhdGFzZXQubXVzaWNBaUZpbGVFbmhhbmNlZD09PSd2MThfMWInKXJldHVybjsKICAgIGlmKCFpbnB1dC5pZClpbnB1dC5pZD0nbXVzaWMtYWktZmlsZS1pbnB1dC12MTgtMWItJytpKyctJytNYXRoLnJhbmRvbSgpLnRvU3RyaW5nKDM2KS5zbGljZSgyKTsKICAgIGlucHV0LmRhdGFzZXQubXVzaWNBaUZpbGVFbmhhbmNlZD0ndjE4XzFiJzsKICAgIGlucHV0LnN0eWxlLnBvc2l0aW9uPSdhYnNvbHV0ZSc7CiAgICBpbnB1dC5zdHlsZS53aWR0aD0nMXB4JzsKICAgIGlucHV0LnN0eWxlLmhlaWdodD0nMXB4JzsKICAgIGlucHV0LnN0eWxlLm9wYWNpdHk9Jy4wMSc7CiAgICBpbnB1dC5zdHlsZS5vdmVyZmxvdz0naGlkZGVuJzsKICAgIGNvbnN0IHdyYXA9ZG9jdW1lbnQuY3JlYXRlRWxlbWVudCgnc3BhbicpOwogICAgd3JhcC5jbGFzc05hbWU9J211c2ljLWFpLWZpbGUtd3JhcCc7CiAgICB3cmFwLnN0eWxlLmNzc1RleHQ9J2Rpc3BsYXk6ZmxleDthbGlnbi1pdGVtczpjZW50ZXI7Z2FwOjEwcHg7ZmxleC13cmFwOndyYXA7bWFyZ2luOi40NXJlbSAwJzsKICAgIGNvbnN0IGJ0bj1kb2N1bWVudC5jcmVhdGVFbGVtZW50KCdidXR0b24nKTsKICAgIGJ0bi50eXBlPSdidXR0b24nOwogICAgYnRuLnRleHRDb250ZW50PXQoJ2Zvcm0uY2hvb3NlRmlsZScpOwogICAgYnRuLnN0eWxlLmNzc1RleHQ9J2JvcmRlcjoxcHggc29saWQgcmdiYSgxMjAsMjIwLDI1NSwuMzUpO2JvcmRlci1yYWRpdXM6MTJweDtiYWNrZ3JvdW5kOnJnYmEoMCwyMTAsMjU1LC4xMCk7Y29sb3I6aW5oZXJpdDtwYWRkaW5nOi41NXJlbSAuODVyZW07Y3Vyc29yOnBvaW50ZXInOwogICAgY29uc3QgbmFtZT1kb2N1bWVudC5jcmVhdGVFbGVtZW50KCdzcGFuJyk7CiAgICBuYW1lLnRleHRDb250ZW50PXQoJ2Zvcm0ubm9GaWxlU2VsZWN0ZWQnKTsKICAgIG5hbWUuc3R5bGUuY3NzVGV4dD0nb3BhY2l0eTouNzg7Zm9udC1zaXplOi45NWVtO21heC13aWR0aDo0MnJlbTtvdmVyZmxvdzpoaWRkZW47dGV4dC1vdmVyZmxvdzplbGxpcHNpczt3aGl0ZS1zcGFjZTpub3dyYXA7ZGlyZWN0aW9uOmx0cic7CiAgICBidG4uYWRkRXZlbnRMaXN0ZW5lcignY2xpY2snLCgpPT5pbnB1dC5jbGljaygpKTsKICAgIGlucHV0LmFkZEV2ZW50TGlzdGVuZXIoJ2NoYW5nZScsKCk9PntuYW1lLnRleHRDb250ZW50PWlucHV0LmZpbGVzJiZpbnB1dC5maWxlcy5sZW5ndGg/aW5wdXQuZmlsZXNbMF0ubmFtZTp0KCdmb3JtLm5vRmlsZVNlbGVjdGVkJyk7fSk7CiAgICB3cmFwLmFwcGVuZENoaWxkKGJ0bik7CiAgICB3cmFwLmFwcGVuZENoaWxkKG5hbWUpOwogICAgaW5wdXQuaW5zZXJ0QWRqYWNlbnRFbGVtZW50KCdhZnRlcmVuZCcsd3JhcCk7CiAgfSk7Cn0KZnVuY3Rpb24gc3RhdHVzS2V5KHYpewogIGNvbnN0IHM9bm9ybSh2KS50b0xvd2VyQ2FzZSgpOwogIGNvbnN0IG09ewogICAgJ2RvbmUnOidqb2IuZG9uZScsJ2NvbXBsZXRlJzonam9iLmNvbXBsZXRlZCcsJ2NvbXBsZXRlZCc6J2pvYi5jb21wbGV0ZWQnLCd0ZXJtaW7DqSc6J2pvYi5jb21wbGV0ZWQnLCd0ZXJtaW5lJzonam9iLmNvbXBsZXRlZCcsJ2ZpbmlzaGVkJzonam9iLmNvbXBsZXRlZCcsCiAgICAncnVubmluZyc6J2pvYi5ydW5uaW5nJywnZW4gY291cnMnOidqb2IucnVubmluZycsJ3Byb2Nlc3NpbmcnOidqb2IucnVubmluZycsCiAgICAncGVuZGluZyc6J2pvYi5wZW5kaW5nJywncXVldWVkJzonam9iLnBlbmRpbmcnLCd3YWl0aW5nJzonam9iLnBlbmRpbmcnLCdlbiBhdHRlbnRlJzonam9iLnBlbmRpbmcnLAogICAgJ3N0YXJ0aW5nJzonam9iLnN0YXJ0aW5nJywnZMOpbWFycmFnZSc6J2pvYi5zdGFydGluZycsJ2RlbWFycmFnZSc6J2pvYi5zdGFydGluZycsCiAgICAnZXJyb3InOidqb2IuZXJyb3InLCdmYWlsZWQnOidqb2IuZXJyb3InLCdlcnJldXInOidqb2IuZXJyb3InLAogICAgJ3dyaXRpbmcgc3RlbXMnOidqb2Iud3JpdGluZ1N0ZW1zJywnw6ljcml0dXJlIGRlcyBzdGVtcyc6J2pvYi53cml0aW5nU3RlbXMnLCdlY3JpdHVyZSBkZXMgc3RlbXMnOidqb2Iud3JpdGluZ1N0ZW1zJywKICAgICdtb2RlbCBsb2FkZWQnOidqb2IubW9kZWxMb2FkZWQnLCdtb2TDqGxlIGNoYXJnw6knOidqb2IubW9kZWxMb2FkZWQnLCdtb2RlbGUgY2hhcmdlJzonam9iLm1vZGVsTG9hZGVkJywKICAgICdsb2FkaW5nIG1vZGVsJzonam9iLmxvYWRpbmdNb2RlbCcsJ2NoYXJnZW1lbnQgLyB0w6lsw6ljaGFyZ2VtZW50IG1vZMOobGUnOidqb2IubG9hZGluZ01vZGVsJywnY2hhcmdlbWVudCAvIHRlbGVjaGFyZ2VtZW50IG1vZGVsZSc6J2pvYi5sb2FkaW5nTW9kZWwnCiAgfTsKICByZXR1cm4gbVtzXXx8dGV4dFRvS2V5KHYpfHwnJzsKfQpmdW5jdGlvbiB0clN0YXR1cyh2KXsKICBjb25zdCBrPXN0YXR1c0tleSh2KTsKICByZXR1cm4gaz90KGspOlN0cmluZyh2fHwnJyk7Cn0KZnVuY3Rpb24gcHJvZ3Jlc3NOdW0odil7CiAgY29uc3Qgbj1OdW1iZXIodik7CiAgcmV0dXJuIE51bWJlci5pc0Zpbml0ZShuKT9NYXRoLm1heCgwLE1hdGgubWluKDEwMCxNYXRoLnJvdW5kKG4pKSk6MDsKfQpmdW5jdGlvbiBlbnN1cmVKb2JCb3goKXsKICBsZXQgYm94PWRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdtdXNpY0FpSm9iTGl2ZVYxOF8xQicpOwogIGlmKGJveClyZXR1cm4gYm94OwogIGJveD1kb2N1bWVudC5jcmVhdGVFbGVtZW50KCdzZWN0aW9uJyk7CiAgYm94LmlkPSdtdXNpY0FpSm9iTGl2ZVYxOF8xQic7CiAgYm94LnN0eWxlLmNzc1RleHQ9J2JvcmRlcjoxcHggc29saWQgcmdiYSgxMjAsMjIwLDI1NSwuMjUpO2JvcmRlci1yYWRpdXM6MThweDtwYWRkaW5nOjE0cHggMTZweDttYXJnaW46MTRweCAwO2JhY2tncm91bmQ6cmdiYSg0LDEwLDI1LC40NCk7Ym94LXNoYWRvdzowIDAgMjRweCByZ2JhKDAsMjAwLDI1NSwuMTApJzsKICBib3guaW5uZXJIVE1MPSc8ZGl2IHN0eWxlPSJkaXNwbGF5OmZsZXg7YWxpZ24taXRlbXM6Y2VudGVyO2p1c3RpZnktY29udGVudDpzcGFjZS1iZXR3ZWVuO2dhcDoxMnB4O2ZsZXgtd3JhcDp3cmFwIj48c3Ryb25nIGRhdGEtaTE4bj0iam9iLnRyYWNraW5nIj4nK3QoJ2pvYi50cmFja2luZycpKyc8L3N0cm9uZz48c3BhbiBjbGFzcz0ibXVzaWMtYWktbGl2ZS1wZXJjZW50Ij4wJTwvc3Bhbj48L2Rpdj48ZGl2IHN0eWxlPSJoZWlnaHQ6MTJweDtib3JkZXItcmFkaXVzOjk5OXB4O2JhY2tncm91bmQ6cmdiYSgyNTUsMjU1LDI1NSwuMTApO292ZXJmbG93OmhpZGRlbjttYXJnaW4tdG9wOjEwcHgiPjxkaXYgY2xhc3M9Im11c2ljLWFpLXByb2dyZXNzLWJhciIgcm9sZT0icHJvZ3Jlc3NiYXIiIGFyaWEtdmFsdWVtaW49IjAiIGFyaWEtdmFsdWVtYXg9IjEwMCIgYXJpYS12YWx1ZW5vdz0iMCIgc3R5bGU9ImhlaWdodDoxMDAlO3dpZHRoOjAlO2JvcmRlci1yYWRpdXM6OTk5cHg7YmFja2dyb3VuZDpsaW5lYXItZ3JhZGllbnQoOTBkZWcscmdiYSgwLDIyMCwyNTUsLjY1KSxyZ2JhKDE5MCw5MCwyNTUsLjgpKSI+PC9kaXY+PC9kaXY+PGRpdiBjbGFzcz0ibXVzaWMtYWktbGl2ZS1zdGF0dXMiPicrdCgnam9iLmxpdmVTeW5jSW5pdCcpKyc8L2Rpdj48ZGl2IGNsYXNzPSJtdXNpYy1haS1saXZlLXN0YWdlIj48L2Rpdj4nOwogIGNvbnN0IHRhcmdldD1kb2N1bWVudC5xdWVyeVNlbGVjdG9yKCdtYWluJyl8fGRvY3VtZW50LmJvZHk7CiAgdGFyZ2V0Lmluc2VydEJlZm9yZShib3gsdGFyZ2V0LmZpcnN0Q2hpbGQpOwogIHJldHVybiBib3g7Cn0KYXN5bmMgZnVuY3Rpb24gZmV0Y2hTdGF0dXMoam9iSWQpewogIGNvbnN0IHVybHM9W107CiAgaWYoam9iSWQpdXJscy5wdXNoKCcvYXBpL3N0YXR1cz9qb2JfaWQ9JytlbmNvZGVVUklDb21wb25lbnQoam9iSWQpKTsKICB1cmxzLnB1c2goJy9hcGkvc3RhdHVzJyk7CiAgZm9yKGNvbnN0IHUgb2YgdXJscyl7CiAgICB0cnl7CiAgICAgIGNvbnN0IHI9YXdhaXQgZmV0Y2godSx7Y2FjaGU6J25vLXN0b3JlJ30pOwogICAgICBpZighci5vayl0aHJvdyBuZXcgRXJyb3IoJ0hUVFAgJytyLnN0YXR1cyk7CiAgICAgIHJldHVybiBhd2FpdCByLmpzb24oKTsKICAgIH1jYXRjaChlKXt9CiAgfQogIHRocm93IG5ldyBFcnJvcignc3RhdHVzIHVuYXZhaWxhYmxlJyk7Cn0KZnVuY3Rpb24gdXBkYXRlRXhpc3RpbmdQcm9ncmVzcyhwLHN0YXR1cyxzdGFnZSl7CiAgZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnW3JvbGU9InByb2dyZXNzYmFyIl0sLnByb2dyZXNzQmFyLC5wcm9ncmVzcy1iYXIsI3Byb2dyZXNzQmFyLCNiYXInKS5mb3JFYWNoKGI9PnsKICAgIGIuc3R5bGUud2lkdGg9cCsnJSc7CiAgICBiLnNldEF0dHJpYnV0ZSgnYXJpYS12YWx1ZW5vdycsU3RyaW5nKHApKTsKICB9KTsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcjcGVyY2VudCwjcHJvZ3Jlc3MtcGVyY2VudCwucGVyY2VudCwubXVzaWMtYWktbGl2ZS1wZXJjZW50JykuZm9yRWFjaChlPT57aWYoIXNob3VsZFNraXAoZSkpZS50ZXh0Q29udGVudD1wKyclJzt9KTsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcjc3RhdHVzLCNqb2Itc3RhdHVzLC5zdGF0dXMsLm11c2ljLWFpLWxpdmUtc3RhdHVzJykuZm9yRWFjaChlPT57aWYoIXNob3VsZFNraXAoZSkpZS50ZXh0Q29udGVudD1zdGF0dXM7fSk7CiAgZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnI3N0YWdlLCNqb2Itc3RhZ2UsLnN0YWdlLC5tdXNpYy1haS1saXZlLXN0YWdlJykuZm9yRWFjaChlPT57aWYoIXNob3VsZFNraXAoZSkpZS50ZXh0Q29udGVudD1zdGFnZTt9KTsKfQpmdW5jdGlvbiBpbnN0YWxsSm9iU3luYygpewogIGlmKCEvXlwvam9iXC8/JC8udGVzdChsb2NhdGlvbi5wYXRobmFtZSkpcmV0dXJuOwogIGNvbnN0IHBhcmFtcz1uZXcgVVJMU2VhcmNoUGFyYW1zKGxvY2F0aW9uLnNlYXJjaCk7CiAgY29uc3Qgam9iSWQ9cGFyYW1zLmdldCgnam9iX2lkJyl8fHBhcmFtcy5nZXQoJ2lkJyl8fCcnOwogIGVuc3VyZUpvYkJveCgpOwogIGFzeW5jIGZ1bmN0aW9uIHJlZnJlc2goKXsKICAgIHRyeXsKICAgICAgY29uc3QgZGF0YT1hd2FpdCBmZXRjaFN0YXR1cyhqb2JJZCk7CiAgICAgIGNvbnN0IHA9cHJvZ3Jlc3NOdW0oZGF0YS5wcm9ncmVzcyk7CiAgICAgIGNvbnN0IHN0PXRyU3RhdHVzKGRhdGEuc3RhdHVzfHwocD49MTAwPydkb25lJzoncnVubmluZycpKTsKICAgICAgY29uc3Qgc2c9dHJTdGF0dXMoZGF0YS5zdGFnZXx8JycpOwogICAgICB1cGRhdGVFeGlzdGluZ1Byb2dyZXNzKHAsc3Qsc2cpOwogICAgICBhcHBseUkxOG4oZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ211c2ljQWlKb2JMaXZlVjE4XzFCJykpOwogICAgfWNhdGNoKGUpewogICAgICBjb25zdCBib3g9ZW5zdXJlSm9iQm94KCk7CiAgICAgIGNvbnN0IHM9Ym94LnF1ZXJ5U2VsZWN0b3IoJy5tdXNpYy1haS1saXZlLXN0YXR1cycpOwogICAgICBpZihzKXMudGV4dENvbnRlbnQ9dCgnZ3B1LmxpdmVIdHRwRXJyb3InKTsKICAgIH0KICB9CiAgcmVmcmVzaCgpOwogIHNldEludGVydmFsKHJlZnJlc2gsMjUwMCk7Cn0KZnVuY3Rpb24gYm9vdHN0cmFwKCl7CiAgcmVuZGVyTGFuZ1N3aXRjaCgpOwogIGVuaGFuY2VGaWxlSW5wdXRzKGRvY3VtZW50KTsKICBhcHBseUkxOG4oZG9jdW1lbnQpOwogIGluc3RhbGxKb2JTeW5jKCk7CiAgZG9jdW1lbnQuZG9jdW1lbnRFbGVtZW50LnNldEF0dHJpYnV0ZSgnZGF0YS1tdXNpYy1haS1pMThuLXYxOC0xYicsJ3JlYWR5Jyk7CiAgZG9jdW1lbnQuZG9jdW1lbnRFbGVtZW50LnNldEF0dHJpYnV0ZSgKICAgICdkYXRhLW11c2ljLWFpLWkxOG4tYXBpJywKICAgICh0eXBlb2Ygd2luZG93Lm11c2ljQWlUcj09PSdmdW5jdGlvbicgJiYgdHlwZW9mIHdpbmRvdy5tdXNpY0FpVD09PSdmdW5jdGlvbicgJiYgdHlwZW9mIHdpbmRvdy5tdXNpY0FpUGhyYXNlPT09J2Z1bmN0aW9uJyAmJiB0eXBlb2Ygd2luZG93Lm11c2ljQWlBcHBseUkxOG49PT0nZnVuY3Rpb24nKSA/ICdvaycgOiAnYmFkJwogICk7Cn0Kd2luZG93Lm11c2ljQWlUPXQ7CndpbmRvdy5tdXNpY0FpVHI9dHJUZXh0Owp3aW5kb3cubXVzaWNBaVBocmFzZT1mdW5jdGlvbihrLHZhbHVlKXtyZXR1cm4gcGhyYXNlKGssdmFsdWUpO307CndpbmRvdy5tdXNpY0FpQXBwbHlJMThuPWFwcGx5STE4bjsKd2luZG93Lk1VU0lDX0FJX0kxOE5fVjE4XzFCPXtMQU5HUyxJMThOLGdldExhbmcsc2V0TGFuZyx0LHBocmFzZSxhcHBseUkxOG4sdHJUZXh0fTsKaWYoZG9jdW1lbnQucmVhZHlTdGF0ZT09PSdsb2FkaW5nJylkb2N1bWVudC5hZGRFdmVudExpc3RlbmVyKCdET01Db250ZW50TG9hZGVkJyxib290c3RyYXAse29uY2U6dHJ1ZX0pOwplbHNlIGJvb3RzdHJhcCgpOwp9KSgpOwo='),c=>c.charCodeAt(0))))</script>
<!-- MUSIC_AI_I18N_V18_1B_END -->

<!-- MUSIC_AI_I18N_V18_1D_HOTFIX_BEGIN -->
<script id="music-ai-i18n-v18-1d-hotfix">eval(new TextDecoder().decode(Uint8Array.from(atob('CihmdW5jdGlvbigpewondXNlIHN0cmljdCc7CgppZiAod2luZG93Ll9fTVVTSUNfQUlfSTE4Tl9WMThfMURfSE9URklYX18pIHJldHVybjsKd2luZG93Ll9fTVVTSUNfQUlfSTE4Tl9WMThfMURfSE9URklYX18gPSB0cnVlOwoKY29uc3QgTUVUQSA9IHsKICBlbjp7ZmxhZzon8J+HrPCfh6cnLG5hbWU6J0VuZ2xpc2gnLGRpcjonbHRyJ30sCiAgZnI6e2ZsYWc6J/Cfh6vwn4e3JyxuYW1lOidGcmFuw6dhaXMnLGRpcjonbHRyJ30sCiAgaGU6e2ZsYWc6J/Cfh67wn4exJyxuYW1lOifXoteR16jXmdeqJyxkaXI6J3J0bCd9LAogIGVzOntmbGFnOifwn4eq8J+HuCcsbmFtZTonRXNwYcOxb2wnLGRpcjonbHRyJ30sCiAgZGU6e2ZsYWc6J/Cfh6nwn4eqJyxuYW1lOidEZXV0c2NoJyxkaXI6J2x0cid9LAogIGl0OntmbGFnOifwn4eu8J+HuScsbmFtZTonSXRhbGlhbm8nLGRpcjonbHRyJ30sCiAgcHQ6e2ZsYWc6J/Cfh7Xwn4e5JyxuYW1lOidQb3J0dWd1w6pzJyxkaXI6J2x0cid9LAogIGFyOntmbGFnOifwn4e48J+HpicsbmFtZTon2KfZhNi52LHYqNmK2KknLGRpcjoncnRsJ30KfTsKCmNvbnN0IFggPSB7CiAgZW46ewogICAgZ3JlZW46J0dSRUVOJywgbGl2ZVByb2dyZXNzOidMaXZlIHByb2dyZXNzJywgbXVsdGlTZWxlY3Q6J011bHRpLXNlbGVjdCcsCiAgICBncHVBZHZpY2U6J05WSURJQS9DVURBIEdQVSBzdWl0YWJsZSBmb3IgbG9jYWwgTVVTSUMgQUkgam9icy4gT25seSBhdm9pZCBoZWF2eSBwYXJhbGxlbCBwcm9jZXNzaW5nLicsCiAgICBncHVVcGRhdGVkOidHUFUgbGl2ZSB1cGRhdGVkJywgZ3B1QWN0aXZlOidHUFUgbGl2ZSBhY3RpdmUnLAogICAgcGxheVNlbGVjdGlvbjon4pa2IFBsYXkgc2VsZWN0aW9uJywgcGF1c2U6J+KPuCBQYXVzZScsIHN0b3A6J+KPuSBTdG9wJywKICAgIG5vU3RlbTonTm8gc3RlbSBzZWxlY3RlZCcsIGxpc3RlblNlZWs6J0xpc3RlbiAvIHNlZWsgYXVkaW8nLAogICAgYmFsYW5jZWQ6J0JhbGFuY2VkIOKAlCB2b2NhbHMgKyBpbnN0cnVtZW50YWwnLAogICAgaW5zdHJ1bWVudGFsSHE6J0NsZWFuIGluc3RydW1lbnRhbCDigJQgVVZSIE1EWCBIUSA0JywKICAgIHJvZm9ybWVyOidVbHRyYS1jbGVhbiB2b2NhbHMg4oCUIE1lbEJhbmQgUm9Gb3JtZXInLAogICAgZm91clN0ZW1zOic0IHN0ZW1zIOKAlCB2b2NhbHMgLyBkcnVtcyAvIGJhc3MgLyBvdGhlcicsCiAgICBsYXN0U3luYzonTGFzdCBzeW5jaHJvbml6YXRpb24gVjMuMTonLAogICAgbGl2ZUluaXQ6J0xpdmUgc3luYyBpbml0aWFsaXplZC4nLAogICAgbm9HZW5lcmF0ZWQ6J05vIGdlbmVyYXRlZCBmaWxlIGRldGVjdGVkIGZvciB0aGlzIGpvYi4nLAogICAgYmFjazonQmFjayB0byBkYXNoYm9hcmQnLAogICAgcXVpdDonUXVpdCcsCiAgICBzaHV0ZG93bkNvbmZpcm06J1F1aXQgTVVTSUMgQUkgRGFzaGJvYXJkIGFuZCBzdG9wIHRoZSBsb2NhbCBiYWNrZW5kPyBDdXJyZW50IHByb2Nlc3Npbmcgd2lsbCBiZSBpbnRlcnJ1cHRlZC4nLAogICAgc2h1dGRvd25UaXRsZTonUXVpdCBkYXNoYm9hcmQgYW5kIHN0b3AgYmFja2VuZCcKICB9LAogIGZyOnsKICAgIGdyZWVuOidWRVJUJywgbGl2ZVByb2dyZXNzOidQcm9ncmVzc2lvbiBsaXZlJywgbXVsdGlTZWxlY3Q6J1PDqWxlY3Rpb24gbXVsdGlwbGUnLAogICAgZ3B1QWR2aWNlOidHUFUgTlZJRElBL0NVREEgYWRhcHTDqSBhdXggam9icyBNVVNJQyBBSSBsb2NhdXguIMOJdml0ZSBzZXVsZW1lbnQgbGVzIHRyYWl0ZW1lbnRzIGxvdXJkcyBlbiBwYXJhbGzDqGxlLicsCiAgICBncHVVcGRhdGVkOidHUFUgbGl2ZSBtaXMgw6Agam91cicsIGdwdUFjdGl2ZTonR1BVIGxpdmUgYWN0aWYnLAogICAgcGxheVNlbGVjdGlvbjon4pa2IExpcmUgbGEgc8OpbGVjdGlvbicsIHBhdXNlOifij7ggUGF1c2UnLCBzdG9wOifij7kgU3RvcCcsCiAgICBub1N0ZW06J0F1Y3VuIHN0ZW0gc8OpbGVjdGlvbm7DqScsIGxpc3RlblNlZWs6J8OJY291dGVyIC8gYXZhbmNlciBkYW5zIGzigJlhdWRpbycsCiAgICBiYWxhbmNlZDonw4lxdWlsaWJyw6kg4oCUIHZvY2FscyArIGluc3RydW1lbnRhbCcsCiAgICBpbnN0cnVtZW50YWxIcTonSW5zdHJ1bWVudGFsIHByb3ByZSDigJQgVVZSIE1EWCBIUSA0JywKICAgIHJvZm9ybWVyOidWb2l4IHVsdHJhIHByb3ByZSDigJQgTWVsQmFuZCBSb0Zvcm1lcicsCiAgICBmb3VyU3RlbXM6JzQgc3RlbXMg4oCUIHZvY2FscyAvIGRydW1zIC8gYmFzcyAvIG90aGVyJywKICAgIGxhc3RTeW5jOidEZXJuacOocmUgc3luY2hyb25pc2F0aW9uIFYzLjEgOicsCiAgICBsaXZlSW5pdDonU3luY2hyb25pc2F0aW9uIGxpdmUgaW5pdGlhbGlzw6llLicsCiAgICBub0dlbmVyYXRlZDonQXVjdW4gZmljaGllciBnw6luw6lyw6kgZMOpdGVjdMOpIHBvdXIgY2Ugam9iLicsCiAgICBiYWNrOidSZXRvdXIgZGFzaGJvYXJkJywKICAgIHF1aXQ6J1F1aXR0ZXInLAogICAgc2h1dGRvd25Db25maXJtOidRdWl0dGVyIE1VU0lDIEFJIERhc2hib2FyZCBldCBhcnLDqnRlciBsZSBiYWNrZW5kIGxvY2FsID8gTGVzIHRyYWl0ZW1lbnRzIGVuIGNvdXJzIHNlcm9udCBpbnRlcnJvbXB1cy4nLAogICAgc2h1dGRvd25UaXRsZTonUXVpdHRlciBsZSBkYXNoYm9hcmQgZXQgYXJyw6p0ZXIgbGUgYmFja2VuZCcKICB9LAogIGhlOnsKICAgIGdyZWVuOifXmdeo15XXpycsIGxpdmVQcm9ncmVzczon15TXqten15PXnteV16og15fXmdeUJywgbXVsdGlTZWxlY3Q6J9eR15fXmdeo15Qg157XqNeV15HXlCcsCiAgICBncHVBZHZpY2U6J0dQVSDXqdecIE5WSURJQS9DVURBINee16rXkNeZ150g15zXntep15nXnteV16ogTVVTSUMgQUkg157Xp9eV157XmdeV16ouINeo16cg15TXmdee16DXoiDXntei15nXkdeV15PXmdedINeb15HXk9eZ150g15HXnten15HXmdecLicsCiAgICBncHVVcGRhdGVkOidHUFUg15fXmSDXoteV15PXm9efJywgZ3B1QWN0aXZlOidHUFUg15fXmSDXpNei15nXnCcsCiAgICBwbGF5U2VsZWN0aW9uOifilrYg16DXktefINeR15fXmdeo15QnLCBwYXVzZTon4o+4INeU16nXlNeZ15QnLCBzdG9wOifij7kg16LXpteZ16jXlCcsCiAgICBub1N0ZW06J9ec15Ag16DXkdeX16ggc3RlbScsIGxpc3RlblNlZWs6J9eU15DXlteg15QgLyDXk9eZ15zXldeSINeR15DXldeT15nXlScsCiAgICBiYWxhbmNlZDon157XkNeV15bXnyDigJQg16nXmdeo15QgKyDXkNeZ16DXodeY16jXldee16DXmNec15knLAogICAgaW5zdHJ1bWVudGFsSHE6J9eQ15nXoNeh15jXqNeV157XoNeY15zXmSDXoNen15kg4oCUIFVWUiBNRFggSFEgNCcsCiAgICByb2Zvcm1lcjon16nXmdeo15Qg16DXp9eZ15nXlCDXkdee15nXldeX15Mg4oCUIE1lbEJhbmQgUm9Gb3JtZXInLAogICAgZm91clN0ZW1zOic0IHN0ZW1zIOKAlCB2b2NhbHMgLyBkcnVtcyAvIGJhc3MgLyBvdGhlcicsCiAgICBsYXN0U3luYzon16HXoNeb16jXldefINeQ15fXqNeV158gVjMuMTonLAogICAgbGl2ZUluaXQ6J9eh16DXm9eo15XXnyDXl9eZINeQ15XXqteX15wuJywKICAgIG5vR2VuZXJhdGVkOifXnNeQINeW15XXlNeUINen15XXkdelINep16DXldem16gg16LXkdeV16gg157XqdeZ157XlCDXlteVLicsCiAgICBiYWNrOifXl9eW16jXlCDXnNeT16nXkdeV16jXkycsCiAgICBxdWl0OifXmdem15nXkNeUJywKICAgIHNodXRkb3duQ29uZmlybTon15zXpteQ16og154tTVVTSUMgQUkgRGFzaGJvYXJkINeV15zXotem15XXqCDXkNeqINeU16nXqNeqINeU157Xp9eV157XmT8g16rXlNec15nXm9eZ150g16TXoteZ15zXmdedINeZ15XXpNeh16fXlS4nLAogICAgc2h1dGRvd25UaXRsZTon15nXpteZ15DXlCDXnteU15PXqdeR15XXqNeTINeV16LXpteZ16jXqiDXlNep16jXqicKICB9LAogIGVzOnsKICAgIGdyZWVuOidWRVJERScsIGxpdmVQcm9ncmVzczonUHJvZ3Jlc28gZW4gdml2bycsIG11bHRpU2VsZWN0OidTZWxlY2Npw7NuIG3Dumx0aXBsZScsCiAgICBncHVBZHZpY2U6J0dQVSBOVklESUEvQ1VEQSBhZGVjdWFkYSBwYXJhIGpvYnMgbG9jYWxlcyBkZSBNVVNJQyBBSS4gRXZpdGEgc29sbyBwcm9jZXNvcyBwZXNhZG9zIGVuIHBhcmFsZWxvLicsCiAgICBncHVVcGRhdGVkOidHUFUgZW4gdml2byBhY3R1YWxpemFkbycsIGdwdUFjdGl2ZTonR1BVIGVuIHZpdm8gYWN0aXZvJywKICAgIHBsYXlTZWxlY3Rpb246J+KWtiBSZXByb2R1Y2lyIHNlbGVjY2nDs24nLCBwYXVzZTon4o+4IFBhdXNhJywgc3RvcDon4o+5IERldGVuZXInLAogICAgbm9TdGVtOidOaW5nw7puIHN0ZW0gc2VsZWNjaW9uYWRvJywgbGlzdGVuU2VlazonRXNjdWNoYXIgLyBhdmFuemFyIGF1ZGlvJywKICAgIGJhbGFuY2VkOidFcXVpbGlicmFkbyDigJQgdm9jZXMgKyBpbnN0cnVtZW50YWwnLAogICAgaW5zdHJ1bWVudGFsSHE6J0luc3RydW1lbnRhbCBsaW1waW8g4oCUIFVWUiBNRFggSFEgNCcsCiAgICByb2Zvcm1lcjonVm9jZXMgdWx0cmEgbGltcGlhcyDigJQgTWVsQmFuZCBSb0Zvcm1lcicsCiAgICBmb3VyU3RlbXM6JzQgc3RlbXMg4oCUIHZvY2FscyAvIGRydW1zIC8gYmFzcyAvIG90aGVyJywKICAgIGxhc3RTeW5jOifDmmx0aW1hIHNpbmNyb25pemFjacOzbiBWMy4xOicsCiAgICBsaXZlSW5pdDonU2luY3Jvbml6YWNpw7NuIGVuIHZpdm8gaW5pY2lhbGl6YWRhLicsCiAgICBub0dlbmVyYXRlZDonTm8gc2UgZGV0ZWN0w7MgbmluZ8O6biBhcmNoaXZvIGdlbmVyYWRvIHBhcmEgZXN0ZSBqb2IuJywKICAgIGJhY2s6J1ZvbHZlciBhbCBkYXNoYm9hcmQnLAogICAgcXVpdDonU2FsaXInLAogICAgc2h1dGRvd25Db25maXJtOifCv1NhbGlyIGRlIE1VU0lDIEFJIERhc2hib2FyZCB5IGRldGVuZXIgZWwgYmFja2VuZCBsb2NhbD8gTG9zIHByb2Nlc29zIGFjdGl2b3Mgc2UgaW50ZXJydW1waXLDoW4uJywKICAgIHNodXRkb3duVGl0bGU6J1NhbGlyIGRlbCBkYXNoYm9hcmQgeSBkZXRlbmVyIGJhY2tlbmQnCiAgfSwKICBkZTp7CiAgICBncmVlbjonR1LDnE4nLCBsaXZlUHJvZ3Jlc3M6J0xpdmUtRm9ydHNjaHJpdHQnLCBtdWx0aVNlbGVjdDonTWVocmZhY2hhdXN3YWhsJywKICAgIGdwdUFkdmljZTonTlZJRElBL0NVREEtR1BVIGdlZWlnbmV0IGbDvHIgbG9rYWxlIE1VU0lDIEFJLUpvYnMuIE51ciBzY2h3ZXJlIHBhcmFsbGVsZSBWZXJhcmJlaXR1bmcgdmVybWVpZGVuLicsCiAgICBncHVVcGRhdGVkOidHUFUgbGl2ZSBha3R1YWxpc2llcnQnLCBncHVBY3RpdmU6J0dQVSBsaXZlIGFrdGl2JywKICAgIHBsYXlTZWxlY3Rpb246J+KWtiBBdXN3YWhsIGFic3BpZWxlbicsIHBhdXNlOifij7ggUGF1c2UnLCBzdG9wOifij7kgU3RvcCcsCiAgICBub1N0ZW06J0tlaW4gU3RlbSBhdXNnZXfDpGhsdCcsIGxpc3RlblNlZWs6J0FuaMO2cmVuIC8gaW0gQXVkaW8gc3ByaW5nZW4nLAogICAgYmFsYW5jZWQ6J0F1c2dld29nZW4g4oCUIEdlc2FuZyArIEluc3RydW1lbnRhbCcsCiAgICBpbnN0cnVtZW50YWxIcTonU2F1YmVyZXMgSW5zdHJ1bWVudGFsIOKAlCBVVlIgTURYIEhRIDQnLAogICAgcm9mb3JtZXI6J1NlaHIgc2F1YmVyZSBWb2NhbHMg4oCUIE1lbEJhbmQgUm9Gb3JtZXInLAogICAgZm91clN0ZW1zOic0IHN0ZW1zIOKAlCB2b2NhbHMgLyBkcnVtcyAvIGJhc3MgLyBvdGhlcicsCiAgICBsYXN0U3luYzonTGV0enRlIFN5bmNocm9uaXNpZXJ1bmcgVjMuMTonLAogICAgbGl2ZUluaXQ6J0xpdmUtU3luY2hyb25pc2llcnVuZyBpbml0aWFsaXNpZXJ0LicsCiAgICBub0dlbmVyYXRlZDonS2VpbmUgZXJ6ZXVndGUgRGF0ZWkgZsO8ciBkaWVzZW4gSm9iIGVya2FubnQuJywKICAgIGJhY2s6J1p1csO8Y2sgenVtIERhc2hib2FyZCcsCiAgICBxdWl0OidCZWVuZGVuJywKICAgIHNodXRkb3duQ29uZmlybTonTVVTSUMgQUkgRGFzaGJvYXJkIGJlZW5kZW4gdW5kIGxva2FsZXMgQmFja2VuZCBzdG9wcGVuPyBMYXVmZW5kZSBQcm96ZXNzZSB3ZXJkZW4gdW50ZXJicm9jaGVuLicsCiAgICBzaHV0ZG93blRpdGxlOidEYXNoYm9hcmQgYmVlbmRlbiB1bmQgQmFja2VuZCBzdG9wcGVuJwogIH0sCiAgaXQ6ewogICAgZ3JlZW46J1ZFUkRFJywgbGl2ZVByb2dyZXNzOidBdmFuemFtZW50byBsaXZlJywgbXVsdGlTZWxlY3Q6J1NlbGV6aW9uZSBtdWx0aXBsYScsCiAgICBncHVBZHZpY2U6J0dQVSBOVklESUEvQ1VEQSBhZGF0dGEgYWkgam9iIGxvY2FsaSBNVVNJQyBBSS4gRXZpdGEgc29sbyBlbGFib3JhemlvbmkgcGVzYW50aSBpbiBwYXJhbGxlbG8uJywKICAgIGdwdVVwZGF0ZWQ6J0dQVSBsaXZlIGFnZ2lvcm5hdGEnLCBncHVBY3RpdmU6J0dQVSBsaXZlIGF0dGl2YScsCiAgICBwbGF5U2VsZWN0aW9uOifilrYgUmlwcm9kdWNpIHNlbGV6aW9uZScsIHBhdXNlOifij7ggUGF1c2EnLCBzdG9wOifij7kgU3RvcCcsCiAgICBub1N0ZW06J05lc3N1bm8gc3RlbSBzZWxlemlvbmF0bycsIGxpc3RlblNlZWs6J0FzY29sdGEgLyBhdmFuemEgYXVkaW8nLAogICAgYmFsYW5jZWQ6J0VxdWlsaWJyYXRvIOKAlCB2b2NlICsgc3RydW1lbnRhbGUnLAogICAgaW5zdHJ1bWVudGFsSHE6J1N0cnVtZW50YWxlIHB1bGl0byDigJQgVVZSIE1EWCBIUSA0JywKICAgIHJvZm9ybWVyOidWb2NlIHVsdHJhIHB1bGl0YSDigJQgTWVsQmFuZCBSb0Zvcm1lcicsCiAgICBmb3VyU3RlbXM6JzQgc3RlbXMg4oCUIHZvY2FscyAvIGRydW1zIC8gYmFzcyAvIG90aGVyJywKICAgIGxhc3RTeW5jOidVbHRpbWEgc2luY3Jvbml6emF6aW9uZSBWMy4xOicsCiAgICBsaXZlSW5pdDonU2luY3Jvbml6emF6aW9uZSBsaXZlIGluaXppYWxpenphdGEuJywKICAgIG5vR2VuZXJhdGVkOidOZXNzdW4gZmlsZSBnZW5lcmF0byByaWxldmF0byBwZXIgcXVlc3RvIGpvYi4nLAogICAgYmFjazonVG9ybmEgYWxsYSBkYXNoYm9hcmQnLAogICAgcXVpdDonRXNjaScsCiAgICBzaHV0ZG93bkNvbmZpcm06J1VzY2lyZSBkYSBNVVNJQyBBSSBEYXNoYm9hcmQgZSBhcnJlc3RhcmUgaWwgYmFja2VuZCBsb2NhbGU/IEkgcHJvY2Vzc2kgaW4gY29yc28gc2FyYW5ubyBpbnRlcnJvdHRpLicsCiAgICBzaHV0ZG93blRpdGxlOidFc2NpIGRhbCBkYXNoYm9hcmQgZSBhcnJlc3RhIGlsIGJhY2tlbmQnCiAgfSwKICBwdDp7CiAgICBncmVlbjonVkVSREUnLCBsaXZlUHJvZ3Jlc3M6J1Byb2dyZXNzbyBhbyB2aXZvJywgbXVsdGlTZWxlY3Q6J1NlbGXDp8OjbyBtw7psdGlwbGEnLAogICAgZ3B1QWR2aWNlOidHUFUgTlZJRElBL0NVREEgYWRlcXVhZGEgcGFyYSBqb2JzIGxvY2FpcyBkbyBNVVNJQyBBSS4gRXZpdGUgYXBlbmFzIHByb2Nlc3NhbWVudG9zIHBlc2Fkb3MgZW0gcGFyYWxlbG8uJywKICAgIGdwdVVwZGF0ZWQ6J0dQVSBhbyB2aXZvIGF0dWFsaXphZG8nLCBncHVBY3RpdmU6J0dQVSBhbyB2aXZvIGF0aXZvJywKICAgIHBsYXlTZWxlY3Rpb246J+KWtiBSZXByb2R1emlyIHNlbGXDp8OjbycsIHBhdXNlOifij7ggUGF1c2EnLCBzdG9wOifij7kgUGFyYXInLAogICAgbm9TdGVtOidOZW5odW0gc3RlbSBzZWxlY2lvbmFkbycsIGxpc3RlblNlZWs6J091dmlyIC8gYXZhbsOnYXIgbm8gw6F1ZGlvJywKICAgIGJhbGFuY2VkOidFcXVpbGlicmFkbyDigJQgdm9jYWlzICsgaW5zdHJ1bWVudGFsJywKICAgIGluc3RydW1lbnRhbEhxOidJbnN0cnVtZW50YWwgbGltcG8g4oCUIFVWUiBNRFggSFEgNCcsCiAgICByb2Zvcm1lcjonVm9jYWlzIHVsdHJhIGxpbXBvcyDigJQgTWVsQmFuZCBSb0Zvcm1lcicsCiAgICBmb3VyU3RlbXM6JzQgc3RlbXMg4oCUIHZvY2FscyAvIGRydW1zIC8gYmFzcyAvIG90aGVyJywKICAgIGxhc3RTeW5jOifDmmx0aW1hIHNpbmNyb25pemHDp8OjbyBWMy4xOicsCiAgICBsaXZlSW5pdDonU2luY3Jvbml6YcOnw6NvIGFvIHZpdm8gaW5pY2lhbGl6YWRhLicsCiAgICBub0dlbmVyYXRlZDonTmVuaHVtIGFycXVpdm8gZ2VyYWRvIGRldGVjdGFkbyBwYXJhIGVzdGUgam9iLicsCiAgICBiYWNrOidWb2x0YXIgYW8gZGFzaGJvYXJkJywKICAgIHF1aXQ6J1NhaXInLAogICAgc2h1dGRvd25Db25maXJtOidTYWlyIGRvIE1VU0lDIEFJIERhc2hib2FyZCBlIHBhcmFyIG8gYmFja2VuZCBsb2NhbD8gUHJvY2Vzc29zIGVtIGFuZGFtZW50byBzZXLDo28gaW50ZXJyb21waWRvcy4nLAogICAgc2h1dGRvd25UaXRsZTonU2FpciBkbyBkYXNoYm9hcmQgZSBwYXJhciBiYWNrZW5kJwogIH0sCiAgYXI6ewogICAgZ3JlZW46J9ij2K7YttixJywgbGl2ZVByb2dyZXNzOifYqtmC2K/ZhSDZhdio2KfYtNixJywgbXVsdGlTZWxlY3Q6J9iq2K3Yr9mK2K8g2YXYqti52K/YrycsCiAgICBncHVBZHZpY2U6J9mF2LnYp9mE2KwgTlZJRElBL0NVREEg2YXZhtin2LPYqCDZhNmF2YfYp9mFIE1VU0lDIEFJINin2YTZhdit2YTZitipLiDYqtis2YbYqCDZgdmC2Lcg2KfZhNmF2LnYp9mE2KzYp9iqINin2YTYq9mC2YrZhNipINio2KfZhNiq2YjYp9iy2YouJywKICAgIGdwdVVwZGF0ZWQ6J9iq2YUg2KrYrdiv2YrYqyBHUFUg2KfZhNmF2KjYp9i02LEnLCBncHVBY3RpdmU6J0dQVSDYp9mE2YXYqNin2LTYsSDZhti02LcnLAogICAgcGxheVNlbGVjdGlvbjon4pa2INiq2LTYutmK2YQg2KfZhNiq2K3Yr9mK2K8nLCBwYXVzZTon4o+4INil2YrZgtin2YEg2YXYpNmC2KonLCBzdG9wOifij7kg2KXZitmC2KfZgScsCiAgICBub1N0ZW06J9mE2YUg2YrYqtmFINiq2K3Yr9mK2K8g2KPZiiBzdGVtJywgbGlzdGVuU2Vlazon2KfYs9iq2YXYp9i5IC8g2KrZgtiv2YrZhSDYp9mE2LXZiNiqJywKICAgIGJhbGFuY2VkOifZhdiq2YjYp9iy2YYg4oCUINi62YbYp9ihICsg2YXZiNiz2YrZgtmJJywKICAgIGluc3RydW1lbnRhbEhxOifZhdmI2LPZitmC2Ykg2YbYuNmK2YHYqSDigJQgVVZSIE1EWCBIUSA0JywKICAgIHJvZm9ybWVyOifYutmG2KfYoSDZhti42YrZgSDYrNiv2YvYpyDigJQgTWVsQmFuZCBSb0Zvcm1lcicsCiAgICBmb3VyU3RlbXM6JzQgc3RlbXMg4oCUIHZvY2FscyAvIGRydW1zIC8gYmFzcyAvIG90aGVyJywKICAgIGxhc3RTeW5jOifYotiu2LEg2YXYstin2YXZhtipIFYzLjE6JywKICAgIGxpdmVJbml0OifYqtmF2Kog2KrZh9mK2KbYqSDYp9mE2YXYstin2YXZhtipINin2YTZhdio2KfYtNix2KkuJywKICAgIG5vR2VuZXJhdGVkOifZhNmFINmK2KrZhSDYp9mD2KrYtNin2YEg2KPZiiDZhdmE2YEg2KrZhSDYpdmG2LTYp9ik2Ycg2YTZh9iw2Ycg2KfZhNmF2YfZhdipLicsCiAgICBiYWNrOifYp9mE2LnZiNiv2Kkg2KXZhNmJINmE2YjYrdipINin2YTYqtit2YPZhScsCiAgICBxdWl0OifYrtix2YjYrCcsCiAgICBzaHV0ZG93bkNvbmZpcm06J9in2YTYrtix2YjYrCDZhdmGIE1VU0lDIEFJIERhc2hib2FyZCDZiNil2YrZgtin2YEg2KfZhNiu2KfYr9mFINin2YTZhdit2YTZitifINiz2YrYqtmFINil2YrZgtin2YEg2KfZhNi52YXZhNmK2KfYqiDYp9mE2KzYp9ix2YrYqS4nLAogICAgc2h1dGRvd25UaXRsZTon2KfZhNiu2LHZiNisINmF2YYg2KfZhNmE2YjYrdipINmI2KXZitmC2KfZgSDYp9mE2K7Yp9iv2YUnCiAgfQp9OwoKZnVuY3Rpb24gbGFuZygpewogIHRyeXsKICAgIGNvbnN0IHEgPSBuZXcgVVJMU2VhcmNoUGFyYW1zKGxvY2F0aW9uLnNlYXJjaCkuZ2V0KCdsYW5nJyk7CiAgICBpZihxICYmIE1FVEFbcV0pIHJldHVybiBxOwogIH1jYXRjaChlKXt9CiAgdHJ5ewogICAgY29uc3QgcyA9IGxvY2FsU3RvcmFnZS5nZXRJdGVtKCdtdXNpY19haV91aV9sYW5nJyk7CiAgICBpZihzICYmIE1FVEFbc10pIHJldHVybiBzOwogIH1jYXRjaChlKXt9CiAgcmV0dXJuICdlbic7Cn0KCmZ1bmN0aW9uIHRyKGspewogIGNvbnN0IGwgPSBsYW5nKCk7CiAgcmV0dXJuIChYW2xdICYmIFhbbF1ba10pIHx8IChYLmVuICYmIFguZW5ba10pIHx8IGs7Cn0KCmZ1bmN0aW9uIHBlcnNpc3QobCl7CiAgdHJ5ewogICAgbG9jYWxTdG9yYWdlLnNldEl0ZW0oJ211c2ljX2FpX3VpX2xhbmcnLCBsKTsKICAgIGxvY2FsU3RvcmFnZS5zZXRJdGVtKCdtdXNpY19haV9pMThuX3ZlcnNpb24nLCAnMTguMUInKTsKICAgIGRvY3VtZW50LmNvb2tpZSA9ICdtdXNpY19haV91aV9sYW5nPScgKyBlbmNvZGVVUklDb21wb25lbnQobCkgKyAnOyBNYXgtQWdlPTMxNTM2MDAwOyBQYXRoPS87IFNhbWVTaXRlPUxheCc7CiAgfWNhdGNoKGUpe30KfQoKZnVuY3Rpb24gaW5qZWN0U3R5bGUoKXsKICBpZihkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnbXVzaWMtYWktaTE4bi12MTgtMWQtc3R5bGUnKSkgcmV0dXJuOwogIGNvbnN0IHN0ID0gZG9jdW1lbnQuY3JlYXRlRWxlbWVudCgnc3R5bGUnKTsKICBzdC5pZCA9ICdtdXNpYy1haS1pMThuLXYxOC0xZC1zdHlsZSc7CiAgc3QudGV4dENvbnRlbnQgPSBgCiNtdXNpY0FpSm9iTGl2ZVYxOF8xQntkaXNwbGF5Om5vbmUhaW1wb3J0YW50O3Zpc2liaWxpdHk6aGlkZGVuIWltcG9ydGFudDtoZWlnaHQ6MCFpbXBvcnRhbnQ7bWluLWhlaWdodDowIWltcG9ydGFudDttYXJnaW46MCFpbXBvcnRhbnQ7cGFkZGluZzowIWltcG9ydGFudDtib3JkZXI6MCFpbXBvcnRhbnQ7b3ZlcmZsb3c6aGlkZGVuIWltcG9ydGFudH0KI211c2ljQWlMYW5nU3dpdGNoLm11c2ljQWlMYW5nQ29tcGFjdFYxOER7CiAgcG9zaXRpb246Zml4ZWQhaW1wb3J0YW50O3RvcDoxNHB4IWltcG9ydGFudDtyaWdodDoxNHB4IWltcG9ydGFudDtsZWZ0OmF1dG8haW1wb3J0YW50O3otaW5kZXg6OTk5OTkhaW1wb3J0YW50OwogIGRpc3BsYXk6YmxvY2shaW1wb3J0YW50O3BhZGRpbmc6MCFpbXBvcnRhbnQ7Ym9yZGVyOjAhaW1wb3J0YW50O2JhY2tncm91bmQ6dHJhbnNwYXJlbnQhaW1wb3J0YW50O2JveC1zaGFkb3c6bm9uZSFpbXBvcnRhbnQ7ZGlyZWN0aW9uOmx0ciFpbXBvcnRhbnQKfQpodG1sW2Rpcj0icnRsIl0gI211c2ljQWlMYW5nU3dpdGNoLm11c2ljQWlMYW5nQ29tcGFjdFYxOER7bGVmdDoxNHB4IWltcG9ydGFudDtyaWdodDphdXRvIWltcG9ydGFudH0KLmxhbmdNYWluVjE4RHsKICBkaXNwbGF5OmZsZXg7YWxpZ24taXRlbXM6Y2VudGVyO2dhcDo3cHg7aGVpZ2h0OjM0cHg7cGFkZGluZzowIDEycHg7Ym9yZGVyLXJhZGl1czo5OTlweDsKICBib3JkZXI6MXB4IHNvbGlkIHJnYmEoMTIwLDIyMCwyNTUsLjM0KTtjb2xvcjojZTVmOGZmO2JhY2tncm91bmQ6cmdiYSg1LDEwLDI0LC43Nik7CiAgYm94LXNoYWRvdzowIDAgMjJweCByZ2JhKDAsMjAwLDI1NSwuMTgpLCBpbnNldCAwIDFweCAwIHJnYmEoMjU1LDI1NSwyNTUsLjA4KTsKICBiYWNrZHJvcC1maWx0ZXI6Ymx1cigxNHB4KTtjdXJzb3I6cG9pbnRlcjtmb250LXdlaWdodDo5MDAKfQoubGFuZ01lbnVWMThEewogIHBvc2l0aW9uOmFic29sdXRlO3RvcDo0MnB4O3JpZ2h0OjA7bWluLXdpZHRoOjE3OHB4O3BhZGRpbmc6OHB4O2JvcmRlci1yYWRpdXM6MThweDsKICBib3JkZXI6MXB4IHNvbGlkIHJnYmEoMTIwLDIyMCwyNTUsLjI4KTtiYWNrZ3JvdW5kOnJnYmEoNSwxMCwyNCwuOTQpOwogIGJveC1zaGFkb3c6MCAyNHB4IDcwcHggcmdiYSgwLDAsMCwuNDQpLDAgMCAyOHB4IHJnYmEoMCwyMDAsMjU1LC4xMyk7YmFja2Ryb3AtZmlsdGVyOmJsdXIoMTZweCkKfQpodG1sW2Rpcj0icnRsIl0gLmxhbmdNZW51VjE4RHtsZWZ0OjA7cmlnaHQ6YXV0b30KLmxhbmdNZW51VjE4RFtoaWRkZW5de2Rpc3BsYXk6bm9uZSFpbXBvcnRhbnR9Ci5sYW5nTWVudVYxOEQgYnV0dG9uewogIHdpZHRoOjEwMCU7ZGlzcGxheTpmbGV4O2FsaWduLWl0ZW1zOmNlbnRlcjtnYXA6MTBweDtwYWRkaW5nOjlweCAxMHB4O2JvcmRlcjowO2JvcmRlci1yYWRpdXM6MTNweDsKICBjb2xvcjojZGZmOGZmO2JhY2tncm91bmQ6dHJhbnNwYXJlbnQ7Y3Vyc29yOnBvaW50ZXI7dGV4dC1hbGlnbjpsZWZ0Cn0KLmxhbmdNZW51VjE4RCBidXR0b246aG92ZXIsLmxhbmdNZW51VjE4RCBidXR0b24uYWN0aXZle2JhY2tncm91bmQ6cmdiYSgwLDIyMCwyNTUsLjEzKX0KLmNvZGVWMThEe2ZvbnQtc2l6ZToxMnB4O2xldHRlci1zcGFjaW5nOi4wNGVtfQpgOwogIGRvY3VtZW50LmhlYWQuYXBwZW5kQ2hpbGQoc3QpOwp9CgpmdW5jdGlvbiByZW1vdmVEdXBsaWNhdGVKb2JCYXIoKXsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcjbXVzaWNBaUpvYkxpdmVWMThfMUInKS5mb3JFYWNoKGUgPT4gewogICAgZS5zdHlsZS5kaXNwbGF5ID0gJ25vbmUnOwogICAgZS5zdHlsZS52aXNpYmlsaXR5ID0gJ2hpZGRlbic7CiAgICBlLnN0eWxlLmhlaWdodCA9ICcwJzsKICAgIGUuc3R5bGUubWFyZ2luID0gJzAnOwogICAgZS5zdHlsZS5wYWRkaW5nID0gJzAnOwogICAgZS5zdHlsZS5vdmVyZmxvdyA9ICdoaWRkZW4nOwogIH0pOwp9CgpmdW5jdGlvbiBjb21wYWN0TGFuZ1N3aXRjaCgpewogIGNvbnN0IGJveCA9IGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdtdXNpY0FpTGFuZ1N3aXRjaCcpOwogIGlmKCFib3gpIHJldHVybjsKCiAgY29uc3QgbCA9IGxhbmcoKTsKICBjb25zdCBtID0gTUVUQVtsXSB8fCBNRVRBLmVuOwoKICBpZihib3guZGF0YXNldC52MThkTGFuZyA9PT0gbCAmJiBib3guY2xhc3NMaXN0LmNvbnRhaW5zKCdtdXNpY0FpTGFuZ0NvbXBhY3RWMThEJykpIHJldHVybjsKCiAgYm94LmRhdGFzZXQudjE4ZExhbmcgPSBsOwogIGJveC5jbGFzc05hbWUgPSAnbXVzaWNBaUxhbmdDb21wYWN0VjE4RCc7CiAgYm94LmlubmVySFRNTCA9CiAgICAnPGJ1dHRvbiB0eXBlPSJidXR0b24iIGNsYXNzPSJsYW5nTWFpblYxOEQiIGFyaWEtbGFiZWw9Ikxhbmd1YWdlIj4nICsKICAgICAgJzxzcGFuIGNsYXNzPSJmbGFnVjE4RCI+JyArIG0uZmxhZyArICc8L3NwYW4+PHNwYW4gY2xhc3M9ImNvZGVWMThEIj4nICsgbC50b1VwcGVyQ2FzZSgpICsgJzwvc3Bhbj4nICsKICAgICc8L2J1dHRvbj4nICsKICAgICc8ZGl2IGNsYXNzPSJsYW5nTWVudVYxOEQiIGhpZGRlbj48L2Rpdj4nOwoKICBjb25zdCBtZW51ID0gYm94LnF1ZXJ5U2VsZWN0b3IoJy5sYW5nTWVudVYxOEQnKTsKCiAgT2JqZWN0LmtleXMoTUVUQSkuZm9yRWFjaChjb2RlID0+IHsKICAgIGNvbnN0IGIgPSBkb2N1bWVudC5jcmVhdGVFbGVtZW50KCdidXR0b24nKTsKICAgIGIudHlwZSA9ICdidXR0b24nOwogICAgYi5kYXRhc2V0LmxhbmcgPSBjb2RlOwogICAgYi5jbGFzc05hbWUgPSBjb2RlID09PSBsID8gJ2FjdGl2ZScgOiAnJzsKICAgIGIuaW5uZXJIVE1MID0gJzxzcGFuPicgKyBNRVRBW2NvZGVdLmZsYWcgKyAnPC9zcGFuPjxzcGFuPicgKyBNRVRBW2NvZGVdLm5hbWUgKyAnPC9zcGFuPic7CiAgICBiLmFkZEV2ZW50TGlzdGVuZXIoJ2NsaWNrJywgKCkgPT4gewogICAgICBwZXJzaXN0KGNvZGUpOwogICAgICBjb25zdCB1ID0gbmV3IFVSTChsb2NhdGlvbi5ocmVmKTsKICAgICAgdS5zZWFyY2hQYXJhbXMuc2V0KCdsYW5nJywgY29kZSk7CiAgICAgIGxvY2F0aW9uLmFzc2lnbih1LnRvU3RyaW5nKCkpOwogICAgfSk7CiAgICBtZW51LmFwcGVuZENoaWxkKGIpOwogIH0pOwoKICBib3gucXVlcnlTZWxlY3RvcignLmxhbmdNYWluVjE4RCcpLmFkZEV2ZW50TGlzdGVuZXIoJ2NsaWNrJywgZSA9PiB7CiAgICBlLnN0b3BQcm9wYWdhdGlvbigpOwogICAgbWVudS5oaWRkZW4gPSAhbWVudS5oaWRkZW47CiAgfSk7CgogIG1lbnUuYWRkRXZlbnRMaXN0ZW5lcignY2xpY2snLCBlID0+IGUuc3RvcFByb3BhZ2F0aW9uKCkpOwogIGRvY3VtZW50LmFkZEV2ZW50TGlzdGVuZXIoJ2NsaWNrJywgKCkgPT4geyBtZW51LmhpZGRlbiA9IHRydWU7IH0pOwp9CgpmdW5jdGlvbiBzZXRUZXh0KHNlbGVjdG9yLCB2YWx1ZSl7CiAgY29uc3QgZWwgPSBkb2N1bWVudC5xdWVyeVNlbGVjdG9yKHNlbGVjdG9yKTsKICBpZihlbCkgZWwudGV4dENvbnRlbnQgPSB2YWx1ZTsKfQoKZnVuY3Rpb24gcGF0Y2hHcHUoKXsKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuZ3B1QWR2aWNlJykuZm9yRWFjaChlID0+IGUudGV4dENvbnRlbnQgPSB0cignZ3B1QWR2aWNlJykpOwoKICBkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuZ3B1SGVhbHRoVG9wIHNwYW46bm90KC5ncHVMaWdodCknKS5mb3JFYWNoKGUgPT4gewogICAgY29uc3QgdHh0ID0gZS50ZXh0Q29udGVudCB8fCAnJzsKICAgIGUudGV4dENvbnRlbnQgPSB0eHQucmVwbGFjZSgvXihWRVJUfEdSRUVOfEdSw5xOfFZFUkRFfNeZ16jXldenfNij2K7YttixKS91LCB0cignZ3JlZW4nKSk7CiAgfSk7CgogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy5ncHVMaXZlU3RhdHVzJykuZm9yRWFjaChlID0+IHsKICAgIGNvbnN0IHR4dCA9IGUudGV4dENvbnRlbnQgfHwgJyc7CiAgICBjb25zdCB0aW1lID0gdHh0LmluY2x1ZGVzKCfCtycpID8gJyDCtyAnICsgdHh0LnNwbGl0KCfCtycpLnBvcCgpLnRyaW0oKSA6ICcnOwogICAgaWYoL21pcyDDoCBqb3VyfHVwZGF0ZWR8YWdnaW9ybmF0YXxhY3R1YWxpemFkb3xhdHVhbGl6YWRvfGFrdHVhbGlzaWVydHzXoteV15PXm9effNiq2K3Yr9mK2KsvdS50ZXN0KHR4dCkpewogICAgICBlLnRleHRDb250ZW50ID0gdHIoJ2dwdVVwZGF0ZWQnKSArIHRpbWU7CiAgICB9ZWxzZSBpZigvYWN0aWZ8YWN0aXZlfGF0dGl2YXxhY3Rpdm98YXRpdm98YWt0aXZ816TXoteZ15x82YbYtNi3L3UudGVzdCh0eHQpKXsKICAgICAgZS50ZXh0Q29udGVudCA9IHRyKCdncHVBY3RpdmUnKSArIHRpbWU7CiAgICB9CiAgfSk7Cn0KCmZ1bmN0aW9uIHBhdGNoQmFkZ2VzKCl7CiAgY29uc3QgYmFkZ2VzID0gQXJyYXkuZnJvbShkb2N1bWVudC5xdWVyeVNlbGVjdG9yQWxsKCcuaGVybyAuYmFkZ2VzIC5iYWRnZScpKTsKICBpZihiYWRnZXMubGVuZ3RoID49IDQpIGJhZGdlc1szXS50ZXh0Q29udGVudCA9IHRyKCdsaXZlUHJvZ3Jlc3MnKTsKICBpZihiYWRnZXMubGVuZ3RoID49IDUpIGJhZGdlc1s0XS50ZXh0Q29udGVudCA9IHRyKCdtdWx0aVNlbGVjdCcpOwp9CgpmdW5jdGlvbiBwYXRjaE1peCgpewogIHNldFRleHQoJyNtaXhQbGF5QnRuJywgdHIoJ3BsYXlTZWxlY3Rpb24nKSk7CiAgc2V0VGV4dCgnI21peFBhdXNlQnRuJywgdHIoJ3BhdXNlJykpOwogIHNldFRleHQoJyNtaXhTdG9wQnRuJywgdHIoJ3N0b3AnKSk7CgogIGNvbnN0IG1peCA9IGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdtaXhTdGF0dXMnKTsKICBpZihtaXggJiYgL0F1Y3VuIHN0ZW18Tm8gc3RlbXxOZXNzdW5vIHN0ZW18S2VpbiBTdGVtfE5pbmfDum4gc3RlbXxOZW5odW0gc3RlbXzXnNeQINeg15HXl9eofNmE2YUg2YrYqtmFL3UudGVzdChtaXgudGV4dENvbnRlbnQgfHwgJycpKXsKICAgIG1peC50ZXh0Q29udGVudCA9IHRyKCdub1N0ZW0nKTsKICB9CgogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy5maWxlQXVkaW9QcmV2aWV3IHN1bW1hcnknKS5mb3JFYWNoKGUgPT4gewogICAgaWYoIWUuY2xvc2VzdCgncHJlLGNvZGUnKSkgZS50ZXh0Q29udGVudCA9IHRyKCdsaXN0ZW5TZWVrJyk7CiAgfSk7Cn0KCmZ1bmN0aW9uIHBhdGNoUHJlc2V0cygpewogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJ3NlbGVjdFtuYW1lPSJwcmVzZXQiXSBvcHRpb24nKS5mb3JFYWNoKG8gPT4gewogICAgaWYoby52YWx1ZSA9PT0gJ2JhbGFuY2VkJykgby50ZXh0Q29udGVudCA9IHRyKCdiYWxhbmNlZCcpOwogICAgaWYoby52YWx1ZSA9PT0gJ2luc3RydW1lbnRhbF9ocScpIG8udGV4dENvbnRlbnQgPSB0cignaW5zdHJ1bWVudGFsSHEnKTsKICAgIGlmKG8udmFsdWUgPT09ICdyb2Zvcm1lcl92b2NhbHMnKSBvLnRleHRDb250ZW50ID0gdHIoJ3JvZm9ybWVyJyk7CiAgICBpZihvLnZhbHVlID09PSAnZm91cl9zdGVtcycpIG8udGV4dENvbnRlbnQgPSB0cignZm91clN0ZW1zJyk7CiAgfSk7CgogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJy5vdXRwdXRzQ2FyZCBoMycpLmZvckVhY2goaCA9PiB7CiAgICBjb25zdCB0ID0gKGgudGV4dENvbnRlbnQgfHwgJycpLnRvTG93ZXJDYXNlKCk7CiAgICBpZih0LmluY2x1ZGVzKCfDqXF1aWxpYnLDqScpIHx8IHQuaW5jbHVkZXMoJ2JhbGFuY2VkJykgfHwgdC5pbmNsdWRlcygnZXF1aWxpYnJhdG8nKSl7CiAgICAgIGgudGV4dENvbnRlbnQgPSB0cignYmFsYW5jZWQnKTsKICAgIH0KICB9KTsKfQoKZnVuY3Rpb24gcGF0Y2hKb2JUZXh0cygpewogIGNvbnN0IGxpdmVTeW5jID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ2xpdmVTeW5jJyk7CiAgaWYobGl2ZVN5bmMpewogICAgY29uc3QgdHh0ID0gbGl2ZVN5bmMudGV4dENvbnRlbnQgfHwgJyc7CiAgICBjb25zdCB0aW1lID0gdHh0LmluY2x1ZGVzKCc6JykgPyB0eHQuc3BsaXQoJzonKS5zbGljZSgtMykuam9pbignOicpLnRyaW0oKSA6ICcnOwogICAgbGl2ZVN5bmMudGV4dENvbnRlbnQgPSB0cignbGFzdFN5bmMnKSArICh0aW1lID8gJyAnICsgdGltZSA6ICcnKTsKICB9CgogIGNvbnN0IGZyb250ID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ2Zyb250VmVyc2lvbicpOwogIGlmKGZyb250KSBmcm9udC50ZXh0Q29udGVudCA9IHRyKCdsaXZlSW5pdCcpOwoKICBjb25zdCBub091dCA9IGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdub091dHB1dHNNc2cnKTsKICBpZihub091dCkgbm9PdXQudGV4dENvbnRlbnQgPSB0cignbm9HZW5lcmF0ZWQnKTsKCiAgZG9jdW1lbnQucXVlcnlTZWxlY3RvckFsbCgnYVtocmVmPSIvIl0sIGFbaHJlZl49Ii8/Il0nKS5mb3JFYWNoKGEgPT4gewogICAgaWYoL1JldG91cnxCYWNrfFRvcm5hfFZvbHZlcnxadXLDvGNrfNeX15bXqNeUfNin2YTYudmI2K/YqS91LnRlc3QoYS50ZXh0Q29udGVudCB8fCAnJykpewogICAgICBhLnRleHRDb250ZW50ID0gJ+KGkCAnICsgdHIoJ2JhY2snKTsKICAgIH0KICB9KTsKfQoKZnVuY3Rpb24gcGF0Y2hTaHV0ZG93bigpewogIGNvbnN0IHNodXQgPSBkb2N1bWVudC5xdWVyeVNlbGVjdG9yKCcuc2h1dGRvd25Eb2NrJyk7CiAgaWYoIXNodXQpIHJldHVybjsKICBzaHV0LnNldEF0dHJpYnV0ZSgnb25zdWJtaXQnLCAicmV0dXJuIGNvbmZpcm0oJyIgKyB0cignc2h1dGRvd25Db25maXJtJykucmVwbGFjZSgvJy9nLCAiXFwnIikgKyAiJyk7Iik7CiAgY29uc3QgYnRuID0gc2h1dC5xdWVyeVNlbGVjdG9yKCdidXR0b24nKTsKICBpZihidG4pIGJ0bi50aXRsZSA9IHRyKCdzaHV0ZG93blRpdGxlJyk7CiAgY29uc3QgdGV4dCA9IHNodXQucXVlcnlTZWxlY3RvcignLnNodXRkb3duVGV4dCcpOwogIGlmKHRleHQpIHRleHQudGV4dENvbnRlbnQgPSB0cigncXVpdCcpOwp9CgpmdW5jdGlvbiBrZWVwTGFuZ0luTGlua3MoKXsKICBjb25zdCBsID0gbGFuZygpOwogIGRvY3VtZW50LnF1ZXJ5U2VsZWN0b3JBbGwoJ2FbaHJlZl49Ii9qb2IiXSwgYVtocmVmPSIvIl0sIGFbaHJlZl49Ii8/Il0nKS5mb3JFYWNoKGEgPT4gewogICAgdHJ5ewogICAgICBjb25zdCB1ID0gbmV3IFVSTChhLmdldEF0dHJpYnV0ZSgnaHJlZicpLCBsb2NhdGlvbi5vcmlnaW4pOwogICAgICBpZih1LnBhdGhuYW1lID09PSAnLycgfHwgdS5wYXRobmFtZSA9PT0gJy9qb2InKXsKICAgICAgICB1LnNlYXJjaFBhcmFtcy5zZXQoJ2xhbmcnLCBsKTsKICAgICAgICBhLnNldEF0dHJpYnV0ZSgnaHJlZicsIHUucGF0aG5hbWUgKyB1LnNlYXJjaCk7CiAgICAgIH0KICAgIH1jYXRjaChlKXt9CiAgfSk7Cn0KCmZ1bmN0aW9uIHJ1bigpewogIGluamVjdFN0eWxlKCk7CiAgY29uc3QgbCA9IGxhbmcoKTsKICBkb2N1bWVudC5kb2N1bWVudEVsZW1lbnQubGFuZyA9IGw7CiAgZG9jdW1lbnQuZG9jdW1lbnRFbGVtZW50LmRpciA9IChNRVRBW2xdIHx8IE1FVEEuZW4pLmRpcjsKCiAgcmVtb3ZlRHVwbGljYXRlSm9iQmFyKCk7CiAgY29tcGFjdExhbmdTd2l0Y2goKTsKICBwYXRjaEdwdSgpOwogIHBhdGNoQmFkZ2VzKCk7CiAgcGF0Y2hNaXgoKTsKICBwYXRjaFByZXNldHMoKTsKICBwYXRjaEpvYlRleHRzKCk7CiAgcGF0Y2hTaHV0ZG93bigpOwogIGtlZXBMYW5nSW5MaW5rcygpOwoKICBkb2N1bWVudC5kb2N1bWVudEVsZW1lbnQuc2V0QXR0cmlidXRlKCdkYXRhLW11c2ljLWFpLWkxOG4tdjE4LTFkJywgJ3JlYWR5Jyk7Cn0KCmNvbnN0IG9sZEFwcGx5ID0gd2luZG93Lm11c2ljQWlBcHBseUkxOG47CndpbmRvdy5tdXNpY0FpQXBwbHlJMThuID0gZnVuY3Rpb24ocm9vdCl7CiAgaWYodHlwZW9mIG9sZEFwcGx5ID09PSAnZnVuY3Rpb24nKXsKICAgIHRyeXsgb2xkQXBwbHkocm9vdCk7IH1jYXRjaChlKXt9CiAgfQogIHJ1bigpOwp9OwoKaWYoZG9jdW1lbnQucmVhZHlTdGF0ZSA9PT0gJ2xvYWRpbmcnKXsKICBkb2N1bWVudC5hZGRFdmVudExpc3RlbmVyKCdET01Db250ZW50TG9hZGVkJywgcnVuLCB7b25jZTp0cnVlfSk7Cn1lbHNlewogIHJ1bigpOwp9CgpzZXRJbnRlcnZhbChydW4sIDcwMCk7Cn0pKCk7Cg=='),c=>c.charCodeAt(0))))</script>
<!-- MUSIC_AI_I18N_V18_1D_HOTFIX_END -->

<!-- MUSIC_AI_I18N_V18_1F_SELECTOR_BEGIN -->
<script id="music-ai-i18n-v18-1f-selector">eval(new TextDecoder().decode(Uint8Array.from(atob('CihmdW5jdGlvbigpewondXNlIHN0cmljdCc7CgppZiAod2luZG93Ll9fTVVTSUNfQUlfSTE4Tl9WMThfMUZfU0VMRUNUT1JfXykgcmV0dXJuOwp3aW5kb3cuX19NVVNJQ19BSV9JMThOX1YxOF8xRl9TRUxFQ1RPUl9fID0gdHJ1ZTsKCmNvbnN0IExBTkdTID0gewogIGVuOntmbGFnOifwn4es8J+HpycsbGFiZWw6J0VuZ2xpc2gnLG5hdGl2ZTonRW5nbGlzaCcsZGlyOidsdHInfSwKICBmcjp7ZmxhZzon8J+Hq/Cfh7cnLGxhYmVsOidGcmVuY2gnLG5hdGl2ZTonRnJhbsOnYWlzJyxkaXI6J2x0cid9LAogIGhlOntmbGFnOifwn4eu8J+HsScsbGFiZWw6J0hlYnJldycsbmF0aXZlOifXoteR16jXmdeqJyxkaXI6J3J0bCd9LAogIGVzOntmbGFnOifwn4eq8J+HuCcsbGFiZWw6J1NwYW5pc2gnLG5hdGl2ZTonRXNwYcOxb2wnLGRpcjonbHRyJ30sCiAgZGU6e2ZsYWc6J/Cfh6nwn4eqJyxsYWJlbDonR2VybWFuJyxuYXRpdmU6J0RldXRzY2gnLGRpcjonbHRyJ30sCiAgaXQ6e2ZsYWc6J/Cfh67wn4e5JyxsYWJlbDonSXRhbGlhbicsbmF0aXZlOidJdGFsaWFubycsZGlyOidsdHInfSwKICBwdDp7ZmxhZzon8J+HtfCfh7knLGxhYmVsOidQb3J0dWd1ZXNlJyxuYXRpdmU6J1BvcnR1Z3XDqnMnLGRpcjonbHRyJ30sCiAgYXI6e2ZsYWc6J/Cfh7jwn4emJyxsYWJlbDonQXJhYmljJyxuYXRpdmU6J9in2YTYudix2KjZitipJyxkaXI6J3J0bCd9Cn07CgpmdW5jdGlvbiBnZXRMYW5nKCl7CiAgdHJ5ewogICAgY29uc3QgcSA9IG5ldyBVUkxTZWFyY2hQYXJhbXMobG9jYXRpb24uc2VhcmNoKS5nZXQoJ2xhbmcnKTsKICAgIGlmKHEgJiYgTEFOR1NbcV0pIHJldHVybiBxOwogIH1jYXRjaChlKXt9CiAgdHJ5ewogICAgY29uc3QgcyA9IGxvY2FsU3RvcmFnZS5nZXRJdGVtKCdtdXNpY19haV91aV9sYW5nJyk7CiAgICBpZihzICYmIExBTkdTW3NdKSByZXR1cm4gczsKICB9Y2F0Y2goZSl7fQogIHJldHVybiAnZW4nOwp9CgpmdW5jdGlvbiBwZXJzaXN0KGNvZGUpewogIHRyeXsKICAgIGxvY2FsU3RvcmFnZS5zZXRJdGVtKCdtdXNpY19haV91aV9sYW5nJywgY29kZSk7CiAgICBsb2NhbFN0b3JhZ2Uuc2V0SXRlbSgnbXVzaWNfYWlfaTE4bl92ZXJzaW9uJywgJzE4LjFCJyk7CiAgICBkb2N1bWVudC5jb29raWUgPSAnbXVzaWNfYWlfdWlfbGFuZz0nICsgZW5jb2RlVVJJQ29tcG9uZW50KGNvZGUpICsgJzsgTWF4LUFnZT0zMTUzNjAwMDsgUGF0aD0vOyBTYW1lU2l0ZT1MYXgnOwogIH1jYXRjaChlKXt9Cn0KCmZ1bmN0aW9uIHNldExhbmcoY29kZSl7CiAgaWYoIUxBTkdTW2NvZGVdKSBjb2RlID0gJ2VuJzsKICBwZXJzaXN0KGNvZGUpOwogIGNvbnN0IHUgPSBuZXcgVVJMKGxvY2F0aW9uLmhyZWYpOwogIHUuc2VhcmNoUGFyYW1zLnNldCgnbGFuZycsIGNvZGUpOwogIGxvY2F0aW9uLmFzc2lnbih1LnRvU3RyaW5nKCkpOwp9CgpmdW5jdGlvbiBpbmplY3RTdHlsZSgpewogIGlmKGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdtdXNpYy1haS1pMThuLXYxOC0xZi1zZWxlY3Rvci1zdHlsZScpKSByZXR1cm47CgogIGNvbnN0IHN0ID0gZG9jdW1lbnQuY3JlYXRlRWxlbWVudCgnc3R5bGUnKTsKICBzdC5pZCA9ICdtdXNpYy1haS1pMThuLXYxOC0xZi1zZWxlY3Rvci1zdHlsZSc7CiAgc3QudGV4dENvbnRlbnQgPSBgCiNtdXNpY0FpTGFuZ1N3aXRjaC5tdXNpY0FpTGFuZ0R5bmFtaWNWMThGewogIHBvc2l0aW9uOmZpeGVkIWltcG9ydGFudDsKICB0b3A6MTRweCFpbXBvcnRhbnQ7CiAgcmlnaHQ6MTRweCFpbXBvcnRhbnQ7CiAgbGVmdDphdXRvIWltcG9ydGFudDsKICB6LWluZGV4Ojk5OTk5OSFpbXBvcnRhbnQ7CiAgZGlzcGxheTpibG9jayFpbXBvcnRhbnQ7CiAgcGFkZGluZzowIWltcG9ydGFudDsKICBtYXJnaW46MCFpbXBvcnRhbnQ7CiAgYm9yZGVyOjAhaW1wb3J0YW50OwogIGJhY2tncm91bmQ6dHJhbnNwYXJlbnQhaW1wb3J0YW50OwogIGJveC1zaGFkb3c6bm9uZSFpbXBvcnRhbnQ7CiAgZGlyZWN0aW9uOmx0ciFpbXBvcnRhbnQ7CiAgb3BhY2l0eToxIWltcG9ydGFudDsKfQpodG1sW2Rpcj0icnRsIl0gI211c2ljQWlMYW5nU3dpdGNoLm11c2ljQWlMYW5nRHluYW1pY1YxOEZ7CiAgcmlnaHQ6YXV0byFpbXBvcnRhbnQ7CiAgbGVmdDoxNHB4IWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAubGFuZ01haW5WMThGewogIGRpc3BsYXk6ZmxleCFpbXBvcnRhbnQ7CiAgYWxpZ24taXRlbXM6Y2VudGVyIWltcG9ydGFudDsKICBnYXA6OHB4IWltcG9ydGFudDsKICBoZWlnaHQ6MzZweCFpbXBvcnRhbnQ7CiAgcGFkZGluZzowIDEzcHghaW1wb3J0YW50OwogIGJvcmRlci1yYWRpdXM6OTk5cHghaW1wb3J0YW50OwogIGJvcmRlcjoxcHggc29saWQgcmdiYSgxMjUsMjExLDI1MiwuNDIpIWltcG9ydGFudDsKICBjb2xvcjojZTVmOGZmIWltcG9ydGFudDsKICBiYWNrZ3JvdW5kOgogICAgcmFkaWFsLWdyYWRpZW50KGNpcmNsZSBhdCAxOCUgMCUscmdiYSgxMjUsMjExLDI1MiwuMjIpLHRyYW5zcGFyZW50IDQyJSksCiAgICBsaW5lYXItZ3JhZGllbnQoMTgwZGVnLHJnYmEoNSwxMCwyNCwuODYpLHJnYmEoMyw3LDE4LC43OCkpIWltcG9ydGFudDsKICBib3gtc2hhZG93OgogICAgMCAxOHB4IDQ4cHggcmdiYSgwLDAsMCwuMzYpLAogICAgMCAwIDI2cHggcmdiYSgzNCwyMTEsMjM4LC4xOCksCiAgICBpbnNldCAwIDFweCAwIHJnYmEoMjU1LDI1NSwyNTUsLjEwKSFpbXBvcnRhbnQ7CiAgYmFja2Ryb3AtZmlsdGVyOmJsdXIoMTZweCkhaW1wb3J0YW50OwogIC13ZWJraXQtYmFja2Ryb3AtZmlsdGVyOmJsdXIoMTZweCkhaW1wb3J0YW50OwogIGN1cnNvcjpwb2ludGVyIWltcG9ydGFudDsKICBmb250LXdlaWdodDo5MDAhaW1wb3J0YW50OwogIG9wYWNpdHk6MSFpbXBvcnRhbnQ7CiAgdHJhbnNmb3JtOnRyYW5zbGF0ZVooMCkhaW1wb3J0YW50OwogIHRyYW5zaXRpb246dHJhbnNmb3JtIC4xOHMgZWFzZSxib3JkZXItY29sb3IgLjE4cyBlYXNlLGJveC1zaGFkb3cgLjE4cyBlYXNlIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAubGFuZ01haW5WMThGOmhvdmVyewogIHRyYW5zZm9ybTp0cmFuc2xhdGVZKC0xcHgpIWltcG9ydGFudDsKICBib3JkZXItY29sb3I6cmdiYSgxNjUsMjQzLDI1MiwuNjgpIWltcG9ydGFudDsKICBib3gtc2hhZG93OgogICAgMCAyMnB4IDYwcHggcmdiYSgwLDAsMCwuNDIpLAogICAgMCAwIDM2cHggcmdiYSgzNCwyMTEsMjM4LC4yOCksCiAgICBpbnNldCAwIDFweCAwIHJnYmEoMjU1LDI1NSwyNTUsLjE0KSFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYub3BlbiAubGFuZ01haW5WMThGewogIGJvcmRlci1jb2xvcjpyZ2JhKDE5MiwxMzIsMjUyLC43MikhaW1wb3J0YW50OwogIGJveC1zaGFkb3c6CiAgICAwIDI0cHggNjZweCByZ2JhKDAsMCwwLC40NiksCiAgICAwIDAgNDJweCByZ2JhKDE2OCw4NSwyNDcsLjIyKSwKICAgIGluc2V0IDAgMXB4IDAgcmdiYSgyNTUsMjU1LDI1NSwuMTQpIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAuZmxhZ1YxOEZ7CiAgZm9udC1zaXplOjE4cHghaW1wb3J0YW50OwogIGxpbmUtaGVpZ2h0OjEhaW1wb3J0YW50OwogIGZpbHRlcjpkcm9wLXNoYWRvdygwIDAgOHB4IHJnYmEoMTI1LDIxMSwyNTIsLjMwKSkhaW1wb3J0YW50Owp9Ci5tdXNpY0FpTGFuZ0R5bmFtaWNWMThGIC5jb2RlVjE4RnsKICBmb250LXNpemU6MTJweCFpbXBvcnRhbnQ7CiAgbGV0dGVyLXNwYWNpbmc6LjA3NWVtIWltcG9ydGFudDsKICBjb2xvcjojZGZmOGZmIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAuY2hldlYxOEZ7CiAgZm9udC1zaXplOjEwcHghaW1wb3J0YW50OwogIG9wYWNpdHk6Ljc4IWltcG9ydGFudDsKICB0cmFuc2Zvcm06dHJhbnNsYXRlWSgtMXB4KSByb3RhdGUoMGRlZykhaW1wb3J0YW50OwogIHRyYW5zaXRpb246dHJhbnNmb3JtIC4xOHMgZWFzZSxvcGFjaXR5IC4xOHMgZWFzZSFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYub3BlbiAuY2hldlYxOEZ7CiAgdHJhbnNmb3JtOnRyYW5zbGF0ZVkoLTFweCkgcm90YXRlKDE4MGRlZykhaW1wb3J0YW50OwogIG9wYWNpdHk6MSFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLmxhbmdNZW51VjE4RnsKICBwb3NpdGlvbjphYnNvbHV0ZSFpbXBvcnRhbnQ7CiAgdG9wOjQ1cHghaW1wb3J0YW50OwogIHJpZ2h0OjAhaW1wb3J0YW50OwogIG1pbi13aWR0aDoyMjRweCFpbXBvcnRhbnQ7CiAgcGFkZGluZzo5cHghaW1wb3J0YW50OwogIGJvcmRlci1yYWRpdXM6MjBweCFpbXBvcnRhbnQ7CiAgYm9yZGVyOjFweCBzb2xpZCByZ2JhKDEyNSwyMTEsMjUyLC4zMCkhaW1wb3J0YW50OwogIGJhY2tncm91bmQ6CiAgICByYWRpYWwtZ3JhZGllbnQoY2lyY2xlIGF0IDE1JSAwJSxyZ2JhKDEyNSwyMTEsMjUyLC4xNiksdHJhbnNwYXJlbnQgMzglKSwKICAgIHJhZGlhbC1ncmFkaWVudChjaXJjbGUgYXQgMTAwJSAxOCUscmdiYSgxNjgsODUsMjQ3LC4xNiksdHJhbnNwYXJlbnQgNDIlKSwKICAgIGxpbmVhci1ncmFkaWVudCgxODBkZWcscmdiYSg1LDEwLDI0LC45NikscmdiYSgzLDcsMTgsLjkyKSkhaW1wb3J0YW50OwogIGJveC1zaGFkb3c6CiAgICAwIDI4cHggODRweCByZ2JhKDAsMCwwLC41MiksCiAgICAwIDAgNDRweCByZ2JhKDM0LDIxMSwyMzgsLjEzKSwKICAgIGluc2V0IDAgMXB4IDAgcmdiYSgyNTUsMjU1LDI1NSwuMDcpIWltcG9ydGFudDsKICBiYWNrZHJvcC1maWx0ZXI6Ymx1cigyMHB4KSFpbXBvcnRhbnQ7CiAgLXdlYmtpdC1iYWNrZHJvcC1maWx0ZXI6Ymx1cigyMHB4KSFpbXBvcnRhbnQ7CiAgb3BhY2l0eTowIWltcG9ydGFudDsKICB2aXNpYmlsaXR5OmhpZGRlbiFpbXBvcnRhbnQ7CiAgcG9pbnRlci1ldmVudHM6bm9uZSFpbXBvcnRhbnQ7CiAgdHJhbnNmb3JtOnRyYW5zbGF0ZTNkKDAsLTEwcHgsMCkgc2NhbGUoLjk2NSkhaW1wb3J0YW50OwogIHRyYW5zZm9ybS1vcmlnaW46dG9wIHJpZ2h0IWltcG9ydGFudDsKICB0cmFuc2l0aW9uOm9wYWNpdHkgLjE4cyBlYXNlLHRyYW5zZm9ybSAuMThzIGVhc2UsdmlzaWJpbGl0eSAuMThzIGVhc2UhaW1wb3J0YW50Owp9Cmh0bWxbZGlyPSJydGwiXSAubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAubGFuZ01lbnVWMThGewogIHJpZ2h0OmF1dG8haW1wb3J0YW50OwogIGxlZnQ6MCFpbXBvcnRhbnQ7CiAgdHJhbnNmb3JtLW9yaWdpbjp0b3AgbGVmdCFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYub3BlbiAubGFuZ01lbnVWMThGewogIG9wYWNpdHk6MSFpbXBvcnRhbnQ7CiAgdmlzaWJpbGl0eTp2aXNpYmxlIWltcG9ydGFudDsKICBwb2ludGVyLWV2ZW50czphdXRvIWltcG9ydGFudDsKICB0cmFuc2Zvcm06dHJhbnNsYXRlM2QoMCwwLDApIHNjYWxlKDEpIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAubGFuZ09wdGlvblYxOEZ7CiAgd2lkdGg6MTAwJSFpbXBvcnRhbnQ7CiAgZGlzcGxheTpmbGV4IWltcG9ydGFudDsKICBhbGlnbi1pdGVtczpjZW50ZXIhaW1wb3J0YW50OwogIGdhcDoxMXB4IWltcG9ydGFudDsKICBwYWRkaW5nOjEwcHggMTFweCFpbXBvcnRhbnQ7CiAgbWFyZ2luOjJweCAwIWltcG9ydGFudDsKICBib3JkZXI6MXB4IHNvbGlkIHRyYW5zcGFyZW50IWltcG9ydGFudDsKICBib3JkZXItcmFkaXVzOjE0cHghaW1wb3J0YW50OwogIGNvbG9yOiNkZmY4ZmYhaW1wb3J0YW50OwogIGJhY2tncm91bmQ6dHJhbnNwYXJlbnQhaW1wb3J0YW50OwogIGN1cnNvcjpwb2ludGVyIWltcG9ydGFudDsKICB0ZXh0LWFsaWduOmxlZnQhaW1wb3J0YW50OwogIGZvbnQ6aW5oZXJpdCFpbXBvcnRhbnQ7CiAgb3BhY2l0eToxIWltcG9ydGFudDsKICB0cmFuc2l0aW9uOmJhY2tncm91bmQgLjE2cyBlYXNlLGJvcmRlci1jb2xvciAuMTZzIGVhc2UsdHJhbnNmb3JtIC4xNnMgZWFzZSxib3gtc2hhZG93IC4xNnMgZWFzZSFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLmxhbmdPcHRpb25WMThGOmhvdmVyewogIHRyYW5zZm9ybTp0cmFuc2xhdGVYKDJweCkhaW1wb3J0YW50OwogIGJvcmRlci1jb2xvcjpyZ2JhKDEyNSwyMTEsMjUyLC4yOCkhaW1wb3J0YW50OwogIGJhY2tncm91bmQ6bGluZWFyLWdyYWRpZW50KDkwZGVnLHJnYmEoMzQsMjExLDIzOCwuMTIpLHJnYmEoMTY4LDg1LDI0NywuMTApKSFpbXBvcnRhbnQ7CiAgYm94LXNoYWRvdzowIDAgMjJweCByZ2JhKDM0LDIxMSwyMzgsLjA4KSFpbXBvcnRhbnQ7Cn0KaHRtbFtkaXI9InJ0bCJdIC5tdXNpY0FpTGFuZ0R5bmFtaWNWMThGIC5sYW5nT3B0aW9uVjE4Rjpob3ZlcnsKICB0cmFuc2Zvcm06dHJhbnNsYXRlWCgtMnB4KSFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLmxhbmdPcHRpb25WMThGLmFjdGl2ZXsKICBib3JkZXItY29sb3I6cmdiYSgxNjUsMjQzLDI1MiwuNDIpIWltcG9ydGFudDsKICBiYWNrZ3JvdW5kOgogICAgcmFkaWFsLWdyYWRpZW50KGNpcmNsZSBhdCAxMiUgMCUscmdiYSgxMjUsMjExLDI1MiwuMTgpLHRyYW5zcGFyZW50IDQyJSksCiAgICBsaW5lYXItZ3JhZGllbnQoOTBkZWcscmdiYSgzNCwyMTEsMjM4LC4xNikscmdiYSgxNjgsODUsMjQ3LC4xMykpIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAub3B0RmxhZ1YxOEZ7CiAgd2lkdGg6MjdweCFpbXBvcnRhbnQ7CiAgdGV4dC1hbGlnbjpjZW50ZXIhaW1wb3J0YW50OwogIGZvbnQtc2l6ZToxOXB4IWltcG9ydGFudDsKICBsaW5lLWhlaWdodDoxIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAub3B0VGV4dHNWMThGewogIG1pbi13aWR0aDowIWltcG9ydGFudDsKICBkaXNwbGF5OmZsZXghaW1wb3J0YW50OwogIGZsZXgtZGlyZWN0aW9uOmNvbHVtbiFpbXBvcnRhbnQ7CiAgZ2FwOjFweCFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLm9wdE5hdGl2ZVYxOEZ7CiAgZm9udC1zaXplOjEzcHghaW1wb3J0YW50OwogIGZvbnQtd2VpZ2h0Ojg1MCFpbXBvcnRhbnQ7CiAgY29sb3I6I2YwZmJmZiFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLm9wdExhYmVsVjE4RnsKICBmb250LXNpemU6MTFweCFpbXBvcnRhbnQ7CiAgY29sb3I6cmdiYSgxOTEsMjE5LDI1NCwuNzIpIWltcG9ydGFudDsKfQoubXVzaWNBaUxhbmdEeW5hbWljVjE4RiAuYWN0aXZlRG90VjE4RnsKICBtYXJnaW4tbGVmdDphdXRvIWltcG9ydGFudDsKICB3aWR0aDo3cHghaW1wb3J0YW50OwogIGhlaWdodDo3cHghaW1wb3J0YW50OwogIGJvcmRlci1yYWRpdXM6OTk5cHghaW1wb3J0YW50OwogIGJhY2tncm91bmQ6IzY3ZThmOSFpbXBvcnRhbnQ7CiAgYm94LXNoYWRvdzowIDAgMTRweCByZ2JhKDEwMywyMzIsMjQ5LC43MikhaW1wb3J0YW50OwogIG9wYWNpdHk6MCFpbXBvcnRhbnQ7Cn0KLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLmxhbmdPcHRpb25WMThGLmFjdGl2ZSAuYWN0aXZlRG90VjE4RnsKICBvcGFjaXR5OjEhaW1wb3J0YW50Owp9CkBtZWRpYShtYXgtd2lkdGg6NzIwcHgpewogICNtdXNpY0FpTGFuZ1N3aXRjaC5tdXNpY0FpTGFuZ0R5bmFtaWNWMThGewogICAgdG9wOjEwcHghaW1wb3J0YW50OwogICAgcmlnaHQ6MTBweCFpbXBvcnRhbnQ7CiAgfQogIGh0bWxbZGlyPSJydGwiXSAjbXVzaWNBaUxhbmdTd2l0Y2gubXVzaWNBaUxhbmdEeW5hbWljVjE4RnsKICAgIGxlZnQ6MTBweCFpbXBvcnRhbnQ7CiAgICByaWdodDphdXRvIWltcG9ydGFudDsKICB9CiAgLm11c2ljQWlMYW5nRHluYW1pY1YxOEYgLmxhbmdNZW51VjE4RnsKICAgIG1pbi13aWR0aDoyMTBweCFpbXBvcnRhbnQ7CiAgICBtYXgtd2lkdGg6Y2FsYygxMDB2dyAtIDIwcHgpIWltcG9ydGFudDsKICB9Cn0KYDsKICBkb2N1bWVudC5oZWFkLmFwcGVuZENoaWxkKHN0KTsKfQoKZnVuY3Rpb24gbW91bnRTZWxlY3RvcigpewogIGluamVjdFN0eWxlKCk7CgogIGNvbnN0IGN1cnJlbnQgPSBnZXRMYW5nKCk7CiAgY29uc3QgbWV0YSA9IExBTkdTW2N1cnJlbnRdIHx8IExBTkdTLmVuOwoKICBsZXQgYm94ID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ211c2ljQWlMYW5nU3dpdGNoJyk7CiAgaWYoIWJveCl7CiAgICBib3ggPSBkb2N1bWVudC5jcmVhdGVFbGVtZW50KCdkaXYnKTsKICAgIGJveC5pZCA9ICdtdXNpY0FpTGFuZ1N3aXRjaCc7CiAgICBkb2N1bWVudC5ib2R5LmFwcGVuZENoaWxkKGJveCk7CiAgfQoKICAvLyBCbG9xdWUgbGVzIGFuY2llbnMgc2NyaXB0cyBWMTguMUIvVjE4LjFEIDogaWxzIHZvaWVudCByZWFkeSArIHYxOGRMYW5nIGV0IG5lIHJlY29uc3RydWlzZW50IHBhcy4KICBib3guZGF0YXNldC5yZWFkeSA9ICcxJzsKICBib3guZGF0YXNldC52MThkTGFuZyA9IGN1cnJlbnQ7CiAgYm94LmRhdGFzZXQudjE4Zk1vdW50ZWQgPSBjdXJyZW50OwogIGJveC5kYXRhc2V0Lm11c2ljQWlMYW5nU2VsZWN0b3JWMThmID0gJ3JlYWR5JzsKCiAgYm94LmNsYXNzTmFtZSA9ICdtdXNpY0FpTGFuZ0NvbXBhY3RWMThEIG11c2ljQWlMYW5nRHluYW1pY1YxOEYnOwogIGJveC5zZXRBdHRyaWJ1dGUoJ2FyaWEtbGFiZWwnLCdMYW5ndWFnZSBzZWxlY3RvcicpOwoKICBib3guaW5uZXJIVE1MID0KICAgICc8YnV0dG9uIHR5cGU9ImJ1dHRvbiIgY2xhc3M9ImxhbmdNYWluVjE4RiIgYXJpYS1oYXNwb3B1cD0ibGlzdGJveCIgYXJpYS1leHBhbmRlZD0iZmFsc2UiPicgKwogICAgICAnPHNwYW4gY2xhc3M9ImZsYWdWMThGIj4nICsgbWV0YS5mbGFnICsgJzwvc3Bhbj4nICsKICAgICAgJzxzcGFuIGNsYXNzPSJjb2RlVjE4RiI+JyArIGN1cnJlbnQudG9VcHBlckNhc2UoKSArICc8L3NwYW4+JyArCiAgICAgICc8c3BhbiBjbGFzcz0iY2hldlYxOEYiPuKWvjwvc3Bhbj4nICsKICAgICc8L2J1dHRvbj4nICsKICAgICc8ZGl2IGNsYXNzPSJsYW5nTWVudVYxOEYiIHJvbGU9Imxpc3Rib3giIGFyaWEtbGFiZWw9Ikxhbmd1YWdlIGxpc3QiPjwvZGl2Pic7CgogIGNvbnN0IG1haW4gPSBib3gucXVlcnlTZWxlY3RvcignLmxhbmdNYWluVjE4RicpOwogIGNvbnN0IG1lbnUgPSBib3gucXVlcnlTZWxlY3RvcignLmxhbmdNZW51VjE4RicpOwoKICBPYmplY3Qua2V5cyhMQU5HUykuZm9yRWFjaChjb2RlID0+IHsKICAgIGNvbnN0IG0gPSBMQU5HU1tjb2RlXTsKICAgIGNvbnN0IGIgPSBkb2N1bWVudC5jcmVhdGVFbGVtZW50KCdidXR0b24nKTsKICAgIGIudHlwZSA9ICdidXR0b24nOwogICAgYi5jbGFzc05hbWUgPSAnbGFuZ09wdGlvblYxOEYnICsgKGNvZGUgPT09IGN1cnJlbnQgPyAnIGFjdGl2ZScgOiAnJyk7CiAgICBiLmRhdGFzZXQubGFuZyA9IGNvZGU7CiAgICBiLnNldEF0dHJpYnV0ZSgncm9sZScsJ29wdGlvbicpOwogICAgYi5zZXRBdHRyaWJ1dGUoJ2FyaWEtc2VsZWN0ZWQnLCBjb2RlID09PSBjdXJyZW50ID8gJ3RydWUnIDogJ2ZhbHNlJyk7CiAgICBiLmlubmVySFRNTCA9CiAgICAgICc8c3BhbiBjbGFzcz0ib3B0RmxhZ1YxOEYiPicgKyBtLmZsYWcgKyAnPC9zcGFuPicgKwogICAgICAnPHNwYW4gY2xhc3M9Im9wdFRleHRzVjE4RiI+JyArCiAgICAgICAgJzxzcGFuIGNsYXNzPSJvcHROYXRpdmVWMThGIj4nICsgbS5uYXRpdmUgKyAnPC9zcGFuPicgKwogICAgICAgICc8c3BhbiBjbGFzcz0ib3B0TGFiZWxWMThGIj4nICsgbS5sYWJlbCArICcgwrcgJyArIGNvZGUudG9VcHBlckNhc2UoKSArICc8L3NwYW4+JyArCiAgICAgICc8L3NwYW4+JyArCiAgICAgICc8c3BhbiBjbGFzcz0iYWN0aXZlRG90VjE4RiI+PC9zcGFuPic7CiAgICBiLmFkZEV2ZW50TGlzdGVuZXIoJ2NsaWNrJywgZSA9PiB7CiAgICAgIGUucHJldmVudERlZmF1bHQoKTsKICAgICAgZS5zdG9wUHJvcGFnYXRpb24oKTsKICAgICAgc2V0TGFuZyhjb2RlKTsKICAgIH0pOwogICAgbWVudS5hcHBlbmRDaGlsZChiKTsKICB9KTsKCiAgZnVuY3Rpb24gY2xvc2UoKXsKICAgIGJveC5jbGFzc0xpc3QucmVtb3ZlKCdvcGVuJyk7CiAgICBtYWluLnNldEF0dHJpYnV0ZSgnYXJpYS1leHBhbmRlZCcsJ2ZhbHNlJyk7CiAgfQoKICBmdW5jdGlvbiB0b2dnbGUoKXsKICAgIGJveC5jbGFzc0xpc3QudG9nZ2xlKCdvcGVuJyk7CiAgICBtYWluLnNldEF0dHJpYnV0ZSgnYXJpYS1leHBhbmRlZCcsIGJveC5jbGFzc0xpc3QuY29udGFpbnMoJ29wZW4nKSA/ICd0cnVlJyA6ICdmYWxzZScpOwogIH0KCiAgbWFpbi5hZGRFdmVudExpc3RlbmVyKCdjbGljaycsIGUgPT4gewogICAgZS5wcmV2ZW50RGVmYXVsdCgpOwogICAgZS5zdG9wUHJvcGFnYXRpb24oKTsKICAgIHRvZ2dsZSgpOwogIH0pOwoKICBib3guYWRkRXZlbnRMaXN0ZW5lcignY2xpY2snLCBlID0+IGUuc3RvcFByb3BhZ2F0aW9uKCkpOwoKICBpZighd2luZG93Ll9fTVVTSUNfQUlfSTE4Tl9WMThfMUZfU0VMRUNUT1JfRE9DX0JPVU5EX18pewogICAgd2luZG93Ll9fTVVTSUNfQUlfSTE4Tl9WMThfMUZfU0VMRUNUT1JfRE9DX0JPVU5EX18gPSB0cnVlOwogICAgZG9jdW1lbnQuYWRkRXZlbnRMaXN0ZW5lcignY2xpY2snLCAoKSA9PiB7CiAgICAgIGNvbnN0IGIgPSBkb2N1bWVudC5nZXRFbGVtZW50QnlJZCgnbXVzaWNBaUxhbmdTd2l0Y2gnKTsKICAgICAgaWYoYikgYi5jbGFzc0xpc3QucmVtb3ZlKCdvcGVuJyk7CiAgICAgIGNvbnN0IG0gPSBiID8gYi5xdWVyeVNlbGVjdG9yKCcubGFuZ01haW5WMThGJykgOiBudWxsOwogICAgICBpZihtKSBtLnNldEF0dHJpYnV0ZSgnYXJpYS1leHBhbmRlZCcsJ2ZhbHNlJyk7CiAgICB9KTsKICAgIGRvY3VtZW50LmFkZEV2ZW50TGlzdGVuZXIoJ2tleWRvd24nLCBlID0+IHsKICAgICAgaWYoZS5rZXkgPT09ICdFc2NhcGUnKXsKICAgICAgICBjb25zdCBiID0gZG9jdW1lbnQuZ2V0RWxlbWVudEJ5SWQoJ211c2ljQWlMYW5nU3dpdGNoJyk7CiAgICAgICAgaWYoYikgYi5jbGFzc0xpc3QucmVtb3ZlKCdvcGVuJyk7CiAgICAgICAgY29uc3QgbSA9IGIgPyBiLnF1ZXJ5U2VsZWN0b3IoJy5sYW5nTWFpblYxOEYnKSA6IG51bGw7CiAgICAgICAgaWYobSkgbS5zZXRBdHRyaWJ1dGUoJ2FyaWEtZXhwYW5kZWQnLCdmYWxzZScpOwogICAgICB9CiAgICB9KTsKICB9CgogIGRvY3VtZW50LmRvY3VtZW50RWxlbWVudC5zZXRBdHRyaWJ1dGUoJ2RhdGEtbXVzaWMtYWktbGFuZy1zZWxlY3Rvci12MThmJywncmVhZHknKTsKfQoKZnVuY3Rpb24gZW5zdXJlU2VsZWN0b3IoKXsKICBjb25zdCBjdXJyZW50ID0gZ2V0TGFuZygpOwogIGNvbnN0IGJveCA9IGRvY3VtZW50LmdldEVsZW1lbnRCeUlkKCdtdXNpY0FpTGFuZ1N3aXRjaCcpOwoKICBpZigKICAgIGJveCAmJgogICAgYm94LmRhdGFzZXQudjE4Zk1vdW50ZWQgPT09IGN1cnJlbnQgJiYKICAgIGJveC5jbGFzc0xpc3QuY29udGFpbnMoJ211c2ljQWlMYW5nRHluYW1pY1YxOEYnKSAmJgogICAgYm94LnF1ZXJ5U2VsZWN0b3IoJy5sYW5nTWFpblYxOEYnKSAmJgogICAgYm94LnF1ZXJ5U2VsZWN0b3IoJy5sYW5nTWVudVYxOEYnKSAmJgogICAgYm94LnF1ZXJ5U2VsZWN0b3JBbGwoJy5sYW5nT3B0aW9uVjE4RicpLmxlbmd0aCA+PSA4CiAgKXsKICAgIGJveC5kYXRhc2V0LnJlYWR5ID0gJzEnOwogICAgYm94LmRhdGFzZXQudjE4ZExhbmcgPSBjdXJyZW50OwogICAgcmV0dXJuOwogIH0KCiAgbW91bnRTZWxlY3RvcigpOwp9CgppZihkb2N1bWVudC5yZWFkeVN0YXRlID09PSAnbG9hZGluZycpewogIGRvY3VtZW50LmFkZEV2ZW50TGlzdGVuZXIoJ0RPTUNvbnRlbnRMb2FkZWQnLCBlbnN1cmVTZWxlY3Rvciwge29uY2U6dHJ1ZX0pOwp9ZWxzZXsKICBlbnN1cmVTZWxlY3RvcigpOwp9CgpzZXRUaW1lb3V0KGVuc3VyZVNlbGVjdG9yLCA4MCk7CnNldFRpbWVvdXQoZW5zdXJlU2VsZWN0b3IsIDI1MCk7CnNldFRpbWVvdXQoZW5zdXJlU2VsZWN0b3IsIDcwMCk7CnNldFRpbWVvdXQoZW5zdXJlU2VsZWN0b3IsIDE1MDApOwoKLy8gR2FyZGUtZm91IGzDqWdlciA6IHVuaXF1ZW1lbnQgbGUgc8OpbGVjdGV1ciwgcGFzIGRlIHRyYWR1Y3Rpb24gZ2xvYmFsZSwgcGFzIGRlIE11dGF0aW9uT2JzZXJ2ZXIsIHBhcyBkZSBmZXRjaCBwYXRjaC4Kc2V0SW50ZXJ2YWwoZW5zdXJlU2VsZWN0b3IsIDE4MDApOwp9KSgpOwo='),c=>c.charCodeAt(0))))</script>
<!-- MUSIC_AI_I18N_V18_1F_SELECTOR_END -->
</body>
</html>"""

def main_page(message=""):
    preset_options = "\n".join(
        f"<option value='{html.escape(k)}'>{html.escape(v['label'])}</option>"
        for k, v in PRESETS.items()
    )
    msg = f"<div class='notice'>{html.escape(message)}</div>" if message else ""
    body = f"""
  {msg}
  <div class="grid" style="margin-top:18px;">
    <section class="card">
      <h2>Séparer un fichier</h2>
      <form method="post" action="/process" enctype="multipart/form-data" id="uploadForm" novalidate>
        <label>Fichier audio</label>
        <input type="file" name="audio" accept="audio/*" id="audioInput">
        <label>Preset</label>
        <select name="preset">{preset_options}</select>
        <button type="submit" id="submitBtn">Lancer la séparation</button>
      </form>
      <p class="footer">Le job démarre en arrière-plan avec page de suivi.</p>
    </section>
    <section class="card jobsCard">
      <h2>Jobs récents</h2>
      {active_jobs_html()}
    </section>
  </div>

  <section class="card outputsCard" style="margin-top:18px;">
    <h2>Sorties générées</h2>
    {output_sections_html()}
  </section>
"""
    script = """
<script>
const form = document.getElementById('uploadForm');
const btn = document.getElementById('submitBtn');
const audioInput = document.getElementById('audioInput') || (form ? form.querySelector('input[type="file"][name="audio"]') : null);

function musicAiFormText(key, fallback) {
  try {
    if (window.musicAiT) {
      const value = window.musicAiT(key);
      if (value && value !== key) return value;
    }
  } catch(e) {}
  try {
    if (window.musicAiPhrase) {
      const value = window.musicAiPhrase(key);
      if (value && value !== key) return value;
    }
  } catch(e) {}
  return fallback;
}

if (form && btn) {
  form.addEventListener('submit', (e) => {
    if (audioInput && (!audioInput.files || audioInput.files.length === 0)) {
      e.preventDefault();
      btn.disabled = false;
      btn.textContent = musicAiFormText('form.startSeparation', 'Start separation');
      alert(musicAiFormText('noFileSelected', 'No file selected.'));
      try { audioInput.focus(); } catch(err) {}
      return;
    }

    btn.disabled = true;
    btn.textContent = window.musicAiPhrase ? window.musicAiPhrase('jobLaunched') : 'Starting...';
  });
}

function selectAllFiles(state) {
  document.querySelectorAll('.outcheck').forEach(cb => cb.checked = state);
}

const bulkForm = document.getElementById('bulkDeleteForm');
if (bulkForm) {
  bulkForm.addEventListener('submit', (e) => {
    const count = document.querySelectorAll('.outcheck:checked').length;
    if (count === 0) {
      e.preventDefault();
      alert(window.musicAiPhrase ? window.musicAiPhrase('noFileSelected') : 'No file selected.');
      return;
    }
    if (!confirm(window.musicAiPhrase ? window.musicAiPhrase('moveFilesToTrash', count) : ('Move ' + count + ' selected file(s) to trash?'))) {
      e.preventDefault();
    }
  });
}
</script>
"""
    return layout("MUSIC AI Local Studio", body, script)


# === MUSIC_AI_PATCH_V2_PROGRESS_AUDIO_BEGIN ===

def normalize_dashboard_job_state(job, tail):
    import re as _re

    try:
        progress, stage = infer_progress(job, tail)
    except Exception:
        try:
            progress = int(job.get("progress", 0) or 0)
        except Exception:
            progress = 0
        stage = str(job.get("stage", "") or "")

    try:
        progress = int(progress or 0)
    except Exception:
        progress = 0

    progress = max(0, min(100, progress))
    status = str(job.get("status", "unknown") or "unknown").lower()
    text = str(tail or "")
    low = text.lower()

    done_markers = (
        "separation complete",
        "separation complete!",
        "completed successfully",
        "process complete",
        "processing complete",
    )

    if any(marker in low for marker in done_markers):
        return "done", 100, "Terminé"

    if _re.search(
        r"(?im)(traceback \(most recent call last\)|cuda out of memory|^\s*error\b|\berror:|\bexception\b|\bfailed\b)",
        text,
    ):
        return "error", 100, "Erreur"

    if status == "done":
        return "done", 100, "Terminé"

    if status == "error":
        return "error", 100, "Erreur"

    if status == "unknown" and text.strip():
        return "archived", progress, stage or "Log archivé"

    return status, progress, stage or "En cours"


def _dashboard_is_audio_suffix(path):
    return str(path.suffix).lower() in ALLOWED_AUDIO_SUFFIXES


def _dashboard_resolve_audio_file(raw):
    try:
        target = resolve_output_file(raw)
    except Exception:
        return None

    if not target:
        return None

    try:
        if not target.exists() or not target.is_file():
            return None
    except Exception:
        return None

    if not _dashboard_is_audio_suffix(target):
        return None

    return target


def _dashboard_send_text(handler, code, text):
    payload = str(text).encode("utf-8", "replace")

    try:
        handler.send_response(code)
        handler.send_header("Content-Type", "text/plain; charset=utf-8")
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()

        if getattr(handler, "command", "GET") != "HEAD":
            handler.wfile.write(payload)
    except BrokenPipeError:
        pass


def _dashboard_send_audio(handler, file_path):
    import mimetypes as _mimetypes
    import re as _re

    try:
        size = file_path.stat().st_size
    except Exception:
        _dashboard_send_text(handler, 404, "Fichier introuvable")
        return

    if size <= 0:
        _dashboard_send_text(handler, 204, "")
        return

    content_type = _mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"

    start = 0
    end = size - 1
    status_code = 200

    range_header = handler.headers.get("Range", "")
    match = _re.match(r"bytes=(\d*)-(\d*)$", range_header.strip())

    if match:
        first, last = match.groups()

        if first == "" and last:
            length = min(int(last), size)
            start = max(0, size - length)
        elif first:
            start = int(first)
            if last:
                end = min(int(last), size - 1)

        if start > end or start >= size:
            try:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{size}")
                handler.send_header("Accept-Ranges", "bytes")
                handler.send_header("Connection", "close")
                handler.end_headers()
            except BrokenPipeError:
                pass
            return

        status_code = 206

    length = end - start + 1

    try:
        handler.send_response(status_code)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(length))
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.send_header("Content-Disposition", f'inline; filename="{header_filename(file_path.name)}"')

        if status_code == 206:
            handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")

        handler.end_headers()

        if getattr(handler, "command", "GET") == "HEAD":
            return

        with file_path.open("rb") as f:
            f.seek(start)
            remaining = length

            while remaining > 0:
                chunk = f.read(min(1024 * 1024, remaining))
                if not chunk:
                    break

                handler.wfile.write(chunk)
                remaining -= len(chunk)

    except BrokenPipeError:
        pass


def _dashboard_handle_audio_request(handler, parsed):
    from urllib.parse import parse_qs as _parse_qs

    qs = _parse_qs(parsed.query or "")
    rel = qs.get("file", [""])[0]
    target = _dashboard_resolve_audio_file(rel)

    if not target:
        _dashboard_send_text(handler, 404, "Audio introuvable ou type non autorisé")
        return True

    _dashboard_send_audio(handler, target)
    return True


def _dashboard_audio_enhancer_script():
    return r"""
<!-- === MUSIC_AI_PATCH_AUDIO_UI_V32_BEGIN === -->
<!-- === MUSIC_AI_PATCH_UX_UI_V4_FRONT_BEGIN === -->
<style>
.brandTitle{
  display:flex;
  align-items:center;
  flex-wrap:wrap;
  gap:14px;
}

.brandPiano{
  display:inline-flex;
  align-items:center;
  gap:10px;
  transform:translateY(2px);
}

.pianoKeys{
  position:relative;
  display:inline-flex;
  overflow:hidden;
  width:74px;
  height:34px;
  border-radius:11px;
  border:1px solid rgba(255,255,255,.24);
  background:linear-gradient(135deg,#f8fafc,#dbeafe 48%,#0f172a 49%,#020617);
  box-shadow:0 14px 38px rgba(0,0,0,.38),0 0 28px rgba(34,211,238,.13);
}

.pianoKeys i{
  flex:1;
  border-right:1px solid rgba(2,6,23,.25);
}

.pianoKeys::before{
  content:"";
  position:absolute;
  left:12px;
  top:0;
  width:8px;
  height:21px;
  background:#020617;
  border-radius:0 0 5px 5px;
  box-shadow:16px 0 #020617, 33px 0 #020617, 50px 0 #020617;
  opacity:.92;
}

.pianoNotes{
  color:#7dd3fc;
  font-size:24px;
  letter-spacing:.12em;
  text-shadow:0 0 24px rgba(34,211,238,.44);
  animation:v4NotesFloat 3.6s ease-in-out infinite;
}

@keyframes v4NotesFloat{
  0%,100%{transform:translateY(0);opacity:.78}
  50%{transform:translateY(-7px);opacity:1}
}

body::before{
  color:rgba(34,211,238,.095) !important;
  text-shadow:
    0 0 52px rgba(34,211,238,.22),
    0 0 110px rgba(139,92,246,.20) !important;
}

body::after{
  color:rgba(226,232,240,.105) !important;
  text-shadow:0 0 34px rgba(34,211,238,.14);
}

.card::after{
  content:"";
  position:absolute;
  inset:0;
  pointer-events:none;
  border-radius:inherit;
  background:
    radial-gradient(circle at 14% 0%,rgba(34,211,238,.055),transparent 28%),
    radial-gradient(circle at 92% 14%,rgba(139,92,246,.055),transparent 34%);
  opacity:.86;
}

.card > *{
  position:relative;
  z-index:1;
}

.gpuHealth{
  border:1px solid rgba(148,163,184,.24);
  border-radius:20px;
  padding:16px;
  background:
    radial-gradient(circle at 0% 0%,rgba(34,211,238,.12),transparent 32%),
    linear-gradient(135deg,rgba(2,6,23,.78),rgba(15,23,42,.82));
  box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 16px 44px rgba(0,0,0,.24);
}

.gpuHealthTop{
  display:flex;
  align-items:center;
  gap:13px;
  margin-bottom:13px;
}

.gpuHealthTop strong{
  display:block;
  font-size:17px;
}

.gpuHealthTop span:not(.gpuLight){
  display:block;
  color:var(--muted);
  margin-top:3px;
  font-size:13px;
  font-weight:800;
}

.gpuLight{
  width:18px;
  height:18px;
  border-radius:999px;
  flex:0 0 auto;
  box-shadow:0 0 22px currentColor;
}

.gpuHealth-green .gpuLight{background:#22c55e;color:#22c55e;}
.gpuHealth-orange .gpuLight{background:#f59e0b;color:#f59e0b;}
.gpuHealth-red .gpuLight{background:#ef4444;color:#ef4444;}

.gpuRaw{
  font-family:ui-monospace,Menlo,monospace;
  color:#d1fae5;
  white-space:pre-wrap;
  background:rgba(2,6,23,.72);
  border:1px solid rgba(34,211,238,.18);
  border-radius:14px;
  padding:12px;
  margin-top:10px;
}

.gpuAdvice,
.gpuPrivacyNote{
  margin:12px 0 0;
  color:#b8c4d7;
}

.jobsCard{
  overflow:hidden;
}

.jobsToolbar{
  display:flex;
  align-items:center;
  justify-content:space-between;
  gap:10px;
  margin:2px 0 14px;
  flex-wrap:wrap;
}

.tinyBtn{
  padding:9px 12px;
  border-radius:999px;
  font-size:12px;
}

.jobTrashBtn{
  margin-left:auto;
  color:#fee2e2;
  background:
    radial-gradient(circle at 10% 0%,rgba(248,113,113,.22),transparent 36%),
    linear-gradient(135deg,rgba(127,29,29,.92),rgba(30,41,59,.82));
  border:1px solid rgba(248,113,113,.32);
  border-radius:999px;
  padding:9px 13px;
}

.recentJobsList{
  display:grid;
  gap:10px;
}

.jobMiniCard{
  display:grid;
  grid-template-columns:auto minmax(0,1fr) auto auto;
  gap:12px;
  align-items:center;
  padding:12px;
  border:1px solid rgba(148,163,184,.18);
  border-radius:17px;
  background:rgba(2,6,23,.34);
}

.jobPick input{
  width:auto;
  transform:scale(1.08);
}

.jobMiniMain{
  min-width:0;
}

.jobMiniId{
  display:block;
  font-family:ui-monospace,Menlo,monospace;
  color:#67e8f9;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
}

.jobMiniMeta{
  display:flex;
  gap:8px;
  flex-wrap:wrap;
  margin-top:6px;
  color:#9fb0c5;
  font-size:12px;
}

.jobMiniMeta span{
  border:1px solid rgba(148,163,184,.18);
  border-radius:999px;
  padding:4px 8px;
  background:rgba(15,23,42,.55);
}

.jobMiniState{
  font-size:12px;
  font-weight:900;
  border-radius:999px;
  padding:6px 9px;
  border:1px solid rgba(148,163,184,.18);
}

.jobStateDone{color:#bbf7d0;background:rgba(34,197,94,.10);}
.jobStateError{color:#fecaca;background:rgba(239,68,68,.10);}
.jobStateRun{color:#fde68a;background:rgba(245,158,11,.10);}

.jobDeleteOne{
  display:inline-flex;
  align-items:center;
  justify-content:center;
  width:34px;
  height:34px;
  border-radius:999px;
  color:#fecaca;
  border:1px solid rgba(248,113,113,.22);
  background:rgba(127,29,29,.14);
  cursor:pointer;
}

.outputsCard{
  overflow:hidden;
}

.outputsCard h3{
  display:none;
}

.syncMixToolbar{
  display:flex;
  align-items:center;
  gap:10px;
  flex-wrap:wrap;
  margin:8px 0 18px;
  padding:14px;
  border:1px solid rgba(34,211,238,.18);
  border-radius:20px;
  background:
    radial-gradient(circle at 0% 0%,rgba(34,211,238,.13),transparent 28%),
    linear-gradient(135deg,rgba(2,6,23,.48),rgba(15,23,42,.68));
}

.mixBtn{
  color:#e6f1ff;
  border:1px solid rgba(34,211,238,.28);
  border-radius:999px;
  background:rgba(15,23,42,.82);
  padding:10px 14px;
}

.mixBtn.primary{
  color:#020617;
  background:linear-gradient(90deg,#67e8f9,#a78bfa);
}

.mixStatus{
  color:#9fb0c5;
  font-size:13px;
  font-weight:800;
  margin-left:auto;
}

.outputRow{
  transition:background .18s ease, box-shadow .18s ease;
}

.outputRow:has(.outcheck:checked){
  background:rgba(34,211,238,.035);
  box-shadow:inset 3px 0 0 rgba(34,211,238,.55);
}

.fileNameMain{
  display:block;
  max-width:100%;
  line-height:1.42;
  word-break:break-word;
  overflow-wrap:anywhere;
}

.fileAudioPreview{
  display:block;
  width:100%;
  max-width:540px;
  margin:12px 0 4px 0;
  padding:12px 14px;
  border:1px solid rgba(34,211,238,.22);
  border-radius:18px;
  background:
    radial-gradient(circle at 0% 0%,rgba(34,211,238,.16),transparent 32%),
    linear-gradient(135deg,rgba(15,23,42,.78),rgba(2,6,23,.58));
  box-shadow:
    0 14px 34px rgba(0,0,0,.22),
    inset 0 1px 0 rgba(255,255,255,.06);
}

.fileAudioPreview summary{
  cursor:pointer;
  color:#7dd3fc;
  font-weight:900;
  font-size:13px;
  letter-spacing:.01em;
  list-style:none;
  user-select:none;
}

.fileAudioPreview summary::-webkit-details-marker{
  display:none;
}

.fileAudioPreview summary::before{
  content:"▶ ";
  opacity:.9;
}

.fileAudioPreview[open] summary::before{
  content:"▾ ";
}

.fileAudioPreview audio{
  display:block;
  width:100%;
  min-width:280px;
  height:44px;
  margin-top:10px;
  border-radius:999px;
  outline:none;
}

td.actions{
  min-width:120px;
  gap:10px;
}

td.actions details.fileAudioPreview,
td.actions details.listenBox{
  display:none !important;
}

@media(max-width:980px){
  .hero,.grid{
    grid-template-columns:1fr !important;
  }

  .jobMiniCard{
    grid-template-columns:auto minmax(0,1fr) auto;
  }

  .jobDeleteOne{
    grid-column:3;
  }

  .mixStatus{
    width:100%;
    margin-left:0;
  }

  .fileAudioPreview{
    max-width:100%;
  }

  .fileAudioPreview audio{
    min-width:220px;
  }
}
</style>

<script>
(function(){
  const AUDIO_RE = /\.(wav|mp3|flac|m4a|ogg|opus|aac)$/i;
  let mixAudios = [];

  function safeRelFromLink(a){
    try {
      const u = new URL(a.getAttribute('href') || '', window.location.origin);
      return u.searchParams.get('file') || '';
    } catch(e) {
      return '';
    }
  }

  function alreadyExists(host, key){
    for (const d of host.querySelectorAll('details[data-listen-key]')) {
      if (d.getAttribute('data-listen-key') === key) return true;
    }
    return false;
  }

  function buildAudio(rel){
    const details = document.createElement('details');
    details.className = 'fileAudioPreview';
    details.setAttribute('data-listen-key', 'listen:' + rel);

    const summary = document.createElement('summary');
    summary.textContent = window.musicAiPhrase ? window.musicAiPhrase('listenSeek') : 'Écouter / avancer dans l’audio';

    const audio = document.createElement('audio');
    audio.controls = true;
    audio.preload = 'metadata';
    audio.src = '/audio?file=' + encodeURIComponent(rel);

    details.appendChild(summary);
    details.appendChild(audio);
    return details;
  }

  function arrangeOutputRows(root){
    root = root || document;

    const bulkForm = document.getElementById('bulkDeleteForm');
    if (!bulkForm) return;

    const rows = bulkForm.querySelectorAll('tbody tr');

    for (const row of rows) {
      row.classList.add('outputRow');

      const cb = row.querySelector('.outcheck');
      const cells = row.querySelectorAll('td');
      if (!cb || cells.length < 2) continue;

      const checkCell = cells[0];
      const fileCell = cells[1];

      let audioDetails = checkCell.querySelector('details.fileAudioPreview, details.listenBox');
      if (!audioDetails) {
        audioDetails = fileCell.querySelector('details.fileAudioPreview, details.listenBox');
      }

      if (audioDetails && audioDetails.parentElement !== fileCell) {
        fileCell.appendChild(audioDetails);
      }

      if (!fileCell.querySelector('.fileNameMain')) {
        const textNodes = Array.from(fileCell.childNodes).filter(n => n.nodeType === Node.TEXT_NODE && n.textContent.trim());
        if (textNodes.length) {
          const div = document.createElement('div');
          div.className = 'fileNameMain';
          div.textContent = textNodes.map(n => n.textContent).join(' ').trim();
          for (const n of textNodes) n.remove();
          fileCell.insertBefore(div, fileCell.firstChild);
        }
      }
    }
  }

  function enhanceAudio(root){
    root = root || document;

    const links = root.querySelectorAll('a[href^="/open_folder?file="], a[href^="/download?file="], a[href^="/delete?file="]');

    for (const a of links) {
      const rel = safeRelFromLink(a);
      if (!rel || !AUDIO_RE.test(rel)) continue;

      const row = a.closest('tr');
      const fileCell = row ? (row.children[1] || row.querySelector('td:first-child')) : null;
      if (!fileCell) continue;

      const key = 'listen:' + rel;
      if (alreadyExists(fileCell, key)) continue;

      fileCell.appendChild(buildAudio(rel));
    }

    arrangeOutputRows(root);
  }

  function selectedOutputRows(){
    return Array.from(document.querySelectorAll('.outcheck:checked'))
      .map(cb => cb.closest('tr'))
      .filter(Boolean);
  }

  function selectedAudios(){
    const audios = [];
    for (const row of selectedOutputRows()) {
      const audio = row.querySelector('audio');
      if (audio) audios.push(audio);
    }
    return audios;
  }

  function setMixStatus(text){
    const el = document.getElementById('mixStatus');
    if (el) el.textContent = window.musicAiTr ? window.musicAiTr(text) : text;
  }

  function updateSelectedCount(){
    const count = document.querySelectorAll('.outcheck:checked').length;
    const label = count ? (window.musicAiPhrase ? window.musicAiPhrase('stemsSelected', count) : count + ' stem(s) sélectionné(s)') : (window.musicAiPhrase ? window.musicAiPhrase('noStemSelected') : 'Aucun stem sélectionné');
    setMixStatus(label);
  }

  function installMixToolbar(){
    const bulkForm = document.getElementById('bulkDeleteForm');
    if (!bulkForm || document.getElementById('syncMixToolbar')) return;

    const toolbar = bulkForm.querySelector('.toolbar') || bulkForm;

    const box = document.createElement('div');
    box.className = 'syncMixToolbar';
    box.id = 'syncMixToolbar';
    box.innerHTML =
      '<button type="button" class="mixBtn primary" id="mixPlayBtn">▶ Lire la sélection</button>' +
      '<button type="button" class="mixBtn" id="mixPauseBtn">⏸ Pause</button>' +
      '<button type="button" class="mixBtn" id="mixStopBtn">⏹ Stop</button>' +
      '<span class="mixStatus" id="mixStatus">Aucun stem sélectionné</span>';

    toolbar.insertAdjacentElement('afterend', box);

    document.getElementById('mixPlayBtn').addEventListener('click', async function(){
      const audios = selectedAudios();

      if (!audios.length) {
        alert(window.musicAiPhrase ? window.musicAiPhrase('selectStemToPlay') : 'Sélectionne au moins un stem à lire.');
        return;
      }

      mixAudios = audios;

      for (const a of mixAudios) {
        try {
          a.pause();
          a.currentTime = 0;
          a.preload = 'auto';
        } catch(e) {}
      }

      await new Promise(resolve => setTimeout(resolve, 90));

      let started = 0;
      for (const a of mixAudios) {
        try {
          await a.play();
          started += 1;
        } catch(e) {}
      }

      setMixStatus(window.musicAiPhrase ? window.musicAiPhrase('stemsPlaying', started) : started + ' stem(s) en lecture synchronisée');
    });

    document.getElementById('mixPauseBtn').addEventListener('click', function(){
      const audios = mixAudios.length ? mixAudios : selectedAudios();
      for (const a of audios) {
        try { a.pause(); } catch(e) {}
      }
      setMixStatus(window.musicAiPhrase ? window.musicAiPhrase('playbackPaused') : 'Lecture en pause');
    });

    document.getElementById('mixStopBtn').addEventListener('click', function(){
      const audios = mixAudios.length ? mixAudios : selectedAudios();
      for (const a of audios) {
        try {
          a.pause();
          a.currentTime = 0;
        } catch(e) {}
      }
      setMixStatus(window.musicAiPhrase ? window.musicAiPhrase('playbackStopped') : 'Lecture arrêtée');
    });

    document.addEventListener('change', function(e){
      if (e.target && e.target.classList && e.target.classList.contains('outcheck')) {
        updateSelectedCount();
      }
    });

    updateSelectedCount();
  }

  function hideRawPresetTitles(){
    for (const h3 of document.querySelectorAll('.outputsCard h3')) {
      const txt = (h3.textContent || '').trim().toLowerCase();
      if (txt.includes('demucs') || txt.includes('4 stems')) {
        h3.style.display = 'none';
      }
    }
  }

  window.selectAllJobs = function(state){
    document.querySelectorAll('.jobcheck').forEach(cb => cb.checked = !!state);
  };

  function installJobsDeleteGuard(){
    const form = document.getElementById('jobsDeleteForm');
    if (!form || form.dataset.v4Bound === '1') return;

    form.dataset.v4Bound = '1';

    form.addEventListener('submit', function(e){
      const submitter = e.submitter || null;
      const isSingleDelete = submitter && submitter.getAttribute('formaction') === '/delete_job';

      if (isSingleDelete) {
        return;
      }

      const count = document.querySelectorAll('.jobcheck:checked').length;
      if (!count) {
        e.preventDefault();
        alert(window.musicAiPhrase ? window.musicAiPhrase('noJobSelected') : 'Aucun job sélectionné.');
        return;
      }

      if (!confirm(window.musicAiPhrase ? window.musicAiPhrase('deleteJobsConfirm', count) : ('Supprimer ' + count + ' projet(s) et déplacer leurs fichiers vers la corbeille ?'))) {
        e.preventDefault();
      }
    });
  }

  function bootV4(){
    enhanceAudio(document);
    installMixToolbar();
    hideRawPresetTitles();
    installJobsDeleteGuard();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', bootV4);
  } else {
    bootV4();
  }

  if (window.location.pathname !== '/job') {
    if (window.location.pathname !== '/job') {
    setInterval(bootV4, 2000);
  }
  }
})();
</script>

<!-- === MUSIC_AI_GPU_LIVE_CONTAINER_V2_FRONT_BEGIN === -->
<style>
.gpuHealthLive{
  position:relative;
}

.gpuLiveStatus{
  margin-top:10px;
  padding:9px 11px;
  border:1px solid rgba(34,211,238,.18);
  border-radius:999px;
  color:#7dd3fc;
  background:rgba(2,6,23,.34);
  font-size:12px;
  font-weight:900;
  line-height:1.2;
  display:inline-flex;
  align-items:center;
  gap:7px;
}

.gpuLiveStatus::before{
  content:"";
  width:8px;
  height:8px;
  border-radius:999px;
  background:#22c55e;
  box-shadow:0 0 18px rgba(34,197,94,.7);
}

.gpuLiveStatus.gpuLiveError{
  color:#fecaca;
  border-color:rgba(248,113,113,.26);
}

.gpuLiveStatus.gpuLiveError::before{
  background:#ef4444;
  box-shadow:0 0 18px rgba(239,68,68,.7);
}
</style>

<script>
(function(){
  const REFRESH_MS = window.location.pathname === '/job' ? 10000 : 2000;

  let busy = false;
  let lastRaw = '';
  let timer = null;

  function getGpuContainer(){
    return document.getElementById('gpuHealthLive');
  }

  function setStatus(text, isError){
    const host = getGpuContainer();
    if (!host) return;

    let status = host.querySelector('.gpuLiveStatus');

    if (!status) {
      status = document.createElement('div');
      status.className = 'gpuLiveStatus';
      host.appendChild(status);
    }

    status.textContent = window.musicAiTr ? window.musicAiTr(text) : text;
    status.classList.toggle('gpuLiveError', !!isError);
  }

  function clock(){
    const now = new Date();
    return [
      String(now.getHours()).padStart(2, '0'),
      String(now.getMinutes()).padStart(2, '0'),
      String(now.getSeconds()).padStart(2, '0')
    ].join(':');
  }

  function replaceGpuHealth(healthHtml){
    const host = getGpuContainer();
    if (!host || !healthHtml) return false;

    const previousStatus = host.querySelector('.gpuLiveStatus');
    const previousStatusText = previousStatus ? previousStatus.textContent : '';
    const previousStatusError = previousStatus ? previousStatus.classList.contains('gpuLiveError') : false;

    host.innerHTML = healthHtml;
    if (window.musicAiApplyI18n) window.musicAiApplyI18n(host);
    normalizeHiddenGpuHealth(host);

    if (previousStatusText) {
      setStatus(previousStatusText, previousStatusError);
    }

    return true;
  }

  function currentLang(){
    try {
      const q = new URLSearchParams(window.location.search || '').get('lang');
      if (q) return q;
    } catch(e) {}
    try {
      return localStorage.getItem('music_ai_ui_lang') || 'en';
    } catch(e) {
      return 'en';
    }
  }

  function normalizeHiddenGpuHealth(host){
    if (!host) return;

    const raw = host.querySelector('.gpuRaw');
    if (!raw || !(raw.textContent || '').includes('GPU status hidden by local configuration')) {
      return;
    }

    const advice = host.querySelector('.gpuAdvice');
    if (!advice) return;

    const lang = currentLang();
    advice.textContent = lang === 'fr'
      ? 'Statut GPU masqué par configuration locale.'
      : 'GPU status hidden by local configuration.';
  }

  function replaceBadges(badgesHtml){
    const badges = document.querySelector('.hero .badges');
    if (!badges || !badgesHtml) return false;

    badges.innerHTML = badgesHtml;
    if (window.musicAiApplyI18n) window.musicAiApplyI18n(badges);
    return true;
  }


  function gpuLiveI18n(key){
    try {
      if (window.musicAiT) return window.musicAiT(key);
    } catch(e) {}

    const lang = currentLang();
    const dict = {
      en: {
        'gpu.liveUpdated': 'GPU live updated',
        'gpu.liveActive': 'GPU live active',
        'gpu.liveUnavailable': 'GPU live unavailable',
        'gpu.liveHttpError': 'GPU live HTTP error',
        'gpu.liveInvalid': 'Invalid GPU live response'
      },
      fr: {
        'gpu.liveUpdated': 'GPU live mis à jour',
        'gpu.liveActive': 'GPU live actif',
        'gpu.liveUnavailable': 'GPU live indisponible',
        'gpu.liveHttpError': 'Erreur HTTP GPU live',
        'gpu.liveInvalid': 'Réponse GPU live invalide'
      },
      he: {
        'gpu.liveUpdated': 'GPU חי עודכן',
        'gpu.liveActive': 'GPU חי פעיל',
        'gpu.liveUnavailable': 'GPU חי לא זמין',
        'gpu.liveHttpError': 'שגיאת HTTP ב-GPU חי',
        'gpu.liveInvalid': 'תגובה לא תקינה מ-GPU חי'
      },
      es: {
        'gpu.liveUpdated': 'GPU en vivo actualizado',
        'gpu.liveActive': 'GPU en vivo activo',
        'gpu.liveUnavailable': 'GPU en vivo no disponible',
        'gpu.liveHttpError': 'Error HTTP GPU en vivo',
        'gpu.liveInvalid': 'Respuesta GPU en vivo inválida'
      },
      de: {
        'gpu.liveUpdated': 'GPU live aktualisiert',
        'gpu.liveActive': 'GPU live aktiv',
        'gpu.liveUnavailable': 'GPU live nicht verfügbar',
        'gpu.liveHttpError': 'GPU-live HTTP-Fehler',
        'gpu.liveInvalid': 'Ungültige GPU-live-Antwort'
      },
      it: {
        'gpu.liveUpdated': 'GPU live aggiornata',
        'gpu.liveActive': 'GPU live attiva',
        'gpu.liveUnavailable': 'GPU live non disponibile',
        'gpu.liveHttpError': 'Errore HTTP GPU live',
        'gpu.liveInvalid': 'Risposta GPU live non valida'
      },
      pt: {
        'gpu.liveUpdated': 'GPU ao vivo atualizado',
        'gpu.liveActive': 'GPU ao vivo ativo',
        'gpu.liveUnavailable': 'GPU ao vivo indisponível',
        'gpu.liveHttpError': 'Erro HTTP GPU ao vivo',
        'gpu.liveInvalid': 'Resposta GPU ao vivo inválida'
      },
      ar: {
        'gpu.liveUpdated': 'تم تحديث GPU المباشر',
        'gpu.liveActive': 'GPU مباشر نشط',
        'gpu.liveUnavailable': 'GPU مباشر غير متاح',
        'gpu.liveHttpError': 'خطأ HTTP في GPU المباشر',
        'gpu.liveInvalid': 'استجابة GPU المباشر غير صالحة'
      }
    };

    return (dict[lang] && dict[lang][key]) || dict.en[key] || key;
  }

  async function refreshGpu(){
    if (busy) return;
    busy = true;

    try {
      const res = await fetch('/api/gpu?_=' + Date.now(), {
        method: 'GET',
        cache: 'no-store',
        headers: {
          'Accept': 'application/json'
        }
      });

      if (!res.ok) {
        setStatus(gpuLiveI18n('gpu.liveHttpError') + ' ' + res.status + ' · ' + clock(), true);
        return;
      }

      const data = await res.json();

      if (!data || !data.ok) {
        setStatus(gpuLiveI18n('gpu.liveInvalid') + ' · ' + clock(), true);
        return;
      }

      replaceGpuHealth(data.health_html);
      replaceBadges(data.badges_html);

      const raw = data.raw || '';
      const changed = raw && raw !== lastRaw;
      lastRaw = raw || lastRaw;

      setStatus((changed ? gpuLiveI18n('gpu.liveUpdated') : gpuLiveI18n('gpu.liveActive')) + ' · ' + clock(), false);

    } catch(e) {
      setStatus(gpuLiveI18n('gpu.liveUnavailable') + ' · ' + clock(), true);
    } finally {
      busy = false;
    }
  }

  function ensureContainer(){
    if (getGpuContainer()) return true;

    const gpu = document.querySelector('.gpuHealth');
    if (!gpu || !gpu.parentElement) return false;

    const host = document.createElement('div');
    host.id = 'gpuHealthLive';
    host.className = 'gpuHealthLive';

    gpu.parentElement.insertBefore(host, gpu);
    host.appendChild(gpu);

    return true;
  }

  function boot(){
    ensureContainer();
    normalizeHiddenGpuHealth(getGpuContainer());
    refreshGpu();

    if (!timer) {
      timer = setInterval(refreshGpu, REFRESH_MS);
    }
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
</script>
<!-- === MUSIC_AI_GPU_LIVE_CONTAINER_V2_FRONT_END === -->

<!-- === MUSIC_AI_PATCH_UX_UI_V4_FRONT_END === -->
<!-- === MUSIC_AI_PATCH_AUDIO_UI_V32_END === -->
"""


# === MUSIC_AI_PATCH_V2_PROGRESS_AUDIO_END ===


def job_page(job_id):
    # === MUSIC_AI_PATCH_V31_FRONT_LIVE_BEGIN ===
    import html as _html
    import json as _json
    from pathlib import Path as _Path
    from urllib.parse import quote as _quote

    with JOBS_LOCK:
        job = dict(JOBS.get(job_id, {}))

    try:
        log_file = _Path(job.get("log_file", LOG_DIR / f"{job_id}.log"))
    except Exception:
        log_file = LOG_DIR / f"{job_id}.log"

    tail = read_tail(log_file)
    status, progress, stage = normalize_dashboard_job_state(job, tail)
    outputs = outputs_for_job(job_id)

    status_class = ""
    if status == "done":
        status_class = "statusDone"
    elif status == "error":
        status_class = "statusError"

    def _is_audio_rel(rel):
        return str(rel or "").lower().endswith((".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac"))

    def audio_cell(item):
        rel = str(item.get("rel", "") or "")
        if not _is_audio_rel(rel):
            return ""

        rel_q = _quote(rel)
        rel_h = _html.escape(rel, quote=True)

        return (
            f"<details class='fileAudioPreview' data-listen-key='listen:{rel_h}'>"
            "<summary>Écouter</summary>"
            f"<audio controls preload='none' src='/audio?file={rel_q}'></audio>"
            "</details>"
        )

    rows = []

    for item in outputs:
        rel = str(item.get("rel", "") or "")
        rel_q = _quote(rel)

        rows.append(
            "<tr>"
            f"<td><div class='fileNameMain'>{_html.escape(str(item.get('name', '') or ''))}</div>{audio_cell(item)}</td>"
            f"<td><span class='stemBadge {_html.escape(str(item.get('cls', 'stemGeneric') or 'stemGeneric'))}'>{_html.escape(str(item.get('stem', '🎧 Audio') or '🎧 Audio'))}</span></td>"
            f"<td><strong>{_html.escape(str(item.get('role', '') or ''))}</strong></td>"
            f"<td class='muted'>{_html.escape(str(item.get('advice', '') or ''))}</td>"
            f"<td>{_html.escape(str(item.get('size', '') or ''))}</td>"
            f"<td class='actions'>"
            f"<a href='/open_folder?file={rel_q}'>Ouvrir dossier</a>"
            f"<a href='/delete?file={rel_q}' class='danger' onclick=\"return confirm(window.musicAiPhrase ? window.musicAiPhrase(&quot;moveFileToTrash&quot;) : 'Move this file to trash?')\">Delete</a>"
            f"</td>"
            "</tr>"
        )

    if rows:
        outputs_html = (
            "<h3>Fichiers générés</h3>"
            "<table>"
            "<thead><tr><th>Fichier</th><th>Stem</th><th>Rôle</th><th>Conseil</th><th>Taille</th><th>Actions</th></tr></thead>"
            "<tbody>" + "".join(rows) + "</tbody></table>"
        )
    else:
        outputs_html = "<p class='muted' id='noOutputsMsg'>Aucun fichier généré détecté pour ce job.</p>"

    body = f"""
  <section class="card" style="margin-top:18px;">
    <h2>Suivi du job</h2>
    <p><strong>Job :</strong> <code>{_html.escape(str(job_id))}</code></p>
    <p id="stage" class="muted">{_html.escape(str(stage))}</p>
    <div class="progressShell"><div class="progressBar" id="bar" style="width:{int(progress)}%"></div></div>
    <p><strong id="percent">{int(progress)}%</strong> — <span id="status" class="{status_class}">{_html.escape(str(status))}</span></p>
    <p class="muted" id="liveSync">Synchronisation live V3.1 initialisée.</p>
    <p class="muted" id="frontVersion" data-front-version="front-live-v3-1">Front live : V3.1</p>
    <div id="outputs">{outputs_html}</div>
  </section>

  <section class="card" style="margin-top:18px;">
    <h2>Log live</h2>
    <pre id="log">{_html.escape((compact_log_for_ui(tail) if tail else "Log en attente..."))}</pre>
  </section>

  <p class="footer"><a href="/">← Retour dashboard</a></p>
"""

    fallback_reload = ""
    if False and status not in {"done", "error"}:  # disabled by MUSIC_AI_LOG_STABILITY_V11
        fallback_reload = r"""
<script>
setTimeout(function(){
  try {
    var u = new URL(window.location.href);
    u.searchParams.set('_front_fallback', String(Date.now()));
    window.location.replace(u.toString());
  } catch(e) {
    window.location.reload();
  }
}, 7000);
</script>
"""

    live_script = r"""
<script>
(function(){
  var jobId = __JOB_ID__;
  var timer = null;
  var failures = 0;
  var lastOutputsKey = '';

  function byId(id) {
    return document.getElementById(id);
  }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function(m) {
      return {
        '&':'&amp;',
        '<':'&lt;',
        '>':'&gt;',
        '"':'&quot;',
        "'":'&#039;'
      }[m];
    });
  }

  function isAudioRel(rel) {
    rel = String(rel || '').toLowerCase();
    return (
      rel.endsWith('.wav') ||
      rel.endsWith('.mp3') ||
      rel.endsWith('.flac') ||
      rel.endsWith('.m4a') ||
      rel.endsWith('.ogg') ||
      rel.endsWith('.opus') ||
      rel.endsWith('.aac')
    );
  }

  function audioHtml(f) {
    var rel = String((f && f.rel) || '');
    if (!isAudioRel(rel)) return '';

    return '<details class="fileAudioPreview" data-listen-key="' + esc('listen:' + rel) + '">' +
           '<summary>Écouter</summary>' +
           '<audio controls preload="none" src="/audio?file=' + encodeURIComponent(rel) + '"></audio>' +
           '</details>';
  }

  function outputsKey(items) {
    try {
      return JSON.stringify((items || []).map(function(f){
        f = f || {};
        return [f.name || '', f.rel || '', f.size || '', f.stem || '', f.role || ''];
      }));
    } catch(e) {
      return String(Date.now());
    }
  }

  function renderOutputs(items) {
    var out = byId('outputs');
    if (!out) return;

    items = items || [];
    var key = outputsKey(items);

    if (key === lastOutputsKey) return;
    lastOutputsKey = key;

    if (!items.length) {
      out.innerHTML = '<p class="muted" id="noOutputsMsg">' + (window.musicAiPhrase ? window.musicAiPhrase('noGeneratedFile') : 'Aucun fichier généré détecté pour ce job.') + '</p>';
      return;
    }

    var html = '<h3>' + (window.musicAiPhrase ? window.musicAiPhrase('generatedFiles') : 'Fichiers générés') + '</h3>';
    html += '<table><thead><tr><th>Fichier</th><th>Stem</th><th>Rôle</th><th>Conseil</th><th>Taille</th><th>Actions</th></tr></thead><tbody>';

    for (var i = 0; i < items.length; i++) {
      var f = items[i] || {};
      var rel = String(f.rel || '');

      html += '<tr>';
      html += '<td><div class="fileNameMain">' + esc(f.name || '') + '</div>' + audioHtml(f) + '</td>';
      html += '<td><span class="stemBadge ' + esc(f.cls || 'stemGeneric') + '">' + esc(f.stem || '🎧 Audio') + '</span></td>';
      html += '<td><strong>' + esc(f.role || '') + '</strong></td>';
      html += '<td class="muted">' + esc(f.advice || '') + '</td>';
      html += '<td>' + esc(f.size || '') + '</td>';
      html += '<td class="actions">';
      html += '<a href="/open_folder?file=' + encodeURIComponent(rel) + '">Ouvrir dossier</a>';
      html += '<a href="/delete?file=' + encodeURIComponent(rel) + '" class="danger" onclick="return confirm(window.musicAiPhrase ? window.musicAiPhrase(&quot;moveFileToTrash&quot;) : &quot;Move this file to trash?&quot;)">Delete</a>';
      html += '</td>';
      html += '</tr>';
    }

    html += '</tbody></table>';
    if (out.dataset.lastHtml !== html) {
        if (out.dataset.lastHtml !== html) {
        out.innerHTML = html;
        if (window.musicAiApplyI18n) window.musicAiApplyI18n(out);
        out.dataset.lastHtml = html;
      }
        out.dataset.lastHtml = html;
      }
  }

  function applyStatus(data) {
    data = data || {};

    var progress = Number(data.progress || 0);
    if (!isFinite(progress)) progress = 0;
    progress = Math.max(0, Math.min(100, progress));

    var status = String(data.status || 'unknown');
    var stage = String(data.stage || '');
    var tail = typeof data.tail_log === 'string' ? data.tail_log : '';

    var bar = byId('bar');
    var percent = byId('percent');
    var statusEl = byId('status');
    var stageEl = byId('stage');
    var logEl = byId('log');
    var liveSync = byId('liveSync');

    if (bar) {
      bar.style.width = Math.round(progress) + '%';
      bar.setAttribute('aria-valuenow', String(Math.round(progress)));
    }

    if (percent) percent.textContent = Math.round(progress) + '%';

    if (statusEl) {
      statusEl.textContent = window.musicAiTr ? window.musicAiTr(status) : status;
      if (status === 'done') statusEl.className = 'statusDone';
      else if (status === 'error') statusEl.className = 'statusError';
      else statusEl.className = '';
    }

    if (stageEl) stageEl.textContent = window.musicAiTr ? window.musicAiTr(stage || 'Synchronisation...') : (stage || 'Synchronisation...');

    if (logEl) {
      var nextLog = tail || 'Log en attente...';
      var nearBottom = (logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight) < 96;

      if (logEl.textContent !== nextLog) {
        logEl.textContent = nextLog;

        if (nearBottom) {
          requestAnimationFrame(function(){
            logEl.scrollTop = logEl.scrollHeight;
          });
        }
      }
    }

    renderOutputs(data.outputs || []);

    if (liveSync) {
      liveSync.textContent = (window.musicAiPhrase ? window.musicAiPhrase('lastSyncPrefix') : 'Dernière synchronisation V3.1 :') + ' ' + new Date().toLocaleTimeString();
    }

    if ((status === 'done' || status === 'error') && timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  async function refreshStatus() {
    try {
      var u = new URL('/api/status', window.location.origin);
      u.searchParams.set('job_id', jobId);
      u.searchParams.set('_front_live_v31', String(Date.now()));

      var res = await fetch(u.toString(), {
        method: 'GET',
        cache: 'no-store',
        headers: {
          'Cache-Control': 'no-cache, no-store, must-revalidate',
          'Pragma': 'no-cache',
          'Expires': '0'
        }
      });

      if (!res.ok) throw new Error('HTTP ' + res.status);

      var data = await res.json();
      failures = 0;
      applyStatus(data);
    } catch (e) {
      failures += 1;

      var stageEl = byId('stage');
      var liveSync = byId('liveSync');

      if (stageEl) stageEl.textContent = window.musicAiPhrase ? window.musicAiPhrase('syncWaiting') : 'Synchronisation live en attente...';
      if (liveSync) liveSync.textContent = (window.musicAiPhrase ? window.musicAiPhrase('liveErrorPrefix') : 'Erreur live V3.1 #') + failures + ' : ' + e;

      if (failures >= 5) {
        try {
          var u = new URL(window.location.href);
          u.searchParams.set('_front_recover_v31', String(Date.now()));
          window.location.replace(u.toString());
        } catch(err) {
          window.location.reload();
        }
      }
    }
  }

  refreshStatus();
  timer = setInterval(refreshStatus, 2500);
})();
</script>
""".replace("__JOB_ID__", _json.dumps(str(job_id)))

    return layout("MUSIC AI — Job", body, fallback_reload + live_script)
    # === MUSIC_AI_PATCH_V31_FRONT_LIVE_END ===




# === MUSIC_AI_FIX_DELETE_JOB_OVERRIDE_BEGIN ===
def delete_job_runtime_files(job_id):
    import shutil as _shutil
    import time as _time
    from pathlib import Path as _Path

    job_id = str(job_id or "").strip()

    if not _v4_job_id_ok(job_id):
        return {"moved": 0, "errors": ["job_id invalide"]}

    trash_job_root = TRASH_DIR / f"job_{job_id}_{_time.strftime('%Y%m%dT%H%M%S')}"
    trash_job_root.mkdir(parents=True, exist_ok=True)

    candidates = []

    safe_roots = [
        INPUT_DIR,
        OUTPUT_DIR,
        LOG_DIR,
    ]

    direct_candidates = [
        INPUT_DIR / job_id,
        OUTPUT_DIR / "_tmp" / job_id,
        LOG_DIR / f"{job_id}.log",
    ]

    for p in direct_candidates:
        try:
            if p.exists():
                candidates.append(p)
        except Exception:
            pass

    # Recherche robuste :
    # - fichiers input nommés <job_id>_audio...
    # - dossiers output contenant le job_id
    # - logs ou fichiers temporaires contenant le job_id
    for root in safe_roots:
        try:
            if not root.exists():
                continue
        except Exception:
            continue

        try:
            iterator = root.rglob("*")
        except Exception:
            continue

        for p in iterator:
            try:
                if not p.exists():
                    continue

                if trash_job_root in p.parents or p == trash_job_root:
                    continue

                rel = str(p.relative_to(root))
                if job_id in p.name or job_id in rel:
                    candidates.append(p)
            except Exception:
                continue

    # Déduplication + sécurité : ne déplacer que ce qui est dans input/output/log
    unique = []
    seen = set()

    for p in candidates:
        try:
            rp = p.resolve()
        except Exception:
            continue

        allowed = False
        for root in safe_roots:
            try:
                rr = root.resolve()
                if rp == rr or rr in rp.parents:
                    allowed = True
                    break
            except Exception:
                pass

        if not allowed:
            continue

        key = str(rp)
        if key not in seen and p.exists():
            seen.add(key)
            unique.append(p)

    # Déplacer d'abord les dossiers parents pour éviter de déplacer leurs enfants deux fois
    unique.sort(key=lambda x: len(x.parts))

    filtered = []
    moved_roots = []

    for p in unique:
        skip = False
        for root in moved_roots:
            try:
                if p != root and root in p.parents:
                    skip = True
                    break
            except Exception:
                pass

        if not skip:
            filtered.append(p)
            if p.is_dir():
                moved_roots.append(p)

    moved = 0
    errors = []

    for p in filtered:
        try:
            if not p.exists():
                continue

            dest = _v4_unique_dest(trash_job_root / p.name)
            _shutil.move(str(p), str(dest))
            moved += 1
        except Exception as e:
            errors.append(f"{p}: {e}")

    if errors:
        try:
            errlog = LOG_DIR / f"delete_job_{job_id}.errors.log"
            errlog.parent.mkdir(parents=True, exist_ok=True)
            errlog.write_text("\n".join(errors), encoding="utf-8")
        except Exception:
            pass

    with JOBS_LOCK:
        JOBS.pop(job_id, None)

    return {"moved": moved, "errors": errors}
# === MUSIC_AI_FIX_DELETE_JOB_OVERRIDE_END ===


class Handler(BaseHTTPRequestHandler):
    def send_html(self, body, code=200):
        data = body.encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except BrokenPipeError:
            pass

    def send_json(self, payload, code=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)
        except BrokenPipeError:
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        qs = parse_qs(parsed.query)

        if parsed.path in ("/audio", "/media", "/listen"):
            _dashboard_handle_audio_request(self, parsed)
            return

        if parsed.path == "/":
            self.send_html(main_page())
            return

        if parsed.path in ("/favicon.ico", "/favicon.svg"):
            send_dashboard_favicon(self)
            return

        if parsed.path == "/job":
            job_id = qs.get("job_id", [""])[0]
            self.send_html(job_page(job_id) if job_id else main_page("Job manquant."))
            return


        # === MUSIC_AI_GPU_LIVE_CONTAINER_V2_BEGIN ===
        if parsed.path == "/api/gpu":
            import json as _json
            import time as _time

            try:
                gpu_raw = gpu_status()

                payload = {
                    "ok": True,
                    "ts": _time.time(),
                    "raw": str(gpu_raw or ""),
                    "health_html": gpu_health_html(gpu_raw),
                    "badges_html": gpu_badges_html(gpu_raw),
                }

                body = _json.dumps(payload, ensure_ascii=False).encode("utf-8")

                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            except Exception as e:
                payload = {
                    "ok": False,
                    "error": str(e),
                }

                body = _json.dumps(payload, ensure_ascii=False).encode("utf-8")

                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            return
        # === MUSIC_AI_GPU_LIVE_CONTAINER_V2_END ===

        if parsed.path == "/api/status":
            job_id = qs.get("job_id", [""])[0]

            with JOBS_LOCK:
                job = dict(JOBS.get(job_id, {}))

            try:
                log_file = Path(job.get("log_file", LOG_DIR / f"{job_id}.log"))
            except Exception:
                log_file = LOG_DIR / f"{job_id}.log"

            tail = read_tail(log_file)
            status, progress, stage = normalize_dashboard_job_state(job, tail)

            self.send_json({
                "job_id": job_id,
                "status": status,
                "progress": int(progress),
                "stage": stage,
                "outputs": outputs_for_job(job_id),
                "tail_log": compact_log_for_ui(tail),
            })
            return

        if parsed.path == "/download":
            target = resolve_output_file(qs.get("file", [""])[0])
            if not target or not target.exists() or not target.is_file():
                self.send_error(404, "Fichier introuvable")
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{header_filename(target.name)}"')
                self.send_header("Content-Length", str(target.stat().st_size))
                self.end_headers()
                with target.open("rb") as f:
                    shutil.copyfileobj(f, self.wfile)
            except BrokenPipeError:
                pass
            return

        if parsed.path == "/open_folder":
            target = resolve_output_file(qs.get("file", [""])[0])
            if target and target.exists():
                subprocess.Popen(["xdg-open", str(target.parent)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    opened = target.parent.relative_to(OUTPUT_DIR)
                except Exception:
                    opened = Path(target.parent.name)
                self.send_html(main_page(f"Dossier ouvert : output/{opened}"))
            else:
                self.send_html(main_page("Fichier introuvable, dossier non ouvert."), 404)
            return

        if parsed.path == "/delete":
            target = resolve_output_file(qs.get("file", [""])[0])
            if target and target.exists() and target.is_file():
                deleted = target.name
                dest = move_to_trash(target)
                try:
                    moved_to = dest.relative_to(TRASH_DIR)
                except Exception:
                    moved_to = Path(dest.name)
                self.send_html(main_page(f"Fichier déplacé vers la corbeille : {deleted} -> trash/{moved_to}"))
            else:
                self.send_html(main_page("Fichier introuvable, suppression impossible."), 404)
            return

        self.send_error(404)

    def do_POST(self):
        if self.path.split("?", 1)[0] == "/shutdown":
            self.send_html(dashboard_shutdown_page())
            dashboard_trigger_shutdown(self.server)
            return

        if self.path == "/delete_job":
            form = _v4_parse_post_form(self)
            job_id = _v4_first(form, "job_id", "")
            result = delete_job_runtime_files(job_id)
            moved = int(result.get("moved") or 0)
            errors = result.get("errors") or []

            if moved:
                msg = f"Projet supprimé : {html.escape(job_id)} — {moved} élément(s) déplacé(s) vers la corbeille."
                if errors:
                    msg += f" Attention : {len(errors)} erreur(s) non bloquante(s), voir le journal d’exécution."
                self.send_html(main_page(msg))
            else:
                msg = "Projet introuvable, déjà nettoyé ou invalide."
                if errors:
                    msg += " Détail : " + html.escape(errors[0])
                self.send_html(main_page(msg), 404)
            return

        if self.path == "/bulk_delete_jobs":
            form = _v4_parse_post_form(self)
            selected = [jid for jid in _v4_list(form, "job_id") if _v4_job_id_ok(jid)]
            jobs_deleted = 0
            moved_total = 0
            error_total = 0

            for job_id in selected:
                result = delete_job_runtime_files(job_id)
                moved = int(result.get("moved") or 0)
                errors = result.get("errors") or []
                if moved:
                    jobs_deleted += 1
                    moved_total += moved
                error_total += len(errors)

            msg = f"Deleted {jobs_deleted} job(s), moved {moved_total} item(s) to trash."
            if error_total:
                msg += f" {error_total} erreur(s) non bloquante(s) pendant le déplacement."
            self.send_html(main_page(msg))
            return

        if self.path == "/bulk_delete":
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": self.headers.get("Content-Length", ""),
                },
            )

            selected = form.getlist("file")
            moved = 0
            for rel in selected:
                target = resolve_output_file(rel)
                if target and target.exists() and target.is_file():
                    move_to_trash(target)
                    moved += 1

            self.send_html(main_page(f"{moved} fichier(s) déplacé(s) to trash."))
            return

        if self.path != "/process":
            self.send_error(404)
            return

        upload_length = request_content_length(self)
        if upload_length < 0 or upload_length > MAX_UPLOAD_BYTES:
            self.send_html(main_page(f"Upload refusé : taille maximale {MAX_UPLOAD_MB} MiB."), 413)
            return

        form = cgi.FieldStorage(
            fp=self.rfile,
            headers=self.headers,
            environ={
                "REQUEST_METHOD": "POST",
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": self.headers.get("Content-Length", ""),
            },
        )

        preset_key = form.getvalue("preset", "balanced")
        preset = PRESETS.get(preset_key, PRESETS["balanced"])

        fileitem = form["audio"] if "audio" in form else None
        if isinstance(fileitem, list):
            fileitem = fileitem[0] if fileitem else None

        if fileitem is None or not getattr(fileitem, "filename", ""):
            self.send_html(main_page("Aucun fichier audio valide reçu."), 400)
            return

        original_name = safe_name(fileitem.filename)
        suffix = Path(original_name).suffix.lower()
        if not is_allowed_audio_name(original_name):
            self.send_html(main_page("Format refusé : fichier audio non autorisé."), 400)
            return

        if not allowed_upload_mime(getattr(fileitem, "type", ""), suffix):
            self.send_html(main_page("Type MIME refusé pour cet upload audio."), 400)
            return

        job_id = time.strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8]

        job_input_dir = INPUT_DIR / job_id
        temp_out = OUTPUT_DIR / "_tmp" / job_id
        final_out = preset_output_dir(preset_key, job_id)

        job_input_dir.mkdir(parents=True, exist_ok=True)
        temp_out.mkdir(parents=True, exist_ok=True)
        final_out.mkdir(parents=True, exist_ok=True)

        in_file = job_input_dir / original_name
        log_file = LOG_DIR / f"{job_id}.log"

        with in_file.open("wb") as f:
            shutil.copyfileobj(fileitem.file, f)

        with JOBS_LOCK:
            JOBS[job_id] = {
                "status": "queued",
                "preset": preset_key,
                "preset_label": preset["label"],
                "model": preset["model"],
                "args": list(preset["args"]),
                "input_file": str(in_file),
                "temp_out": str(temp_out),
                "final_out": str(final_out),
                "log_file": str(log_file),
                "created_at": time.time(),
                "outputs": [],
            }

        threading.Thread(target=run_job, args=(job_id,), daemon=True).start()

        self.send_response(303)
        self.send_header("Location", f"/job?job_id={quote(job_id)}")
        self.send_header("Connection", "close")
        self.end_headers()

def main():
    host = os.environ.get("MUSIC_AI_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = env_int("MUSIC_AI_PORT", 7865, 1, 65535)
    print(f"MUSIC AI Local Studio 1.0 lancé : http://{host}:{port}", flush=True)
    print("Ctrl+C pour arrêter.", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()

if __name__ == "__main__":
    main()
