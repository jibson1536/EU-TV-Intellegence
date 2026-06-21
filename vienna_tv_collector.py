#!/usr/bin/env python3
"""
Vienna TV Live Stream Data Collector
=====================================
Captures live streams from ORF 1, ORF 2, Puls 4, and ATV,
extracts audio as MP4, and transcribes with OpenAI Whisper for NLP analysis.

Designed to be triggered by cron — runs once and exits cleanly.
A lock file prevents overlapping runs if a job is still active when cron fires.

Requirements:
    pip install openai-whisper yt-dlp streamlink ffmpeg-python pandas
    sudo apt install ffmpeg   # or: brew install ffmpeg (macOS)

Cron setup (one-time):
    python vienna_tv_collector.py --install-cron   # installs daily 19:00 job
    python vienna_tv_collector.py --remove-cron    # removes it
    python vienna_tv_collector.py --cron-status    # check if active

Manual run:
    python vienna_tv_collector.py                        # all stations, 60 min
    python vienna_tv_collector.py --stations orf1 puls4  # specific stations
    python vienna_tv_collector.py --duration 30          # 30-minute capture
    python vienna_tv_collector.py --no-transcribe        # skip Whisper
    python vienna_tv_collector.py --whisper-model medium # bigger model
"""

import os
import sys
import json
import time
import fcntl
import logging
import argparse
import subprocess
import threading
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# Paths — all relative to the script's own directory so cron finds them
# ---------------------------------------------------------------------------
SCRIPT_DIR  = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR / "vienna_tv_data"
LOG_DIR     = SCRIPT_DIR / "logs"
LOCK_FILE   = SCRIPT_DIR / ".vienna_tv.lock"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging — console + daily rotating file (so cron output is captured too)
# ---------------------------------------------------------------------------
log = logging.getLogger("vienna_tv")
log.setLevel(logging.INFO)

_fmt = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
_ch = logging.StreamHandler(sys.stdout)
_ch.setFormatter(_fmt)
log.addHandler(_ch)

_log_file = LOG_DIR / f"collector_{datetime.now().strftime('%Y%m%d')}.log"
_fh = logging.FileHandler(_log_file, encoding="utf-8")
_fh.setFormatter(_fmt)
log.addHandler(_fh)

# ---------------------------------------------------------------------------
# Geo-block detection — skip captures that contain legal notices
# ---------------------------------------------------------------------------
GEOBLOCK_PHRASES = [
    "Dieses Video darf aus rechtlichen",
    "nur in Österreich wiedergegeben",
    "This video is not available in your region",
    "not available in your country",
    "geographical restrictions",
]

def is_geoblocked(transcript: str) -> bool:
    """Return True if transcript is a geo-block message, not real content."""
    if not transcript:
        return False
    return any(phrase.lower() in transcript.lower() for phrase in GEOBLOCK_PHRASES)

# ---------------------------------------------------------------------------
# Station registry
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# EU TV Intelligence Platform — Station Registry
# Verified working HLS URLs
#
# To add a new station:
#   1. Open the channel in your browser
#   2. F12 → Network tab → filter "m3u8" → copy manifest URL
#   3. Test: ffmpeg -user_agent "Mozilla/5.0..." -seekable 0 -multiple_requests 1
#            -i "URL" -t 10 -c copy test.mp4
#   4. Add entry below with country_code and region
#
# REGIONS: western_eu | southern_eu | northern_eu | eastern_eu
# ---------------------------------------------------------------------------
STATIONS = {
    # ── AUSTRIA (Western EU) ────────────────────────────────
    "w24": {
        "name":             "W24",
        "direct_hls":       "https://ms01.w24.at/W24/smil:liveevent.smil/playlist.m3u8",
        "language":         "de",
        "country_code":     "AT",
        "country_name":     "Austria",
        "region":           "western_eu",
        "broadcaster_type": "private",
        "description":      "Vienna city news channel",
    },
    "r9": {
        "name":             "R9",
        "direct_hls":       "https://ms01.w24.at/R9/smil:liveeventR9.smil/playlist.m3u8",
        "language":         "de",
        "country_code":     "AT",
        "country_name":     "Austria",
        "region":           "western_eu",
        "broadcaster_type": "private",
        "description":      "Austrian national news channel",
    },
    "steiermark_tv": {
        "name":             "Steiermark TV",
        "direct_hls":       "https://60efd7a2b4d02.streamlock.net/a_steiermark/ngrp:livestream_all/playlist.m3u8",
        "language":         "de",
        "country_code":     "AT",
        "country_name":     "Austria",
        "region":           "western_eu",
        "broadcaster_type": "private",
        "description":      "Styrian regional news channel",
    },
    # ── GERMANY (Western EU) ────────────────────────────────
    "ard": {
        "name":             "ARD Das Erste",
        "direct_hls":       "https://daserste-live.ard-mcdn.de/daserste/live/hls/int/master.m3u8",
        "language":         "de",
        "country_code":     "DE",
        "country_name":     "Germany",
        "region":           "western_eu",
        "broadcaster_type": "public",
        "description":      "Germany main public broadcaster",
    },
    "swr": {
        "name":             "SWR",
        "direct_hls":       "https://swrdasdingvr-hls.akamaized.net/hls/live/2018681/dasdingvr/master-360p-1328.m3u8",
        "language":         "de",
        "country_code":     "DE",
        "country_name":     "Germany",
        "region":           "western_eu",
        "broadcaster_type": "public",
        "description":      "Southwest German public broadcaster",
    },
    # ── FRANCE (Western EU) ─────────────────────────────────
    "arte_fr": {
        "name":             "ARTE",
        "direct_hls":       "https://artesimulcast.akamaized.net/hls/live/2031003/artelive_fr/master.m3u8",
        "language":         "fr",
        "country_code":     "FR",
        "country_name":     "France",
        "region":           "western_eu",
        "broadcaster_type": "public",
        "description":      "Franco-German public cultural broadcaster",
    },
    "cnews": {
        "name":             "CNews",
        "direct_hls":       "https://raw.githubusercontent.com/LeBazarDeBryan/XTVZ_/main/Stream/Live/CNews.m3u8",
        "language":         "fr",
        "country_code":     "FR",
        "country_name":     "France",
        "region":           "western_eu",
        "broadcaster_type": "private",
        "description":      "French 24h news channel",
    },
    # ── ITALY (Southern EU) ─────────────────────────────────
    "rai1": {
        "name":             "RAI 1",
        "direct_hls":       "https://de1.dstv.cx/Rai1/tracks-v1a1/mono.ts.m3u8",
        "language":         "it",
        "country_code":     "IT",
        "country_name":     "Italy",
        "region":           "southern_eu",
        "broadcaster_type": "public",
        "description":      "Italy main public broadcaster",
    },
    "rai2": {
        "name":             "RAI 2",
        "direct_hls":       "https://de1.dstv.cx/Rai2/tracks-v1a1/mono.ts.m3u8",
        "language":         "it",
        "country_code":     "IT",
        "country_name":     "Italy",
        "region":           "southern_eu",
        "broadcaster_type": "public",
        "description":      "Italy second public broadcaster",
    },
    # ── ROMANIA (Eastern EU) ────────────────────────────────
    "tvr1": {
        "name":             "TVR 1",
        "direct_hls":       "https://tvr-1.lg.mncdn.com/tvr1/smil:tvr1.smil/playlist.m3u8",
        "language":         "ro",
        "country_code":     "RO",
        "country_name":     "Romania",
        "region":           "eastern_eu",
        "broadcaster_type": "public",
        "description":      "Romania main public broadcaster",
    },
    "tvr_info": {
        "name":             "TVR Info",
        "direct_hls":       "https://tvr-info.lg.mncdn.com/tvrinfo/smil:tvrinfo.smil/playlist.m3u8",
        "language":         "ro",
        "country_code":     "RO",
        "country_name":     "Romania",
        "region":           "eastern_eu",
        "broadcaster_type": "public",
        "description":      "Romania 24h news channel",
    },
    # ── SPAIN (Southern EU) ─────────────────────────────────
    "rtve_1080": {
        "name":             "RTVE Internacional",
        "direct_hls":       "https://rtvelivestream-rtveplayplus.rtve.es/rtvesec/int/tvei_eu_main_1080.m3u8",
        "language":         "es",
        "country_code":     "ES",
        "country_name":     "Spain",
        "region":           "southern_eu",
        "broadcaster_type": "public",
        "description":      "Spain public international broadcaster",
    },
    "rtve_720": {
        "name":             "RTVE Internacional HD",
        "direct_hls":       "https://rtvelivestream-rtveplayplus.rtve.es/rtvesec/int/tvei_eu_main_720.m3u8",
        "language":         "es",
        "country_code":     "ES",
        "country_name":     "Spain",
        "region":           "southern_eu",
        "broadcaster_type": "public",
        "description":      "Spain public international broadcaster HD",
    },
    # ── NETHERLANDS (Western EU) ────────────────────────────
    "noos": {
        "name":             "Omroep NOOS",
        "direct_hls":       "https://ms2.mx-cd.net/tv/276-2860564/Omroep_NOOS.smil/playlist.m3u8",
        "language":         "nl",
        "country_code":     "NL",
        "country_name":     "Netherlands",
        "region":           "western_eu",
        "broadcaster_type": "public",
        "description":      "Dutch public news broadcaster",
    },
    "tweede_kamer": {
        "name":             "Tweede Kamer",
        "direct_hls":       "https://livestreaming.b67buv2.tweedekamer.nl/live/plenairezaal/stream_06/prog_index.m3u8",
        "language":         "nl",
        "country_code":     "NL",
        "country_name":     "Netherlands",
        "region":           "western_eu",
        "broadcaster_type": "public",
        "description":      "Dutch Parliament live debates",
    },
    # ── POLAND (Eastern EU) ─────────────────────────────────
    "tvp1": {
        "name":             "TVP 1",
        "direct_hls":       "https://ec06-krk3.cache.orange.pl/dai4/org1/vb/104/tvp1hd/v4-221.m3u8",
        "language":         "pl",
        "country_code":     "PL",
        "country_name":     "Poland",
        "region":           "eastern_eu",
        "broadcaster_type": "public",
        "description":      "Poland main public broadcaster",
    },
    "tvp_info": {
        "name":             "TVP Info",
        "direct_hls":       "https://dash4.antik.sk/live/test_tvp_info/playlist.m3u8",
        "language":         "pl",
        "country_code":     "PL",
        "country_name":     "Poland",
        "region":           "eastern_eu",
        "broadcaster_type": "public",
        "description":      "Poland 24h news channel",
    },
    # ── DENMARK (Northern EU) ───────────────────────────────
    "dr_tv": {
        "name":             "DR TV",
        "direct_hls":       "https://drlivedrtvahls.akamaized.net/hls/live/2113613/drlivedrtva/3.m3u8",
        "language":         "da",
        "country_code":     "DK",
        "country_name":     "Denmark",
        "region":           "northern_eu",
        "broadcaster_type": "public",
        "description":      "Denmark public broadcaster",
    },
    # ── FINLAND (Northern EU) ───────────────────────────────
    "yle1": {
        "name":             "YLE TV1",
        "direct_hls":       "https://yletvworld.akamaized.net/hls/live/622540/yletv1w/yletv_video720p.m3u8",
        "language":         "fi",
        "country_code":     "FI",
        "country_name":     "Finland",
        "region":           "northern_eu",
        "broadcaster_type": "public",
        "description":      "Finland main public broadcaster",
    },

}
# ---------------------------------------------------------------------------
# Data structure
# ---------------------------------------------------------------------------
@dataclass
class CaptureResult:
    station_id:        str
    station_name:      str
    started_at:        str
    ended_at:          str
    duration_seconds:  int
    video_path:        str
    audio_path:        str
    transcript_path:   str
    transcript_text:   str
    whisper_model:     str
    language_detected: str
    word_count:        int
    success:           bool
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Lock file — prevents two cron instances overlapping
# ---------------------------------------------------------------------------
class SingleInstanceLock:
    """Exclusive flock — works across OS processes, not just threads."""

    def __init__(self, path: Path):
        self.path = path
        self._fh  = None

    def acquire(self) -> bool:
        self._fh = open(self.path, "w")
        try:
            fcntl.flock(self._fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fh.write(str(os.getpid()))
            self._fh.flush()
            return True
        except OSError:
            self._fh.close()
            self._fh = None
            return False

    def release(self):
        if self._fh:
            fcntl.flock(self._fh, fcntl.LOCK_UN)
            self._fh.close()
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------------------
# Stream resolution
# ---------------------------------------------------------------------------
def _run_cmd(cmd, timeout=30) -> Optional[str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def get_stream_url(station: dict) -> str:
    """
    Return the direct HLS URL for the station.
    Uses verified CDN endpoints — no yt-dlp resolution needed.
    If the URL is unreachable, logs a warning with instructions to update.
    """
    url = station["direct_hls"]
    log.info(f"[{station['name']}] Stream URL: {url}")

    # Quick health check with browser User-Agent
    result = _run_cmd(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                        "-A", USER_AGENT, "-I", url], timeout=10)
    if result and result.strip() == "200":
        log.info(f"[{station['name']}] ✓ Stream URL healthy")
    else:
        log.warning(
            f"[{station['name']}] Stream URL returned {result} — "
            f"may be down. Check on.orf.at or globetv.app/at/ via browser Network tab to get updated URL."
        )
    return url


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

def capture_stream(stream_url: str, output_path: str, duration_seconds: int) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-user_agent", USER_AGENT,
        "-i", stream_url,
        "-t", str(duration_seconds),
        "-c", "copy",
        "-movflags", "+faststart",
        output_path,
    ]
    log.info(f"ffmpeg: {duration_seconds}s → {Path(output_path).name}")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=duration_seconds * 15 + 300)
        if r.returncode != 0:
            log.error(f"ffmpeg error:\n{r.stderr[-600:]}")
            return False
        return True
    except subprocess.TimeoutExpired:
        log.error("ffmpeg timed out")
        return False
    except Exception as e:
        log.error(f"ffmpeg exception: {e}")
        return False


# ---------------------------------------------------------------------------
# Audio extraction
# ---------------------------------------------------------------------------
def extract_audio(video_path: str, audio_path: str) -> bool:
    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn", "-acodec", "aac", "-b:a", "128k",
        audio_path,
    ]
    log.info(f"Extracting audio → {Path(audio_path).name}")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return r.returncode == 0
    except Exception as e:
        log.error(f"Audio extraction failed: {e}")
        return False


# ---------------------------------------------------------------------------
# Transcription (faster-whisper — no llvmlite/numba dependency)
# ---------------------------------------------------------------------------
_whisper_cache: dict = {}

def load_whisper(model_name: str):
    if model_name not in _whisper_cache:
        log.info(f"Loading faster-whisper '{model_name}' (downloads on first run)…")
        from faster_whisper import WhisperModel
        _whisper_cache[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8")
    return _whisper_cache[model_name]


def transcribe_audio(audio_path: str, model_name: str, language: str = "de") -> dict:
    model = load_whisper(model_name)
    log.info(f"Transcribing {Path(audio_path).name} …")
    segments, info = model.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        beam_size=5,
    )
    segment_list = list(segments)  # consume the generator
    full_text = " ".join(s.text.strip() for s in segment_list)
    return {
        "text":     full_text,
        "language": info.language,
        "segments": segment_list,
    }


def save_transcript(result: dict, json_path: str, txt_path: str):
    payload = {
        "text":     result["text"],
        "language": result.get("language", "de"),
        "segments": [
            {
                "id":    i,
                "start": round(s.start, 2),
                "end":   round(s.end,   2),
                "text":  s.text.strip(),
            }
            for i, s in enumerate(result.get("segments", []))
        ],
    }
    Path(json_path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(txt_path).write_text(
        result["text"].encode("utf-8", errors="ignore").decode("utf-8").strip(), 
        encoding="utf-8"
    )
    log.info(f"Transcript saved → {Path(json_path).name}")



# ---------------------------------------------------------------------------
# Per-station pipeline
# ---------------------------------------------------------------------------
def process_station(
    station_id:      str,
    output_dir:      Path,
    duration_seconds:int,
    whisper_model:   str,
    do_transcribe:   bool,
) -> CaptureResult:

    station = STATIONS[station_id]
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    base    = str(output_dir / f"{station_id}_{ts}")

    video_path = base + "_video.mp4"
    audio_path = base + "_audio.mp4"
    json_path  = base + "_transcript.json"
    txt_path   = base + "_transcript.txt"

    r = CaptureResult(
        station_id=station_id, station_name=station["name"],
        started_at=datetime.now().isoformat(), ended_at="",
        duration_seconds=duration_seconds,
        video_path=video_path, audio_path=audio_path,
        transcript_path=json_path, transcript_text="",
        whisper_model=whisper_model, language_detected="",
        word_count=0, success=False,
    )

    try:
        stream_url = get_stream_url(station)
    except Exception as e:
        r.error = f"Stream resolution failed: {e}"
        log.error(r.error)
        return r

    if not capture_stream(stream_url, video_path, duration_seconds):
        r.error = "Capture failed"
        return r

    if not extract_audio(video_path, audio_path):
        r.error = "Audio extraction failed"
        return r

    r.ended_at = datetime.now().isoformat()
    r.success  = True

    if do_transcribe:
        try:
            tr = transcribe_audio(audio_path, whisper_model, station["language"])
            save_transcript(tr, json_path, txt_path)
            raw_text = tr["text"]
            if isinstance(raw_text, bytes):
                raw_text = raw_text.decode("utf-8", errors="ignore")
            r.transcript_text   = raw_text.encode("utf-8", errors="ignore").decode("utf-8").strip()
            r.language_detected = tr.get("language", "de")
            r.word_count        = len(r.transcript_text.split())
            if is_geoblocked(r.transcript_text):
                log.warning(f"[{station['name']}] Geo-blocked content detected — skipping upload")
                r.transcript_text = ""
                r.word_count = 0
                r.success = False
                r.error = "Geo-blocked content"
        except Exception as e:
            r.error = f"Transcription failed: {e}"
            log.error(f"[{station['name']}] {r.error}")


    # Auto-cleanup — delete video/audio files after transcription
    for f in [video_path, audio_path]:
        try:
            if os.path.exists(f):
                os.remove(f)
        except Exception:
            pass

    log.info(f"[{station['name']}] ✓ Complete | words: {r.word_count}")
    return r

# ---------------------------------------------------------------------------
# Parallel runner
# ---------------------------------------------------------------------------
def run_all_stations(
    station_ids:     list,
    output_dir:      Path,
    duration_seconds:int,
    whisper_model:   str,
    do_transcribe:   bool,
    parallel:        bool = True,
) -> list:

    results = [None] * len(station_ids)

    if parallel:
        # Phase 1 — all stations capture concurrently
        threads = []
        def _capture(idx, sid):
            results[idx] = process_station(
                sid, output_dir, duration_seconds, whisper_model, do_transcribe=True
            )

        for i, sid in enumerate(station_ids):
            t = threading.Thread(target=_capture, args=(i, sid))
            threads.append(t)
            t.start()
            time.sleep(2)   # stagger slightly

        for t in threads:
            t.join()

        # Phase 2 — sequential transcription (avoids RAM/GPU exhaustion)
        if do_transcribe:
            for i, sid in enumerate(station_ids):
                r = results[i]
                if r and r.success and Path(r.audio_path).exists():
                    station = STATIONS[sid]
                    try:
                        tr = transcribe_audio(r.audio_path, whisper_model, station["language"])
                        txt = r.transcript_path.replace("_transcript.json", "_transcript.txt")
                        save_transcript(tr, r.transcript_path, txt)
                        r.transcript_text   = tr["text"].strip()
                        r.language_detected = tr.get("language", "de")
                        r.word_count        = len(r.transcript_text.split())
                        if is_geoblocked(r.transcript_text):
                            log.warning(f"[{r.station_name}] Geo-blocked content detected — skipping upload")
                            r.transcript_text = ""
                            r.word_count = 0
                            r.success = False
                            r.error = "Geo-blocked content"
                    except Exception as e:
                        r.error = f"Transcription failed: {e}"
                        log.error(f"[{r.station_name}] {r.error}")
    else:
        for i, sid in enumerate(station_ids):
            results[i] = process_station(
                sid, output_dir, duration_seconds, whisper_model, do_transcribe
            )

    return results


# ---------------------------------------------------------------------------
# Summary + corpus
# ---------------------------------------------------------------------------
def save_summary(results: list, output_dir: Path):
    try:
        import pandas as pd
        rows = [asdict(r) for r in results if r]
        pd.DataFrame(rows).to_csv(
            output_dir / "collection_summary.csv", index=False, encoding="utf-8"
        )
    except ImportError:
        log.warning("pandas not installed — skipping CSV summary")

    corpus_path = output_dir / "combined_corpus.txt"
    with corpus_path.open("w", encoding="utf-8") as f:
        for r in results:
            if r and r.success and r.transcript_text:
                f.write(f"### SOURCE: {r.station_name} | {r.started_at}\n\n")
                f.write(r.transcript_text)
                f.write("\n\n" + "=" * 80 + "\n\n")

    print("\n" + "=" * 60)
    print("  COLLECTION SUMMARY")
    print("=" * 60)
    for r in results:
        if r is None:
            continue
        status = "✓" if r.success else "✗"
        print(f"  {status} {r.station_name:<12} | words: {r.word_count:>6} | {r.started_at[:19]}")
        if r.error:
            print(f"      ↳ Error: {r.error}")
    print("=" * 60)
    print(f"  Log  : {_log_file}")
    print(f"  Data : {output_dir.resolve()}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Cron management
# ---------------------------------------------------------------------------
def _build_cmd(args) -> str:
    """Reconstruct the CLI command for cron, preserving user flags."""
    python = sys.executable
    script = Path(__file__).resolve()
    flags  = []

    if set(args.stations) != set(STATIONS.keys()):
        flags += ["--stations"] + args.stations
    if args.duration != 60:
        flags += ["--duration", str(args.duration)]
    if args.whisper_model != "small":
        flags += ["--whisper-model", args.whisper_model]
    if args.no_transcribe:
        flags.append("--no-transcribe")
    if args.sequential:
        flags.append("--sequential")

    return f"{python} {script}" + (f" {' '.join(flags)}" if flags else "")


def install_cron(args):
    cmd       = _build_cmd(args)
    cron_log  = LOG_DIR / "cron.log"
    cron_line = f"0 19 * * * {cmd} >> {cron_log} 2>&1"
    marker    = "# vienna_tv_collector"

    existing = _run_cmd(["crontab", "-l"], timeout=10) or ""
    lines    = [l for l in existing.splitlines() if marker not in l]
    lines.append(f"{cron_line}  {marker}")

    proc = subprocess.run(
        ["crontab", "-"], input="\n".join(lines) + "\n",
        text=True, capture_output=True
    )
    if proc.returncode == 0:
        print("✓ Cron job installed — will run every day at 19:00 automatically.")
        print(f"\n  Cron entry : {cron_line}")
        print(f"  Cron log   : {cron_log}")
        print(f"  App log    : {LOG_DIR}/collector_YYYYMMDD.log")
        print(f"  Data dir   : {OUTPUT_ROOT}")
        print("\nYou can close your terminal. The OS will handle the scheduling.")
    else:
        print(f"✗ Failed to install cron: {proc.stderr}")


def remove_cron():
    marker   = "# vienna_tv_collector"
    existing = _run_cmd(["crontab", "-l"], timeout=10) or ""
    lines    = [l for l in existing.splitlines() if marker not in l]
    proc = subprocess.run(
        ["crontab", "-"], input="\n".join(lines) + "\n",
        text=True, capture_output=True
    )
    print("✓ Cron job removed." if proc.returncode == 0 else f"✗ Failed: {proc.stderr}")


def show_cron_status():
    existing = _run_cmd(["crontab", "-l"], timeout=10) or ""
    entries  = [l for l in existing.splitlines() if "vienna_tv_collector" in l]
    if entries:
        print("✓ Cron job is ACTIVE:")
        for e in entries:
            print(f"  {e}")
    else:
        print("✗ No active cron job found.")
        print("  Run:  python vienna_tv_collector.py --install-cron")


# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------
def check_deps():
    for tool in ["ffmpeg"]:
        if not _run_cmd(["which", tool], timeout=5):
            log.warning(f"Missing tool: {tool} — brew install ffmpeg")
    try:
        from faster_whisper import WhisperModel  # noqa: F401
    except ImportError:
        log.warning("Missing: faster-whisper — pip install faster-whisper")
    try:
        import pandas  # noqa: F401
    except ImportError:
        log.warning("Missing: pandas — pip install pandas")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Vienna TV collector — cron-scheduled 19:00 capture + Whisper transcription",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python vienna_tv_collector.py --install-cron          # set up & forget
  python vienna_tv_collector.py --cron-status           # check schedule
  python vienna_tv_collector.py                         # manual full run
  python vienna_tv_collector.py --duration 30           # 30-min test run
  python vienna_tv_collector.py --whisper-model medium  # higher accuracy
        """,
    )
    p.add_argument("--stations", nargs="+", choices=list(STATIONS.keys()),
                   default=list(STATIONS.keys()),
                   help="Stations to capture (default: all four)")
    p.add_argument("--duration", type=int, default=60,
                   help="Capture duration in minutes (default: 60)")
    p.add_argument("--output-dir", type=str, default=str(OUTPUT_ROOT),
                   help=f"Root output directory (default: {OUTPUT_ROOT})")
    p.add_argument("--whisper-model", type=str, default="small",
                   choices=["tiny", "base", "small", "medium", "large"],
                   help="Whisper model size (default: small)")
    p.add_argument("--no-transcribe", action="store_true",
                   help="Skip Whisper transcription")
    p.add_argument("--sequential", action="store_true",
                   help="Capture stations one at a time (default: parallel)")

    # Cron helpers
    g = p.add_argument_group("cron scheduling")
    g.add_argument("--install-cron", action="store_true",
                   help="Install a daily 19:00 cron job and exit")
    g.add_argument("--remove-cron",  action="store_true",
                   help="Remove the cron job and exit")
    g.add_argument("--cron-status",  action="store_true",
                   help="Show whether the cron job is installed")

    # Dashboard upload
    d = p.add_argument_group("dashboard (PythonAnywhere)")
    d.add_argument("--dashboard-url", type=str, default="",
                   help="PythonAnywhere app URL, e.g. https://youruser.pythonanywhere.com")
    d.add_argument("--dashboard-key", type=str, default="",
                   help="Secret API key set in your PythonAnywhere Flask app")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Dashboard upload
# ---------------------------------------------------------------------------
def upload_to_dashboard(results: list, dashboard_url: str, api_key: str):
    """
    POST each successful capture's transcript + metadata to the
    PythonAnywhere Flask dashboard so it appears in the web UI.
    """
    try:
        import urllib.request
        import urllib.error
    except ImportError:
        log.warning("urllib not available — skipping upload")
        return

    endpoint = dashboard_url.rstrip("/") + "/api/upload"
    uploaded = 0

    for r in results:
        if not r or not r.success:
            continue
        payload = json.dumps({
            "api_key":          api_key,
            "station_id":       r.station_id,
            "station_name":     r.station_name,
            "started_at":       r.started_at,
            "duration_seconds": r.duration_seconds,
            "word_count":       r.word_count,
            "language":         r.language_detected,
            "whisper_model":    r.whisper_model,
            "transcript":       r.transcript_text,
        }, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                log.info(f"[{r.station_name}] Uploaded to dashboard → HTTP {resp.status}")
                uploaded += 1
        except urllib.error.URLError as e:
            log.error(f"[{r.station_name}] Upload failed: {e}")

    log.info(f"Dashboard upload complete: {uploaded}/{len(results)} records sent")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    if args.install_cron:
        install_cron(args)
        return
    if args.remove_cron:
        remove_cron()
        return
    if args.cron_status:
        show_cron_status()
        return

    check_deps()

    # Prevent overlapping runs when triggered by cron
    lock = SingleInstanceLock(LOCK_FILE)
    if not lock.acquire():
        log.warning("Another instance is already running — skipping this trigger.")
        sys.exit(0)

    try:
        duration_seconds = args.duration * 60
        output_dir = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M")
        output_dir.mkdir(parents=True, exist_ok=True)

        log.info("=" * 55)
        log.info(f"  Vienna TV Collector — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        log.info(f"  Stations : {args.stations}")
        log.info(f"  Duration : {args.duration} min")
        log.info(f"  Model    : {args.whisper_model}")
        log.info(f"  Output   : {output_dir}")
        log.info("=" * 55)

        results = run_all_stations(
            station_ids=args.stations,
            output_dir=output_dir,
            duration_seconds=duration_seconds,
            whisper_model=args.whisper_model,
            do_transcribe=not args.no_transcribe,
            parallel=not args.sequential,
        )

        save_summary(results, output_dir)

        # Upload to PythonAnywhere dashboard if configured
        if args.dashboard_url and args.dashboard_key:
            log.info("Uploading results to dashboard…")
            upload_to_dashboard(results, args.dashboard_url, args.dashboard_key)
        elif args.dashboard_url:
            log.warning("--dashboard-url set but --dashboard-key missing. Skipping upload.")

    finally:
        lock.release()


if __name__ == "__main__":
    main()