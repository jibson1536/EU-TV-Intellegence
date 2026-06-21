"""
EU TV Intelligence Platform — Flask Dashboard
===============================================
Pan-European broadcast data collection & NLP analysis platform.
"""

import os
import json
import math
import sqlite3
from datetime import datetime
from functools import wraps
from pathlib import Path
from flask import Flask, request, jsonify, render_template_string, abort, Response

app = Flask(__name__)

API_KEY = os.environ.get("SECRET_API_KEY", "jibson-vienna-tv-2026")
DB_PATH = Path(__file__).parent / "vienna_tv.db"

REGIONS = {
    "western_eu":  {"name": "Western Europe",  "countries": ["AT","DE","FR","NL","BE","LU"]},
    "southern_eu": {"name": "Southern Europe", "countries": ["IT","ES","PT","GR","MT","CY"]},
    "northern_eu": {"name": "Northern Europe", "countries": ["SE","DK","FI","EE","LV","LT"]},
    "eastern_eu":  {"name": "Eastern Europe",  "countries": ["PL","CZ","HU","RO","BG","SK"]},
}

COUNTRIES = {
    "AT": {"name":"Austria",     "flag":"🇦🇹","region":"western_eu"},
    "DE": {"name":"Germany",     "flag":"🇩🇪","region":"western_eu"},
    "FR": {"name":"France",      "flag":"🇫🇷","region":"western_eu"},
    "IT": {"name":"Italy",       "flag":"🇮🇹","region":"southern_eu"},
    "ES": {"name":"Spain",       "flag":"🇪🇸","region":"southern_eu"},
    "NL": {"name":"Netherlands", "flag":"🇳🇱","region":"western_eu"},
    "SE": {"name":"Sweden",      "flag":"🇸🇪","region":"northern_eu"},
    "PL": {"name":"Poland",      "flag":"🇵🇱","region":"eastern_eu"},
    "PT": {"name":"Portugal",    "flag":"🇵🇹","region":"southern_eu"},
    "BE": {"name":"Belgium",     "flag":"🇧🇪","region":"western_eu"},
    "DK": {"name":"Denmark",     "flag":"🇩🇰","region":"northern_eu"},
    "FI": {"name":"Finland",     "flag":"🇫🇮","region":"northern_eu"},
    "GR": {"name":"Greece",      "flag":"🇬🇷","region":"southern_eu"},
    "CZ": {"name":"Czech Rep.",  "flag":"🇨🇿","region":"eastern_eu"},
    "HU": {"name":"Hungary",     "flag":"🇭🇺","region":"eastern_eu"},
    "RO": {"name":"Romania",     "flag":"🇷🇴","region":"eastern_eu"},
}

STATION_COUNTRIES = {
    "orf3":"AT","w24":"AT","r9":"AT","steiermark_tv":"AT",
    "ard":"DE","swr":"DE","zdf":"DE",
    "arte_fr":"FR","cnews":"FR","bfm":"FR",
    "rai1":"IT","rai2":"IT",
    "rtve_1080":"ES","rtve_720":"ES",
    "noos":"NL","tweede_kamer":"NL",
    "tvp1":"PL","tvp_info":"PL",
    "dr_tv":"DK","yle1":"FI",
    "tvr1":"RO","tvr_info":"RO",
}

def get_country_for_station(sid):
    return STATION_COUNTRIES.get(sid,"EU")

def get_flag_for_station(sid):
    cc = get_country_for_station(sid)
    return COUNTRIES.get(cc,{}).get("flag","🌍")

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS captures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            station_id TEXT NOT NULL, station_name TEXT NOT NULL,
            started_at TEXT NOT NULL, received_at TEXT NOT NULL,
            duration_seconds INTEGER DEFAULT 0, word_count INTEGER DEFAULT 0,
            language TEXT DEFAULT 'de', whisper_model TEXT DEFAULT 'small',
            transcript TEXT DEFAULT '')""")
        db.execute("""CREATE TABLE IF NOT EXISTS segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            capture_id INTEGER NOT NULL, seg_index INTEGER NOT NULL,
            start_sec REAL NOT NULL, end_sec REAL NOT NULL, text TEXT NOT NULL,
            FOREIGN KEY (capture_id) REFERENCES captures(id))""")
        db.execute("""CREATE TABLE IF NOT EXISTS pings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pinged_at TEXT NOT NULL, source_ip TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS sentiment (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            capture_id INTEGER NOT NULL UNIQUE REFERENCES captures(id),
            label TEXT NOT NULL, score REAL NOT NULL,
            positive_score REAL, negative_score REAL, neutral_score REAL,
            model_used TEXT NOT NULL DEFAULT 'multilingual-sentiment',
            analyzed_at TEXT NOT NULL DEFAULT (datetime('now')))""")
        db.execute("""CREATE TABLE IF NOT EXISTS keywords (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            capture_id INTEGER NOT NULL REFERENCES captures(id),
            keyword TEXT NOT NULL, frequency INTEGER NOT NULL DEFAULT 1,
            analyzed_at TEXT NOT NULL DEFAULT (datetime('now')))""")
        try:
            db.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS captures_fts
                USING fts5(transcript, content=captures, content_rowid=id)""")
        except: pass
        db.commit()

init_db()

def require_key(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        data = request.get_json(silent=True) or {}
        key = data.get("api_key") or request.args.get("api_key","")
        if key != API_KEY: abort(401)
        return f(*args, **kwargs)
    return wrapper

# ── PING ──────────────────────────────────────────────────────────────────────
@app.route("/ping")
def ping():
    with get_db() as db:
        db.execute("INSERT INTO pings (pinged_at,source_ip) VALUES (?,?)",
                   (datetime.utcnow().isoformat(), request.remote_addr))
        db.commit()
        count = db.execute("SELECT COUNT(*) FROM pings").fetchone()[0]
    return jsonify({"status":"alive","timestamp":datetime.utcnow().isoformat(),"pings":count})

# ── UPLOAD ────────────────────────────────────────────────────────────────────
@app.route("/api/upload", methods=["POST"])
@require_key
def api_upload():
    data = request.get_json(force=True)
    required = ["station_id","station_name","started_at","transcript"]
    if not all(k in data for k in required):
        return jsonify({"error":"Missing fields","required":required}), 400
    with get_db() as db:
        cur = db.execute("""INSERT INTO captures
            (station_id,station_name,started_at,received_at,duration_seconds,
             word_count,language,whisper_model,transcript)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (data["station_id"],data["station_name"],data["started_at"],
             datetime.utcnow().isoformat(),data.get("duration_seconds",0),
             data.get("word_count",0),data.get("language","de"),
             data.get("whisper_model","small"),data["transcript"]))
        cid = cur.lastrowid
        for seg in data.get("segments",[]):
            db.execute("INSERT INTO segments (capture_id,seg_index,start_sec,end_sec,text) VALUES (?,?,?,?,?)",
                       (cid,seg.get("id",0),seg.get("start",0),seg.get("end",0),seg.get("text","")))
        try:
            db.execute("INSERT INTO captures_fts(rowid,transcript) VALUES (?,?)",(cid,data["transcript"]))
        except: pass
        db.commit()
    return jsonify({"status":"ok","id":cid,"station":data["station_name"]}), 201

# ── CAPTURES API ──────────────────────────────────────────────────────────────
@app.route("/api/captures")
def api_captures():
    page     = max(1,int(request.args.get("page",1)))
    per_page = min(100,int(request.args.get("per_page",20)))
    station  = request.args.get("station","")
    country  = request.args.get("country","")
    region   = request.args.get("region","")
    language = request.args.get("language","")
    date_from= request.args.get("from","")
    date_to  = request.args.get("to","")
    keyword  = request.args.get("keyword","").strip()
    stations_param = request.args.get("stations","")
    offset   = (page-1)*per_page

    with get_db() as db:
        where, params = [], []
        if keyword:
            try:
                fts = db.execute("SELECT rowid FROM captures_fts WHERE transcript MATCH ?",(keyword,)).fetchall()
                ids = [r[0] for r in fts]
                if not ids:
                    return jsonify({"total":0,"page":page,"captures":[]})
                where.append(f"id IN ({','.join('?'*len(ids))})")
                params.extend(ids)
            except: pass
        if stations_param:
            sids = [s.strip() for s in stations_param.split(",") if s.strip()]
            if sids:
                where.append(f"station_id IN ({','.join('?'*len(sids))})")
                params.extend(sids)
        if station:
            where.append("station_id=?"); params.append(station)
        if country:
            sids = [s for s,c in STATION_COUNTRIES.items() if c==country]
            if sids:
                where.append(f"station_id IN ({','.join('?'*len(sids))})")
                params.extend(sids)
        if region:
            rc = REGIONS.get(region,{}).get("countries",[])
            sids = [s for s,c in STATION_COUNTRIES.items() if c in rc]
            if sids:
                where.append(f"station_id IN ({','.join('?'*len(sids))})")
                params.extend(sids)
        if language:
            where.append("language=?"); params.append(language)
        if date_from:
            where.append("started_at>=?"); params.append(date_from)
        if date_to:
            where.append("started_at<=?"); params.append(date_to+"T23:59:59")
        ws = ("WHERE "+" AND ".join(where)) if where else ""
        total = db.execute(f"SELECT COUNT(*) FROM captures {ws}",params).fetchone()[0]
        rows  = db.execute(f"""SELECT id,station_id,station_name,started_at,received_at,
                                      duration_seconds,word_count,language,whisper_model
                               FROM captures {ws} ORDER BY started_at DESC LIMIT ? OFFSET ?""",
                           params+[per_page,offset]).fetchall()
    return jsonify({"total":total,"page":page,"per_page":per_page,
                    "pages":math.ceil(total/per_page) if total else 1,
                    "captures":[dict(r) for r in rows]})

@app.route("/api/captures/<int:cid>")
def api_capture_detail(cid):
    with get_db() as db:
        row  = db.execute("SELECT * FROM captures WHERE id=?",(cid,)).fetchone()
        if not row: abort(404)
        segs = db.execute("SELECT seg_index,start_sec,end_sec,text FROM segments WHERE capture_id=? ORDER BY seg_index",(cid,)).fetchall()
    r = dict(row)
    r["segments"]     = [dict(s) for s in segs]
    r["country_code"] = get_country_for_station(r["station_id"])
    r["country_name"] = COUNTRIES.get(r["country_code"],{}).get("name","")
    r["flag"]         = get_flag_for_station(r["station_id"])
    return jsonify(r)

# ── CORPUS ────────────────────────────────────────────────────────────────────
@app.route("/api/corpus")
def api_corpus():
    station  = request.args.get("station","")
    country  = request.args.get("country","")
    language = request.args.get("language","")
    date_from= request.args.get("from","")
    date_to  = request.args.get("to","")
    stations_param = request.args.get("stations","")
    fmt      = request.args.get("format","txt")
    with get_db() as db:
        where, params = [], []
        if stations_param:
            sids = [s.strip() for s in stations_param.split(",") if s.strip()]
            if sids:
                where.append(f"station_id IN ({','.join('?'*len(sids))})")
                params.extend(sids)
        if station: where.append("station_id=?"); params.append(station)
        if language: where.append("language=?"); params.append(language)
        if date_from: where.append("started_at>=?"); params.append(date_from)
        if date_to: where.append("started_at<=?"); params.append(date_to+"T23:59:59")
        ws = ("WHERE "+" AND ".join(where)) if where else ""
        rows = db.execute(f"SELECT station_name,station_id,started_at,word_count,language,transcript FROM captures {ws} ORDER BY started_at",params).fetchall()

    if fmt=="json":
        data = []
        for r in rows:
            d = dict(r)
            d["country_code"] = get_country_for_station(r["station_id"])
            d["flag"] = get_flag_for_station(r["station_id"])
            data.append(d)
        return Response(json.dumps(data,ensure_ascii=False,indent=2),mimetype="application/json",
                        headers={"Content-Disposition":"attachment; filename=eu_corpus.json"})
    elif fmt=="csv":
        import csv, io
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["station_id","station_name","country_code","language","started_at","word_count","transcript"])
        for r in rows:
            cc = get_country_for_station(r["station_id"])
            w.writerow([r["station_id"],r["station_name"],cc,r["language"],r["started_at"],r["word_count"],r["transcript"]])
        return Response(buf.getvalue(),mimetype="text/csv",
                        headers={"Content-Disposition":"attachment; filename=eu_corpus.csv"})
    else:
        lines = []
        for r in rows:
            flag = get_flag_for_station(r["station_id"])
            cc   = get_country_for_station(r["station_id"])
            lines.append(f"### {flag} {r['station_name']} ({cc}) | {r['started_at'][:19]} | {r['language'].upper()}\n")
            lines.append(r["transcript"].strip())
            lines.append("\n\n"+"="*80+"\n\n")
        return Response("\n".join(lines),mimetype="text/plain",
                        headers={"Content-Disposition":"attachment; filename=eu_corpus.txt"})

# ── STATS ─────────────────────────────────────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    with get_db() as db:
        total_captures = db.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        total_words    = db.execute("SELECT SUM(word_count) FROM captures").fetchone()[0] or 0
        last_ping      = db.execute("SELECT pinged_at FROM pings ORDER BY id DESC LIMIT 1").fetchone()
        by_station     = db.execute("""SELECT station_id,station_name,COUNT(*) as captures,
                                              SUM(word_count) as total_words,language
                                       FROM captures GROUP BY station_id ORDER BY station_name""").fetchall()
    stations_data = []
    for s in by_station:
        d = dict(s)
        d["country_code"] = get_country_for_station(s["station_id"])
        d["country_name"] = COUNTRIES.get(d["country_code"],{}).get("name","")
        d["flag"]         = get_flag_for_station(s["station_id"])
        d["region"]       = COUNTRIES.get(d["country_code"],{}).get("region","")
        stations_data.append(d)
    return jsonify({"total_captures":total_captures,"total_words":total_words,
                    "last_ping":last_ping["pinged_at"] if last_ping else None,
                    "by_station":stations_data})

# ── ANALYTICS APIs ────────────────────────────────────────────────────────────
def parse_stations(req):
    sp = req.args.get("stations","")
    return [s.strip() for s in sp.split(",") if s.strip()]

def station_where(stations):
    if not stations: return "", []
    return f"WHERE c.station_id IN ({','.join('?'*len(stations))})", stations

def station_where_simple(stations):
    if not stations: return "", []
    return f"WHERE station_id IN ({','.join('?'*len(stations))})", stations

@app.route("/api/analytics/summary")
def api_analytics_summary():
    stations = parse_stations(request)
    sw, sp = station_where_simple(stations)
    with get_db() as db:
        total_captures = db.execute(f"SELECT COUNT(*) FROM captures {sw}",sp).fetchone()[0]
        total_words    = db.execute(f"SELECT SUM(word_count) FROM captures {sw}",sp).fetchone()[0] or 0
        avg_words      = db.execute(f"SELECT AVG(word_count) FROM captures {sw}",sp).fetchone()[0] or 0
        sw2 = sw.replace("WHERE","WHERE") if sw else ""
        sent = db.execute(f"""SELECT AVG(s.score) as avg_score,
                                     SUM(CASE WHEN s.label='negative' THEN 1 ELSE 0 END) as neg_count,
                                     COUNT(*) as total
                              FROM sentiment s
                              JOIN captures c ON s.capture_id=c.id
                              {sw2.replace('station_id','c.station_id')}""",sp).fetchone()
        neg_share = 0
        avg_sentiment = 0
        if sent and sent["total"] > 0:
            neg_share     = round((sent["neg_count"] or 0)/sent["total"]*100,1)
            avg_sentiment = round(sent["avg_score"] or 0, 3)
    return jsonify({"total_captures":total_captures,"total_words":total_words,
                    "avg_words_per_capture":round(avg_words,0),
                    "avg_sentiment":avg_sentiment,"negative_share":neg_share})

@app.route("/api/analytics/sentiment")
def api_analytics_sentiment():
    stations = parse_stations(request)
    sw, sp = station_where(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT c.station_id,c.station_name,s.label,
                                     COUNT(*) as count,
                                     ROUND(AVG(s.score),3) as avg_score,
                                     ROUND(AVG(s.positive_score),3) as avg_pos,
                                     ROUND(AVG(s.negative_score),3) as avg_neg,
                                     ROUND(AVG(s.neutral_score),3) as avg_neu
                              FROM sentiment s JOIN captures c ON s.capture_id=c.id
                              {sw} GROUP BY c.station_id,s.label ORDER BY c.station_name,s.label""",sp).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/analytics/words_by_station")
def api_analytics_words():
    stations = parse_stations(request)
    sw, sp = station_where_simple(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT station_id,station_name,COUNT(*) as captures,
                                     SUM(word_count) as total_words,
                                     ROUND(AVG(word_count),0) as avg_words,language
                              FROM captures {sw} GROUP BY station_id ORDER BY total_words DESC""",sp).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["country_code"] = get_country_for_station(r["station_id"])
        d["flag"]         = get_flag_for_station(r["station_id"])
        d["country_name"] = COUNTRIES.get(d["country_code"],{}).get("name","")
        result.append(d)
    return jsonify(result)

@app.route("/api/analytics/captures_over_time")
def api_analytics_time():
    stations = parse_stations(request)
    sw, sp = station_where_simple(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT DATE(started_at) as date,
                                     COUNT(*) as captures,SUM(word_count) as total_words,
                                     strftime('%H',started_at) as hour
                              FROM captures {sw} GROUP BY DATE(started_at) ORDER BY date""",sp).fetchall()
        # sentiment over time
        sw2 = sw.replace("station_id","c.station_id") if sw else ""
        sent_rows = db.execute(f"""SELECT DATE(c.started_at) as date,
                                          ROUND(AVG(s.score),3) as avg_sentiment
                                   FROM sentiment s JOIN captures c ON s.capture_id=c.id
                                   {sw2} GROUP BY DATE(c.started_at) ORDER BY date""",sp).fetchall()
    sent_map = {r["date"]: r["avg_sentiment"] for r in sent_rows}
    result = []
    for r in rows:
        d = dict(r)
        d["avg_sentiment"] = sent_map.get(r["date"], None)
        result.append(d)
    return jsonify(result)

@app.route("/api/analytics/keywords")
def api_analytics_keywords():
    stations = parse_stations(request)
    sw, sp = station_where(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT k.keyword,SUM(k.frequency) as total,
                                     COUNT(DISTINCT k.capture_id) as in_captures
                              FROM keywords k JOIN captures c ON k.capture_id=c.id
                              {sw} GROUP BY k.keyword ORDER BY total DESC LIMIT 30""",sp).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/analytics/language_distribution")
def api_analytics_languages():
    stations = parse_stations(request)
    sw, sp = station_where_simple(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT language,COUNT(*) as captures,SUM(word_count) as total_words
                              FROM captures {sw} GROUP BY language ORDER BY total_words DESC""",sp).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/analytics/sentiment_by_station")
def api_analytics_sentiment_station():
    stations = parse_stations(request)
    sw, sp = station_where(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT c.station_id,c.station_name,
                                     ROUND(AVG(s.positive_score),3) as avg_pos,
                                     ROUND(AVG(s.negative_score),3) as avg_neg,
                                     ROUND(AVG(s.neutral_score),3) as avg_neu,
                                     ROUND(AVG(s.score),3) as avg_score,
                                     COUNT(*) as total
                              FROM sentiment s JOIN captures c ON s.capture_id=c.id
                              {sw} GROUP BY c.station_id ORDER BY avg_neg DESC""",sp).fetchall()
    result = []
    for r in rows:
        d = dict(r)
        d["country_code"] = get_country_for_station(r["station_id"])
        d["flag"]         = get_flag_for_station(r["station_id"])
        d["country_name"] = COUNTRIES.get(d["country_code"],{}).get("name","")
        result.append(d)
    return jsonify(result)

@app.route("/api/analytics/bigrams")
def api_analytics_bigrams():
    stations = parse_stations(request)
    sw, sp = station_where(stations)
    with get_db() as db:
        try:
            rows = db.execute(f"""SELECT b.bigram, SUM(b.frequency) as total,
                       COUNT(DISTINCT b.capture_id) as in_captures
                FROM bigrams b JOIN captures c ON b.capture_id=c.id
                {sw} GROUP BY b.bigram ORDER BY total DESC LIMIT 25""", sp).fetchall()
        except: rows = []
    return jsonify([dict(r) for r in rows])

@app.route("/api/analytics/topics")
def api_analytics_topics():
    stations = parse_stations(request)
    sw, sp = station_where(stations)
    with get_db() as db:
        try:
            rows = db.execute(f"""SELECT t.topic_label, COUNT(*) as captures,
                       ROUND(AVG(t.confidence),3) as avg_confidence
                FROM topics t JOIN captures c ON t.capture_id=c.id
                {sw} GROUP BY t.topic_label ORDER BY captures DESC""", sp).fetchall()
        except: rows = []
    return jsonify([dict(r) for r in rows])

@app.route("/api/analytics/entities")
def api_analytics_entities():
    stations = parse_stations(request)
    entity_type = request.args.get("type","")
    sw, sp = station_where(stations)
    type_filter = " AND e.entity_type=?" if entity_type else ""
    if entity_type: sp = sp + [entity_type]
    with get_db() as db:
        try:
            rows = db.execute(f"""SELECT e.entity_text, e.entity_type,
                       SUM(e.frequency) as total,
                       COUNT(DISTINCT e.capture_id) as in_captures
                FROM entities e JOIN captures c ON e.capture_id=c.id
                {sw} {type_filter}
                GROUP BY e.entity_text, e.entity_type
                ORDER BY total DESC LIMIT 30""", sp).fetchall()
        except: rows = []
    return jsonify([dict(r) for r in rows])

@app.route("/api/analytics/sentiment_mix")
def api_analytics_mix():
    stations = parse_stations(request)
    sw, sp = station_where(stations)
    with get_db() as db:
        rows = db.execute(f"""SELECT s.label,COUNT(*) as count
                              FROM sentiment s JOIN captures c ON s.capture_id=c.id
                              {sw} GROUP BY s.label""",sp).fetchall()
    return jsonify([dict(r) for r in rows])

# ── HOME PAGE ─────────────────────────────────────────────────────────────────
@app.route("/")
def home():
    with get_db() as db:
        total_captures = db.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        total_words    = db.execute("SELECT SUM(word_count) FROM captures").fetchone()[0] or 0
        active_stations= db.execute("SELECT COUNT(DISTINCT station_id) FROM captures").fetchone()[0]
        last_ping      = db.execute("SELECT pinged_at FROM pings ORDER BY id DESC LIMIT 1").fetchone()
        countries = set()
        for sid in db.execute("SELECT DISTINCT station_id FROM captures").fetchall():
            cc = get_country_for_station(sid[0])
            if cc != "EU": countries.add(cc)
    last_ping_str = (last_ping["pinged_at"][:19].replace("T"," ")+" UTC") if last_ping else "Never"
    return render_template_string(HOME_HTML, **{
        "total_captures": f"{total_captures:,}",
        "total_words":    f"{total_words:,}",
        "active_stations": active_stations,
        "active_countries": len(countries),
        "last_ping": last_ping_str,
    })

# ── OPERATIONAL DASHBOARD ─────────────────────────────────────────────────────
@app.route("/operational")
def operational():
    with get_db() as db:
        total_captures = db.execute("SELECT COUNT(*) FROM captures").fetchone()[0]
        total_words    = db.execute("SELECT SUM(word_count) FROM captures").fetchone()[0] or 0
        total_segments = db.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
        last_ping      = db.execute("SELECT pinged_at FROM pings ORDER BY id DESC LIMIT 1").fetchone()
        by_station     = db.execute("""SELECT station_id,station_name,COUNT(*) as captures,
                                              SUM(word_count) as total_words,language
                                       FROM captures GROUP BY station_id ORDER BY station_name""").fetchall()
        recent = db.execute("""SELECT id,station_id,station_name,started_at,word_count,language
                               FROM captures ORDER BY started_at DESC LIMIT 100""").fetchall()
        stations = db.execute("SELECT DISTINCT station_id,station_name FROM captures ORDER BY station_name").fetchall()
        languages= db.execute("SELECT DISTINCT language FROM captures ORDER BY language").fetchall()
        active_countries = {}
        for s in by_station:
            cc = get_country_for_station(s["station_id"])
            if cc not in active_countries and cc in COUNTRIES:
                active_countries[cc] = COUNTRIES[cc]

    last_ping_str = (last_ping["pinged_at"][:19].replace("T"," ")+" UTC") if last_ping else "Never"
    station_data  = []
    for s in by_station:
        d = dict(s)
        d["country_code"] = get_country_for_station(s["station_id"])
        d["flag"]         = get_flag_for_station(s["station_id"])
        d["country_name"] = COUNTRIES.get(d["country_code"],{}).get("name","")
        station_data.append(d)
    recent_data = []
    for c in recent:
        d = dict(c)
        d["flag"]         = get_flag_for_station(c["station_id"])
        d["country_code"] = get_country_for_station(c["station_id"])
        recent_data.append(d)
    return render_template_string(OPERATIONAL_HTML, **{
        "total_captures":   f"{total_captures:,}",
        "total_words":      f"{total_words:,}",
        "total_segments":   f"{total_segments:,}",
        "last_ping":        last_ping_str,
        "by_station":       station_data,
        "recent":           recent_data,
        "stations":         [dict(s) for s in stations],
        "languages":        [r["language"] for r in languages],
        "active_countries": active_countries,
        "regions":          REGIONS,
    })

# ── ANALYTICS DASHBOARD ───────────────────────────────────────────────────────
@app.route("/analytics")
def analytics():
    stations_param = request.args.get("stations","")
    selected = [s.strip() for s in stations_param.split(",") if s.strip()]
    with get_db() as db:
        all_stations = db.execute("""SELECT DISTINCT station_id,station_name,language
                                     FROM captures ORDER BY station_name""").fetchall()
    station_list = []
    for s in all_stations:
        d = dict(s)
        d["country_code"] = get_country_for_station(s["station_id"])
        d["flag"]         = get_flag_for_station(s["station_id"])
        d["country_name"] = COUNTRIES.get(d["country_code"],{}).get("name","")
        d["selected"]     = s["station_id"] in selected if selected else True
        station_list.append(d)
    all_ids = [s["station_id"] for s in all_stations]
    return render_template_string(ANALYTICS_HTML, **{
        "stations":       station_list,
        "selected":       ",".join(selected) if selected else ",".join(all_ids),
        "selected_count": len(selected) if selected else len(all_ids),
    })


# ── HTML TEMPLATES ────────────────────────────────────────────────────────────

CSS_VARS = """
:root {
  --bg:#07090d; --surface:#0d1219; --surface2:#121a24;
  --border:#1c2a3a; --accent:#00c8ff; --accent2:#ff5c35;
  --green:#00e87a; --red:#ff3b3b; --yellow:#ffc340; --purple:#a78bfa;
  --text:#b8ccd8; --muted:#3d5468; --white:#e8f4ff;
  --mono:'DM Mono',monospace; --display:'Syne',sans-serif; --body:'Inter',sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--text);font-family:var(--body);min-height:100vh;font-size:14px;line-height:1.6;}
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:var(--border);border-radius:3px;}
"""

NAV_HTML = """
<style>
nav{position:sticky;top:0;z-index:100;background:rgba(7,9,13,0.95);
    backdrop-filter:blur(12px);border-bottom:1px solid var(--border);
    padding:0.9rem 2rem;display:flex;align-items:center;gap:1.5rem;}
.nav-brand{font-family:var(--display);font-size:1rem;font-weight:800;
           color:var(--white);display:flex;align-items:center;gap:0.5rem;}
.nav-brand-sub{font-family:var(--mono);font-size:0.6rem;color:var(--muted);
               text-transform:uppercase;letter-spacing:0.12em;display:block;}
.nav-links{display:flex;gap:0.25rem;margin-left:auto;}
.nav-link{font-family:var(--mono);font-size:0.72rem;color:var(--muted);
          text-decoration:none;padding:0.35rem 0.8rem;border-radius:6px;
          border:1px solid transparent;transition:all 0.2s;}
.nav-link:hover{color:var(--accent);border-color:var(--border);}
.nav-link.active{color:var(--accent);background:rgba(0,200,255,0.08);
                 border-color:rgba(0,200,255,0.25);}
.ping-badge{font-family:var(--mono);font-size:0.65rem;color:var(--green);
            background:rgba(0,232,122,0.08);border:1px solid rgba(0,232,122,0.2);
            padding:0.25rem 0.65rem;border-radius:999px;display:flex;align-items:center;gap:0.4rem;}
.ping-dot{width:6px;height:6px;background:var(--green);border-radius:50%;animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.3}}
</style>
"""

HOME_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EU TV Intelligence</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&family=Inter:wght@300;400;500&display=swap" rel="stylesheet">
<style>
""" + CSS_VARS + """
body{display:flex;flex-direction:column;}
.hero{min-height:100vh;display:flex;flex-direction:column;align-items:center;
      justify-content:center;text-align:center;padding:3rem 2rem;position:relative;overflow:hidden;}
.hero::before{content:'';position:fixed;inset:0;
  background:radial-gradient(ellipse 80% 60% at 50% 0%, rgba(0,200,255,0.06) 0%, transparent 70%);
  pointer-events:none;}
.hero::after{content:'';position:fixed;inset:0;
  background-image:linear-gradient(rgba(0,200,255,0.025) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,200,255,0.025) 1px,transparent 1px);
  background-size:50px 50px;pointer-events:none;}
.hero-badge{font-family:var(--mono);font-size:0.7rem;letter-spacing:0.15em;text-transform:uppercase;
            color:var(--accent);border:1px solid rgba(0,200,255,0.3);padding:0.3rem 1rem;
            border-radius:999px;background:rgba(0,200,255,0.06);margin-bottom:2rem;
            display:inline-block;position:relative;z-index:1;}
.hero-title{font-family:var(--display);font-size:clamp(2.5rem,6vw,4.5rem);font-weight:800;
            color:var(--white);line-height:1.1;letter-spacing:-0.03em;margin-bottom:1.25rem;
            position:relative;z-index:1;}
.hero-title span{color:var(--accent);}
.hero-desc{font-size:1rem;color:var(--muted);max-width:560px;line-height:1.7;
           margin-bottom:2.5rem;position:relative;z-index:1;}
.hero-stats{display:flex;gap:2.5rem;margin-bottom:3rem;position:relative;z-index:1;}
.hero-stat{text-align:center;}
.hero-stat-val{font-family:var(--display);font-size:1.8rem;font-weight:800;color:var(--accent);}
.hero-stat-lbl{font-family:var(--mono);font-size:0.65rem;color:var(--muted);
               text-transform:uppercase;letter-spacing:0.1em;}
.dashboard-cards{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem;
                 max-width:800px;width:100%;position:relative;z-index:1;}
.dash-card{background:var(--surface);border:1px solid var(--border);border-radius:16px;
           padding:2rem;text-align:left;text-decoration:none;transition:all 0.3s;
           display:block;position:relative;overflow:hidden;}
.dash-card::before{content:'';position:absolute;inset:0;opacity:0;transition:opacity 0.3s;
  background:radial-gradient(circle at 50% 0%,rgba(0,200,255,0.08),transparent 70%);}
.dash-card:hover{border-color:rgba(0,200,255,0.4);transform:translateY(-2px);}
.dash-card:hover::before{opacity:1;}
.dash-card-icon{font-size:1.5rem;margin-bottom:1rem;}
.dash-card-type{font-family:var(--mono);font-size:0.65rem;text-transform:uppercase;
                letter-spacing:0.12em;color:var(--accent);margin-bottom:0.5rem;}
.dash-card-title{font-family:var(--display);font-size:1.1rem;font-weight:700;
                 color:var(--white);margin-bottom:0.5rem;}
.dash-card-desc{font-size:0.8rem;color:var(--muted);line-height:1.6;margin-bottom:1.25rem;}
.dash-card-link{font-family:var(--mono);font-size:0.72rem;color:var(--accent);}
.ping-bar{position:fixed;bottom:1.5rem;right:1.5rem;
          font-family:var(--mono);font-size:0.65rem;color:var(--green);
          background:rgba(0,232,122,0.08);border:1px solid rgba(0,232,122,0.2);
          padding:0.3rem 0.75rem;border-radius:999px;
          display:flex;align-items:center;gap:0.4rem;z-index:10;}
.ping-dot{width:5px;height:5px;background:var(--green);border-radius:50%;animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.3}}
@media(max-width:600px){.dashboard-cards{grid-template-columns:1fr;}.hero-stats{gap:1.5rem;}}
</style>
</head>
<body>
<div class="hero">
  <div class="hero-badge">📡 Live Broadcasting Intelligence</div>
  <h1 class="hero-title">EU TV<br><span>Intelligence</span></h1>
  <p class="hero-desc">Automated live stream capture, Whisper transcription, and NLP analysis across European TV broadcasters. Built for media researchers, data scientists, and journalists.</p>
  <div class="hero-stats">
    <div class="hero-stat">
      <div class="hero-stat-val">{{ total_captures }}</div>
      <div class="hero-stat-lbl">Total Captures</div>
    </div>
    <div class="hero-stat">
      <div class="hero-stat-val">{{ total_words }}</div>
      <div class="hero-stat-lbl">Words Transcribed</div>
    </div>
    <div class="hero-stat">
      <div class="hero-stat-val">{{ active_countries }}</div>
      <div class="hero-stat-lbl">EU Countries</div>
    </div>
    <div class="hero-stat">
      <div class="hero-stat-val">{{ active_stations }}</div>
      <div class="hero-stat-lbl">TV Stations</div>
    </div>
  </div>
  <div class="dashboard-cards">
    <a href="/operational" class="dash-card">
      <div class="dash-card-icon">🖥️</div>
      <div class="dash-card-type">Operational</div>
      <div class="dash-card-title">Live Monitor</div>
      <div class="dash-card-desc">Real-time capture pipeline monitoring. Search and filter transcripts by country, station, language and date. Export corpus for NLP pipelines.</div>
      <div class="dash-card-link">Open live monitor →</div>
    </a>
    <a href="/analytics" class="dash-card">
      <div class="dash-card-icon">📊</div>
      <div class="dash-card-type">Analytical</div>
      <div class="dash-card-title">Insights & Analytics</div>
      <div class="dash-card-desc">Sentiment trends, keyword analysis, language distribution and cross-station comparisons. Select stations and drill into the data.</div>
      <div class="dash-card-link">Open analytics →</div>
    </a>
  </div>
  <div style="margin-top:2rem;font-family:var(--mono);font-size:0.65rem;color:var(--muted);position:relative;z-index:1;">
    Flask · SQLite · Chart.js · faster-whisper · Hetzner VPS
  </div>
</div>
<div class="ping-bar"><div class="ping-dot"></div>Last ping: {{ last_ping }}</div>
</body>
</html>
"""


OPERATIONAL_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EU TV Intelligence — Live Monitor</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&family=Inter:wght@300;400;500&display=swap" rel="stylesheet">
<style>
""" + CSS_VARS + """
body::before{content:'';position:fixed;inset:0;
  background-image:linear-gradient(rgba(0,200,255,0.02) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,200,255,0.02) 1px,transparent 1px);
  background-size:40px 40px;pointer-events:none;z-index:0;}
nav{position:sticky;top:0;z-index:100;background:rgba(7,9,13,0.95);
    backdrop-filter:blur(12px);border-bottom:1px solid var(--border);
    padding:0.9rem 2rem;display:flex;align-items:center;gap:1rem;}
.nav-brand{font-family:var(--display);font-size:1rem;font-weight:800;color:var(--white);}
.nav-sub{font-family:var(--mono);font-size:0.6rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.12em;}
.nav-links{display:flex;gap:0.25rem;margin-left:auto;}
.nav-link{font-family:var(--mono);font-size:0.72rem;color:var(--muted);text-decoration:none;
          padding:0.35rem 0.8rem;border-radius:6px;border:1px solid transparent;transition:all 0.2s;}
.nav-link:hover{color:var(--accent);border-color:var(--border);}
.nav-link.active{color:var(--accent);background:rgba(0,200,255,0.08);border-color:rgba(0,200,255,0.25);}
.ping-badge{font-family:var(--mono);font-size:0.65rem;color:var(--green);
            background:rgba(0,232,122,0.08);border:1px solid rgba(0,232,122,0.2);
            padding:0.25rem 0.65rem;border-radius:999px;display:flex;align-items:center;gap:0.4rem;}
.ping-dot{width:6px;height:6px;background:var(--green);border-radius:50%;animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:0.3}}
main{position:relative;z-index:1;max-width:1400px;margin:0 auto;padding:2rem;}
.stats-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;
            background:var(--border);border:1px solid var(--border);
            border-radius:12px;overflow:hidden;margin-bottom:2rem;}
.stat-card{background:var(--surface);padding:1.5rem;position:relative;overflow:hidden;}
.stat-card::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,var(--accent),transparent);opacity:0;transition:opacity 0.3s;}
.stat-card:hover::after{opacity:1;}
.stat-label{font-family:var(--mono);font-size:0.62rem;color:var(--muted);
            text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.5rem;}
.stat-value{font-family:var(--display);font-size:2rem;font-weight:800;color:var(--accent);line-height:1;}
.stat-sub{font-size:0.72rem;color:var(--muted);margin-top:0.3rem;}
.layout{display:grid;grid-template-columns:340px 1fr;gap:1.5rem;margin-bottom:2rem;}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;}
.panel-header{padding:0.9rem 1.25rem;border-bottom:1px solid var(--border);
              display:flex;align-items:center;justify-content:space-between;}
.panel-title{font-family:var(--mono);font-size:0.67rem;text-transform:uppercase;
             letter-spacing:0.12em;color:var(--muted);}
.panel-body{padding:1.25rem;}
.country-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(100px,1fr));gap:0.5rem;margin-bottom:1rem;}
.country-card{background:var(--bg);border:1px solid var(--border);border-radius:8px;
              padding:0.6rem;text-align:center;cursor:pointer;transition:all 0.2s;}
.country-card:hover,.country-card.active{border-color:var(--accent);background:rgba(0,200,255,0.05);}
.country-flag{font-size:1.4rem;}
.country-name{font-size:0.68rem;color:var(--muted);margin-top:0.15rem;}
.station-list{display:flex;flex-direction:column;gap:0.4rem;margin-bottom:1rem;}
.station-item{background:var(--bg);border:1px solid var(--border);border-radius:8px;
              padding:0.65rem 0.9rem;display:flex;align-items:center;gap:0.65rem;
              transition:border-color 0.2s;cursor:pointer;}
.station-item:hover{border-color:var(--accent);}
.station-item.selected{border-color:var(--accent);background:rgba(0,200,255,0.05);}
.station-check{width:14px;height:14px;border:1px solid var(--muted);border-radius:3px;
               display:flex;align-items:center;justify-content:center;flex-shrink:0;transition:all 0.2s;}
.station-item.selected .station-check{background:var(--accent);border-color:var(--accent);color:#000;}
.station-flag{font-size:1rem;}
.station-info{flex:1;min-width:0;}
.station-name{font-weight:500;color:var(--white);font-size:0.82rem;
              white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.station-country{font-size:0.68rem;color:var(--muted);}
.station-words{font-family:var(--mono);font-size:0.72rem;color:var(--accent);}
.station-sessions{font-family:var(--mono);font-size:0.65rem;color:var(--muted);}
.analyse-btn{width:100%;padding:0.7rem;background:var(--accent);color:#000;
             border:none;border-radius:8px;font-family:var(--mono);font-size:0.8rem;
             font-weight:600;cursor:pointer;transition:all 0.2s;margin-bottom:0.5rem;}
.analyse-btn:hover{background:#00a8d4;}
.filter-grid{display:grid;grid-template-columns:1fr 1fr;gap:0.65rem;margin-bottom:0.75rem;}
.filter-full{grid-column:1/-1;}
.field-label{font-family:var(--mono);font-size:0.62rem;color:var(--muted);
             text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.3rem;display:block;}
input,select{width:100%;background:var(--bg);border:1px solid var(--border);border-radius:6px;
             padding:0.5rem 0.75rem;color:var(--text);font-family:var(--body);font-size:0.85rem;
             outline:none;transition:border-color 0.2s;}
input:focus,select:focus{border-color:var(--accent);}
input::placeholder{color:var(--muted);}
select option{background:var(--surface);}
.btn-row{display:flex;gap:0.5rem;flex-wrap:wrap;}
.btn{padding:0.45rem 0.9rem;border-radius:6px;font-size:0.78rem;font-weight:500;
     font-family:var(--mono);cursor:pointer;border:none;transition:all 0.2s;}
.btn-primary{background:var(--accent);color:#000;}
.btn-primary:hover{background:#00a8d4;}
.btn-ghost{background:transparent;color:var(--text);border:1px solid var(--border);}
.btn-ghost:hover{border-color:var(--accent);color:var(--accent);}
.download-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:0.5rem;}
.download-card{background:var(--bg);border:1px solid var(--border);border-radius:8px;
               padding:0.65rem;text-align:center;cursor:pointer;transition:all 0.2s;
               text-decoration:none;display:block;}
.download-card:hover{border-color:var(--accent);background:rgba(0,200,255,0.05);}
.dl-fmt{font-family:var(--mono);font-size:0.82rem;font-weight:500;color:var(--accent);}
.dl-desc{font-size:0.68rem;color:var(--muted);margin-top:0.15rem;}
.table-wrap{overflow-x:auto;}
table{width:100%;border-collapse:collapse;font-size:0.8rem;}
thead th{font-family:var(--mono);font-size:0.62rem;text-transform:uppercase;letter-spacing:0.1em;
         color:var(--muted);padding:0.6rem 0.9rem;text-align:left;border-bottom:1px solid var(--border);}
tbody tr{border-bottom:1px solid rgba(28,42,58,0.5);transition:background 0.15s;}
tbody tr:hover{background:rgba(0,200,255,0.025);}
tbody td{padding:0.6rem 0.9rem;vertical-align:middle;}
.badge{font-family:var(--mono);font-size:0.62rem;padding:0.2rem 0.5rem;border-radius:4px;
       background:rgba(0,200,255,0.1);color:var(--accent);border:1px solid rgba(0,200,255,0.2);}
.lang-badge{font-family:var(--mono);font-size:0.62rem;padding:0.15rem 0.4rem;border-radius:3px;
            background:rgba(255,195,64,0.1);color:var(--yellow);border:1px solid rgba(255,195,64,0.2);}
.wc{font-family:var(--mono);font-size:0.75rem;color:var(--accent);}
.ts{font-family:var(--mono);font-size:0.7rem;color:var(--muted);}
.view-btn{font-family:var(--mono);font-size:0.62rem;padding:0.2rem 0.5rem;
          background:transparent;border:1px solid var(--border);border-radius:4px;
          color:var(--muted);cursor:pointer;text-decoration:none;transition:all 0.15s;}
.view-btn:hover{border-color:var(--accent);color:var(--accent);}
.pagination{display:flex;align-items:center;justify-content:center;gap:0.5rem;
            margin-top:1rem;font-family:var(--mono);font-size:0.72rem;}
.page-info{color:var(--muted);}
@media(max-width:900px){.layout{grid-template-columns:1fr;}.stats-grid{grid-template-columns:repeat(2,1fr);}}
</style>
</head>
<body>
<nav>
  <div>
    <div class="nav-brand">📡 EU TV Intelligence</div>
    <div class="nav-sub">Live Monitor</div>
  </div>
  <div class="nav-links">
    <a href="/" class="nav-link">Home</a>
    <a href="/operational" class="nav-link active">Operational</a>
    <a href="/analytics" class="nav-link">Analytics</a>
  </div>
  <div class="ping-badge" style="margin-left:1rem;">
    <div class="ping-dot"></div>{{ last_ping }}
  </div>
</nav>
<main>
  <div class="stats-grid">
    <div class="stat-card">
      <div class="stat-label">Total Captures</div>
      <div class="stat-value">{{ total_captures }}</div>
      <div class="stat-sub">across all stations</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Words Transcribed</div>
      <div class="stat-value">{{ total_words }}</div>
      <div class="stat-sub">ready for NLP</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Active Countries</div>
      <div class="stat-value">{{ active_countries|length }}</div>
      <div class="stat-sub">EU member states</div>
    </div>
    <div class="stat-card">
      <div class="stat-label">Active Stations</div>
      <div class="stat-value">{{ by_station|length }}</div>
      <div class="stat-sub">TV channels</div>
    </div>
  </div>
  <div class="layout">
    <div style="display:flex;flex-direction:column;gap:1.25rem;">
      <div class="panel">
        <div class="panel-header"><div class="panel-title">🌍 Country Coverage</div></div>
        <div class="panel-body">
          <div class="country-grid">
            {% for code,info in active_countries.items() %}
            <div class="country-card" onclick="filterByCountry('{{ code }}')" id="cc-{{ code }}">
              <div class="country-flag">{{ info.flag }}</div>
              <div class="country-name">{{ info.name }}</div>
            </div>
            {% endfor %}
          </div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">📺 Stations</div>
          <span style="font-family:var(--mono);font-size:0.65rem;color:var(--muted)" id="sel-count">
            {{ by_station|length }} stations
          </span>
        </div>
        <div class="panel-body">
          <div class="station-list" id="station-list">
            {% for s in by_station %}
            <div class="station-item selected" id="si-{{ s.station_id }}"
                 onclick="toggleStation('{{ s.station_id }}')">
              <div class="station-check">✓</div>
              <div class="station-flag">{{ s.flag }}</div>
              <div class="station-info">
                <div class="station-name">{{ s.station_name }}</div>
                <div class="station-country">{{ s.country_name }} · {{ s.language|upper }}</div>
              </div>
              <div style="text-align:right">
                <div class="station-words">{{ "{:,}".format(s.total_words or 0) }}w</div>
                <div class="station-sessions">{{ s.captures }} sessions</div>
              </div>
            </div>
            {% endfor %}
          </div>
          <button class="analyse-btn" onclick="goToAnalytics()">📊 Analyse Selected →</button>
          <div class="btn-row">
            <button class="btn btn-ghost" onclick="selectAll()" style="flex:1">Select All</button>
            <button class="btn btn-ghost" onclick="selectNone()" style="flex:1">Clear</button>
          </div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header"><div class="panel-title">⬇ Export Corpus</div></div>
        <div class="panel-body">
          <p style="font-size:0.75rem;color:var(--muted);margin-bottom:0.75rem;">Filters apply to all exports</p>
          <div class="download-grid">
            <a class="download-card" id="dl-txt" href="/api/corpus?format=txt">
              <div class="dl-fmt">TXT</div><div class="dl-desc">Plain corpus</div>
            </a>
            <a class="download-card" id="dl-csv" href="/api/corpus?format=csv">
              <div class="dl-fmt">CSV</div><div class="dl-desc">Spreadsheet</div>
            </a>
            <a class="download-card" id="dl-json" href="/api/corpus?format=json">
              <div class="dl-fmt">JSON</div><div class="dl-desc">API ready</div>
            </a>
          </div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header"><div class="panel-title">🔌 API Reference</div></div>
        <div class="panel-body">
          {% for path,desc in [('/api/captures','station,country,region,language,from,to,keyword'),('/api/captures/:id','Full transcript + segments'),('/api/corpus','format=txt|csv|json + filters'),('/api/stats','Platform statistics'),('/ping','Keepalive endpoint')] %}
          <div style="background:var(--bg);border:1px solid var(--border);border-radius:6px;padding:0.6rem 0.8rem;margin-bottom:0.4rem;">
            <div style="font-family:var(--mono);font-size:0.6rem;color:var(--green);">GET</div>
            <div style="font-family:var(--mono);font-size:0.75rem;color:var(--accent);">{{ path }}</div>
            <div style="font-size:0.7rem;color:var(--muted);">{{ desc }}</div>
          </div>
          {% endfor %}
        </div>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:1.25rem;">
      <div class="panel">
        <div class="panel-header"><div class="panel-title">🔍 Search & Filter</div></div>
        <div class="panel-body">
          <div class="filter-grid">
            <div class="filter-full">
              <label class="field-label">Keyword Search</label>
              <input type="text" id="f-keyword" placeholder='e.g. "Wien" or "Klimawandel"'>
            </div>
            <div>
              <label class="field-label">Region</label>
              <select id="f-region" onchange="onRegionChange()">
                <option value="">All regions</option>
                {% for rid,rinfo in regions.items() %}
                <option value="{{ rid }}">{{ rinfo.name }}</option>
                {% endfor %}
              </select>
            </div>
            <div>
              <label class="field-label">Country</label>
              <select id="f-country">
                <option value="">All countries</option>
                {% for code,info in active_countries.items() %}
                <option value="{{ code }}">{{ info.flag }} {{ info.name }}</option>
                {% endfor %}
              </select>
            </div>
            <div>
              <label class="field-label">Station</label>
              <select id="f-station">
                <option value="">All stations</option>
                {% for s in stations %}
                <option value="{{ s.station_id }}">{{ s.station_name }}</option>
                {% endfor %}
              </select>
            </div>
            <div>
              <label class="field-label">Language</label>
              <select id="f-language">
                <option value="">Any</option>
                {% for lang in languages %}
                <option value="{{ lang }}">{{ lang|upper }}</option>
                {% endfor %}
              </select>
            </div>
            <div>
              <label class="field-label">Date From</label>
              <input type="date" id="f-from">
            </div>
            <div>
              <label class="field-label">Date To</label>
              <input type="date" id="f-to">
            </div>
          </div>
          <div class="btn-row">
            <button class="btn btn-primary" onclick="search()">⚡ Search</button>
            <button class="btn btn-ghost" onclick="reset()">Reset</button>
            <button class="btn btn-ghost" onclick="applyToExports()">Apply to Exports</button>
          </div>
        </div>
      </div>
      <div class="panel">
        <div class="panel-header">
          <div class="panel-title">📋 Captures</div>
          <div id="result-count" style="font-family:var(--mono);font-size:0.67rem;color:var(--muted);">
            {{ recent|length }} records
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr>
              <th>Station</th><th>Country</th><th>Captured At</th>
              <th>Words</th><th>Lang</th><th>View</th>
            </tr></thead>
            <tbody id="results-body">
              {% for c in recent %}
              <tr>
                <td><span class="badge">{{ c.station_name }}</span></td>
                <td><span style="font-size:1rem">{{ c.flag }}</span> <span class="ts">{{ c.country_code }}</span></td>
                <td><span class="ts">{{ c.started_at[:16].replace('T',' ') }}</span></td>
                <td><span class="wc">{{ "{:,}".format(c.word_count or 0) }}</span></td>
                <td><span class="lang-badge">{{ (c.language or 'de')|upper }}</span></td>
                <td><a class="view-btn" href="/api/captures/{{ c.id }}" target="_blank">JSON ↗</a></td>
              </tr>
              {% endfor %}
            </tbody>
          </table>
        </div>
        <div class="pagination" id="pagination"></div>
      </div>
    </div>
  </div>
</main>
<script>
const STATION_COUNTRIES={orf3:'AT',w24:'AT',r9:'AT',steiermark_tv:'AT',ard:'DE',swr:'DE',arte_fr:'FR',cnews:'FR',rai1:'IT',rai2:'IT',tvr1:'RO',tvr_info:'RO',rtve_1080:'ES',rtve_720:'ES',noos:'NL',tweede_kamer:'NL',tvp1:'PL',tvp_info:'PL',dr_tv:'DK',yle1:'FI'};
const FLAGS={AT:'🇦🇹',DE:'🇩🇪',FR:'🇫🇷',IT:'🇮🇹',ES:'🇪🇸',NL:'🇳🇱',SE:'🇸🇪',PL:'🇵🇱',DK:'🇩🇰',FI:'🇫🇮',RO:'🇷🇴'};
let selectedStations = new Set(document.querySelectorAll('.station-item').length ? 
  Array.from(document.querySelectorAll('.station-item')).map(el=>el.id.replace('si-','')) : []);

function toggleStation(sid){
  const el = document.getElementById('si-'+sid);
  if(selectedStations.has(sid)){
    selectedStations.delete(sid);
    el.classList.remove('selected');
    el.querySelector('.station-check').textContent='';
  } else {
    selectedStations.add(sid);
    el.classList.add('selected');
    el.querySelector('.station-check').textContent='✓';
  }
  updateSelCount();
}
function selectAll(){
  document.querySelectorAll('.station-item').forEach(el=>{
    const sid=el.id.replace('si-','');
    selectedStations.add(sid);
    el.classList.add('selected');
    el.querySelector('.station-check').textContent='✓';
  });
  updateSelCount();
}
function selectNone(){
  document.querySelectorAll('.station-item').forEach(el=>{
    const sid=el.id.replace('si-','');
    selectedStations.delete(sid);
    el.classList.remove('selected');
    el.querySelector('.station-check').textContent='';
  });
  updateSelCount();
}
function updateSelCount(){
  const n=selectedStations.size;
  document.getElementById('sel-count').textContent=n+' station'+(n!==1?'s':'');
}
function goToAnalytics(){
  if(selectedStations.size===0){alert('Please select at least one station');return;}
  window.location.href='/analytics?stations='+encodeURIComponent(Array.from(selectedStations).join(','));
}
function filterByCountry(cc){
  document.querySelectorAll('.country-card').forEach(el=>el.classList.remove('active'));
  document.getElementById('cc-'+cc)?.classList.add('active');
  document.getElementById('f-country').value=cc;
  search(1);
}
function onRegionChange(){document.getElementById('f-country').value='';search(1);}
function getFilters(){
  return{keyword:document.getElementById('f-keyword').value.trim(),
         region:document.getElementById('f-region').value,
         country:document.getElementById('f-country').value,
         station:document.getElementById('f-station').value,
         language:document.getElementById('f-language').value,
         from:document.getElementById('f-from').value,
         to:document.getElementById('f-to').value};
}
function buildQuery(extra={}){
  const f={...getFilters(),...extra};
  const p=new URLSearchParams();
  Object.entries(f).forEach(([k,v])=>{if(v)p.set(k,v);});
  return p.toString();
}
async function search(page=1){
  const qs=buildQuery({page});
  const res=await fetch('/api/captures?'+qs);
  const data=await res.json();
  document.getElementById('result-count').textContent=data.total+' records';
  const tbody=document.getElementById('results-body');
  if(!data.captures.length){
    tbody.innerHTML=`<tr><td colspan="6" style="text-align:center;padding:2rem;color:var(--muted)">No results found</td></tr>`;
  } else {
    tbody.innerHTML=data.captures.map(c=>{
      const cc=STATION_COUNTRIES[c.station_id]||'EU';
      const flag=FLAGS[cc]||'🌍';
      return`<tr>
        <td><span class="badge">${c.station_name}</span></td>
        <td><span style="font-size:1rem">${flag}</span> <span class="ts">${cc}</span></td>
        <td><span class="ts">${c.started_at.slice(0,16).replace('T',' ')}</span></td>
        <td><span class="wc">${(c.word_count||0).toLocaleString()}</span></td>
        <td><span class="lang-badge">${(c.language||'de').toUpperCase()}</span></td>
        <td><a class="view-btn" href="/api/captures/${c.id}" target="_blank">JSON ↗</a></td>
      </tr>`;
    }).join('');
  }
  const pages=data.pages||1;
  const pg=document.getElementById('pagination');
  if(pages<=1){pg.innerHTML='';return;}
  let html='';
  if(page>1)html+=`<button class="btn btn-ghost" onclick="search(${page-1})">← Prev</button>`;
  html+=`<span class="page-info">Page ${page} of ${pages}</span>`;
  if(page<pages)html+=`<button class="btn btn-ghost" onclick="search(${page+1})">Next →</button>`;
  pg.innerHTML=html;
}
function reset(){
  ['f-keyword','f-region','f-country','f-station','f-language','f-from','f-to']
    .forEach(id=>document.getElementById(id).value='');
  document.querySelectorAll('.country-card').forEach(el=>el.classList.remove('active'));
  search(1);
}
function applyToExports(){
  const qs=buildQuery();
  document.getElementById('dl-txt').href='/api/corpus?format=txt&'+qs;
  document.getElementById('dl-csv').href='/api/corpus?format=csv&'+qs;
  document.getElementById('dl-json').href='/api/corpus?format=json&'+qs;
  const btn=event.target;
  const orig=btn.textContent;
  btn.textContent='✓ Applied';btn.style.color='var(--green)';
  setTimeout(()=>{btn.textContent=orig;btn.style.color='';},2000);
}
document.getElementById('f-keyword').addEventListener('keydown',e=>{if(e.key==='Enter')search(1);});
</script>
</body>
</html>
"""


ANALYTICS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EU TV Intelligence — Analytics</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&family=Inter:wght@300;400;500&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
""" + CSS_VARS + """
body::before{content:'';position:fixed;inset:0;
  background-image:linear-gradient(rgba(0,200,255,0.02) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,200,255,0.02) 1px,transparent 1px);
  background-size:40px 40px;pointer-events:none;z-index:0;}
nav{position:sticky;top:0;z-index:100;background:rgba(7,9,13,0.95);
    backdrop-filter:blur(12px);border-bottom:1px solid var(--border);
    padding:0.9rem 2rem;display:flex;align-items:center;gap:1rem;}
.nav-brand{font-family:var(--display);font-size:1rem;font-weight:800;color:var(--white);}
.nav-sub{font-family:var(--mono);font-size:0.6rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.12em;}
.nav-links{display:flex;gap:0.25rem;margin-left:auto;}
.nav-link{font-family:var(--mono);font-size:0.72rem;color:var(--muted);text-decoration:none;
          padding:0.35rem 0.8rem;border-radius:6px;border:1px solid transparent;transition:all 0.2s;}
.nav-link:hover{color:var(--accent);border-color:var(--border);}
.nav-link.active{color:var(--accent);background:rgba(0,200,255,0.08);border-color:rgba(0,200,255,0.25);}
main{position:relative;z-index:1;max-width:1400px;margin:0 auto;padding:2rem;}
.page-header{margin-bottom:1.5rem;}
.page-title{font-family:var(--display);font-size:1.6rem;font-weight:800;color:var(--white);margin-bottom:0.3rem;}
.page-desc{font-size:0.82rem;color:var(--muted);}

/* Filter bar */
.filter-bar{background:var(--surface);border:1px solid var(--border);border-radius:12px;
            padding:1rem 1.25rem;margin-bottom:1.5rem;display:flex;gap:0.75rem;
            align-items:flex-end;flex-wrap:wrap;}
.filter-item{display:flex;flex-direction:column;gap:0.3rem;min-width:130px;}
.filter-item.grow{flex:1;}
.fl{font-family:var(--mono);font-size:0.6rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.1em;}
input,select{background:var(--bg);border:1px solid var(--border);border-radius:6px;
             padding:0.45rem 0.7rem;color:var(--text);font-family:var(--body);font-size:0.82rem;
             outline:none;transition:border-color 0.2s;width:100%;}
input:focus,select:focus{border-color:var(--accent);}
select option{background:var(--surface);}
.btn{padding:0.45rem 1rem;border-radius:6px;font-size:0.78rem;font-weight:500;
     font-family:var(--mono);cursor:pointer;border:none;transition:all 0.2s;white-space:nowrap;}
.btn-primary{background:var(--accent);color:#000;}
.btn-primary:hover{background:#00a8d4;}
.btn-ghost{background:transparent;color:var(--text);border:1px solid var(--border);}
.btn-ghost:hover{border-color:var(--accent);color:var(--accent);}

/* Station selector */
.station-selector{background:var(--surface);border:1px solid var(--border);
                  border-radius:12px;padding:1rem 1.25rem;margin-bottom:1.5rem;}
.sel-title{font-family:var(--mono);font-size:0.67rem;text-transform:uppercase;
           letter-spacing:0.12em;color:var(--muted);margin-bottom:0.75rem;}
.station-pills{display:flex;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.75rem;}
.pill{font-family:var(--mono);font-size:0.72rem;padding:0.3rem 0.7rem;border-radius:999px;
      border:1px solid var(--border);color:var(--muted);cursor:pointer;
      transition:all 0.2s;user-select:none;display:flex;align-items:center;gap:0.3rem;}
.pill:hover{border-color:var(--accent);}
.pill.on{border-color:var(--accent);color:var(--white);background:rgba(0,200,255,0.1);}
.sel-actions{display:flex;gap:0.5rem;align-items:center;}
.sel-info{font-family:var(--mono);font-size:0.7rem;color:var(--muted);}

/* KPI cards */
.kpi-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;
          background:var(--border);border:1px solid var(--border);
          border-radius:12px;overflow:hidden;margin-bottom:1.5rem;}
.kpi{background:var(--surface);padding:1.25rem;position:relative;overflow:hidden;}
.kpi::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;
  background:linear-gradient(90deg,var(--accent),transparent);opacity:0;transition:opacity 0.3s;}
.kpi:hover::after{opacity:1;}
.kpi-label{font-family:var(--mono);font-size:0.6rem;color:var(--muted);
           text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.4rem;}
.kpi-value{font-family:var(--display);font-size:1.6rem;font-weight:800;
           color:var(--accent);line-height:1;}
.kpi-value.neg{color:var(--red);}
.kpi-value.pos{color:var(--green);}
.kpi-sub{font-size:0.7rem;color:var(--muted);margin-top:0.25rem;}

/* Charts */
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:1.25rem;margin-bottom:1.25rem;}
.chart-full{grid-column:1/-1;}
.chart-third{grid-column:span 1;}
.charts-thirds{display:grid;grid-template-columns:2fr 1fr;gap:1.25rem;margin-bottom:1.25rem;}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;}
.panel-hdr{padding:0.9rem 1.25rem;border-bottom:1px solid var(--border);}
.panel-title{font-family:var(--mono);font-size:0.67rem;text-transform:uppercase;
             letter-spacing:0.12em;color:var(--muted);}
.panel-sub{font-size:0.75rem;color:var(--muted);margin-top:0.15rem;}
.panel-body{padding:1.25rem;}
.chart-wrap{position:relative;height:260px;}
.chart-wrap-lg{position:relative;height:320px;}
.chart-wrap-sm{position:relative;height:220px;}

/* Sentiment cards */
.sent-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));
           gap:0.75rem;margin-bottom:1.25rem;}
.sent-card{background:var(--surface);border:1px solid var(--border);
           border-radius:10px;padding:0.9rem;}
.sent-name{font-size:0.82rem;font-weight:500;color:var(--white);
           margin-bottom:0.6rem;display:flex;align-items:center;gap:0.35rem;}
.sent-bar{height:8px;border-radius:4px;overflow:hidden;background:var(--bg);
          display:flex;margin-bottom:0.4rem;}
.bar-p{background:var(--green);}
.bar-n{background:var(--red);}
.bar-u{background:var(--muted);}
.sent-lbls{display:flex;gap:0.6rem;font-family:var(--mono);font-size:0.62rem;}
.lp{color:var(--green);}
.ln{color:var(--red);}
.lu{color:var(--muted);}

/* Keyword cloud */
.kw-cloud{display:flex;flex-wrap:wrap;gap:0.4rem;padding:0.25rem 0;}
.kw-tag{font-family:var(--mono);padding:0.2rem 0.55rem;border-radius:4px;
        background:rgba(0,200,255,0.07);border:1px solid rgba(0,200,255,0.15);
        color:var(--accent);cursor:default;transition:all 0.2s;display:inline-flex;
        align-items:center;gap:0.3rem;}
.kw-tag:hover{background:rgba(0,200,255,0.15);}
.kw-cnt{font-size:0.6rem;color:var(--muted);}

/* Table */
.tbl{width:100%;border-collapse:collapse;font-size:0.78rem;}
.tbl thead th{font-family:var(--mono);font-size:0.6rem;text-transform:uppercase;
              letter-spacing:0.1em;color:var(--muted);padding:0.55rem 0.9rem;
              text-align:left;border-bottom:1px solid var(--border);}
.tbl tbody tr{border-bottom:1px solid rgba(28,42,58,0.4);transition:background 0.15s;}
.tbl tbody tr:hover{background:rgba(0,200,255,0.025);}
.tbl tbody td{padding:0.55rem 0.9rem;vertical-align:middle;}
.badge{font-family:var(--mono);font-size:0.6rem;padding:0.18rem 0.45rem;border-radius:4px;
       background:rgba(0,200,255,0.1);color:var(--accent);border:1px solid rgba(0,200,255,0.2);}
.bp{background:rgba(0,232,122,0.1);color:var(--green);border-color:rgba(0,232,122,0.2);}
.bn{background:rgba(255,59,59,0.1);color:var(--red);border-color:rgba(255,59,59,0.2);}
.bu{background:rgba(61,84,104,0.2);color:var(--muted);border-color:var(--border);}
.loading{text-align:center;padding:2rem;color:var(--muted);font-family:var(--mono);font-size:0.78rem;}

@media(max-width:900px){.charts-grid,.charts-thirds{grid-template-columns:1fr;}
  .kpi-grid{grid-template-columns:repeat(2,1fr);}.chart-full,.chart-third{grid-column:1;}}
</style>
</head>
<body>
<nav>
  <div>
    <div class="nav-brand">📊 EU TV Intelligence</div>
    <div class="nav-sub">Analytical Dashboard</div>
  </div>
  <div class="nav-links">
    <a href="/" class="nav-link">Home</a>
    <a href="/operational" class="nav-link">Operational</a>
    <a href="/analytics" class="nav-link active">Analytics</a>
  </div>
</nav>
<main>
  <div class="page-header">
    <div class="page-title">Sentiment & Broadcast Analytics</div>
    <div class="page-desc">Select stations, apply filters, and explore sentiment trends, keyword patterns and language distribution across EU broadcasters.</div>
  </div>

  <!-- Station selector -->
  <div class="station-selector">
    <div class="sel-title">📡 Select Stations to Analyse</div>
    <div class="station-pills" id="station-pills">
      {% for s in stations %}
      <div class="pill {% if s.selected %}on{% endif %}" id="pill-{{ s.station_id }}"
           onclick="togglePill('{{ s.station_id }}')">
        <span>{{ s.flag }}</span><span>{{ s.station_name }}</span>
      </div>
      {% endfor %}
    </div>
    <div class="sel-actions">
      <button class="btn btn-primary" onclick="applySelection()">⚡ Apply Selection</button>
      <button class="btn btn-ghost" onclick="selectAllPills()">All</button>
      <button class="btn btn-ghost" onclick="clearPills()">None</button>
      <span class="sel-info" id="pill-info">{{ selected_count }} stations selected</span>
    </div>
  </div>

  <!-- Filter bar -->
  <div class="filter-bar">
    <div class="filter-item grow">
      <span class="fl">Keyword</span>
      <input type="text" id="f-keyword" placeholder='Search transcripts...'>
    </div>
    <div class="filter-item">
      <span class="fl">Sentiment</span>
      <select id="f-sentiment">
        <option value="">All</option>
        <option value="positive">Positive</option>
        <option value="negative">Negative</option>
        <option value="neutral">Neutral</option>
      </select>
    </div>
    <div class="filter-item">
      <span class="fl">From</span>
      <input type="date" id="f-from">
    </div>
    <div class="filter-item">
      <span class="fl">To</span>
      <input type="date" id="f-to">
    </div>
    <button class="btn btn-primary" onclick="loadAll()">Apply</button>
    <button class="btn btn-ghost" onclick="resetFilters()">Reset</button>
  </div>

  <!-- KPI row -->
  <div class="kpi-grid" id="kpi-row">
    <div class="kpi"><div class="kpi-label">Total Captures</div><div class="kpi-value" id="kpi-captures">—</div><div class="kpi-sub">selected stations</div></div>
    <div class="kpi"><div class="kpi-label">Words Transcribed</div><div class="kpi-value" id="kpi-words">—</div><div class="kpi-sub">ready for NLP</div></div>
    <div class="kpi"><div class="kpi-label">Avg Sentiment</div><div class="kpi-value" id="kpi-sentiment">—</div><div class="kpi-sub">VADER compound</div></div>
    <div class="kpi"><div class="kpi-label">Negative Share</div><div class="kpi-value neg" id="kpi-negshare">—</div><div class="kpi-sub">of analysed captures</div></div>
    <div class="kpi"><div class="kpi-label">Avg Words/Capture</div><div class="kpi-value" id="kpi-avgwords">—</div><div class="kpi-sub">per session</div></div>
  </div>

  <!-- Sentiment cards -->
  <div class="sel-title" style="margin-bottom:0.6rem;font-family:var(--mono);font-size:0.67rem;text-transform:uppercase;letter-spacing:0.12em;color:var(--muted);">
    😐 Sentiment Distribution by Station
  </div>
  <div class="sent-grid" id="sent-cards"><div class="loading">Loading...</div></div>

  <!-- Charts row 1: timeline + sentiment mix -->
  <div class="charts-thirds">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">📈 Words & Sentiment Over Time</div>
        <div class="panel-sub">Daily word count (bars) with average sentiment score (line)</div>
      </div>
      <div class="panel-body"><div class="chart-wrap-lg"><canvas id="c-timeline"></canvas></div></div>
    </div>
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">🎭 Sentiment Mix</div>
        <div class="panel-sub">Share of positive / negative / neutral captures</div>
      </div>
      <div class="panel-body"><div class="chart-wrap-lg"><canvas id="c-mix"></canvas></div></div>
    </div>
  </div>

  <!-- Charts row 2: words by station + language -->
  <div class="charts-grid">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">📊 Total Words by Station</div>
        <div class="panel-sub">Corpus size per broadcaster</div>
      </div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="c-words"></canvas></div></div>
    </div>
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">🌍 Language Distribution</div>
        <div class="panel-sub">Captures by broadcast language</div>
      </div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="c-langs"></canvas></div></div>
    </div>
  </div>

  <!-- Charts row 3: sentiment by station + keywords -->
  <div class="charts-grid">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">😊 Sentiment Scores by Station</div>
        <div class="panel-sub">Average positive / negative / neutral scores</div>
      </div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="c-sent"></canvas></div></div>
    </div>
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">🏷️ Top Keywords</div>
        <div class="panel-sub">Most frequent words across selected corpus</div>
      </div>
      <div class="panel-body"><div class="chart-wrap"><canvas id="c-kw"></canvas></div></div>
    </div>
  </div>

  <!-- Keyword cloud -->
  <div class="panel" style="margin-bottom:1.25rem;">
    <div class="panel-hdr">
      <div class="panel-title">☁️ Keyword Cloud</div>
      <div class="panel-sub">Larger = more frequent across selected corpus</div>
    </div>
    <div class="panel-body">
      <div class="kw-cloud" id="kw-cloud"><div class="loading">Loading...</div></div>
    </div>
  </div>

  <!-- Sentiment detail table -->
  <div class="panel">
    <div class="panel-hdr">
      <div class="panel-title">📋 Sentiment Detail by Station</div>
      <div class="panel-sub">Breakdown of positive, negative and neutral captures per broadcaster</div>
    </div>
    <div style="overflow-x:auto;">
      <table class="tbl">
        <thead><tr>
          <th>Station</th><th>Country</th><th>Sentiment</th>
          <th>Captures</th><th>Avg Score</th>
          <th>Positive %</th><th>Negative %</th><th>Neutral %</th>
        </tr></thead>
        <tbody id="sent-tbl"><tr><td colspan="8" class="loading">Loading...</td></tr></tbody>
      </table>
    </div>
  </div>
</main>

<script>
const STATION_COUNTRIES={orf3:'AT',w24:'AT',r9:'AT',steiermark_tv:'AT',ard:'DE',swr:'DE',arte_fr:'FR',cnews:'FR',rai1:'IT',rai2:'IT',tvr1:'RO',tvr_info:'RO',rtve_1080:'ES',rtve_720:'ES',noos:'NL',tweede_kamer:'NL',tvp1:'PL',tvp_info:'PL',dr_tv:'DK',yle1:'FI'};
const FLAGS={AT:'🇦🇹',DE:'🇩🇪',FR:'🇫🇷',IT:'🇮🇹',ES:'🇪🇸',NL:'🇳🇱',PL:'🇵🇱',DK:'🇩🇰',FI:'🇫🇮',RO:'🇷🇴'};
const LANG_NAMES={de:'German',fr:'French',it:'Italian',ro:'Romanian',es:'Spanish',nl:'Dutch',pl:'Polish',da:'Danish',fi:'Finnish',en:'English'};
const COLORS=['#00c8ff','#ff5c35','#00e87a','#ffc340','#a78bfa','#e74c3c','#3498db','#2ecc71','#f39c12','#1abc9c'];
let charts={};

let selectedPills=new Set(
  Array.from(document.querySelectorAll('.pill.on')).map(el=>el.id.replace('pill-',''))
);

function togglePill(sid){
  const el=document.getElementById('pill-'+sid);
  if(selectedPills.has(sid)){selectedPills.delete(sid);el.classList.remove('on');}
  else{selectedPills.add(sid);el.classList.add('on');}
  updatePillInfo();
}
function selectAllPills(){
  document.querySelectorAll('.pill').forEach(el=>{
    selectedPills.add(el.id.replace('pill-',''));el.classList.add('on');});
  updatePillInfo();
}
function clearPills(){
  selectedPills.clear();
  document.querySelectorAll('.pill').forEach(el=>el.classList.remove('on'));
  updatePillInfo();
}
function updatePillInfo(){
  const n=selectedPills.size;
  document.getElementById('pill-info').textContent=n+' station'+(n!==1?'s':'')+' selected';
}
function applySelection(){
  if(selectedPills.size===0){alert('Please select at least one station');return;}
  window.location.href='/analytics?stations='+encodeURIComponent(Array.from(selectedPills).join(','));
}

const STATIONS_PARAM="{{ selected }}";
const QS=STATIONS_PARAM?'?stations='+encodeURIComponent(STATIONS_PARAM):'';

Chart.defaults.color='#3d5468';
Chart.defaults.borderColor='#1c2a3a';
Chart.defaults.font.family="'DM Mono',monospace";
Chart.defaults.font.size=11;

function dc(id){if(charts[id]){charts[id].destroy();delete charts[id];}}

async function loadAll(){
  const [summary,words,langs,timeline,sentStation,sentDetail,keywords,mix]=await Promise.all([
    fetch('/api/analytics/summary'+QS).then(r=>r.json()),
    fetch('/api/analytics/words_by_station'+QS).then(r=>r.json()),
    fetch('/api/analytics/language_distribution'+QS).then(r=>r.json()),
    fetch('/api/analytics/captures_over_time'+QS).then(r=>r.json()),
    fetch('/api/analytics/sentiment_by_station'+QS).then(r=>r.json()),
    fetch('/api/analytics/sentiment'+QS).then(r=>r.json()),
    fetch('/api/analytics/keywords'+QS).then(r=>r.json()),
    fetch('/api/analytics/sentiment_mix'+QS).then(r=>r.json()),
  ]);
  renderKPIs(summary);
  renderSentCards(sentStation);
  renderTimeline(timeline);
  renderMix(mix);
  renderWords(words);
  renderLangs(langs);
  renderSentChart(sentStation);
  renderKeywords(keywords);
  renderKeywordCloud(keywords);
  renderSentTable(sentDetail);
}

function resetFilters(){
  ['f-keyword','f-sentiment','f-from','f-to'].forEach(id=>document.getElementById(id).value='');
}

function renderKPIs(d){
  document.getElementById('kpi-captures').textContent=(d.total_captures||0).toLocaleString();
  document.getElementById('kpi-words').textContent=(d.total_words||0).toLocaleString();
  const s=d.avg_sentiment||0;
  const se=document.getElementById('kpi-sentiment');
  se.textContent=s.toFixed(3);
  se.className='kpi-value '+(s>0.05?'pos':s<-0.05?'neg':'');
  document.getElementById('kpi-negshare').textContent=(d.negative_share||0)+'%';
  document.getElementById('kpi-avgwords').textContent=Math.round(d.avg_words_per_capture||0).toLocaleString();
}

function renderSentCards(data){
  const el=document.getElementById('sent-cards');
  if(!data.length){el.innerHTML='<div class="loading">No sentiment data. Run analyse.py first.</div>';return;}
  el.innerHTML=data.map(d=>{
    const t=(d.avg_pos||0)+(d.avg_neg||0)+(d.avg_neu||0)||1;
    const pw=Math.round((d.avg_pos||0)/t*100);
    const nw=Math.round((d.avg_neg||0)/t*100);
    const uw=100-pw-nw;
    return`<div class="sent-card">
      <div class="sent-name">${d.flag} ${d.station_name}</div>
      <div class="sent-bar">
        <div class="bar-p" style="width:${pw}%"></div>
        <div class="bar-n" style="width:${nw}%"></div>
        <div class="bar-u" style="width:${uw}%"></div>
      </div>
      <div class="sent-lbls">
        <span class="lp">+${((d.avg_pos||0)*100).toFixed(0)}%</span>
        <span class="ln">−${((d.avg_neg||0)*100).toFixed(0)}%</span>
        <span class="lu">○${((d.avg_neu||0)*100).toFixed(0)}%</span>
      </div>
    </div>`;
  }).join('');
}

function renderTimeline(data){
  dc('timeline');
  const ctx=document.getElementById('c-timeline').getContext('2d');
  charts['timeline']=new Chart(ctx,{
    data:{
      labels:data.map(d=>d.date),
      datasets:[
        {type:'bar',label:'Words Captured',data:data.map(d=>d.total_words),
         backgroundColor:'rgba(0,200,255,0.25)',borderColor:'rgba(0,200,255,0.6)',
         borderWidth:1,borderRadius:3,yAxisID:'y'},
        {type:'line',label:'Avg Sentiment',data:data.map(d=>d.avg_sentiment),
         borderColor:'#ffc340',backgroundColor:'transparent',tension:0.4,
         pointBackgroundColor:'#ffc340',pointRadius:4,borderWidth:2,yAxisID:'y2'},
      ]
    },
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{labels:{color:'#b8ccd8',boxWidth:12}}},
      scales:{
        y:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'},
           title:{display:true,text:'Words',color:'#3d5468'}},
        y2:{position:'right',grid:{display:false},
            title:{display:true,text:'Sentiment',color:'#ffc340'},
            ticks:{color:'#ffc340'},min:-1,max:1},
        x:{grid:{display:false},ticks:{color:'#3d5468'}}
      }}
  });
}

function renderMix(data){
  dc('mix');
  const ctx=document.getElementById('c-mix').getContext('2d');
  const order=['positive','negative','neutral'];
  const cols={'positive':'#00e87a','negative':'#ff3b3b','neutral':'#3d5468'};
  const sorted=order.map(l=>data.find(d=>d.label===l)||{label:l,count:0}).filter(d=>d.count>0);
  charts['mix']=new Chart(ctx,{
    type:'doughnut',
    data:{
      labels:sorted.map(d=>d.label.charAt(0).toUpperCase()+d.label.slice(1)),
      datasets:[{data:sorted.map(d=>d.count),
                 backgroundColor:sorted.map(d=>cols[d.label]),
                 borderWidth:3,borderColor:'#0d1219'}]
    },
    options:{responsive:true,maintainAspectRatio:false,cutout:'65%',
      plugins:{legend:{position:'bottom',labels:{color:'#b8ccd8',padding:16,
                font:{size:11},boxWidth:12}}}}
  });
}

function renderWords(data){
  dc('words');
  const ctx=document.getElementById('c-words').getContext('2d');
  charts['words']=new Chart(ctx,{
    type:'bar',
    data:{labels:data.map(d=>d.flag+' '+d.station_name),
          datasets:[{label:'Total Words',data:data.map(d=>d.total_words),
                     backgroundColor:COLORS.slice(0,data.length),borderRadius:4}]},
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{y:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'}},
              x:{grid:{display:false},ticks:{color:'#3d5468',maxRotation:40}}}}
  });
}

function renderLangs(data){
  dc('langs');
  const ctx=document.getElementById('c-langs').getContext('2d');
  charts['langs']=new Chart(ctx,{
    type:'doughnut',
    data:{labels:data.map(d=>LANG_NAMES[d.language]||d.language.toUpperCase()),
          datasets:[{data:data.map(d=>d.total_words),
                     backgroundColor:COLORS.slice(0,data.length),
                     borderWidth:3,borderColor:'#0d1219'}]},
    options:{responsive:true,maintainAspectRatio:false,cutout:'55%',
      plugins:{legend:{position:'right',labels:{color:'#b8ccd8',padding:12,
                font:{size:11},boxWidth:12}}}}
  });
}

function renderSentChart(data){
  dc('sent');
  const ctx=document.getElementById('c-sent').getContext('2d');
  charts['sent']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:data.map(d=>d.flag+' '+d.station_name),
      datasets:[
        {label:'Positive',data:data.map(d=>d.avg_pos),backgroundColor:'rgba(0,232,122,0.7)',borderRadius:3},
        {label:'Negative',data:data.map(d=>d.avg_neg),backgroundColor:'rgba(255,59,59,0.7)',borderRadius:3},
        {label:'Neutral', data:data.map(d=>d.avg_neu),backgroundColor:'rgba(61,84,104,0.7)',borderRadius:3},
      ]
    },
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{labels:{color:'#b8ccd8',boxWidth:12}}},
      scales:{x:{stacked:false,grid:{display:false},ticks:{color:'#3d5468',maxRotation:40}},
              y:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'},max:1}}}
  });
}

function renderKeywords(data){
  dc('kw');
  const top=data.slice(0,15);
  const ctx=document.getElementById('c-kw').getContext('2d');
  charts['kw']=new Chart(ctx,{
    type:'bar',
    data:{labels:top.map(d=>d.keyword),
          datasets:[{label:'Frequency',data:top.map(d=>d.total),
                     backgroundColor:'rgba(0,200,255,0.5)',borderColor:'rgba(0,200,255,0.8)',
                     borderWidth:1,borderRadius:3}]},
    options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'}},
              y:{grid:{display:false},ticks:{color:'#b8ccd8'}}}}
  });
}

function renderKeywordCloud(data){
  const el=document.getElementById('kw-cloud');
  if(!data.length){el.innerHTML='<div class="loading">No keywords yet.</div>';return;}
  const max=data[0].total;
  el.innerHTML=data.map(d=>{
    const size=0.72+(d.total/max)*1.2;
    const op=0.4+(d.total/max)*0.6;
    return`<span class="kw-tag" style="font-size:${size}rem;opacity:${op}">
      ${d.keyword}<span class="kw-cnt">${d.total}</span></span>`;
  }).join('');
}

function renderSentTable(data){
  const tbody=document.getElementById('sent-tbl');
  if(!data.length){tbody.innerHTML='<tr><td colspan="8" class="loading">No sentiment data yet.</td></tr>';return;}
  tbody.innerHTML=data.map(d=>{
    const cc=STATION_COUNTRIES[d.station_id]||'EU';
    const flag=FLAGS[cc]||'🌍';
    const bc=d.label==='positive'?'bp':d.label==='negative'?'bn':'bu';
    return`<tr>
      <td><span class="badge">${d.station_name}</span></td>
      <td>${flag} <span style="font-size:0.72rem;color:var(--muted)">${cc}</span></td>
      <td><span class="badge ${bc}">${d.label}</span></td>
      <td>${d.count}</td><td>${d.avg_score}</td>
      <td style="color:var(--green)">${((d.avg_pos||0)*100).toFixed(1)}%</td>
      <td style="color:var(--red)">${((d.avg_neg||0)*100).toFixed(1)}%</td>
      <td style="color:var(--muted)">${((d.avg_neu||0)*100).toFixed(1)}%</td>
    </tr>`;
  }).join('');
}

async function loadExtra(){
  const qs=getQS();
  const [bigrams,topics,entPer,entLoc] = await Promise.all([
    fetch('/api/analytics/bigrams?'+qs).then(r=>r.json()),
    fetch('/api/analytics/topics?'+qs).then(r=>r.json()),
    fetch('/api/analytics/entities?'+qs+'&type=PER').then(r=>r.json()),
    fetch('/api/analytics/entities?'+qs+'&type=LOC').then(r=>r.json()),
  ]);
  renderBigrams(bigrams);
  renderTopics(topics);
  renderEntities(entPer,'entity-per-list','PER');
  renderEntities(entLoc,'entity-loc-list','LOC');
}

function renderBigrams(data){
  destroyChart('bigrams');
  const ctx=document.getElementById('chart-bigrams').getContext('2d');
  const top15=data.slice(0,15);
  charts['bigrams']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:top15.map(d=>d.bigram),
      datasets:[{label:'Frequency',data:top15.map(d=>d.total),
        backgroundColor:'rgba(167,139,250,0.6)',borderColor:'rgba(167,139,250,0.9)',
        borderWidth:1,borderRadius:3}]
    },
    options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'}},
              y:{grid:{display:false},ticks:{color:'#b8ccd8',font:{size:10}}}}}
  });
}

function renderTopics(data){
  destroyChart('topics');
  const ctx=document.getElementById('chart-topics').getContext('2d');
  const TOPIC_COLORS=['#00c8ff','#ff5c35','#00e87a','#ffc340','#a78bfa'];
  charts['topics']=new Chart(ctx,{
    type:'doughnut',
    data:{
      labels:data.map(d=>d.topic_label),
      datasets:[{data:data.map(d=>d.captures),
        backgroundColor:TOPIC_COLORS.slice(0,data.length),
        borderWidth:3,borderColor:'#0d1219'}]
    },
    options:{responsive:true,maintainAspectRatio:false,cutout:'55%',
      plugins:{legend:{position:'right',labels:{color:'#b8ccd8',padding:10,
        usePointStyle:true,font:{size:10}}}}}
  });
}

function renderEntities(data, containerId, type){
  const container=document.getElementById(containerId);
  if(!data.length){
    container.innerHTML='<div class="loading">No entities found yet.</div>';
    return;
  }
  const max=data[0].total;
  const TYPE_COLORS={PER:'var(--accent)',ORG:'var(--yellow)',LOC:'var(--green)',GPE:'var(--green)'};
  container.innerHTML=`<div style="display:flex;flex-direction:column;gap:0.5rem;">
    ${data.slice(0,12).map(e=>{
      const pct=Math.round(e.total/max*100);
      const color=TYPE_COLORS[e.entity_type]||'var(--accent)';
      return`<div style="display:flex;align-items:center;gap:0.75rem;">
        <div style="font-size:0.78rem;color:var(--white);width:140px;flex-shrink:0;
                    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${e.entity_text}</div>
        <div style="flex:1;height:6px;background:var(--bg);border-radius:3px;overflow:hidden;">
          <div style="height:100%;width:${pct}%;background:${color};border-radius:3px;"></div>
        </div>
        <div style="font-family:var(--mono);font-size:0.65rem;color:var(--muted);width:25px;text-align:right;">${e.total}</div>
      </div>`;
    }).join('')}
  </div>`;
}

loadAll();
loadExtra();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(f"Running locally at http://localhost:5000  |  API key: {API_KEY}")
    app.run(debug=True, port=5000)

ANALYTICS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EU TV Intelligence — Analytics</title>
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@600;700;800&family=Inter:wght@300;400;500&display=swap" rel="stylesheet">
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<style>
""" + CSS_VARS + """
body::before{content:'';position:fixed;inset:0;
  background-image:linear-gradient(rgba(0,200,255,0.02) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(0,200,255,0.02) 1px,transparent 1px);
  background-size:40px 40px;pointer-events:none;z-index:0;}
nav{position:sticky;top:0;z-index:100;background:rgba(7,9,13,0.95);backdrop-filter:blur(12px);
    border-bottom:1px solid var(--border);padding:0.9rem 2rem;display:flex;align-items:center;gap:1rem;}
.nav-brand{font-family:var(--display);font-size:1rem;font-weight:800;color:var(--white);}
.nav-sub{font-family:var(--mono);font-size:0.6rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.12em;}
.nav-links{display:flex;gap:0.25rem;margin-left:auto;}
.nav-link{font-family:var(--mono);font-size:0.72rem;color:var(--muted);text-decoration:none;
          padding:0.35rem 0.8rem;border-radius:6px;border:1px solid transparent;transition:all 0.2s;}
.nav-link:hover{color:var(--accent);border-color:var(--border);}
.nav-link.active{color:var(--accent);background:rgba(0,200,255,0.08);border-color:rgba(0,200,255,0.25);}
main{position:relative;z-index:1;max-width:1400px;margin:0 auto;padding:2rem;}

/* Filter bar */
.filter-bar{background:var(--surface);border:1px solid var(--border);border-radius:12px;
            padding:1.25rem;margin-bottom:1.5rem;}
.filter-bar-title{font-family:var(--mono);font-size:0.67rem;text-transform:uppercase;
                  letter-spacing:0.12em;color:var(--muted);margin-bottom:0.9rem;}
.filter-row{display:flex;gap:0.75rem;align-items:flex-end;flex-wrap:wrap;}
.filter-field{flex:1;min-width:140px;}
.field-label{font-family:var(--mono);font-size:0.62rem;color:var(--muted);
             text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.3rem;display:block;}
input,select{width:100%;background:var(--bg);border:1px solid var(--border);border-radius:6px;
             padding:0.45rem 0.7rem;color:var(--text);font-family:var(--body);font-size:0.82rem;
             outline:none;transition:border-color 0.2s;}
input:focus,select:focus{border-color:var(--accent);}
select option{background:var(--surface);}
.btn{padding:0.45rem 1rem;border-radius:6px;font-size:0.78rem;font-weight:500;
     font-family:var(--mono);cursor:pointer;border:none;transition:all 0.2s;}
.btn-primary{background:var(--accent);color:#000;}
.btn-primary:hover{background:#00a8d4;}
.btn-ghost{background:transparent;color:var(--text);border:1px solid var(--border);}
.btn-ghost:hover{border-color:var(--accent);color:var(--accent);}

/* Station chips */
.station-chips{display:flex;flex-wrap:wrap;gap:0.4rem;margin-top:0.75rem;}
.chip{font-family:var(--mono);font-size:0.68rem;padding:0.25rem 0.65rem;border-radius:999px;
      border:1px solid var(--border);color:var(--muted);cursor:pointer;transition:all 0.2s;
      user-select:none;display:flex;align-items:center;gap:0.3rem;}
.chip:hover{border-color:var(--accent);}
.chip.active{border-color:var(--accent);color:var(--accent);background:rgba(0,200,255,0.08);}

/* KPI cards */
.kpi-grid{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;
          background:var(--border);border:1px solid var(--border);
          border-radius:12px;overflow:hidden;margin-bottom:1.5rem;}
.kpi-card{background:var(--surface);padding:1.25rem;position:relative;overflow:hidden;}
.kpi-card::after{content:'';position:absolute;top:0;left:0;right:0;height:2px;
                 background:linear-gradient(90deg,var(--accent),transparent);opacity:0;transition:opacity 0.3s;}
.kpi-card:hover::after{opacity:1;}
.kpi-label{font-family:var(--mono);font-size:0.6rem;color:var(--muted);
           text-transform:uppercase;letter-spacing:0.12em;margin-bottom:0.4rem;}
.kpi-value{font-family:var(--display);font-size:1.6rem;font-weight:800;line-height:1;}
.kpi-sub{font-size:0.68rem;color:var(--muted);margin-top:0.25rem;}
.kpi-pos{color:var(--green);}
.kpi-neg{color:var(--red);}
.kpi-neu{color:var(--accent);}

/* Charts */
.charts-grid{display:grid;grid-template-columns:1fr 1fr;gap:1.25rem;margin-bottom:1.25rem;}
.chart-full{grid-column:1/-1;}
.chart-third{grid-column:span 1;}
.charts-3col{display:grid;grid-template-columns:1fr 1fr 1fr;gap:1.25rem;margin-bottom:1.25rem;}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:12px;overflow:hidden;}
.panel-header{padding:0.9rem 1.25rem;border-bottom:1px solid var(--border);}
.panel-title{font-family:var(--mono);font-size:0.67rem;text-transform:uppercase;
             letter-spacing:0.12em;color:var(--muted);}
.panel-sub{font-size:0.72rem;color:var(--muted);margin-top:0.2rem;}
.panel-body{padding:1.25rem;}
.chart-wrap{position:relative;height:260px;}
.chart-wrap-lg{position:relative;height:320px;}
.chart-wrap-sm{position:relative;height:220px;}

/* Sentiment bars */
.sent-station-list{display:flex;flex-direction:column;gap:0.75rem;}
.sent-station{display:flex;align-items:center;gap:0.75rem;}
.sent-name{font-size:0.78rem;color:var(--white);width:130px;flex-shrink:0;
           display:flex;align-items:center;gap:0.35rem;}
.sent-bars{flex:1;display:flex;flex-direction:column;gap:3px;}
.sent-bar-wrap{display:flex;height:7px;border-radius:4px;overflow:hidden;background:var(--bg);}
.bar-pos{background:var(--green);}
.bar-neg{background:var(--red);}
.bar-neu{background:var(--muted);}
.sent-labels{display:flex;gap:0.75rem;font-family:var(--mono);font-size:0.62rem;margin-top:2px;}
.lbl-pos{color:var(--green);}
.lbl-neg{color:var(--red);}
.lbl-neu{color:var(--muted);}

/* Keyword cloud */
.kw-cloud{display:flex;flex-wrap:wrap;gap:0.5rem;padding:0.5rem 0;align-items:baseline;}
.kw-tag{font-family:var(--mono);padding:0.2rem 0.55rem;border-radius:4px;
        background:rgba(0,200,255,0.06);border:1px solid rgba(0,200,255,0.15);
        color:var(--accent);cursor:default;transition:all 0.2s;}
.kw-tag:hover{background:rgba(0,200,255,0.12);}
.kw-cnt{font-size:0.6rem;color:var(--muted);margin-left:2px;}

/* Table */
.data-table{width:100%;border-collapse:collapse;font-size:0.78rem;}
.data-table thead th{font-family:var(--mono);font-size:0.6rem;text-transform:uppercase;
  letter-spacing:0.1em;color:var(--muted);padding:0.5rem 0.9rem;
  text-align:left;border-bottom:1px solid var(--border);}
.data-table tbody tr{border-bottom:1px solid rgba(28,42,58,0.5);transition:background 0.15s;}
.data-table tbody tr:hover{background:rgba(0,200,255,0.025);}
.data-table tbody td{padding:0.55rem 0.9rem;}
.badge{font-family:var(--mono);font-size:0.6rem;padding:0.2rem 0.45rem;border-radius:4px;
       background:rgba(0,200,255,0.1);color:var(--accent);border:1px solid rgba(0,200,255,0.2);}
.badge-pos{background:rgba(0,232,122,0.1);color:var(--green);border-color:rgba(0,232,122,0.2);}
.badge-neg{background:rgba(255,59,59,0.1);color:var(--red);border-color:rgba(255,59,59,0.2);}
.badge-neu{background:rgba(61,84,104,0.3);color:var(--muted);border-color:var(--border);}
.loading{text-align:center;padding:2rem;color:var(--muted);font-family:var(--mono);font-size:0.78rem;}
@media(max-width:1000px){.charts-grid{grid-template-columns:1fr;}.charts-3col{grid-template-columns:1fr;}.kpi-grid{grid-template-columns:repeat(2,1fr);}}
</style>
</head>
<body>
<nav>
  <div>
    <div class="nav-brand">📊 EU TV Intelligence</div>
    <div class="nav-sub">Analytical Dashboard</div>
  </div>
  <div class="nav-links">
    <a href="/" class="nav-link">Home</a>
    <a href="/operational" class="nav-link">Operational</a>
    <a href="/analytics" class="nav-link active">Analytics</a>
  </div>
</nav>
<main>

  <!-- Filter Bar -->
  <div class="filter-bar">
    <div class="filter-bar-title">🎛️ Filters — Select stations then click Apply</div>
    <div class="filter-row">
      <div class="filter-field">
        <label class="field-label">Sentiment</label>
        <select id="f-sentiment">
          <option value="">All</option>
          <option value="positive">Positive</option>
          <option value="negative">Negative</option>
          <option value="neutral">Neutral</option>
        </select>
      </div>
      <div class="filter-field">
        <label class="field-label">Date From</label>
        <input type="date" id="f-from">
      </div>
      <div class="filter-field">
        <label class="field-label">Date To</label>
        <input type="date" id="f-to">
      </div>
      <div class="filter-field">
        <label class="field-label">Search Keyword</label>
        <input type="text" id="f-keyword" placeholder="e.g. Wien, politique...">
      </div>
      <button class="btn btn-primary" onclick="applyFilters()">⚡ Apply</button>
      <button class="btn btn-ghost" onclick="resetFilters()">Reset</button>
    </div>
    <div class="station-chips" id="station-chips">
      {% for s in stations %}
      <div class="chip {% if s.selected %}active{% endif %}"
           id="chip-{{ s.station_id }}"
           onclick="toggleChip('{{ s.station_id }}')">
        {{ s.flag }} {{ s.station_name }}
      </div>
      {% endfor %}
    </div>
    <div style="margin-top:0.6rem;display:flex;gap:0.5rem;align-items:center;">
      <button class="btn btn-ghost" style="font-size:0.7rem;padding:0.3rem 0.7rem" onclick="selectAllChips()">All</button>
      <button class="btn btn-ghost" style="font-size:0.7rem;padding:0.3rem 0.7rem" onclick="clearChips()">None</button>
      <span style="font-family:var(--mono);font-size:0.67rem;color:var(--muted)" id="chip-count">
        {{ selected_count }} stations selected
      </span>
    </div>
  </div>

  <!-- KPI Cards -->
  <div class="kpi-grid" id="kpi-grid">
    <div class="kpi-card"><div class="kpi-label">Total Captures</div>
      <div class="kpi-value kpi-neu" id="kpi-captures">—</div>
      <div class="kpi-sub">selected stations</div></div>
    <div class="kpi-card"><div class="kpi-label">Words Transcribed</div>
      <div class="kpi-value kpi-neu" id="kpi-words">—</div>
      <div class="kpi-sub">ready for NLP</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Words / Capture</div>
      <div class="kpi-value kpi-neu" id="kpi-avg">—</div>
      <div class="kpi-sub">transcription depth</div></div>
    <div class="kpi-card"><div class="kpi-label">Avg Sentiment</div>
      <div class="kpi-value" id="kpi-sentiment">—</div>
      <div class="kpi-sub">compound score</div></div>
    <div class="kpi-card"><div class="kpi-label">Negative Share</div>
      <div class="kpi-value kpi-neg" id="kpi-negshare">—</div>
      <div class="kpi-sub">of analysed captures</div></div>
  </div>

  <!-- Row 1: Timeline + Sentiment Mix -->
  <div class="charts-grid" style="margin-bottom:1.25rem;">
    <div class="panel chart-full">
      <div class="panel-header">
        <div class="panel-title">📈 Broadcast Volume & Sentiment Over Time</div>
        <div class="panel-sub">Daily word count (bars) with average sentiment score (line)</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap-lg"><canvas id="chart-timeline"></canvas></div>
      </div>
    </div>
  </div>

  <!-- Row 2: Words by station + Sentiment mix + Language -->
  <div class="charts-3col">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">📊 Words by Station</div>
        <div class="panel-sub">Corpus size per broadcaster</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-words"></canvas></div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">😐 Sentiment Mix</div>
        <div class="panel-sub">Share of positive / negative / neutral</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-mix"></canvas></div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">🌍 Language Distribution</div>
        <div class="panel-sub">Captures by broadcast language</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-lang"></canvas></div>
      </div>
    </div>
  </div>

  <!-- Row 3: Sentiment by station + Keywords bar -->
  <div class="charts-grid" style="margin-bottom:1.25rem;">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">😊 Sentiment Score by Station</div>
        <div class="panel-sub">Average positive / negative / neutral per broadcaster</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-sentiment"></canvas></div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">🏷️ Top Keywords</div>
        <div class="panel-sub">Most frequent words across selected corpus</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-keywords"></canvas></div>
      </div>
    </div>
  </div>

  <!-- Row 4: Sentiment station breakdown + Keyword cloud -->
  <div class="charts-grid" style="margin-bottom:1.25rem;">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">📻 Sentiment Distribution per Station</div>
        <div class="panel-sub">Proportional breakdown of tone per broadcaster</div>
      </div>
      <div class="panel-body">
        <div class="sent-station-list" id="sent-station-list">
          <div class="loading">Loading...</div>
        </div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">☁️ Keyword Cloud</div>
        <div class="panel-sub">Visual word frequency — size reflects occurrence count</div>
      </div>
      <div class="panel-body">
        <div class="kw-cloud" id="kw-cloud"><div class="loading">Loading...</div></div>
      </div>
    </div>
  </div>

  <!-- Row 5: Topics + Entities -->
  <div class="charts-grid" style="margin-bottom:1.25rem;">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">📋 Topic Distribution</div>
        <div class="panel-sub">LDA topics discovered across selected corpus</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-topics"></canvas></div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">🔗 Top Bigrams</div>
        <div class="panel-sub">Most frequent two-word phrases</div>
      </div>
      <div class="panel-body">
        <div class="chart-wrap"><canvas id="chart-bigrams"></canvas></div>
      </div>
    </div>
  </div>

  <!-- Row 6: Named Entities -->
  <div class="charts-grid" style="margin-bottom:1.25rem;">
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">🏛️ Named Entities — People & Organisations</div>
        <div class="panel-sub">Most mentioned persons and organisations (spaCy NER)</div>
      </div>
      <div class="panel-body">
        <div id="entity-per-list"><div class="loading">Loading entities...</div></div>
      </div>
    </div>
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title">📍 Named Entities — Locations</div>
        <div class="panel-sub">Most mentioned places and regions</div>
      </div>
      <div class="panel-body">
        <div id="entity-loc-list"><div class="loading">Loading locations...</div></div>
      </div>
    </div>
  </div>

  <!-- Row 7: Sentiment detail table -->
  <div class="panel" style="margin-bottom:1.25rem;">
    <div class="panel-header">
      <div class="panel-title">📋 Sentiment Detail by Station</div>
      <div class="panel-sub">Full breakdown with positive, negative and neutral capture counts</div>
    </div>
    <div style="overflow-x:auto;">
      <table class="data-table">
        <thead><tr>
          <th>Station</th><th>Country</th><th>Sentiment</th>
          <th>Captures</th><th>Avg Score</th>
          <th>Positive %</th><th>Negative %</th><th>Neutral %</th>
        </tr></thead>
        <tbody id="sent-table"><tr><td colspan="8" class="loading">Loading...</td></tr></tbody>
      </table>
    </div>
  </div>

</main>
<script>
const STATION_COUNTRIES={orf3:'AT',w24:'AT',r9:'AT',steiermark_tv:'AT',ard:'DE',swr:'DE',arte_fr:'FR',cnews:'FR',rai1:'IT',rai2:'IT',tvr1:'RO',tvr_info:'RO',rtve_1080:'ES',rtve_720:'ES',noos:'NL',tweede_kamer:'NL',tvp1:'PL',tvp_info:'PL',dr_tv:'DK',yle1:'FI'};
const FLAGS={AT:'🇦🇹',DE:'🇩🇪',FR:'🇫🇷',IT:'🇮🇹',ES:'🇪🇸',NL:'🇳🇱',PL:'🇵🇱',DK:'🇩🇰',FI:'🇫🇮',RO:'🇷🇴'};
const LANG_NAMES={de:'German',fr:'French',it:'Italian',ro:'Romanian',es:'Spanish',nl:'Dutch',pl:'Polish',da:'Danish',fi:'Finnish',en:'English'};
const CHART_COLORS=['#00c8ff','#ff5c35','#00e87a','#ffc340','#a78bfa','#f97316','#06b6d4','#84cc16','#e879f9','#fb7185'];
let charts={};

// Station selection
let selected = new Set(
  '{{ selected }}'.split(',').map(s=>s.trim()).filter(Boolean)
);

function toggleChip(sid){
  const el=document.getElementById('chip-'+sid);
  if(selected.has(sid)){selected.delete(sid);el.classList.remove('active');}
  else{selected.add(sid);el.classList.add('active');}
  updateChipCount();
}
function selectAllChips(){
  document.querySelectorAll('.chip').forEach(el=>{
    const sid=el.id.replace('chip-','');
    selected.add(sid);el.classList.add('active');
  });
  updateChipCount();
}
function clearChips(){
  document.querySelectorAll('.chip').forEach(el=>{
    el.classList.remove('active');
    selected.delete(el.id.replace('chip-',''));
  });
  updateChipCount();
}
function updateChipCount(){
  const n=selected.size;
  document.getElementById('chip-count').textContent=n+' station'+(n!==1?'s':'')+' selected';
}

function getQS(){
  const p=new URLSearchParams();
  if(selected.size) p.set('stations',Array.from(selected).join(','));
  const from=document.getElementById('f-from').value;
  const to=document.getElementById('f-to').value;
  if(from) p.set('from',from);
  if(to) p.set('to',to);
  return p.toString();
}

function applyFilters(){
  if(selected.size===0){alert('Please select at least one station');return;}
  window.location.href='/analytics?stations='+encodeURIComponent(Array.from(selected).join(','));
}
function resetFilters(){window.location.href='/analytics';}

// Chart defaults
Chart.defaults.color='#3d5468';
Chart.defaults.borderColor='#1c2a3a';
Chart.defaults.font.family="'DM Mono',monospace";
Chart.defaults.font.size=11;

function destroyChart(id){if(charts[id]){charts[id].destroy();delete charts[id];}}

async function loadAll(){
  const qs=getQS();
  const [summary,words,timeline,mix,lang,sentiment,keywords,sentDetail] = await Promise.all([
    fetch('/api/analytics/summary?'+qs).then(r=>r.json()),
    fetch('/api/analytics/words_by_station?'+qs).then(r=>r.json()),
    fetch('/api/analytics/captures_over_time?'+qs).then(r=>r.json()),
    fetch('/api/analytics/sentiment_mix?'+qs).then(r=>r.json()),
    fetch('/api/analytics/language_distribution?'+qs).then(r=>r.json()),
    fetch('/api/analytics/sentiment_by_station?'+qs).then(r=>r.json()),
    fetch('/api/analytics/keywords?'+qs).then(r=>r.json()),
    fetch('/api/analytics/sentiment?'+qs).then(r=>r.json()),
  ]);
  renderKPIs(summary);
  renderTimeline(timeline);
  renderWords(words);
  renderMix(mix);
  renderLang(lang);
  renderSentiment(sentiment);
  renderKeywords(keywords);
  renderSentimentBars(sentiment);
  renderKeywordCloud(keywords);
  renderSentTable(sentDetail);
}

function renderKPIs(d){
  document.getElementById('kpi-captures').textContent=(d.total_captures||0).toLocaleString();
  document.getElementById('kpi-words').textContent=(d.total_words||0).toLocaleString();
  document.getElementById('kpi-avg').textContent=Math.round(d.avg_words_per_capture||0).toLocaleString();
  const sentEl=document.getElementById('kpi-sentiment');
  const s=d.avg_sentiment||0;
  sentEl.textContent=s.toFixed(3);
  sentEl.className='kpi-value '+(s>0.05?'kpi-pos':s<-0.05?'kpi-neg':'kpi-neu');
  document.getElementById('kpi-negshare').textContent=(d.negative_share||0)+'%';
}

function renderTimeline(data){
  destroyChart('timeline');
  const ctx=document.getElementById('chart-timeline').getContext('2d');
  charts['timeline']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:data.map(d=>d.date),
      datasets:[
        {type:'bar',label:'Words Captured',data:data.map(d=>d.total_words),
         backgroundColor:'rgba(0,200,255,0.25)',borderColor:'rgba(0,200,255,0.6)',
         borderWidth:1,borderRadius:3,yAxisID:'y'},
        {type:'line',label:'Avg Sentiment',data:data.map(d=>d.avg_sentiment),
         borderColor:'#ffc340',backgroundColor:'transparent',
         pointBackgroundColor:'#ffc340',pointRadius:4,tension:0.4,
         yAxisID:'y2',spanGaps:true},
      ]
    },
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{labels:{color:'#b8ccd8',usePointStyle:true}}},
      scales:{
        y:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'},
           title:{display:true,text:'Words',color:'#3d5468'}},
        y2:{position:'right',grid:{display:false},
            ticks:{color:'#ffc340',callback:v=>(v||0).toFixed(2)},
            title:{display:true,text:'Sentiment',color:'#ffc340'},
            min:-1,max:1},
        x:{grid:{display:false},ticks:{color:'#3d5468',maxRotation:45}}
      }
    }
  });
}

function renderWords(data){
  destroyChart('words');
  const ctx=document.getElementById('chart-words').getContext('2d');
  charts['words']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:data.map(d=>(FLAGS[d.country_code]||'🌍')+' '+d.station_name),
      datasets:[{label:'Total Words',data:data.map(d=>d.total_words),
        backgroundColor:CHART_COLORS.slice(0,data.length),borderRadius:4}]
    },
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{y:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'}},
              x:{grid:{display:false},ticks:{color:'#3d5468',maxRotation:45,font:{size:10}}}}}
  });
}

function renderMix(data){
  destroyChart('mix');
  const ctx=document.getElementById('chart-mix').getContext('2d');
  const colors={positive:'#00e87a',negative:'#ff3b3b',neutral:'#3d5468'};
  charts['mix']=new Chart(ctx,{
    type:'doughnut',
    data:{
      labels:data.map(d=>d.label.charAt(0).toUpperCase()+d.label.slice(1)),
      datasets:[{data:data.map(d=>d.count),
        backgroundColor:data.map(d=>colors[d.label]||'#3d5468'),
        borderWidth:3,borderColor:'#0d1219'}]
    },
    options:{responsive:true,maintainAspectRatio:false,cutout:'65%',
      plugins:{legend:{position:'bottom',labels:{color:'#b8ccd8',padding:12,
        usePointStyle:true,font:{size:11}}}}}
  });
}

function renderLang(data){
  destroyChart('lang');
  const ctx=document.getElementById('chart-lang').getContext('2d');
  charts['lang']=new Chart(ctx,{
    type:'doughnut',
    data:{
      labels:data.map(d=>LANG_NAMES[d.language]||d.language.toUpperCase()),
      datasets:[{data:data.map(d=>d.total_words),
        backgroundColor:CHART_COLORS.slice(0,data.length),
        borderWidth:3,borderColor:'#0d1219'}]
    },
    options:{responsive:true,maintainAspectRatio:false,cutout:'65%',
      plugins:{legend:{position:'bottom',labels:{color:'#b8ccd8',padding:12,
        usePointStyle:true,font:{size:11}}}}}
  });
}

function renderSentiment(data){
  destroyChart('sentiment');
  const ctx=document.getElementById('chart-sentiment').getContext('2d');
  const labels=[...new Set(data.map(d=>(FLAGS[STATION_COUNTRIES[d.station_id]]||'🌍')+' '+d.station_name))];
  const byStation={};
  data.forEach(d=>{
    if(!byStation[d.station_id]) byStation[d.station_id]={name:(FLAGS[STATION_COUNTRIES[d.station_id]]||'🌍')+' '+d.station_name,pos:0,neg:0,neu:0};
    byStation[d.station_id].pos=d.avg_pos||0;
    byStation[d.station_id].neg=d.avg_neg||0;
    byStation[d.station_id].neu=d.avg_neu||0;
  });
  const stations=Object.values(byStation);
  charts['sentiment']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:stations.map(s=>s.name),
      datasets:[
        {label:'Positive',data:stations.map(s=>s.pos),backgroundColor:'rgba(0,232,122,0.75)',borderRadius:3},
        {label:'Negative',data:stations.map(s=>s.neg),backgroundColor:'rgba(255,59,59,0.75)',borderRadius:3},
        {label:'Neutral', data:stations.map(s=>s.neu),backgroundColor:'rgba(61,84,104,0.75)',borderRadius:3},
      ]
    },
    options:{responsive:true,maintainAspectRatio:false,
      plugins:{legend:{labels:{color:'#b8ccd8',usePointStyle:true}}},
      scales:{x:{stacked:false,grid:{display:false},ticks:{color:'#3d5468',maxRotation:45,font:{size:10}}},
              y:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'},max:1}}}
  });
}

function renderKeywords(data){
  destroyChart('keywords');
  const ctx=document.getElementById('chart-keywords').getContext('2d');
  const top15=data.slice(0,15);
  charts['keywords']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:top15.map(d=>d.keyword),
      datasets:[{label:'Frequency',data:top15.map(d=>d.total),
        backgroundColor:'rgba(0,200,255,0.5)',borderColor:'rgba(0,200,255,0.8)',
        borderWidth:1,borderRadius:3}]
    },
    options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'}},
              y:{grid:{display:false},ticks:{color:'#b8ccd8',font:{size:11}}}}}
  });
}

function renderSentimentBars(data){
  const container=document.getElementById('sent-station-list');
  if(!data.length){container.innerHTML='<div class="loading">No sentiment data. Run analyse.py first.</div>';return;}
  const byStation={};
  data.forEach(d=>{
    if(!byStation[d.station_id]) byStation[d.station_id]={
      name:d.station_name,flag:FLAGS[STATION_COUNTRIES[d.station_id]]||'🌍',pos:0,neg:0,neu:0};
    byStation[d.station_id].pos=d.avg_pos||0;
    byStation[d.station_id].neg=d.avg_neg||0;
    byStation[d.station_id].neu=d.avg_neu||0;
  });
  container.innerHTML=Object.entries(byStation).map(([sid,s])=>{
    const t=(s.pos+s.neg+s.neu)||1;
    const pw=Math.round(s.pos/t*100);
    const nw=Math.round(s.neg/t*100);
    const uw=100-pw-nw;
    return`<div class="sent-station">
      <div class="sent-name">${s.flag} ${s.name}</div>
      <div class="sent-bars">
        <div class="sent-bar-wrap">
          <div class="bar-pos" style="width:${pw}%"></div>
          <div class="bar-neg" style="width:${nw}%"></div>
          <div class="bar-neu" style="width:${uw}%"></div>
        </div>
        <div class="sent-labels">
          <span class="lbl-pos">+${(s.pos*100).toFixed(0)}%</span>
          <span class="lbl-neg">−${(s.neg*100).toFixed(0)}%</span>
          <span class="lbl-neu">○${(s.neu*100).toFixed(0)}%</span>
        </div>
      </div>
    </div>`;
  }).join('');
}

function renderKeywordCloud(data){
  const container=document.getElementById('kw-cloud');
  if(!data.length){container.innerHTML='<div class="loading">No keywords yet.</div>';return;}
  const max=data[0].total;
  container.innerHTML=data.map(d=>{
    const size=0.65+(d.total/max)*1.2;
    const op=0.35+(d.total/max)*0.65;
    return`<span class="kw-tag" style="font-size:${size}rem;opacity:${op}">${d.keyword}<span class="kw-cnt">${d.total}</span></span>`;
  }).join('');
}

function renderSentTable(data){
  const tbody=document.getElementById('sent-table');
  if(!data.length){tbody.innerHTML='<tr><td colspan="8" class="loading">No sentiment data.</td></tr>';return;}
  tbody.innerHTML=data.map(d=>{
    const cc=STATION_COUNTRIES[d.station_id]||'EU';
    const flag=FLAGS[cc]||'🌍';
    const bc=d.label==='positive'?'badge-pos':d.label==='negative'?'badge-neg':'badge-neu';
    return`<tr>
      <td><span class="badge">${d.station_name}</span></td>
      <td>${flag} ${cc}</td>
      <td><span class="badge ${bc}">${d.label}</span></td>
      <td>${d.count}</td><td>${d.avg_score}</td>
      <td style="color:var(--green)">${((d.avg_pos||0)*100).toFixed(1)}%</td>
      <td style="color:var(--red)">${((d.avg_neg||0)*100).toFixed(1)}%</td>
      <td style="color:var(--muted)">${((d.avg_neu||0)*100).toFixed(1)}%</td>
    </tr>`;
  }).join('');
}

async function loadExtra(){
  const qs=getQS();
  const [bigrams,topics,entPer,entLoc] = await Promise.all([
    fetch('/api/analytics/bigrams?'+qs).then(r=>r.json()),
    fetch('/api/analytics/topics?'+qs).then(r=>r.json()),
    fetch('/api/analytics/entities?'+qs+'&type=PER').then(r=>r.json()),
    fetch('/api/analytics/entities?'+qs+'&type=LOC').then(r=>r.json()),
  ]);
  renderBigrams(bigrams);
  renderTopics(topics);
  renderEntities(entPer,'entity-per-list','PER');
  renderEntities(entLoc,'entity-loc-list','LOC');
}

function renderBigrams(data){
  destroyChart('bigrams');
  const ctx=document.getElementById('chart-bigrams').getContext('2d');
  const top15=data.slice(0,15);
  charts['bigrams']=new Chart(ctx,{
    type:'bar',
    data:{
      labels:top15.map(d=>d.bigram),
      datasets:[{label:'Frequency',data:top15.map(d=>d.total),
        backgroundColor:'rgba(167,139,250,0.6)',borderColor:'rgba(167,139,250,0.9)',
        borderWidth:1,borderRadius:3}]
    },
    options:{indexAxis:'y',responsive:true,maintainAspectRatio:false,
      plugins:{legend:{display:false}},
      scales:{x:{grid:{color:'#1c2a3a'},ticks:{color:'#3d5468'}},
              y:{grid:{display:false},ticks:{color:'#b8ccd8',font:{size:10}}}}}
  });
}

function renderTopics(data){
  destroyChart('topics');
  const ctx=document.getElementById('chart-topics').getContext('2d');
  const TOPIC_COLORS=['#00c8ff','#ff5c35','#00e87a','#ffc340','#a78bfa'];
  charts['topics']=new Chart(ctx,{
    type:'doughnut',
    data:{
      labels:data.map(d=>d.topic_label),
      datasets:[{data:data.map(d=>d.captures),
        backgroundColor:TOPIC_COLORS.slice(0,data.length),
        borderWidth:3,borderColor:'#0d1219'}]
    },
    options:{responsive:true,maintainAspectRatio:false,cutout:'55%',
      plugins:{legend:{position:'right',labels:{color:'#b8ccd8',padding:10,
        usePointStyle:true,font:{size:10}}}}}
  });
}

function renderEntities(data, containerId, type){
  const container=document.getElementById(containerId);
  if(!data.length){
    container.innerHTML='<div class="loading">No entities found yet.</div>';
    return;
  }
  const max=data[0].total;
  const TYPE_COLORS={PER:'var(--accent)',ORG:'var(--yellow)',LOC:'var(--green)',GPE:'var(--green)'};
  container.innerHTML=`<div style="display:flex;flex-direction:column;gap:0.5rem;">
    ${data.slice(0,12).map(e=>{
      const pct=Math.round(e.total/max*100);
      const color=TYPE_COLORS[e.entity_type]||'var(--accent)';
      return`<div style="display:flex;align-items:center;gap:0.75rem;">
        <div style="font-size:0.78rem;color:var(--white);width:140px;flex-shrink:0;
                    white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${e.entity_text}</div>
        <div style="flex:1;height:6px;background:var(--bg);border-radius:3px;overflow:hidden;">
          <div style="height:100%;width:${pct}%;background:${color};border-radius:3px;"></div>
        </div>
        <div style="font-family:var(--mono);font-size:0.65rem;color:var(--muted);width:25px;text-align:right;">${e.total}</div>
      </div>`;
    }).join('')}
  </div>`;
}

loadAll();
loadExtra();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    print(f"Running locally at http://localhost:5000  |  API key: {API_KEY}")
    app.run(debug=True, port=5000)