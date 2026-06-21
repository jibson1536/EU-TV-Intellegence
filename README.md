## Overview

An automated live broadcast capture and NLP analysis platform 
for EU Televisions. The system captures live HLS 
streams from EU Tv channels , transcribes 
audio using OpenAI Whisper, and performs multilingual NLP analysis 
including sentiment analysis, keyword extraction, bigram detection, 
topic modeling (LDA), and named entity recognition (spaCy).

---

## Project Structure

vienna_tv_collector.py  → Automated capture pipeline

flask_app.py            → Web dashboard (Flask)

analyse.py              → NLP analysis pipeline

reports/                → Capstone 1, 2, 3 reports

sql/                    → Database schema scripts

screenshots/            → Dashboard screenshots



## Dashboards

| Dashboard | URL | Type |
|-----------|-----|------|
| Home | http://178.105.49.17/ | Landing |
| Operational | http://178.105.49.17/operational | Operational |
| Analytics | http://178.105.49.17/analytics | Analytical |


## Data Collection

- **Stations:** W24 (Vienna), R9 (Regional Austria), Steiermark TV
- **Schedule:** W24 at 18:30, R9 at 21:00, Steiermark at 23:00
- **Duration:** 40 minutes per session
- **Total corpus:** ~90,000+ words transcribed

## Key Findings

- R9 is the most positive broadcaster (0 negative captures)
- W24 shows balanced sentiment reflecting city news coverage
- Wien mentioned 26 times — most referenced location
- Politik & Gesellschaft dominates topic distribution (52%)
- International coverage present despite regional focus

## How to Run

```bash
# Install dependencies
pip install flask gunicorn faster-whisper transformers
pip install scikit-learn spacy
python3 -m spacy download de_core_news_sm

# Capture TV streams
python3 vienna_tv_collector.py --stations w24 r9 --duration 40

# Run NLP analysis
python3 analyse.py

# Start dashboard
python3 flask_app.py
```
