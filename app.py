"""
AttendX Pro  — v6.0
===================
Architecture
  • Unified QR + Face pipeline: single camera session, QR decoded first,
    face verified on the SAME stream without restarting the camera.
  • Sub-second decision path: frame processing on FRAME_SKIP cadence,
    face_recognition called only after QR is confirmed, confidence gate
    stops the loop as soon as threshold is crossed.
  • All heavy I/O (cloud writes, CSV saves) run on daemon threads.
  • Session-level caches for user data (TTL-based) to avoid repeated
    JSON reads inside the hot capture loop.
  • Admin panel includes live Google Apps Script URL configuration,
    connection test, and credential rotation — no code edits required.
  • Zero emojis in UI copy; professional typography throughout.

Install:
  pip install streamlit opencv-python mediapipe face_recognition \
              qrcode pandas numpy pillow requests
"""

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import json
import os
import io
import time
import threading
import hashlib
import secrets
import logging
import requests
from datetime import datetime, date, timedelta
from functools import lru_cache
from PIL import Image

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("attendx")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AttendX Pro",
    page_icon="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>A</text></svg>",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# RUNTIME CONFIGURATION  (overridable via Admin panel or env vars)
# ─────────────────────────────────────────────────────────────────────────────
CONFIG_FILE       = "attendx_config.json"
USER_DATA_FILE    = "user_data.json"
ATTENDANCE_FILE   = "attendance_log.csv"
HISTORY_FILE      = "login_logout_history.csv"
ADMIN_CREDS_FILE  = "admin_creds.json"

_DEFAULT_CONFIG = {
    "apps_script_url":    os.environ.get("APPS_SCRIPT_URL", ""),
    "face_match_thresh":  0.52,
    "frame_skip":         3,
    "detect_scale":       0.5,
    "qr_scale":           0.75,
    "camera_width":       640,
    "camera_height":      480,
    "face_model":         "hog",
    "qr_timeout_sec":     45,
    "face_timeout_sec":   25,
    "auto_redirect_sec":  2,
    "max_login_attempts": 5,
    "session_lock_min":   15,
    "org_name":           "AttendX Pro",
    "org_subtitle":       "Identity & Attendance Management",
    "allow_duplicate_login": False,
    "require_face_for_logout": True,
}

def load_config() -> dict:
    cfg = _DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE) as f:
                saved = json.load(f)
            cfg.update(saved)
        except Exception:
            pass
    return cfg

def save_config(cfg: dict):
    with open(CONFIG_FILE, "w") as f:
        json.dump(cfg, f, indent=2)

# Singleton config — reloaded only when explicitly saved
@st.cache_resource
def _cfg_store():
    return {"data": load_config(), "dirty": False}

def get_cfg() -> dict:
    return _cfg_store()["data"]

def update_cfg(updates: dict):
    store = _cfg_store()
    store["data"].update(updates)
    save_config(store["data"])

CFG = get_cfg()

# ─────────────────────────────────────────────────────────────────────────────
# ADMIN AUTHENTICATION
# ─────────────────────────────────────────────────────────────────────────────
_DEFAULT_ADMIN_HASH = hashlib.sha256(b"admin123").hexdigest()

def _load_admin_creds() -> dict:
    if os.path.exists(ADMIN_CREDS_FILE):
        try:
            with open(ADMIN_CREDS_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {"password_hash": _DEFAULT_ADMIN_HASH, "fail_count": 0, "locked_until": 0}

def _save_admin_creds(creds: dict):
    with open(ADMIN_CREDS_FILE, "w") as f:
        json.dump(creds, f, indent=2)

def admin_check_password(pw: str) -> bool:
    creds = _load_admin_creds()
    now   = time.time()
    if creds.get("locked_until", 0) > now:
        remaining = int(creds["locked_until"] - now)
        st.error(f"Account locked. Try again in {remaining}s.")
        return False
    h = hashlib.sha256(pw.encode()).hexdigest()
    if h == creds.get("password_hash", _DEFAULT_ADMIN_HASH):
        creds["fail_count"]   = 0
        creds["locked_until"] = 0
        _save_admin_creds(creds)
        return True
    creds["fail_count"] = creds.get("fail_count", 0) + 1
    max_attempts = int(CFG.get("max_login_attempts", 5))
    if creds["fail_count"] >= max_attempts:
        creds["locked_until"] = now + int(CFG.get("session_lock_min", 15)) * 60
        st.error(f"Too many failed attempts. Locked for {CFG.get('session_lock_min',15)} minutes.")
    else:
        remaining = max_attempts - creds["fail_count"]
        st.error(f"Incorrect password. {remaining} attempt(s) remaining.")
    _save_admin_creds(creds)
    return False

def admin_change_password(old_pw: str, new_pw: str) -> bool:
    creds = _load_admin_creds()
    if hashlib.sha256(old_pw.encode()).hexdigest() != creds.get("password_hash", _DEFAULT_ADMIN_HASH):
        return False
    if len(new_pw) < 8:
        return False
    creds["password_hash"] = hashlib.sha256(new_pw.encode()).hexdigest()
    creds["fail_count"]    = 0
    creds["locked_until"]  = 0
    _save_admin_creds(creds)
    return True

# ─────────────────────────────────────────────────────────────────────────────
# GOOGLE APPS SCRIPT CLOUD LAYER
# ─────────────────────────────────────────────────────────────────────────────
def _is_cloud_configured() -> bool:
    url = CFG.get("apps_script_url", "")
    return bool(url) and "YOUR_DEPLOYMENT_ID" not in url and url.startswith("https://")

def _gs_get(action: str, params: dict = None) -> dict | None:
    if not _is_cloud_configured():
        return None
    try:
        p = {"action": action, **(params or {})}
        r = requests.get(CFG["apps_script_url"], params=p, timeout=8)
        r.raise_for_status()
        j = r.json()
        return j.get("data") if j.get("status") == "ok" else None
    except Exception as e:
        log.warning("Cloud GET failed: %s", e)
        return None

def _gs_post(action: str, data: dict) -> dict | None:
    if not _is_cloud_configured():
        return None
    try:
        payload = {"action": action, "data": data}
        r = requests.post(CFG["apps_script_url"], json=payload, timeout=8)
        r.raise_for_status()
        j = r.json()
        return j.get("data") if j.get("status") == "ok" else None
    except Exception as e:
        log.warning("Cloud POST failed: %s", e)
        return None

def _gs_post_async(action: str, data: dict):
    threading.Thread(target=lambda: _gs_post(action, data), daemon=True).start()

@st.cache_resource(show_spinner=False)
def check_cloud_connection() -> bool:
    return _gs_get("ping") is not None

def cloud_test_connection(url: str) -> bool:
    """Live test against a specific URL — not cached."""
    try:
        r = requests.get(url, params={"action": "ping"}, timeout=8)
        r.raise_for_status()
        j = r.json()
        return j.get("status") == "ok"
    except Exception:
        return False

def cloud_save_user(record: dict):
    rec = record.copy()
    if isinstance(rec.get("face_encoding"), np.ndarray):
        rec["face_encoding"] = json.dumps(rec["face_encoding"].tolist())
    elif rec.get("face_encoding") is None:
        rec["face_encoding"] = ""
    _gs_post_async("save_user", rec)

def cloud_delete_user(user_id: str):
    _gs_post_async("delete_user", {"user_id": user_id})

def cloud_load_users() -> dict:
    rows = _gs_get("get_users")
    if not rows:
        return {}
    users = {}
    for row in rows:
        uid = row.get("user_id", "").strip()
        if not uid:
            continue
        rec    = dict(row)
        enc_str = rec.get("face_encoding", "")
        if enc_str and enc_str not in ("None", ""):
            try:
                rec["face_encoding"] = np.array(json.loads(enc_str))
            except Exception:
                rec["face_encoding"] = None
        else:
            rec["face_encoding"] = None
        users[uid] = rec
    return users

def cloud_write_event(doc: dict):
    _gs_post_async("write_event", doc)

def cloud_read_events(user_id: str = None, filter_date: str = None) -> pd.DataFrame:
    params = {}
    if user_id:      params["user_id"] = user_id
    if filter_date:  params["date"]    = filter_date
    rows = _gs_get("get_events", params)
    return pd.DataFrame(rows) if rows else pd.DataFrame()

def cloud_mark_attendance(data: dict):
    _gs_post_async("mark_attendance", data)

def cloud_today_summary() -> pd.DataFrame:
    rows = _gs_get("today_summary")
    return pd.DataFrame(rows) if rows else pd.DataFrame()

def cloud_clear_history():
    _gs_post("clear_history", {})

# ─────────────────────────────────────────────────────────────────────────────
# CSS  — precision dark theme, no emojis, professional typography
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    org = CFG.get("org_name", "AttendX Pro")
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');
    :root{{
      --bg:#08090d; --s1:#0e1018; --s2:#131620; --s3:#191d2a;
      --bd:#1f2438; --bd2:#2a3050;
      --ac:#3b82f6; --ac2:#6366f1; --ac-glow:rgba(59,130,246,.18);
      --gr:#10b981; --re:#ef4444; --am:#f59e0b; --pu:#8b5cf6;
      --t1:#f0f2f8; --t2:#9aa3bf; --t3:#5a637d;
      --rr:10px; --shadow:0 4px 24px rgba(0,0,0,.6);
      --mono:'IBM Plex Mono',monospace; --sans:'IBM Plex Sans',sans-serif;
    }}
    *,*::before,*::after{{box-sizing:border-box;margin:0;padding:0}}
    html,body,[data-testid="stAppViewContainer"]{{
      background:var(--bg)!important;color:var(--t1)!important;
      font-family:var(--sans)!important;
    }}
    [data-testid="stSidebar"]{{
      background:var(--s1)!important;
      border-right:1px solid var(--bd)!important;
    }}
    [data-testid="stSidebar"] *{{color:var(--t1)!important}}
    #MainMenu,footer,header{{visibility:hidden!important}}
    .block-container{{padding:1.8rem 2.2rem!important;max-width:1440px!important}}

    /* ── Typography ── */
    h1,h2,h3,h4{{font-family:var(--sans)!important;letter-spacing:-.025em!important}}
    h1{{font-size:1.9rem!important;font-weight:700!important;color:var(--t1)!important}}
    h2{{font-size:1.25rem!important;font-weight:600!important;color:var(--t1)!important}}
    h3{{font-size:1rem!important;font-weight:600!important;color:var(--t2)!important}}

    /* ── Sidebar nav buttons ── */
    [data-testid="stSidebar"] .stButton>button{{
      background:transparent!important;border:1px solid transparent!important;
      color:var(--t2)!important;font-family:var(--sans)!important;
      font-size:.83rem!important;font-weight:500!important;
      text-align:left!important;padding:.52rem .9rem!important;
      border-radius:8px!important;transition:all .18s ease!important;
      width:100%!important;margin:1px 0!important;letter-spacing:.01em!important;
    }}
    [data-testid="stSidebar"] .stButton>button:hover{{
      color:var(--t1)!important;border-color:var(--bd2)!important;
      background:var(--s3)!important;transform:translateX(3px)!important;
    }}
    [data-testid="stSidebar"] .stButton>button[kind="primary"]{{
      background:var(--ac-glow)!important;border-color:var(--ac)!important;
      color:var(--ac)!important;
    }}

    /* ── Main action buttons ── */
    [data-testid="stMainBlockContainer"] .stButton>button{{
      background:linear-gradient(135deg,var(--ac),var(--ac2))!important;
      color:#fff!important;border:none!important;border-radius:8px!important;
      font-family:var(--sans)!important;font-weight:600!important;
      font-size:.85rem!important;padding:.52rem 1.4rem!important;
      letter-spacing:.025em!important;
      box-shadow:0 2px 12px rgba(59,130,246,.25)!important;
      transition:all .18s ease!important;
    }}
    [data-testid="stMainBlockContainer"] .stButton>button:hover{{
      transform:translateY(-1px)!important;
      box-shadow:0 4px 20px rgba(59,130,246,.4)!important;
      filter:brightness(1.08)!important;
    }}
    [data-testid="stMainBlockContainer"] .stButton>button[kind="secondary"]{{
      background:var(--s2)!important;
      border:1px solid var(--bd)!important;
      color:var(--t2)!important;
      box-shadow:none!important;
    }}

    /* ── Inputs ── */
    .stTextInput>div>div>input,
    .stSelectbox>div>div,
    .stTextArea textarea,
    .stNumberInput>div>div>input{{
      background:var(--s2)!important;border:1px solid var(--bd)!important;
      border-radius:8px!important;color:var(--t1)!important;
      font-family:var(--sans)!important;font-size:.88rem!important;
    }}
    .stTextInput>div>div>input:focus,
    .stTextArea textarea:focus{{
      border-color:var(--ac)!important;
      box-shadow:0 0 0 3px var(--ac-glow)!important;
    }}
    label,.stTextInput label,.stSelectbox label,
    .stTextArea label,.stRadio label,.stNumberInput label{{
      color:var(--t3)!important;font-size:.73rem!important;
      text-transform:uppercase!important;letter-spacing:.08em!important;
      font-weight:600!important;font-family:var(--sans)!important;
    }}
    .stRadio>div{{gap:.5rem!important}}
    .stRadio>div>label{{
      background:var(--s2)!important;border:1px solid var(--bd)!important;
      border-radius:8px!important;padding:.4rem .9rem!important;
      color:var(--t2)!important;transition:all .15s!important;
    }}
    .stRadio>div>label:has(input:checked){{
      border-color:var(--ac)!important;color:var(--ac)!important;
      background:var(--ac-glow)!important;
    }}

    /* ── Metrics ── */
    [data-testid="stMetric"]{{
      background:var(--s1)!important;border:1px solid var(--bd)!important;
      border-radius:var(--rr)!important;padding:1rem 1.1rem!important;
      transition:border-color .2s,transform .2s!important;
    }}
    [data-testid="stMetric"]:hover{{
      border-color:var(--ac)!important;transform:translateY(-1px)!important;
    }}
    [data-testid="stMetricLabel"]>div{{
      color:var(--t3)!important;font-size:.7rem!important;
      text-transform:uppercase!important;letter-spacing:.09em!important;
    }}
    [data-testid="stMetricValue"]>div{{
      color:var(--t1)!important;font-family:var(--mono)!important;
      font-weight:600!important;font-size:1.55rem!important;
    }}

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"]{{
      background:var(--s1)!important;border-radius:10px!important;
      padding:3px!important;border:1px solid var(--bd)!important;gap:1px!important;
    }}
    .stTabs [data-baseweb="tab"]{{
      background:transparent!important;color:var(--t3)!important;
      border-radius:8px!important;font-family:var(--sans)!important;
      font-weight:500!important;font-size:.82rem!important;
      border:none!important;padding:.45rem 1rem!important;
      letter-spacing:.02em!important;transition:all .18s!important;
    }}
    .stTabs [aria-selected="true"]{{
      background:var(--s3)!important;color:var(--t1)!important;
      font-weight:600!important;border:1px solid var(--bd2)!important;
    }}

    /* ── Alerts ── */
    .stAlert{{border-radius:var(--rr)!important;border-left-width:3px!important;font-size:.87rem!important}}
    [data-testid="stInfo"]{{background:rgba(59,130,246,.08)!important;border-color:var(--ac)!important}}
    [data-testid="stSuccess"]{{background:rgba(16,185,129,.08)!important;border-color:var(--gr)!important}}
    [data-testid="stError"]{{background:rgba(239,68,68,.08)!important;border-color:var(--re)!important}}
    [data-testid="stWarning"]{{background:rgba(245,158,11,.08)!important;border-color:var(--am)!important}}

    /* ── DataFrames ── */
    [data-testid="stDataFrame"]{{
      border:1px solid var(--bd)!important;border-radius:var(--rr)!important;overflow:hidden!important;
    }}

    /* ── Progress ── */
    .stProgress>div>div>div{{
      background:linear-gradient(90deg,var(--ac),var(--ac2))!important;border-radius:99px!important;
    }}
    .stProgress>div>div{{background:var(--s2)!important;border-radius:99px!important}}

    /* ── Expander ── */
    .streamlit-expanderHeader{{
      background:var(--s1)!important;border:1px solid var(--bd)!important;
      border-radius:8px!important;color:var(--t1)!important;
      font-size:.87rem!important;font-weight:500!important;
    }}
    .streamlit-expanderContent{{
      background:var(--s2)!important;border:1px solid var(--bd)!important;
      border-top:none!important;border-radius:0 0 8px 8px!important;
    }}

    /* ── Download button ── */
    [data-testid="stDownloadButton"] button{{
      background:var(--s2)!important;border:1px solid var(--bd)!important;
      color:var(--ac)!important;border-radius:8px!important;font-size:.82rem!important;
    }}

    /* ── Divider ── */
    hr{{border-color:var(--bd)!important;margin:1rem 0!important}}

    /* ── Scrollbar ── */
    ::-webkit-scrollbar{{width:4px;height:4px}}
    ::-webkit-scrollbar-track{{background:var(--bg)}}
    ::-webkit-scrollbar-thumb{{background:var(--bd2);border-radius:99px}}
    ::-webkit-scrollbar-thumb:hover{{background:var(--ac)}}

    /* ── Custom components ── */
    .ax-card{{
      background:var(--s1);border:1px solid var(--bd);
      border-radius:var(--rr);padding:1.25rem;
      box-shadow:var(--shadow);transition:border-color .2s,transform .2s;
    }}
    .ax-card:hover{{border-color:var(--bd2);transform:translateY(-1px)}}
    .ax-card-accent{{border-left:3px solid var(--ac)}}

    .ax-step-bar{{
      display:flex;align-items:center;gap:0;
      background:var(--s1);border:1px solid var(--bd);
      border-radius:10px;padding:.65rem 1.2rem;margin-bottom:1.4rem;
    }}
    .ax-step{{display:flex;align-items:center;gap:.45rem;font-size:.8rem;font-weight:500;color:var(--t3)}}
    .ax-step.active{{color:var(--ac);font-weight:600}}
    .ax-step.done{{color:var(--gr)}}
    .ax-dot{{
      width:26px;height:26px;border-radius:50%;display:flex;align-items:center;
      justify-content:center;font-size:.7rem;font-weight:700;
      background:var(--s2);border:2px solid var(--bd);font-family:var(--mono);
    }}
    .ax-dot.active{{background:var(--ac);border-color:var(--ac);color:#fff}}
    .ax-dot.done{{background:var(--gr);border-color:var(--gr);color:#fff}}
    .ax-connector{{flex:1;height:1px;background:var(--bd);margin:0 .5rem}}

    .ax-badge{{
      display:inline-block;padding:2px 9px;border-radius:99px;
      font-size:.68rem;font-weight:700;letter-spacing:.05em;font-family:var(--mono);
    }}
    .ax-gr{{background:rgba(16,185,129,.12);color:var(--gr);border:1px solid rgba(16,185,129,.25)}}
    .ax-re{{background:rgba(239,68,68,.12);color:var(--re);border:1px solid rgba(239,68,68,.25)}}
    .ax-am{{background:rgba(245,158,11,.12);color:var(--am);border:1px solid rgba(245,158,11,.25)}}
    .ax-ac{{background:rgba(59,130,246,.12);color:var(--ac);border:1px solid rgba(59,130,246,.25)}}
    .ax-pu{{background:rgba(139,92,246,.12);color:var(--pu);border:1px solid rgba(139,92,246,.25)}}

    .brand-name{{
      font-family:var(--mono);font-size:1.15rem;font-weight:700;
      color:var(--t1);letter-spacing:-.01em;
    }}
    .brand-sub{{font-size:.68rem;color:var(--t3);letter-spacing:.09em;text-transform:uppercase;margin-top:1px}}

    .nav-label{{
      font-size:.63rem;text-transform:uppercase;letter-spacing:.12em;
      color:var(--t3);font-weight:700;padding:.7rem .4rem .25rem;
    }}

    .cloud-on{{background:rgba(16,185,129,.1);color:var(--gr);
      border:1px solid rgba(16,185,129,.25);border-radius:99px;
      padding:3px 11px;font-size:.68rem;font-weight:700;font-family:var(--mono);
      display:inline-block;
    }}
    .cloud-off{{background:rgba(245,158,11,.1);color:var(--am);
      border:1px solid rgba(245,158,11,.25);border-radius:99px;
      padding:3px 11px;font-size:.68rem;font-weight:700;font-family:var(--mono);
      display:inline-block;
    }}

    .page-header{{margin-bottom:1.4rem}}
    .page-title{{
      font-size:1.65rem;font-weight:700;color:var(--t1);
      font-family:var(--sans);letter-spacing:-.03em;line-height:1.2;
    }}
    .page-sub{{font-size:.85rem;color:var(--t3);margin-top:.3rem;font-weight:400}}

    .verify-box{{
      background:var(--s1);border:1px solid var(--bd);border-radius:var(--rr);
      padding:1.1rem 1.3rem;margin-bottom:.8rem;
    }}
    .verify-label{{font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;color:var(--t3);font-weight:600}}
    .verify-value{{font-size:.95rem;color:var(--t1);font-weight:600;margin-top:.15rem}}

    .stat-row{{display:flex;gap:1px;background:var(--bd);border-radius:10px;overflow:hidden;margin:.8rem 0}}
    .stat-cell{{flex:1;background:var(--s1);padding:.75rem 1rem;text-align:center}}
    .stat-num{{font-family:var(--mono);font-size:1.3rem;font-weight:600;color:var(--t1)}}
    .stat-lbl{{font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;color:var(--t3);font-weight:600;margin-top:2px}}

    .timeline-row{{
      background:var(--s2);border:1px solid var(--bd);border-radius:8px;
      padding:.55rem .9rem;margin:3px 0;font-size:.8rem;
      display:flex;align-items:center;gap:.7rem;
    }}
    .tl-dot{{width:8px;height:8px;border-radius:50%;flex-shrink:0}}
    .tl-dot-gr{{background:var(--gr)}}
    .tl-dot-ac{{background:var(--ac)}}

    .conf-bar-wrap{{background:var(--s2);border-radius:99px;height:6px;overflow:hidden;margin:.3rem 0}}
    .conf-bar-fill{{height:6px;border-radius:99px;background:linear-gradient(90deg,var(--ac),var(--gr));transition:width .4s ease}}

    .dir-row{{
      background:var(--s1);border:1px solid var(--bd);border-radius:8px;
      padding:.6rem 1rem;margin:3px 0;display:flex;align-items:center;
      gap:1rem;font-size:.82rem;transition:border-color .15s;
    }}
    .dir-row:hover{{border-color:var(--bd2)}}
    .dir-uid{{font-family:var(--mono);color:var(--ac);font-weight:600;min-width:6rem}}
    .dir-name{{color:var(--t1);font-weight:500;flex:1}}
    .dir-dept{{color:var(--t3);font-size:.75rem;min-width:8rem}}
    </style>
    """, unsafe_allow_html=True)

inject_css()

# ─────────────────────────────────────────────────────────────────────────────
# ROLE OPTIONS
# ─────────────────────────────────────────────────────────────────────────────
ROLE_OPTIONS = [
    "Select Role",
    "Software Engineer","Senior Engineer","Lead Engineer","Engineering Manager",
    "Product Manager","Project Manager",
    "Data Analyst","Data Scientist","ML Engineer",
    "UI/UX Designer","Graphic Designer",
    "HR Manager","HR Executive","Recruiter",
    "Finance Manager","Accountant",
    "Sales Executive","Sales Manager","Business Development",
    "Marketing Manager","Content Writer",
    "DevOps Engineer","System Administrator","Network Engineer",
    "QA Engineer","Security Analyst",
    "Operations Manager","Team Lead",
    "CEO","CTO","CFO","COO","Director","VP",
    "Intern","Contractor","Consultant","Other",
]

DEPT_SUGGESTIONS = [
    "Engineering","Product","Design","Data Science","Human Resources",
    "Finance","Sales","Marketing","Operations","Legal","Security","IT Infrastructure",
]

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
def _init_session():
    defaults = {
        "page":            "scanner",
        "admin_auth":      False,
        "scanned_user":    None,
        "face_verified":   False,
        "confidence":      0.0,
        "attendance_done": False,
        "last_event":      None,      # "login" | "logout"
        "error_msg":       "",
        "success_msg":     "",
        "redirect_at":     None,
        # User data TTL cache
        "_users_cache":    None,
        "_users_ts":       0.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_session()

# ─────────────────────────────────────────────────────────────────────────────
# USER DATA — TTL-cached to avoid repeated JSON reads during camera loops
# ─────────────────────────────────────────────────────────────────────────────
_USER_CACHE_TTL = 8.0  # seconds

def load_user_data(force: bool = False) -> dict:
    now = time.time()
    if (not force
            and st.session_state.get("_users_cache") is not None
            and (now - st.session_state["_users_ts"]) < _USER_CACHE_TTL):
        return st.session_state["_users_cache"]
    if not os.path.exists(USER_DATA_FILE):
        st.session_state["_users_cache"] = {}
        st.session_state["_users_ts"]    = now
        return {}
    try:
        with open(USER_DATA_FILE) as f:
            raw = json.load(f)
    except Exception:
        return {}
    users = {}
    for uid, info in raw.items():
        info = info.copy()
        enc  = info.get("face_encoding")
        if enc:
            try:
                info["face_encoding"] = np.array(enc)
            except Exception:
                info["face_encoding"] = None
        users[uid] = info
    st.session_state["_users_cache"] = users
    st.session_state["_users_ts"]    = now
    return users

def save_user_data(users: dict):
    ser = {}
    for uid, info in users.items():
        rec = info.copy()
        if isinstance(rec.get("face_encoding"), np.ndarray):
            rec["face_encoding"] = rec["face_encoding"].tolist()
        ser[uid] = rec
    with open(USER_DATA_FILE, "w") as f:
        json.dump(ser, f, indent=2)
    # Bust cache
    st.session_state["_users_cache"] = None

def load_attendance() -> pd.DataFrame:
    cols = ["user_id","name","date","login_time","logout_time"]
    if not os.path.exists(ATTENDANCE_FILE):
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(ATTENDANCE_FILE, dtype=str)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df

def save_attendance(df: pd.DataFrame):
    df.to_csv(ATTENDANCE_FILE, index=False)

def load_history() -> pd.DataFrame:
    cols = ["event_id","user_id","name","role","department",
            "date","time","event_type","confidence_pct","duration_since_login"]
    if not os.path.exists(HISTORY_FILE):
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(HISTORY_FILE, dtype=str)
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df

def save_history(df: pd.DataFrame):
    df.to_csv(HISTORY_FILE, index=False)

# ─────────────────────────────────────────────────────────────────────────────
# ATTENDANCE LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def _build_event_doc(user_id, name, role, department,
                     event_type, confidence, now, today, duration="") -> dict:
    return {
        "event_id":             f"{user_id}_{now.strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(3)}",
        "user_id":              user_id,
        "name":                 name,
        "role":                 role,
        "department":           department,
        "date":                 today,
        "time":                 now.strftime("%H:%M:%S"),
        "event_type":           event_type,
        "confidence_pct":       str(round(confidence, 1)),
        "duration_since_login": duration,
        "timestamp_epoch":      str(now.timestamp()),
    }

def _calc_duration(login_time_str: str, now: datetime) -> str:
    try:
        login_dt = datetime.strptime(login_time_str, "%H:%M:%S")
        login_dt = now.replace(hour=login_dt.hour, minute=login_dt.minute, second=login_dt.second)
        secs     = max(0, int((now - login_dt).total_seconds()))
        h, rem   = divmod(secs, 3600)
        m, s     = divmod(rem, 60)
        if h:     return f"{h}h {m}m"
        if m:     return f"{m}m {s}s"
        return f"{s}s"
    except Exception:
        return ""

def append_history_event(user_id, name, role, department, event_type, confidence):
    df    = load_history()
    now   = datetime.now()
    today = now.strftime("%Y-%m-%d")
    duration = ""
    if event_type == "LOGOUT":
        logins = df[(df["user_id"] == user_id) &
                    (df["date"] == today) &
                    (df["event_type"] == "LOGIN")]
        if not logins.empty:
            duration = _calc_duration(logins.iloc[-1]["time"], now)

    doc = _build_event_doc(user_id, name, role, department,
                           event_type, confidence, now, today, duration)
    cols = ["event_id","user_id","name","role","department",
            "date","time","event_type","confidence_pct","duration_since_login"]
    row  = pd.DataFrame([{c: doc.get(c, "") for c in cols}])
    df   = pd.concat([df, row], ignore_index=True)
    # Local write on background thread to avoid blocking
    threading.Thread(target=save_history, args=(df,), daemon=True).start()
    cloud_write_event(doc)

def mark_attendance(user_id, name, role, department, confidence) -> str:
    today   = date.today().strftime("%Y-%m-%d")
    now_str = datetime.now().strftime("%H:%M:%S")
    df      = load_attendance()
    mask    = (df["user_id"] == user_id) & (df["date"] == today)
    existing = df[mask]

    if existing.empty:
        # Duplicate login guard
        if not CFG.get("allow_duplicate_login", False):
            pass  # first login — always allowed
        new_row = pd.DataFrame([{
            "user_id": user_id, "name": name, "date": today,
            "login_time": now_str, "logout_time": ""
        }])
        df = pd.concat([df, new_row], ignore_index=True)
        threading.Thread(target=save_attendance, args=(df,), daemon=True).start()
        append_history_event(user_id, name, role, department, "LOGIN", confidence)
        cloud_mark_attendance({"user_id": user_id, "name": name,
                               "date": today, "login_time": now_str})
        return "login"

    idx = existing.index[-1]
    if not df.at[idx, "logout_time"] or pd.isna(df.at[idx, "logout_time"]):
        df.at[idx, "logout_time"] = now_str
        threading.Thread(target=save_attendance, args=(df,), daemon=True).start()
        append_history_event(user_id, name, role, department, "LOGOUT", confidence)
        cloud_mark_attendance({"user_id": user_id, "name": name,
                               "date": today, "logout_time": now_str})
        return "logout"

    # Already fully logged out — treat as new login
    new_row = pd.DataFrame([{
        "user_id": user_id, "name": name, "date": today,
        "login_time": now_str, "logout_time": ""
    }])
    df = pd.concat([df, new_row], ignore_index=True)
    threading.Thread(target=save_attendance, args=(df,), daemon=True).start()
    append_history_event(user_id, name, role, department, "LOGIN", confidence)
    cloud_mark_attendance({"user_id": user_id, "name": name,
                           "date": today, "login_time": now_str})
    return "login"

def today_summary() -> pd.DataFrame:
    today = date.today().strftime("%Y-%m-%d")
    df    = load_attendance()
    return df[df["date"] == today].reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# QR HELPERS
# ─────────────────────────────────────────────────────────────────────────────
import qrcode

def generate_qr(user_id: str, name: str, department: str) -> Image.Image:
    qr = qrcode.QRCode(version=1, box_size=8, border=4,
                       error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(f"{user_id}|{name}|{department}")
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").convert("RGB")

_qr_detector = cv2.QRCodeDetector()

def decode_qr_from_frame(frame: np.ndarray):
    """Returns (qr_string|None, annotated_frame).
    Resizes to QR_SCALE for speed, upscales coordinates back."""
    qs   = float(CFG.get("qr_scale", 0.75))
    small = cv2.resize(frame, None, fx=qs, fy=qs, interpolation=cv2.INTER_LINEAR)
    data, pts, _ = _qr_detector.detectAndDecode(small)
    ann = frame.copy()
    if pts is not None:
        pts_up = (pts / qs).astype(int)
        cv2.polylines(ann, [pts_up[0]], True, (59, 130, 246), 2)
    return (data.strip() if data else None), ann

def parse_qr_data(raw: str) -> dict | None:
    parts = raw.split("|")
    if len(parts) == 3:
        return {"user_id": parts[0].strip(),
                "name":    parts[1].strip(),
                "department": parts[2].strip()}
    return None

# ─────────────────────────────────────────────────────────────────────────────
# FACE RECOGNITION HELPERS
# ─────────────────────────────────────────────────────────────────────────────
try:
    import face_recognition as _fr
    _FR_AVAILABLE = True
except ImportError:
    _FR_AVAILABLE = False

def get_face_encoding(frame_rgb: np.ndarray) -> np.ndarray | None:
    if not _FR_AVAILABLE:
        return None
    ds   = float(CFG.get("detect_scale", 0.5))
    small = cv2.resize(frame_rgb, None, fx=ds, fy=ds, interpolation=cv2.INTER_LINEAR)
    locs  = _fr.face_locations(small, model=CFG.get("face_model", "hog"))
    # Scale locations back to original resolution
    scaled = [(int(t/ds), int(r/ds), int(b/ds), int(l/ds)) for t, r, b, l in locs]
    encs   = _fr.face_encodings(frame_rgb, scaled)
    return encs[0] if encs else None

def compare_faces(stored: np.ndarray, live: np.ndarray) -> tuple[bool, float]:
    if not _FR_AVAILABLE:
        return False, 0.0
    dist  = _fr.face_distance([stored], live)[0]
    conf  = round((1.0 - float(dist)) * 100.0, 1)
    thresh = float(CFG.get("face_match_thresh", 0.52))
    return float(dist) < thresh, conf

# Mediapipe for bounding boxes (lightweight, no dependency on face_recognition)
_mp_fd = None

def draw_face_boxes(frame: np.ndarray) -> np.ndarray:
    global _mp_fd
    try:
        import mediapipe as mp
        if _mp_fd is None:
            _mp_fd = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=0.5)
        ann   = frame.copy()
        h, w  = frame.shape[:2]
        res   = _mp_fd.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.detections:
            for d in res.detections:
                bb = d.location_data.relative_bounding_box
                x1, y1 = max(0, int(bb.xmin * w)),              max(0, int(bb.ymin * h))
                x2, y2 = min(w, int((bb.xmin + bb.width) * w)), min(h, int((bb.ymin + bb.height) * h))
                cv2.rectangle(ann, (x1, y1), (x2, y2), (59, 130, 246), 2)
                # Corner accents
                sz = 12
                for cx, cy, dx, dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
                    cv2.line(ann, (cx, cy), (cx + dx*sz, cy), (99, 179, 237), 2)
                    cv2.line(ann, (cx, cy), (cx, cy + dy*sz), (99, 179, 237), 2)
        return ann
    except ImportError:
        return frame

def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  int(CFG.get("camera_width",  640)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(CFG.get("camera_height", 480)))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FPS, 30)
    return cap

# ─────────────────────────────────────────────────────────────────────────────
# UNIFIED SCANNER  — QR + Face in one camera session
# This is the core performance innovation: start camera once, decode QR,
# then immediately continue on the same stream for face verification.
# ─────────────────────────────────────────────────────────────────────────────
def run_unified_scanner():
    """
    Single camera lifecycle:
      Phase 1 — QR detection (up to qr_timeout_sec)
      Phase 2 — Face verification (up to face_timeout_sec)
    Returns (user_info_dict | None, event_type | None)
    """
    QR_TIMEOUT   = int(CFG.get("qr_timeout_sec",  45))
    FACE_TIMEOUT = int(CFG.get("face_timeout_sec", 25))
    FRAME_SKIP   = int(CFG.get("frame_skip", 3))

    users = load_user_data()

    # ── Layout ──
    col_cam, col_info = st.columns([3, 1], gap="large")
    with col_cam:
        st.markdown(
            '<div style="font-size:.75rem;color:var(--t3);text-transform:uppercase;'
            'letter-spacing:.09em;font-weight:600;margin-bottom:.4rem">'
            'Live Feed</div>', unsafe_allow_html=True)
        frame_ph  = st.empty()
        status_ph = st.empty()
        prog_ph   = st.empty()

    with col_info:
        info_ph   = st.empty()

    cap = open_camera()
    if not cap.isOpened():
        st.error("Camera unavailable. Check device connection.")
        return None, None

    # ── PHASE 1: QR Detection ──
    _render_phase_label(info_ph, "phase1", users)
    detected_qr = None
    t0           = time.time()
    frame_n      = 0
    prev_status  = ""

    while (time.time() - t0) < QR_TIMEOUT:
        ret, frame = cap.read()
        if not ret:
            break
        frame_n += 1

        qr_data, annotated = decode_qr_from_frame(frame)
        # Show frame every tick (cheap — just display)
        frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                       channels="RGB", width="stretch")

        if qr_data:
            parsed = parse_qr_data(qr_data)
            if parsed and parsed["user_id"] in users:
                detected_qr = parsed
                status_ph.success(f"QR verified — {parsed['name']}  ({parsed['user_id']})")
                break
            elif parsed:
                new_s = f"Unknown ID: {parsed['user_id']}"
                if new_s != prev_status:
                    status_ph.error(new_s); prev_status = new_s
            else:
                new_s = "Invalid QR format"
                if new_s != prev_status:
                    status_ph.warning(new_s); prev_status = new_s
        else:
            elapsed = int(time.time() - t0)
            pct     = min(int(elapsed / QR_TIMEOUT * 100), 98)
            prog_ph.progress(pct, text=f"Scanning for QR code  {elapsed}s / {QR_TIMEOUT}s")

    if not detected_qr:
        cap.release()
        status_ph.error("QR scan timed out. No valid code detected.")
        return None, None

    # ── PHASE 2: Face Verification (same camera, no restart) ──
    user_info  = users[detected_qr["user_id"]]
    stored_enc = user_info.get("face_encoding")

    if stored_enc is None:
        cap.release()
        status_ph.error(f"No face enrolled for {detected_qr['name']}. Register face in Admin panel.")
        return None, None

    _render_phase_label(info_ph, "phase2", users, detected_qr, user_info)
    status_ph.info("QR verified. Position face in frame...")
    time.sleep(0.3)

    match_found = False
    confidence  = 0.0
    t1          = time.time()
    frame_n     = 0

    while (time.time() - t1) < FACE_TIMEOUT:
        ret, frame = cap.read()
        if not ret:
            break
        frame_n += 1

        annotated = draw_face_boxes(frame)
        frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                       channels="RGB", width="stretch")

        elapsed = int(time.time() - t1)
        prog_ph.progress(min(int(elapsed / FACE_TIMEOUT * 100), 98),
                         text=f"Face verification  {elapsed}s / {FACE_TIMEOUT}s")

        if frame_n % FRAME_SKIP == 0:
            live_enc = get_face_encoding(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if live_enc is not None:
                matched, confidence = compare_faces(stored_enc, live_enc)
                if matched:
                    status_ph.success(
                        f"Identity confirmed — {detected_qr['name']}  "
                        f"({confidence}% confidence)"
                    )
                    match_found = True
                    time.sleep(0.5)
                    break
                else:
                    status_ph.warning(
                        f"Face detected — verifying...  ({confidence}%)"
                    )

    cap.release()
    prog_ph.empty()

    if not match_found:
        status_ph.error(
            f"Face verification failed after {FACE_TIMEOUT}s. "
            f"Last confidence: {confidence}%"
        )
        return None, None

    # ── Mark attendance ──
    event = mark_attendance(
        detected_qr["user_id"], detected_qr["name"],
        user_info.get("role", ""), detected_qr["department"],
        confidence
    )
    return {**detected_qr, **user_info, "confidence": confidence}, event


def _render_phase_label(placeholder, phase, users,
                        qr_data=None, user_info=None):
    total = len(users)
    if phase == "phase1":
        placeholder.markdown(f"""
        <div class="ax-card" style="margin-bottom:.6rem">
          <div style="font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--t3);font-weight:700;margin-bottom:.6rem">Scan Status</div>
          <div style="font-size:.82rem;color:var(--t2);line-height:1.7">
            Hold your QR card in front of the camera.<br>
            Ensure consistent lighting for best results.
          </div>
          <div style="margin-top:.8rem;padding-top:.8rem;border-top:1px solid var(--bd)">
            <div style="font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;
                 color:var(--t3);font-weight:700">Registered Users</div>
            <div style="font-family:var(--mono);font-size:1.3rem;
                 font-weight:600;color:var(--t1);margin-top:.2rem">{total}</div>
          </div>
        </div>""", unsafe_allow_html=True)
    else:
        role = user_info.get("role", "—") if user_info else "—"
        dept = qr_data.get("department", "—") if qr_data else "—"
        name = qr_data.get("name", "—") if qr_data else "—"
        uid  = qr_data.get("user_id", "—") if qr_data else "—"
        placeholder.markdown(f"""
        <div class="ax-card" style="margin-bottom:.6rem">
          <div style="font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--gr);font-weight:700;margin-bottom:.6rem">QR Verified</div>
          <div class="verify-label">Employee</div>
          <div class="verify-value">{name}</div>
          <div class="verify-label" style="margin-top:.5rem">ID</div>
          <div style="font-family:var(--mono);color:var(--ac);font-size:.88rem;
               font-weight:600">{uid}</div>
          <div class="verify-label" style="margin-top:.5rem">Role</div>
          <div class="verify-value" style="font-size:.88rem">{role}</div>
          <div class="verify-label" style="margin-top:.5rem">Department</div>
          <div class="verify-value" style="font-size:.88rem">{dept}</div>
          <div style="margin-top:.8rem;padding-top:.8rem;border-top:1px solid var(--bd)">
            <div style="font-size:.68rem;text-transform:uppercase;letter-spacing:.09em;
                 color:var(--am);font-weight:700">Phase 2 — Face Verification</div>
            <div style="font-size:.78rem;color:var(--t3);margin-top:.25rem">
              Look directly into the camera
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
def go_to(page: str):
    st.session_state.page            = page
    st.session_state.error_msg       = ""
    st.session_state.success_msg     = ""
    st.session_state.attendance_done = False
    if page == "scanner":
        st.session_state.scanned_user  = None
        st.session_state.face_verified = False
        st.session_state.confidence    = 0.0
        st.session_state.last_event    = None

# ─────────────────────────────────────────────────────────────────────────────
# STEP INDICATOR
# ─────────────────────────────────────────────────────────────────────────────
def render_steps(current: int):
    steps = [("01","QR Scan"), ("02","Face Verify"), ("03","Attendance")]
    html  = '<div class="ax-step-bar">'
    for i, (num, label) in enumerate(steps, 1):
        cls = "done" if i < current else ("active" if i == current else "")
        dot = "+" if i < current else num
        html += (f'<div class="ax-step {cls}">'
                 f'<div class="ax-dot {cls}">{dot}</div>'
                 f'<span>{label}</span></div>')
        if i < len(steps):
            html += '<div class="ax-connector"></div>'
    st.markdown(html + "</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
def render_sidebar():
    cloud_ok  = check_cloud_connection()
    cloud_tag = ('<span class="cloud-on">CLOUD CONNECTED</span>'
                 if cloud_ok else
                 '<span class="cloud-off">LOCAL ONLY</span>')
    org_name = CFG.get("org_name", "AttendX Pro")
    org_sub  = CFG.get("org_subtitle", "Identity & Attendance")

    with st.sidebar:
        st.markdown(f"""
        <div style="padding:.4rem .2rem .9rem">
          <div class="brand-name">{org_name}</div>
          <div class="brand-sub">{org_sub}</div>
          <div style="margin-top:.55rem">{cloud_tag}</div>
        </div>""", unsafe_allow_html=True)

        page = st.session_state.page

        st.markdown('<div class="nav-label">Check-In System</div>', unsafe_allow_html=True)
        if st.button("Unified Scanner",    use_container_width=True,
                     type="primary" if page == "scanner" else "secondary"):
            go_to("scanner"); st.rerun()

        st.markdown('<div class="nav-label">Reports</div>', unsafe_allow_html=True)
        if st.button("Attendance Log",     use_container_width=True,
                     type="primary" if page == "attendance" else "secondary"):
            go_to("attendance"); st.rerun()
        if st.button("Event History",      use_container_width=True,
                     type="primary" if page == "history" else "secondary"):
            go_to("history"); st.rerun()

        st.markdown('<div class="nav-label">Administration</div>', unsafe_allow_html=True)
        if st.button("Admin Panel",        use_container_width=True,
                     type="primary" if page == "admin" else "secondary"):
            go_to("admin"); st.rerun()

        st.markdown("---")
        st.markdown('<div class="nav-label">Today\'s Snapshot</div>', unsafe_allow_html=True)
        df_today = today_summary()
        users    = load_user_data()
        c1, c2   = st.columns(2)
        c1.metric("Present",    len(df_today))
        c2.metric("Registered", len(users))

        if not df_today.empty:
            for _, row in df_today.head(8).iterrows():
                logout  = row.get("logout_time", "") or ""
                dot_cls = "tl-dot-ac" if logout else "tl-dot-gr"
                st.markdown(f"""
                <div class="timeline-row">
                  <div class="tl-dot {dot_cls}"></div>
                  <div>
                    <div style="font-weight:600;font-size:.78rem;color:var(--t1)">{row['name']}</div>
                    <div style="font-size:.7rem;color:var(--t3)">
                      In: {row['login_time']} &nbsp; Out: {logout or '—'}
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<p style="color:var(--t3);font-size:.77rem">No entries today.</p>',
                        unsafe_allow_html=True)

        st.markdown("---")
        st.markdown(f"""
        <div style="font-size:.72rem;color:var(--t3);font-family:var(--mono);line-height:1.8">
          {datetime.now().strftime('%H:%M:%S')} &nbsp; {date.today().strftime('%d %b %Y')}
        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: UNIFIED SCANNER
# ─────────────────────────────────────────────────────────────────────────────
def page_scanner():
    render_steps(1)
    st.markdown("""
    <div class="page-header">
      <div class="page-title">Attendance Scanner</div>
      <div class="page-sub">QR code and face verification processed in a single camera session</div>
    </div>""", unsafe_allow_html=True)

    if st.session_state.get("attendance_done") and st.session_state.get("scanned_user"):
        _render_success_card()
        redirect_delay = int(CFG.get("auto_redirect_sec", 2))
        if st.session_state.get("redirect_at") is None:
            st.session_state["redirect_at"] = time.time() + redirect_delay
        if time.time() >= st.session_state.get("redirect_at", 9e18):
            go_to("scanner"); st.rerun()
        if st.button("Scan Next Employee", use_container_width=False):
            go_to("scanner"); st.rerun()
        return

    render_steps(1)
    result, event = run_unified_scanner()

    if result and event:
        st.session_state.scanned_user  = result
        st.session_state.face_verified = True
        st.session_state.confidence    = result.get("confidence", 0.0)
        st.session_state.attendance_done = True
        st.session_state.last_event    = event
        st.session_state.redirect_at   = None
        st.rerun()

def _render_success_card():
    render_steps(3)
    user  = st.session_state.scanned_user
    event = st.session_state.last_event
    conf  = st.session_state.confidence
    now   = datetime.now().strftime("%H:%M:%S")
    ev_label = "LOGIN" if event == "login" else "LOGOUT"
    ev_color = "var(--gr)" if event == "login" else "var(--ac)"
    badge_cls = "ax-gr" if event == "login" else "ax-ac"

    st.markdown(f"""
    <div class="ax-card ax-card-accent" style="max-width:520px;margin:0 auto 1rem">
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:1rem">
        <div style="font-size:.75rem;text-transform:uppercase;letter-spacing:.1em;
             color:var(--t3);font-weight:700">Attendance Recorded</div>
        <span class="ax-badge {badge_cls}">{ev_label}</span>
      </div>
      <div style="font-size:1.4rem;font-weight:700;color:var(--t1);
           font-family:var(--sans);letter-spacing:-.02em">{user.get('name','—')}</div>
      <div style="font-family:var(--mono);color:var(--ac);font-size:.83rem;
           margin:.2rem 0 .8rem">{user.get('user_id','—')}</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:.6rem;margin-bottom:.9rem">
        <div>
          <div style="font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--t3);font-weight:700">Role</div>
          <div style="color:var(--t2);font-size:.84rem;margin-top:.1rem">
               {user.get('role','—')}</div>
        </div>
        <div>
          <div style="font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--t3);font-weight:700">Department</div>
          <div style="color:var(--t2);font-size:.84rem;margin-top:.1rem">
               {user.get('department','—')}</div>
        </div>
        <div>
          <div style="font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--t3);font-weight:700">Time</div>
          <div style="font-family:var(--mono);color:var(--t1);font-size:.84rem;
               margin-top:.1rem">{now}</div>
        </div>
        <div>
          <div style="font-size:.65rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--t3);font-weight:700">Confidence</div>
          <div style="font-family:var(--mono);color:{ev_color};font-size:.84rem;
               margin-top:.1rem">{conf:.1f}%</div>
        </div>
      </div>
      <div class="conf-bar-wrap">
        <div class="conf-bar-fill" style="width:{min(conf,100):.0f}%"></div>
      </div>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ATTENDANCE LOG
# ─────────────────────────────────────────────────────────────────────────────
def page_attendance():
    st.markdown("""
    <div class="page-header">
      <div class="page-title">Attendance Log</div>
      <div class="page-sub">Daily login and logout records</div>
    </div>""", unsafe_allow_html=True)

    df = load_attendance()
    today = date.today().strftime("%Y-%m-%d")

    # ── Summary metrics ──
    all_today = df[df["date"] == today]
    present  = len(all_today[all_today["logout_time"].isna() | (all_today["logout_time"] == "")])
    completed = len(all_today[all_today["logout_time"].notna() & (all_today["logout_time"] != "")])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Today — Present",    present)
    m2.metric("Today — Completed",  completed)
    m3.metric("Today — Total",       len(all_today))
    m4.metric("All Time — Records",  len(df))

    st.markdown("---")

    if df.empty:
        st.info("No attendance records yet."); return

    c1, c2 = st.columns([1, 3])
    with c1:
        view_mode = st.radio("Period", ["Today", "This Week", "All Time"], index=0)
    with c2:
        users  = load_user_data()
        uid_opts = ["All Employees"] + sorted(df["user_id"].unique().tolist())
        sel_uid  = st.selectbox("Filter by Employee", uid_opts,
                                format_func=lambda x: x if x == "All Employees"
                                else f"{x}  {users.get(x, {}).get('name', '')}")

    filtered = df.copy()
    if view_mode == "Today":
        filtered = filtered[filtered["date"] == today]
    elif view_mode == "This Week":
        week_start = (date.today() - timedelta(days=date.today().weekday())).strftime("%Y-%m-%d")
        filtered   = filtered[filtered["date"] >= week_start]
    if sel_uid != "All Employees":
        filtered = filtered[filtered["user_id"] == sel_uid]

    filtered = filtered.sort_values("date", ascending=False).reset_index(drop=True)

    display = filtered.copy()
    display.columns = [c.replace("_", " ").title() for c in display.columns]
    st.dataframe(display, use_container_width=True, hide_index=True, height=400)

    buf = io.BytesIO()
    filtered.to_csv(buf, index=False); buf.seek(0)
    st.download_button("Download CSV", data=buf,
                       file_name=f"attendance_{datetime.now().strftime('%Y%m%d')}.csv",
                       mime="text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: EVENT HISTORY
# ─────────────────────────────────────────────────────────────────────────────
def page_history():
    st.markdown("""
    <div class="page-header">
      <div class="page-title">Event History</div>
      <div class="page-sub">Full login and logout event log with biometric confidence scores</div>
    </div>""", unsafe_allow_html=True)

    tab_local, tab_cloud = st.tabs(["Local Records", "Google Sheets (Cloud)"])

    with tab_local:
        df    = load_history()
        users = load_user_data()
        if df.empty:
            st.info("No history recorded yet.")
        else:
            _render_history_table(df, users, key_prefix="local")

    with tab_cloud:
        cloud_ok = check_cloud_connection()
        if not cloud_ok:
            st.warning("Google Sheets not connected. Configure the Apps Script URL in Admin > Cloud Configuration.")
        else:
            with st.spinner("Fetching cloud records..."):
                cdf = cloud_read_events()
            if cdf.empty:
                st.info("No cloud records found.")
            else:
                _render_history_table(cdf, load_user_data(), key_prefix="cloud")

def _render_history_table(df: pd.DataFrame, users: dict, key_prefix: str = ""):
    # ── Filters ──
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        u_opts   = ["All"] + sorted(df["user_id"].unique().tolist())
        sel_user = st.selectbox("Employee", u_opts,
                                format_func=lambda x: x if x == "All"
                                else f"{x} — {users.get(x, {}).get('name', x)}",
                                key=f"{key_prefix}_u")
    with f2:
        d_opts   = ["All"] + sorted(df["date"].unique().tolist(), reverse=True)
        sel_date = st.selectbox("Date", d_opts, key=f"{key_prefix}_d")
    with f3:
        sel_ev   = st.selectbox("Event", ["All", "LOGIN", "LOGOUT"],
                                key=f"{key_prefix}_ev")
    with f4:
        r_opts   = ["All"] + (sorted(df["role"].dropna().unique().tolist())
                              if "role" in df.columns else [])
        sel_role = st.selectbox("Role", r_opts, key=f"{key_prefix}_r")

    flt = df.copy()
    if sel_user != "All":  flt = flt[flt["user_id"]   == sel_user]
    if sel_date != "All":  flt = flt[flt["date"]       == sel_date]
    if sel_ev   != "All":  flt = flt[flt["event_type"] == sel_ev]
    if sel_role != "All" and "role" in flt.columns:
        flt = flt[flt["role"] == sel_role]
    flt = flt.sort_values(["date", "time"], ascending=[False, False]).reset_index(drop=True)

    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Logins",       len(flt[flt["event_type"] == "LOGIN"]))
    m2.metric("Logouts",      len(flt[flt["event_type"] == "LOGOUT"]))
    m3.metric("Unique Users", flt["user_id"].nunique())
    m4.metric("Days Covered", flt["date"].nunique())
    st.markdown("---")

    if flt.empty:
        st.warning("No records match the selected filters."); return

    show_cols = ["date","time","user_id","name","role","department",
                 "event_type","confidence_pct","duration_since_login"]
    avail   = [c for c in show_cols if c in flt.columns]
    display = flt[avail].copy()
    display.columns = [c.replace("_", " ").title() for c in avail]

    def _style_ev(val):
        if val == "LOGIN":  return "color:#10b981;font-weight:700;font-family:monospace"
        if val == "LOGOUT": return "color:#3b82f6;font-weight:700;font-family:monospace"
        return ""

    ec = "Event Type" if "Event Type" in display.columns else None
    try:
        if ec:
            st.dataframe(display.style.applymap(_style_ev, subset=[ec]),
                         use_container_width=True, hide_index=True, height=400)
        else:
            st.dataframe(display, use_container_width=True, hide_index=True, height=400)
    except Exception:
        st.dataframe(display, use_container_width=True, hide_index=True, height=400)

    buf = io.BytesIO(); flt.to_csv(buf, index=False); buf.seek(0)
    st.download_button("Download CSV", data=buf,
                       file_name=f"history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                       mime="text/csv", key=f"{key_prefix}_dl")

    # ── Per-user timeline ──
    st.markdown("---")
    st.markdown("### Per-Employee Timeline")
    if users:
        uid_tl = st.selectbox("Employee", list(users.keys()),
                              format_func=lambda x: f"{x} — {users[x]['name']} — {users[x].get('role','—')}",
                              key=f"{key_prefix}_tl_uid")
        uhist = df[df["user_id"] == uid_tl].sort_values(["date", "time"]).copy()
        if uhist.empty:
            st.info("No history for this employee.")
        else:
            for d in sorted(uhist["date"].unique(), reverse=True):
                dev = uhist[uhist["date"] == d]
                lc  = len(dev[dev["event_type"] == "LOGIN"])
                lo  = len(dev[dev["event_type"] == "LOGOUT"])
                with st.expander(f"{d}   |   {lc} login(s)  {lo} logout(s)",
                                 expanded=(d == date.today().strftime("%Y-%m-%d"))):
                    for _, row in dev.iterrows():
                        dot_cls = "tl-dot-gr" if row["event_type"] == "LOGIN" else "tl-dot-ac"
                        dur_str = f"  —  session {row['duration_since_login']}" if row.get("duration_since_login") else ""
                        conf_str = f"  —  {row['confidence_pct']}% conf" if row.get("confidence_pct") else ""
                        st.markdown(f"""
                        <div class="timeline-row">
                          <div class="tl-dot {dot_cls}"></div>
                          <div style="flex:1">
                            <span style="font-weight:700;font-family:var(--mono);
                              font-size:.78rem;color:var(--t1)">{row['event_type']}</span>
                            <span style="color:var(--t3);font-size:.75rem">
                              &nbsp; {row['time']}{dur_str}{conf_str}
                            </span>
                          </div>
                        </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: ADMIN PANEL
# ─────────────────────────────────────────────────────────────────────────────
def page_admin():
    # ── Auth gate ──
    if not st.session_state.get("admin_auth"):
        st.markdown("""
        <div class="page-header">
          <div class="page-title">Admin Authentication</div>
          <div class="page-sub">Secure access required</div>
        </div>""", unsafe_allow_html=True)

        col, _ = st.columns([1, 2])
        with col:
            pw = st.text_input("Password", type="password", placeholder="Enter admin password")
            if st.button("Authenticate", use_container_width=True):
                if admin_check_password(pw):
                    st.session_state.admin_auth = True
                    st.rerun()
            st.markdown("""
            <div style="margin-top:1rem;font-size:.75rem;color:var(--t3)">
              Default password: <code style="color:var(--ac);font-family:var(--mono)">admin123</code>
              — change immediately via Security Settings.
            </div>""", unsafe_allow_html=True)
        return

    # ── Auth'd ──
    cloud_ok = check_cloud_connection()
    cloud_tag = ('<span class="cloud-on">GOOGLE SHEETS CONNECTED</span>'
                 if cloud_ok else
                 '<span class="cloud-off">LOCAL ONLY — configure below</span>')

    st.markdown(f"""
    <div class="page-header">
      <div class="page-title">Admin Panel</div>
      <div class="page-sub">Employee management, biometric enrolment, system configuration</div>
      <div style="margin-top:.5rem">{cloud_tag}</div>
    </div>""", unsafe_allow_html=True)

    col_logout, _ = st.columns([1, 5])
    with col_logout:
        if st.button("Sign Out", type="secondary"):
            st.session_state.admin_auth = False; st.rerun()

    tabs = st.tabs([
        "Register Employee",
        "Enrol Face",
        "Generate QR",
        "Employee Directory",
        "Attendance Log",
        "History Log",
        "Cloud Configuration",
        "System Settings",
        "Security",
    ])

    # ── TAB 0: Register ──
    with tabs[0]:
        st.markdown("### Register New Employee")
        with st.form("reg_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                uid  = st.text_input("Employee ID",  placeholder="EMP001")
                name = st.text_input("Full Name",     placeholder="Jane Smith")
                email = st.text_input("Email",        placeholder="jane@company.com")
            with c2:
                dept  = st.selectbox("Department", ["(type below)"] + DEPT_SUGGESTIONS)
                dept_custom = st.text_input("Custom Department (if not listed)", placeholder="e.g. Legal")
                role  = st.selectbox("Job Role", ROLE_OPTIONS)
            phone = st.text_input("Phone (optional)", placeholder="+91 XXXXX XXXXX")
            notes = st.text_area("Notes (optional)", placeholder="Any additional information", height=60)
            submitted = st.form_submit_button("Register Employee", use_container_width=True)

        if submitted:
            final_dept = dept_custom.strip() if dept_custom.strip() else (dept if dept != "(type below)" else "")
            errs = []
            if not uid.strip():   errs.append("Employee ID is required.")
            if not name.strip():  errs.append("Full Name is required.")
            if not final_dept:    errs.append("Department is required.")
            if role == "Select Role": errs.append("Job Role is required.")
            for e in errs:
                st.error(e)
            if not errs:
                users = load_user_data()
                is_update = uid.strip() in users
                rec = {
                    "user_id":    uid.strip(),
                    "name":       name.strip(),
                    "department": final_dept,
                    "role":       role,
                    "email":      email.strip(),
                    "phone":      phone.strip(),
                    "notes":      notes.strip(),
                    "qr_data":    f"{uid.strip()}|{name.strip()}|{final_dept}",
                    "face_encoding": users.get(uid.strip(), {}).get("face_encoding"),
                    "registered_at": (users.get(uid.strip(), {}).get("registered_at")
                                      or datetime.now().isoformat()),
                }
                users[uid.strip()] = rec
                save_user_data(users)
                cloud_save_user(rec)
                if is_update:
                    st.warning(f"Employee {uid.strip()} updated.")
                else:
                    st.success(f"{name.strip()} registered as {role} in {final_dept}.")

    # ── TAB 1: Enrol Face ──
    with tabs[1]:
        st.markdown("### Enrol Face Encoding")
        users = load_user_data()
        if not users:
            st.warning("No employees registered yet."); 
        else:
            uid_sel = st.selectbox("Select Employee", list(users.keys()),
                                   format_func=lambda x: f"{x}  —  {users[x]['name']}  —  {users[x].get('role','—')}")
            info = users[uid_sel]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Name",       info.get("name", "—"))
            c2.metric("Role",       info.get("role", "—"))
            c3.metric("Department", info.get("department", "—"))
            c4.metric("Face Status", "Enrolled" if info.get("face_encoding") is not None else "Pending")

            if not _FR_AVAILABLE:
                st.error("face_recognition library not installed. Run: pip install face_recognition")
            else:
                run_enrol = st.checkbox("Open Camera for Face Capture", key="enrol_cam")
                frame_ph  = st.empty()
                status_ph = st.empty()
                if run_enrol:
                    cap = open_camera()
                    if not cap.isOpened():
                        st.error("Cannot access camera.")
                    else:
                        captured_enc = None
                        t0 = time.time()
                        frame_n = 0
                        TIMEOUT = 20
                        while time.time() - t0 < TIMEOUT:
                            ret, frame = cap.read()
                            if not ret: break
                            frame_n += 1
                            annotated = draw_face_boxes(frame)
                            frame_ph.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                           channels="RGB", width="stretch")
                            if frame_n % int(CFG.get("frame_skip", 3)) == 0:
                                enc = get_face_encoding(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                                if enc is not None:
                                    status_ph.success("Face detected. Saving encoding...")
                                    captured_enc = enc
                                    time.sleep(0.6)
                                    break
                                else:
                                    elapsed = int(time.time() - t0)
                                    status_ph.info(f"Looking for face...  {elapsed}s / {TIMEOUT}s")
                            time.sleep(0.03)
                        cap.release()
                        if captured_enc is not None:
                            users[uid_sel]["face_encoding"] = captured_enc
                            save_user_data(users)
                            cloud_save_user(users[uid_sel])
                            st.success(f"Face enrolled for {users[uid_sel]['name']}.")
                        else:
                            st.error(f"No face detected within {TIMEOUT}s. Retry with better lighting.")

    # ── TAB 2: Generate QR ──
    with tabs[2]:
        st.markdown("### Generate QR Code")
        users = load_user_data()
        if not users:
            st.warning("No employees registered.")
        else:
            uid_qr = st.selectbox("Select Employee", list(users.keys()),
                                  format_func=lambda x: f"{x}  —  {users[x]['name']}  —  {users[x].get('role','—')}",
                                  key="qr_sel")
            u = users[uid_qr]
            qc1, qc2 = st.columns([1, 2])
            with qc1:
                if st.button("Generate QR Code", use_container_width=True):
                    img = generate_qr(u["user_id"], u["name"], u["department"])
                    buf = io.BytesIO(); img.save(buf, format="PNG"); buf.seek(0)
                    st.image(img, width=200)
                    st.download_button("Download QR PNG", data=buf,
                                       file_name=f"QR_{uid_qr}.png", mime="image/png")
            with qc2:
                face_status = "Enrolled" if u.get("face_encoding") is not None else "Not enrolled"
                face_color  = "var(--gr)" if u.get("face_encoding") is not None else "var(--re)"
                st.markdown(f"""
                <div class="ax-card">
                  <div style="font-weight:700;font-size:.9rem;margin-bottom:.8rem;
                       font-family:var(--mono)">{u.get('name','—')}</div>
                  <div style="display:grid;grid-template-columns:1fr 1fr;gap:.5rem">
                    <div>
                      <div class="verify-label">ID</div>
                      <div style="font-family:var(--mono);color:var(--ac);
                           font-size:.85rem;margin-top:.1rem">{u.get('user_id','—')}</div>
                    </div>
                    <div>
                      <div class="verify-label">Role</div>
                      <div class="verify-value" style="font-size:.85rem">{u.get('role','—')}</div>
                    </div>
                    <div>
                      <div class="verify-label">Department</div>
                      <div class="verify-value" style="font-size:.85rem">{u.get('department','—')}</div>
                    </div>
                    <div>
                      <div class="verify-label">Face</div>
                      <div style="font-size:.85rem;font-weight:600;color:{face_color};
                           margin-top:.1rem">{face_status}</div>
                    </div>
                  </div>
                </div>""", unsafe_allow_html=True)

    # ── TAB 3: Directory ──
    with tabs[3]:
        st.markdown("### Employee Directory")
        users = load_user_data(force=True)

        col_pull, col_export, _ = st.columns([1, 1, 3])
        with col_pull:
            if st.button("Pull from Google Sheets"):
                with st.spinner("Fetching..."):
                    cloud_users = cloud_load_users()
                if cloud_users:
                    for uid, cu in cloud_users.items():
                        local_enc = users.get(uid, {}).get("face_encoding")
                        if local_enc is not None:
                            cu["face_encoding"] = local_enc
                        users[uid] = cu
                    save_user_data(users)
                    st.success(f"Pulled {len(cloud_users)} users from Google Sheets.")
                    st.rerun()
                else:
                    st.warning("No users in Sheets or connection failed.")
        with col_export:
            if users:
                rows = [{"ID": uid, "Name": i.get("name",""), "Role": i.get("role","—"),
                         "Dept": i.get("department",""), "Email": i.get("email",""),
                         "Phone": i.get("phone",""),
                         "Face": "Yes" if i.get("face_encoding") is not None else "No",
                         "Registered": i.get("registered_at","")[:10]}
                        for uid, i in users.items()]
                buf = io.BytesIO()
                pd.DataFrame(rows).to_csv(buf, index=False); buf.seek(0)
                st.download_button("Export Directory CSV", data=buf,
                                   file_name="employee_directory.csv", mime="text/csv")

        if not users:
            st.info("No employees registered.")
        else:
            # ── Search ──
            search = st.text_input("Search by name, ID, role, or department",
                                   placeholder="Type to filter...")
            rows = [{"ID": uid, "Name": i.get("name",""), "Role": i.get("role","—"),
                     "Department": i.get("department",""), "Email": i.get("email",""),
                     "Face Enrolled": "Yes" if i.get("face_encoding") is not None else "No",
                     "Registered": i.get("registered_at","")[:10]}
                    for uid, i in users.items()]
            df_dir = pd.DataFrame(rows)
            if search.strip():
                mask = df_dir.apply(
                    lambda row: search.lower() in " ".join(str(v) for v in row.values).lower(),
                    axis=1
                )
                df_dir = df_dir[mask]

            st.dataframe(df_dir, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown("### Remove Employee")
            col_del1, col_del2, col_del3 = st.columns([1.5, 2, 2])
            with col_del1:
                del_uid = st.selectbox("Select", list(users.keys()),
                                       format_func=lambda x: f"{x} — {users[x]['name']}",
                                       key="del_sel")
            with col_del2:
                u_del = users.get(del_uid, {})
                st.markdown(f"""
                <div style="padding:.5rem 0;font-size:.83rem;color:var(--t3)">
                  Will remove:
                  <span style="color:var(--re);font-weight:600">
                    {u_del.get('name','?')}  ({del_uid})
                  </span>
                  — {u_del.get('role','—')}
                </div>""", unsafe_allow_html=True)
            with col_del3:
                confirm = st.checkbox("Confirm removal", key="del_confirm")
                if st.button("Remove Employee", type="primary") and confirm:
                    del users[del_uid]
                    save_user_data(users)
                    cloud_delete_user(del_uid)
                    st.success("Employee removed from local storage and Google Sheets.")
                    st.rerun()
                elif st.button("Remove Employee", type="primary", key="del_btn_noconf", disabled=True):
                    pass

    # ── TAB 4: Attendance ──
    with tabs[4]:
        st.markdown("### Attendance Log")
        df = load_attendance()
        if df.empty:
            st.info("No attendance records yet.")
        else:
            today = date.today().strftime("%Y-%m-%d")
            show  = st.radio("Period", ["Today", "All Time"], horizontal=True)
            view  = df[df["date"] == today] if show == "Today" else df
            view  = view.sort_values("date", ascending=False)
            st.dataframe(view, use_container_width=True, hide_index=True)
            buf = io.BytesIO(); view.to_csv(buf, index=False); buf.seek(0)
            st.download_button("Export CSV", data=buf,
                               file_name="attendance_export.csv", mime="text/csv")

    # ── TAB 5: History ──
    with tabs[5]:
        st.markdown("### Event History Log")
        df = load_history()
        if df.empty:
            st.info("No history recorded yet.")
        else:
            _render_history_table(df, load_user_data(), key_prefix="admin_hist")
            st.markdown("---")
            col_clr, _ = st.columns([1, 4])
            with col_clr:
                confirm_clr = st.checkbox("Confirm deletion", key="hist_clear_confirm")
                if st.button("Clear All History", type="primary") and confirm_clr:
                    if os.path.exists(HISTORY_FILE):
                        os.remove(HISTORY_FILE)
                    cloud_clear_history()
                    st.success("History cleared from local storage and Google Sheets.")
                    st.rerun()

    # ── TAB 6: Cloud Configuration ──
    with tabs[6]:
        st.markdown("### Google Apps Script Cloud Configuration")
        st.markdown("""
        <div class="ax-card" style="margin-bottom:1.2rem">
          <div style="font-size:.75rem;text-transform:uppercase;letter-spacing:.09em;
               color:var(--t3);font-weight:700;margin-bottom:.8rem">Setup Instructions</div>
          <ol style="color:var(--t2);font-size:.84rem;line-height:2.1;padding-left:1.2rem">
            <li>Open <code style="color:var(--ac)">script.google.com</code> and create a new project</li>
            <li>Paste the contents of <code style="color:var(--ac)">AttendX_AppScript.gs</code></li>
            <li>Set your Google Sheet ID in the script constants (create a blank Sheet first)</li>
            <li>Click Deploy &gt; New Deployment &gt; Web App</li>
            <li>Set Execute as: <strong style="color:var(--t1)">Me</strong>,
                Who has access: <strong style="color:var(--t1)">Anyone</strong></li>
            <li>Copy the Web App URL and paste it below</li>
          </ol>
        </div>""", unsafe_allow_html=True)

        current_url = CFG.get("apps_script_url", "")
        new_url = st.text_input(
            "Apps Script Web App URL",
            value=current_url,
            placeholder="https://script.google.com/macros/s/DEPLOYMENT_ID/exec",
        )

        col_test, col_save, _ = st.columns([1, 1, 3])
        with col_test:
            if st.button("Test Connection") and new_url.strip():
                with st.spinner("Testing..."):
                    ok = cloud_test_connection(new_url.strip())
                if ok:
                    st.success("Connection successful.")
                else:
                    st.error("Connection failed. Verify the URL and deployment settings.")
        with col_save:
            if st.button("Save URL"):
                if new_url.strip().startswith("https://"):
                    update_cfg({"apps_script_url": new_url.strip()})
                    # Clear cached connection check
                    st.cache_resource.clear()
                    st.success("URL saved. Reconnecting...")
                    st.rerun()
                else:
                    st.error("URL must start with https://")

        st.markdown("---")
        st.markdown("### Connection Status")
        cloud_ok_live = check_cloud_connection()
        if cloud_ok_live:
            st.success("Google Sheets is connected and responding.")
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Sync All Employees to Sheets"):
                    users = load_user_data()
                    count = 0
                    with st.spinner("Syncing..."):
                        for uid, rec in users.items():
                            cloud_save_user(rec)
                            count += 1
                        time.sleep(1)
                    st.success(f"Synced {count} employees to Google Sheets.")
            with col_b:
                if st.button("Force Clear Cloud History"):
                    cloud_clear_history()
                    st.success("Cloud history cleared.")
        else:
            st.warning("Not connected. Enter and save a valid URL above.")

        st.markdown("---")
        st.markdown("### Environment Variable Alternative")
        st.markdown("""
        <div class="ax-card">
          <div style="font-size:.82rem;color:var(--t2);line-height:1.8">
            You can also set the URL via environment variable to avoid storing it in the config file:
          </div>
          <pre style="background:var(--s2);padding:.8rem;border-radius:8px;
               font-family:var(--mono);font-size:.78rem;color:var(--ac);
               margin-top:.7rem;overflow-x:auto">export APPS_SCRIPT_URL="https://script.google.com/macros/s/.../exec"</pre>
        </div>""", unsafe_allow_html=True)

    # ── TAB 7: System Settings ──
    with tabs[7]:
        st.markdown("### System Settings")
        cfg = get_cfg()

        st.markdown("#### Organisation Identity")
        c1, c2 = st.columns(2)
        with c1:
            org_name = st.text_input("Organisation Name", value=cfg.get("org_name", "AttendX Pro"))
        with c2:
            org_sub  = st.text_input("Subtitle", value=cfg.get("org_subtitle", "Identity & Attendance Management"))

        st.markdown("#### Biometric Parameters")
        c1, c2, c3 = st.columns(3)
        with c1:
            thresh = st.slider("Face Match Threshold",
                               min_value=0.35, max_value=0.75,
                               value=float(cfg.get("face_match_thresh", 0.52)),
                               step=0.01,
                               help="Lower = stricter. Recommended: 0.45–0.55")
        with c2:
            face_model = st.selectbox("Face Model",
                                      ["hog", "cnn"],
                                      index=0 if cfg.get("face_model", "hog") == "hog" else 1,
                                      help="HOG: fast (CPU). CNN: accurate (GPU recommended)")
        with c3:
            frame_skip = st.number_input("Frame Skip",
                                         min_value=1, max_value=10,
                                         value=int(cfg.get("frame_skip", 3)),
                                         help="Process every Nth frame for face recognition")

        st.markdown("#### Camera & Timing")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            cam_w = st.number_input("Camera Width",  value=int(cfg.get("camera_width",  640)), step=160)
        with c2:
            cam_h = st.number_input("Camera Height", value=int(cfg.get("camera_height", 480)), step=120)
        with c3:
            qr_to = st.number_input("QR Timeout (s)",   value=int(cfg.get("qr_timeout_sec",  45)), step=5)
        with c4:
            face_to = st.number_input("Face Timeout (s)", value=int(cfg.get("face_timeout_sec", 25)), step=5)

        st.markdown("#### Attendance Rules")
        c1, c2 = st.columns(2)
        with c1:
            allow_dup = st.checkbox("Allow Duplicate Logins (same day)",
                                    value=bool(cfg.get("allow_duplicate_login", False)))
        with c2:
            req_face_logout = st.checkbox("Require Face for Logout",
                                          value=bool(cfg.get("require_face_for_logout", True)))

        if st.button("Save Settings", use_container_width=False):
            update_cfg({
                "org_name":               org_name.strip(),
                "org_subtitle":           org_sub.strip(),
                "face_match_thresh":      round(thresh, 2),
                "face_model":             face_model,
                "frame_skip":             int(frame_skip),
                "camera_width":           int(cam_w),
                "camera_height":          int(cam_h),
                "qr_timeout_sec":         int(qr_to),
                "face_timeout_sec":       int(face_to),
                "allow_duplicate_login":  allow_dup,
                "require_face_for_logout": req_face_logout,
            })
            st.success("Settings saved. Changes take effect on next camera session.")

        st.markdown("---")
        st.markdown("#### Current Configuration")
        display_cfg = {k: v for k, v in cfg.items() if k != "apps_script_url"}
        st.json(display_cfg)

    # ── TAB 8: Security ──
    with tabs[8]:
        st.markdown("### Security Settings")

        st.markdown("#### Admin Password")
        with st.form("pw_form", clear_on_submit=True):
            old_pw  = st.text_input("Current Password",  type="password")
            new_pw1 = st.text_input("New Password",       type="password",
                                    help="Minimum 8 characters")
            new_pw2 = st.text_input("Confirm New Password", type="password")
            pw_submit = st.form_submit_button("Change Password")

        if pw_submit:
            if new_pw1 != new_pw2:
                st.error("Passwords do not match.")
            elif len(new_pw1) < 8:
                st.error("Password must be at least 8 characters.")
            elif not old_pw:
                st.error("Current password is required.")
            else:
                if admin_change_password(old_pw, new_pw1):
                    st.success("Password changed successfully.")
                else:
                    st.error("Current password is incorrect.")

        st.markdown("---")
        st.markdown("#### Login Security")
        cfg = get_cfg()
        c1, c2 = st.columns(2)
        with c1:
            max_att = st.number_input("Max Failed Attempts Before Lock",
                                      min_value=1, max_value=20,
                                      value=int(cfg.get("max_login_attempts", 5)))
        with c2:
            lock_dur = st.number_input("Lockout Duration (minutes)",
                                       min_value=1, max_value=60,
                                       value=int(cfg.get("session_lock_min", 15)))
        if st.button("Save Security Settings"):
            update_cfg({"max_login_attempts": int(max_att),
                        "session_lock_min":   int(lock_dur)})
            st.success("Security settings saved.")

        st.markdown("---")
        st.markdown("#### Unlock Account")
        creds = _load_admin_creds()
        locked_until = creds.get("locked_until", 0)
        if locked_until > time.time():
            remaining = int(locked_until - time.time())
            st.warning(f"Admin account is currently locked. {remaining}s remaining.")
            if st.button("Force Unlock Admin Account"):
                creds["fail_count"]   = 0
                creds["locked_until"] = 0
                _save_admin_creds(creds)
                st.success("Account unlocked.")
        else:
            fail_count = creds.get("fail_count", 0)
            st.markdown(f"""
            <div class="ax-card">
              <div style="font-size:.82rem;color:var(--t2)">
                Account Status:
                <span style="color:var(--gr);font-weight:600">Active</span>
                &nbsp;&nbsp; Failed Attempts:
                <span style="font-family:var(--mono);color:var(--am)">{fail_count}</span>
              </div>
            </div>""", unsafe_allow_html=True)
            if fail_count > 0:
                if st.button("Reset Fail Counter"):
                    creds["fail_count"] = 0
                    _save_admin_creds(creds)
                    st.success("Fail counter reset.")

        st.markdown("---")
        st.markdown("#### Data Integrity")
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Verify Local Data Files"):
                issues = []
                if not os.path.exists(USER_DATA_FILE):    issues.append("user_data.json — missing")
                if not os.path.exists(ATTENDANCE_FILE):   issues.append("attendance_log.csv — missing")
                if not os.path.exists(HISTORY_FILE):      issues.append("login_logout_history.csv — missing")
                if issues:
                    for i in issues:
                        st.warning(i)
                else:
                    users = load_user_data(force=True)
                    st.success(f"All data files present. {len(users)} employees registered.")
        with col_b:
            if st.button("Export Full System Backup"):
                users = load_user_data(force=True)
                backup = {}
                for uid, info in users.items():
                    rec = info.copy()
                    if isinstance(rec.get("face_encoding"), np.ndarray):
                        rec["face_encoding"] = rec["face_encoding"].tolist()
                    backup[uid] = rec
                buf = io.BytesIO()
                json.dump({"exported_at": datetime.now().isoformat(),
                           "users": backup}, buf)
                buf.seek(0)
                st.download_button("Download Backup JSON",
                                   data=buf.getvalue(),
                                   file_name=f"attendx_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                   mime="application/json")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN ROUTER
# ─────────────────────────────────────────────────────────────────────────────
def main():
    render_sidebar()
    page = st.session_state.page

    if page == "scanner":
        page_scanner()
    elif page == "attendance":
        page_attendance()
    elif page == "history":
        page_history()
    elif page == "admin":
        page_admin()
    else:
        page_scanner()

if __name__ == "__main__":
    main()