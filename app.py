"""
Hand Gesture Recognition - One Code Project
-------------------------------------------
Single-file Flask + OpenCV project for VS Code.

Features:
- Browser webcam UI using HTML, CSS and JavaScript
- Python Flask API
- OpenCV hand region detection using skin-color segmentation
- NumPy image processing
- SQLite database logging
- Pandas statistics
- Matplotlib report chart generation
- Optional Tkinter desktop status window

Run:
    python -m pip install -r requirements.txt
    python app.py
Open:
    http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import json
import math
import os
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, redirect, render_template_string, request, send_from_directory, url_for

try:
    import tkinter as tk
    from tkinter import messagebox
except Exception:  # Tkinter is optional on some Linux servers.
    tk = None
    messagebox = None

APP_NAME = "Hand Gesture Recognition"
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "gesture_logs.sqlite3"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

GESTURE_EMOJI = {
    "No Hand": "⚪",
    "Fist": "✊",
    "One Finger": "☝️",
    "Two Fingers": "✌️",
    "Three Fingers": "🤟",
    "Four Fingers": "🖖",
    "Open Palm": "🖐️",
    "Unknown Hand": "🤚",
}

PAGE = r'''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Hand Gesture Recognition</title>
    <style>
        :root {
            --bg1: #090f1f;
            --bg2: #14213d;
            --card: rgba(255, 255, 255, 0.105);
            --line: rgba(255, 255, 255, 0.18);
            --text: #f8fafc;
            --muted: #cbd5e1;
            --accent: #38bdf8;
            --accent2: #a78bfa;
            --good: #22c55e;
            --warn: #f59e0b;
            --danger: #fb7185;
            --shadow: rgba(0, 0, 0, 0.45);
        }
        * { box-sizing: border-box; }
        html, body {
            margin: 0;
            min-height: 100%;
            font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            color: var(--text);
            background:
                radial-gradient(circle at 15% 10%, rgba(56, 189, 248, .38), transparent 27%),
                radial-gradient(circle at 80% 0%, rgba(167, 139, 250, .38), transparent 25%),
                linear-gradient(130deg, var(--bg1), var(--bg2));
            overflow-x: hidden;
        }
        .orb {
            position: fixed;
            width: 320px;
            height: 320px;
            border-radius: 999px;
            background: linear-gradient(135deg, rgba(56,189,248,.35), rgba(167,139,250,.22));
            filter: blur(14px);
            animation: float 10s ease-in-out infinite;
            z-index: -1;
        }
        .orb.one { left: -90px; bottom: 6%; }
        .orb.two { right: -120px; top: 20%; animation-delay: -3s; }
        @keyframes float {
            0%, 100% { transform: translateY(0) scale(1); }
            50% { transform: translateY(-28px) scale(1.06); }
        }
        header {
            width: min(1180px, calc(100% - 32px));
            margin: 28px auto 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 18px;
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .logo {
            width: 54px;
            height: 54px;
            display: grid;
            place-items: center;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(56,189,248,.95), rgba(167,139,250,.95));
            box-shadow: 0 18px 42px var(--shadow);
            font-size: 27px;
        }
        h1 {
            margin: 0;
            font-size: clamp(1.45rem, 3vw, 2.35rem);
            letter-spacing: -0.04em;
        }
        .subtitle {
            margin: 2px 0 0;
            color: var(--muted);
            font-size: .98rem;
        }
        .status-pill {
            padding: 10px 14px;
            border: 1px solid var(--line);
            background: rgba(255,255,255,.08);
            border-radius: 999px;
            color: #e0f2fe;
            display: flex;
            align-items: center;
            gap: 9px;
            white-space: nowrap;
        }
        .dot {
            width: 10px;
            height: 10px;
            border-radius: 999px;
            background: var(--warn);
            box-shadow: 0 0 20px var(--warn);
        }
        .dot.live { background: var(--good); box-shadow: 0 0 20px var(--good); }
        main {
            width: min(1180px, calc(100% - 32px));
            margin: 18px auto 42px;
            display: grid;
            grid-template-columns: minmax(0, 1.35fr) minmax(310px, .65fr);
            gap: 18px;
        }
        .card {
            border: 1px solid var(--line);
            border-radius: 28px;
            background: var(--card);
            backdrop-filter: blur(20px);
            box-shadow: 0 20px 60px var(--shadow);
            overflow: hidden;
        }
        .video-shell {
            position: relative;
            padding: 18px;
        }
        .video-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 12px;
        }
        video, canvas, #serverFrame {
            width: 100%;
            aspect-ratio: 16 / 10;
            object-fit: cover;
            border-radius: 22px;
            background: #050816;
            border: 1px solid rgba(255,255,255,.13);
        }
        #captureCanvas { display: none; }
        #serverFrame {
            display: block;
        }
        .hud {
            position: absolute;
            left: 34px;
            top: 34px;
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .hud span {
            padding: 8px 10px;
            border-radius: 999px;
            background: rgba(15,23,42,.72);
            border: 1px solid rgba(255,255,255,.15);
            font-size: .88rem;
        }
        .controls {
            display: flex;
            gap: 10px;
            padding-top: 14px;
            flex-wrap: wrap;
        }
        button, .button-link {
            border: 0;
            color: white;
            background: linear-gradient(135deg, #0284c7, #7c3aed);
            padding: 12px 15px;
            border-radius: 15px;
            font-weight: 800;
            cursor: pointer;
            text-decoration: none;
            box-shadow: 0 10px 28px rgba(2,132,199,.25);
            transition: .2s ease;
        }
        button:hover, .button-link:hover { transform: translateY(-2px); filter: brightness(1.08); }
        button.secondary { background: rgba(255,255,255,.1); border: 1px solid var(--line); box-shadow: none; }
        button.danger { background: linear-gradient(135deg, #be123c, #fb7185); }
        .side {
            display: grid;
            gap: 18px;
        }
        .metric-card {
            padding: 20px;
        }
        .gesture-big {
            display: flex;
            align-items: center;
            gap: 18px;
            margin-top: 12px;
        }
        .emoji {
            width: 76px;
            height: 76px;
            border-radius: 24px;
            display: grid;
            place-items: center;
            font-size: 38px;
            background: rgba(255,255,255,.12);
            border: 1px solid var(--line);
        }
        .gesture-name {
            font-size: 1.65rem;
            font-weight: 900;
            letter-spacing: -.03em;
        }
        .small-label {
            color: var(--muted);
            font-size: .92rem;
        }
        .bars { display: grid; gap: 11px; margin-top: 16px; }
        .bar-row { display: grid; gap: 5px; }
        .bar-top { display: flex; justify-content: space-between; color: var(--muted); font-size: .88rem; }
        .bar {
            height: 10px;
            background: rgba(255,255,255,.1);
            border-radius: 999px;
            overflow: hidden;
        }
        .bar > div {
            height: 100%;
            width: 0%;
            border-radius: inherit;
            background: linear-gradient(90deg, var(--accent), var(--accent2));
            transition: width .25s ease;
        }
        .stats-list { margin: 14px 0 0; padding: 0; list-style: none; display: grid; gap: 10px; }
        .stats-list li {
            display: flex;
            justify-content: space-between;
            gap: 12px;
            padding: 10px 12px;
            border-radius: 14px;
            background: rgba(255,255,255,.08);
            color: var(--muted);
        }
        .guide {
            padding: 18px 20px;
            color: var(--muted);
        }
        .guide h3, .metric-card h2 { margin: 0; color: white; }
        .guide ol { margin-bottom: 0; padding-left: 20px; }
        footer {
            width: min(1180px, calc(100% - 32px));
            margin: 0 auto 28px;
            color: var(--muted);
            text-align: center;
        }
        @media (max-width: 900px) {
            header, main { width: min(100% - 22px, 720px); }
            header { align-items: flex-start; flex-direction: column; }
            main { grid-template-columns: 1fr; }
            .status-pill { white-space: normal; }
        }
    </style>
</head>
<body>
    <div class="orb one"></div>
    <div class="orb two"></div>
    <header>
        <div class="brand">
            <div class="logo">🖐️</div>
            <div>
                <h1>Hand Gesture Recognition</h1>
                <p class="subtitle">Python + OpenCV + Flask + JavaScript webcam project</p>
            </div>
        </div>
        <div class="status-pill"><span id="liveDot" class="dot"></span><span id="statusText">Camera stopped</span></div>
    </header>
    <main>
        <section class="card video-shell">
            <div class="hud">
                <span id="fpsBadge">FPS: 0</span>
                <span id="frameBadge">Frames: 0</span>
                <span id="areaBadge">Area: 0</span>
            </div>
            <div class="video-grid">
                <video id="webcam" autoplay playsinline muted></video>
                <canvas id="captureCanvas" width="640" height="420"></canvas>
                <img id="serverFrame" alt="Processed frame will appear here" />
            </div>
            <div class="controls">
                <button id="startBtn">Start Camera</button>
                <button id="stopBtn" class="secondary">Stop</button>
                <button id="reportBtn" class="secondary">Create Report</button>
                <button id="clearBtn" class="danger">Clear Logs</button>
            </div>
        </section>
        <aside class="side">
            <section class="card metric-card">
                <h2>Live Result</h2>
                <div class="gesture-big">
                    <div id="emoji" class="emoji">⚪</div>
                    <div>
                        <div id="gestureName" class="gesture-name">No Hand</div>
                        <div id="fingerText" class="small-label">Fingers: 0</div>
                    </div>
                </div>
                <div class="bars">
                    <div class="bar-row">
                        <div class="bar-top"><span>Confidence</span><span id="confValue">0%</span></div>
                        <div class="bar"><div id="confBar"></div></div>
                    </div>
                    <div class="bar-row">
                        <div class="bar-top"><span>Detection area</span><span id="areaValue">0%</span></div>
                        <div class="bar"><div id="areaBar"></div></div>
                    </div>
                </div>
            </section>
            <section class="card metric-card">
                <h2>Database Stats</h2>
                <ul id="statsList" class="stats-list">
                    <li><span>Total logs</span><strong>0</strong></li>
                </ul>
            </section>
            <section class="card guide">
                <h3>How to get better output</h3>
                <ol>
                    <li>Place your hand in front of camera with plain background.</li>
                    <li>Use good light and keep face away from frame.</li>
                    <li>Move slowly; show fist, one, two, three, four or palm.</li>
                </ol>
            </section>
        </aside>
    </main>
    <footer>Made as a single-code VS Code project. No MediaPipe required.</footer>
    <script>
        const video = document.getElementById('webcam');
        const canvas = document.getElementById('captureCanvas');
        const ctx = canvas.getContext('2d');
        const serverFrame = document.getElementById('serverFrame');
        const startBtn = document.getElementById('startBtn');
        const stopBtn = document.getElementById('stopBtn');
        const reportBtn = document.getElementById('reportBtn');
        const clearBtn = document.getElementById('clearBtn');
        const liveDot = document.getElementById('liveDot');
        const statusText = document.getElementById('statusText');
        const fpsBadge = document.getElementById('fpsBadge');
        const frameBadge = document.getElementById('frameBadge');
        const areaBadge = document.getElementById('areaBadge');
        const emoji = document.getElementById('emoji');
        const gestureName = document.getElementById('gestureName');
        const fingerText = document.getElementById('fingerText');
        const confValue = document.getElementById('confValue');
        const confBar = document.getElementById('confBar');
        const areaValue = document.getElementById('areaValue');
        const areaBar = document.getElementById('areaBar');
        const statsList = document.getElementById('statsList');
        let stream = null;
        let timer = null;
        let frameCount = 0;
        let lastSecond = performance.now();
        let framesThisSecond = 0;
        const emojis = {
            'No Hand': '⚪',
            'Fist': '✊',
            'One Finger': '☝️',
            'Two Fingers': '✌️',
            'Three Fingers': '🤟',
            'Four Fingers': '🖖',
            'Open Palm': '🖐️',
            'Unknown Hand': '🤚'
        };
        function setStatus(isLive, text) {
            liveDot.classList.toggle('live', isLive);
            statusText.textContent = text;
        }
        async function startCamera() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 420 }, audio: false });
                video.srcObject = stream;
                setStatus(true, 'Camera live');
                timer = setInterval(captureAndSend, 360);
            } catch (error) {
                setStatus(false, 'Camera permission blocked');
                alert('Camera start failed: ' + error.message);
            }
        }
        function stopCamera() {
            if (timer) clearInterval(timer);
            timer = null;
            if (stream) stream.getTracks().forEach(track => track.stop());
            stream = null;
            setStatus(false, 'Camera stopped');
        }
        async function captureAndSend() {
            if (!stream || video.readyState < 2) return;
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const image = canvas.toDataURL('image/jpeg', 0.78);
            try {
                const response = await fetch('/api/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ image })
                });
                const data = await response.json();
                updateUi(data);
                frameCount += 1;
                framesThisSecond += 1;
                frameBadge.textContent = 'Frames: ' + frameCount;
                const now = performance.now();
                if (now - lastSecond > 1000) {
                    fpsBadge.textContent = 'FPS: ' + framesThisSecond;
                    framesThisSecond = 0;
                    lastSecond = now;
                    loadStats();
                }
            } catch (error) {
                console.warn(error);
            }
        }
        function updateUi(data) {
            const gesture = data.gesture || 'No Hand';
            gestureName.textContent = gesture;
            emoji.textContent = emojis[gesture] || '🤚';
            fingerText.textContent = 'Fingers: ' + (data.fingers ?? 0);
            const confidence = Math.round((data.confidence || 0) * 100);
            confValue.textContent = confidence + '%';
            confBar.style.width = confidence + '%';
            const areaPercent = Math.min(100, Math.round((data.area_ratio || 0) * 100));
            areaValue.textContent = areaPercent + '%';
            areaBar.style.width = areaPercent + '%';
            areaBadge.textContent = 'Area: ' + Math.round(data.area || 0);
            if (data.processed_image) serverFrame.src = data.processed_image;
        }
        async function loadStats() {
            try {
                const response = await fetch('/api/stats');
                const data = await response.json();
                statsList.innerHTML = '';
                const first = document.createElement('li');
                first.innerHTML = `<span>Total logs</span><strong>${data.total}</strong>`;
                statsList.appendChild(first);
                data.by_gesture.forEach(row => {
                    const li = document.createElement('li');
                    li.innerHTML = `<span>${row.gesture}</span><strong>${row.count}</strong>`;
                    statsList.appendChild(li);
                });
            } catch (error) {
                console.warn(error);
            }
        }
        async function createReport() {
            const response = await fetch('/api/report');
            const data = await response.json();
            if (data.ok) {
                window.open(data.chart_url, '_blank');
                alert('Report created. CSV: ' + data.csv_url + '\nChart: ' + data.chart_url);
            } else {
                alert(data.message || 'Report failed.');
            }
        }
        async function clearLogs() {
            if (!confirm('Clear all SQLite gesture logs?')) return;
            await fetch('/api/clear', { method: 'POST' });
            loadStats();
        }
        startBtn.addEventListener('click', startCamera);
        stopBtn.addEventListener('click', stopCamera);
        reportBtn.addEventListener('click', createReport);
        clearBtn.addEventListener('click', clearLogs);
        loadStats();
    </script>
</body>
</html>
'''


def now_text() -> str:
    """Return a local timestamp for database rows and file names."""
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_database() -> None:
    """Create the SQLite table used to store recognition history."""
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS gesture_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                gesture TEXT NOT NULL,
                fingers INTEGER NOT NULL,
                confidence REAL NOT NULL,
                area REAL NOT NULL,
                area_ratio REAL NOT NULL
            )
            """
        )
        con.commit()


def insert_log(gesture: str, fingers: int, confidence: float, area: float, area_ratio: float) -> None:
    """Save one recognition result to SQLite."""
    if gesture == "No Hand":
        return
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """
            INSERT INTO gesture_logs(created_at, gesture, fingers, confidence, area, area_ratio)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now_text(), gesture, int(fingers), float(confidence), float(area), float(area_ratio)),
        )
        con.commit()


def read_logs_dataframe() -> pd.DataFrame:
    """Load logs as a Pandas dataframe."""
    init_database()
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql_query("SELECT * FROM gesture_logs ORDER BY id DESC", con)
    return df


def decode_base64_image(image_data: str) -> Optional[np.ndarray]:
    """Decode a browser canvas data URL into an OpenCV BGR image."""
    if not image_data:
        return None
    try:
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        raw = base64.b64decode(image_data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return frame
    except Exception:
        return None


def encode_image_to_data_url(frame: np.ndarray) -> str:
    """Encode an OpenCV BGR image as a browser-displayable data URL."""
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def resize_frame(frame: np.ndarray, width: int = 760) -> np.ndarray:
    """Resize a frame while keeping the aspect ratio."""
    h, w = frame.shape[:2]
    if w <= width:
        return frame.copy()
    scale = width / float(w)
    new_size = (width, int(h * scale))
    return cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)


def build_skin_mask(frame: np.ndarray) -> np.ndarray:
    """Create a skin-like region mask using HSV and YCrCb thresholds."""
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)

    lower_hsv_1 = np.array([0, 30, 45], dtype=np.uint8)
    upper_hsv_1 = np.array([25, 255, 255], dtype=np.uint8)
    lower_hsv_2 = np.array([160, 30, 45], dtype=np.uint8)
    upper_hsv_2 = np.array([180, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv_1, upper_hsv_1) | cv2.inRange(hsv, lower_hsv_2, upper_hsv_2)

    lower_ycrcb = np.array([0, 133, 77], dtype=np.uint8)
    upper_ycrcb = np.array([255, 173, 127], dtype=np.uint8)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.dilate(mask, kernel, iterations=1)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 40, 255, cv2.THRESH_BINARY)
    return mask


def largest_contour(mask: np.ndarray) -> Optional[np.ndarray]:
    """Return the largest contour from the binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    best = contours[0]
    if cv2.contourArea(best) < 2500:
        return None
    return best


def angle_between(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calculate angle ABC in degrees."""
    ab = a - b
    cb = c - b
    dot = float(np.dot(ab, cb))
    ab_norm = float(np.linalg.norm(ab))
    cb_norm = float(np.linalg.norm(cb))
    denom = max(ab_norm * cb_norm, 1e-6)
    value = max(-1.0, min(1.0, dot / denom))
    return math.degrees(math.acos(value))


def count_fingers_from_defects(contour: np.ndarray, drawing: np.ndarray) -> Tuple[int, int]:
    """Count likely fingers using convexity defects."""
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 4:
        return 0, 0
    defects = cv2.convexityDefects(contour, hull_indices)
    if defects is None:
        return 0, 0

    valid_defects = 0
    for i in range(defects.shape[0]):
        start_idx, end_idx, far_idx, depth = defects[i, 0]
        start = contour[start_idx][0]
        end = contour[end_idx][0]
        far = contour[far_idx][0]
        depth_value = depth / 256.0
        angle = angle_between(start.astype(np.float32), far.astype(np.float32), end.astype(np.float32))
        if angle < 88 and depth_value > 18:
            valid_defects += 1
            cv2.circle(drawing, tuple(far), 7, (0, 0, 255), -1)
            cv2.line(drawing, tuple(start), tuple(end), (255, 255, 0), 2)

    fingers = min(valid_defects + 1, 5) if valid_defects > 0 else 0
    return fingers, valid_defects


def classify_gesture(fingers: int, area: float, area_ratio: float, extent: float, solidity: float) -> Tuple[str, float]:
    """Classify gesture from extracted contour features."""
    if area_ratio < 0.018 or area < 2500:
        return "No Hand", 0.0

    confidence = 0.45 + min(area_ratio * 2.0, 0.28)
    confidence += max(0.0, min((1.0 - abs(0.75 - solidity)) * 0.18, 0.18))
    confidence = float(max(0.2, min(confidence, 0.98)))

    if fingers <= 0:
        if solidity > 0.80 and extent > 0.48:
            return "Fist", min(confidence + 0.08, 0.98)
        return "Unknown Hand", confidence
    if fingers == 1:
        return "One Finger", confidence
    if fingers == 2:
        return "Two Fingers", confidence
    if fingers == 3:
        return "Three Fingers", confidence
    if fingers == 4:
        return "Four Fingers", confidence
    return "Open Palm", min(confidence + 0.06, 0.99)


def analyze_frame(frame: np.ndarray) -> Dict[str, object]:
    """Process one frame and return gesture data plus an annotated image."""
    frame = resize_frame(frame)
    output = frame.copy()
    mask = build_skin_mask(frame)
    contour = largest_contour(mask)
    height, width = frame.shape[:2]
    frame_area = float(height * width)

    result: Dict[str, object] = {
        "gesture": "No Hand",
        "fingers": 0,
        "confidence": 0.0,
        "area": 0.0,
        "area_ratio": 0.0,
        "processed_image": "",
    }

    if contour is None:
        cv2.putText(output, "No hand detected", (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 255), 3)
        result["processed_image"] = encode_image_to_data_url(output)
        return result

    area = float(cv2.contourArea(contour))
    area_ratio = area / max(frame_area, 1.0)
    x, y, w, h = cv2.boundingRect(contour)
    rect_area = float(max(w * h, 1))
    extent = area / rect_area
    hull = cv2.convexHull(contour)
    hull_area = float(max(cv2.contourArea(hull), 1.0))
    solidity = area / hull_area

    fingers, defects = count_fingers_from_defects(contour, output)
    if fingers == 0 and area_ratio > 0.08 and solidity < 0.78:
        fingers = 5
    elif fingers >= 5:
        fingers = 5

    gesture, confidence = classify_gesture(fingers, area, area_ratio, extent, solidity)
    display_fingers = 5 if gesture == "Open Palm" else int(fingers)

    cv2.drawContours(output, [contour], -1, (0, 255, 120), 3)
    cv2.drawContours(output, [hull], -1, (255, 180, 0), 2)
    cv2.rectangle(output, (x, y), (x + w, y + h), (56, 189, 248), 2)
    overlay = output.copy()
    cv2.rectangle(overlay, (12, 12), (min(width - 12, 420), 142), (5, 8, 22), -1)
    output = cv2.addWeighted(overlay, 0.55, output, 0.45, 0)
    cv2.putText(output, f"Gesture: {gesture}", (26, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(output, f"Fingers: {display_fingers}  Confidence: {confidence:.2f}", (26, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (190, 240, 255), 2)
    cv2.putText(output, f"Area: {int(area)}  Defects: {defects}", (26, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 210, 210), 2)

    insert_log(gesture, display_fingers, confidence, area, area_ratio)
    result.update(
        {
            "gesture": gesture,
            "fingers": display_fingers,
            "confidence": round(confidence, 4),
            "area": round(area, 2),
            "area_ratio": round(area_ratio, 4),
            "processed_image": encode_image_to_data_url(output),
        }
    )
    return result


def stats_payload() -> Dict[str, object]:
    """Build statistics JSON using Pandas."""
    df = read_logs_dataframe()
    if df.empty:
        return {"total": 0, "by_gesture": [], "latest": []}
    grouped = df.groupby("gesture").size().reset_index(name="count").sort_values("count", ascending=False)
    latest = df.head(8)[["created_at", "gesture", "fingers", "confidence"]].to_dict(orient="records")
    return {
        "total": int(len(df)),
        "by_gesture": grouped.to_dict(orient="records"),
        "latest": latest,
    }


def create_report_files() -> Dict[str, object]:
    """Export logs to CSV and create a Matplotlib chart."""
    df = read_logs_dataframe()
    if df.empty:
        return {"ok": False, "message": "No gesture logs yet. Start camera first."}

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_name = f"gesture_logs_{stamp}.csv"
    chart_name = f"gesture_chart_{stamp}.png"
    csv_path = REPORT_DIR / csv_name
    chart_path = REPORT_DIR / chart_name
    df.to_csv(csv_path, index=False)

    counts = df.groupby("gesture").size().sort_values(ascending=True)
    plt.figure(figsize=(8, 4.8))
    counts.plot(kind="barh")
    plt.title("Hand Gesture Recognition Logs")
    plt.xlabel("Count")
    plt.ylabel("Gesture")
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150)
    plt.close()

    return {
        "ok": True,
        "csv_url": f"/reports/{csv_name}",
        "chart_url": f"/reports/{chart_name}",
    }


@app.route("/")
def index() -> str:
    """Render the single-page web application."""
    return render_template_string(PAGE)


@app.route("/api/health")
def health() -> Response:
    """Simple health endpoint for testing."""
    return jsonify({"ok": True, "app": APP_NAME, "time": now_text()})


@app.route("/api/analyze", methods=["POST"])
def api_analyze() -> Response:
    """Receive one browser frame and return recognition result."""
    payload = request.get_json(silent=True) or {}
    frame = decode_base64_image(str(payload.get("image", "")))
    if frame is None:
        return jsonify({"gesture": "No Hand", "fingers": 0, "confidence": 0, "error": "Invalid image"}), 400
    result = analyze_frame(frame)
    return jsonify(result)


@app.route("/api/stats")
def api_stats() -> Response:
    """Return database statistics."""
    return jsonify(stats_payload())


@app.route("/api/report")
def api_report() -> Response:
    """Create CSV and chart report."""
    return jsonify(create_report_files())


@app.route("/api/clear", methods=["POST"])
def api_clear() -> Response:
    """Clear all saved recognition logs."""
    init_database()
    with sqlite3.connect(DB_PATH) as con:
        con.execute("DELETE FROM gesture_logs")
        con.commit()
    return jsonify({"ok": True, "message": "Logs cleared"})


@app.route("/reports/<path:filename>")
def reports(filename: str) -> Response:
    """Serve generated report files."""
    return send_from_directory(REPORT_DIR, filename, as_attachment=False)


def launch_tkinter_panel() -> None:
    """Open a small optional desktop panel showing app status."""
    if tk is None:
        print("Tkinter is not available on this Python installation.")
        return
    root = tk.Tk()
    root.title(APP_NAME)
    root.geometry("460x260")
    root.configure(bg="#0f172a")
    title = tk.Label(root, text="Hand Gesture Recognition", fg="white", bg="#0f172a", font=("Segoe UI", 18, "bold"))
    title.pack(pady=(24, 8))
    info = tk.Label(
        root,
        text="Flask web app is running at:\nhttp://127.0.0.1:5000\n\nOpen this URL in Chrome/Edge and allow camera permission.",
        fg="#cbd5e1",
        bg="#0f172a",
        font=("Segoe UI", 11),
        justify="center",
    )
    info.pack(pady=8)

    def show_stats() -> None:
        data = stats_payload()
        text = f"Total logs: {data['total']}"
        if messagebox:
            messagebox.showinfo("Gesture Stats", text)
        else:
            print(text)

    btn = tk.Button(root, text="Show SQLite Stats", command=show_stats, bg="#0284c7", fg="white", relief="flat", padx=12, pady=8)
    btn.pack(pady=14)
    root.mainloop()


def run_flask(host: str, port: int, debug: bool) -> None:
    """Run the Flask server."""
    init_database()
    app.run(host=host, port=port, debug=debug, threaded=True)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Hand Gesture Recognition single-file project")
    parser.add_argument("--host", default="127.0.0.1", help="Flask host")
    parser.add_argument("--port", default=5000, type=int, help="Flask port")
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode")
    parser.add_argument("--desktop", action="store_true", help="Also open optional Tkinter status window")
    return parser.parse_args()


def main() -> None:
    """Program entry point."""
    args = parse_args()
    init_database()
    print("=" * 62)
    print(f"{APP_NAME} is starting")
    print(f"Open: http://{args.host}:{args.port}")
    print("Press CTRL+C to stop")
    print("=" * 62)
    if args.desktop:
        server_thread = threading.Thread(target=run_flask, args=(args.host, args.port, args.debug), daemon=True)
        server_thread.start()
        launch_tkinter_panel()
    else:
        run_flask(args.host, args.port, args.debug)


if __name__ == "__main__":
    main()
