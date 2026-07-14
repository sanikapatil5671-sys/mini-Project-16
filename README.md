# Hand Gesture Recognition - One Code Project

This is an easy VS Code project with one main code file: `app.py`.

## Technologies used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Flask
- SQLite
- Tkinter optional desktop status window
- HTML, CSS, JavaScript inside `app.py`

## How to run in VS Code

1. Extract the ZIP.
2. Open the folder in VS Code.
3. Open VS Code terminal.
4. Run these commands:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

If you are using Linux/Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

5. Open this URL in browser:

```text
http://127.0.0.1:5000
```

6. Click **Start Camera** and allow camera permission.

## Optional Tkinter mode

```bash
python app.py --desktop
```

## Notes

This project uses OpenCV skin-color segmentation and convexity defects. It does not need MediaPipe. Accuracy depends on light, camera quality, and background.
