# 🚗 Smart Driver Monitoring System

A real-time AI-powered system that detects **lane lines** and **driver drowsiness** simultaneously using a webcam.

---

## 📁 Project Structure

```
SmartDriverMonitor/
├── main.py                  # Entry point – runs the full system
├── lane_detection.py        # OpenCV-based lane line detection
├── drowsiness_detection.py  # MediaPipe + CNN drowsiness detection
├── model_training.py        # Train / retrain the CNN eye-state model
├── requirements.txt         # Python dependencies
├── eye_state_model.h5       # ← Generated after training (place here)
└── dataset/                 # ← Your eye dataset (see below)
    ├── train/
    │   ├── open/
    │   └── closed/
    └── test/
        ├── open/
        └── closed/
```

---

## ⚙️ Setup

```bash
# 1. Clone / unzip the project
cd SmartDriverMonitor

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🏋️ Train the CNN Model (optional but recommended)

```bash
# Option A – Use your own eye dataset (MRL / CEW / Kaggle)
#   Place images in dataset/train/open, dataset/train/closed, etc.
python model_training.py

# Option B – Quick synthetic demo (no real dataset needed)
python model_training.py
# → type 'y' when prompted to generate synthetic data
```

After training, `eye_state_model.h5` is saved in the project root.
If no model is found, the system falls back to EAR-only detection.

---

## ▶️ Run the System

```bash
python main.py
```

Press **Q** to quit.

---

## 🧠 How It Works

### Lane Detection (`lane_detection.py`)
| Step | Method |
|---|---|
| Grayscale + Gaussian Blur | Noise reduction |
| Canny Edge Detection | Edge map |
| Trapezoidal ROI Mask | Focus on road area |
| Hough Transform | Detect line segments |
| Slope grouping + EMA smoothing | Stable left/right lanes |
| Polygon fill | Green lane overlay |

### Drowsiness Detection (`drowsiness_detection.py`)
| Step | Method |
|---|---|
| MediaPipe FaceMesh | 468 facial landmarks |
| Eye Aspect Ratio (EAR) | Geometric blink detector |
| CNN classifier | 24×24 grayscale eye patch → open/closed |
| Frame counter | Triggers alert after N consecutive closed frames |
| Audio alarm | Cross-platform beep / bell |

---

## 📊 Recommended Eye Datasets

| Dataset | Link |
|---|---|
| MRL Eye Dataset | http://mrl.cs.vsb.cz/eyedataset |
| CEW (Closed Eyes in the Wild) | Search on Kaggle |
| Drowsiness Dataset | https://www.kaggle.com/datasets/prasadvpatil/mrl-dataset |

---

## 🔧 Tuning Parameters

| File | Parameter | Default | Description |
|---|---|---|---|
| `drowsiness_detection.py` | `EAR_THRESHOLD` | `0.25` | EAR below this = eye closed |
| `drowsiness_detection.py` | `CLOSED_FRAMES` | `20` | Frames before alarm (~0.66 s) |
| `model_training.py` | `EPOCHS` | `30` | Training epochs |
| `lane_detection.py` | `smoothing` | `0.8` | EMA factor for lane jitter |
