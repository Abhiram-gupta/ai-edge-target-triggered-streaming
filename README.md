# AI-Powered Edge Filtering for Target-Triggered Cloud Streaming

##  Overview
This project demonstrates an **Edge AI system** that intelligently controls **when video data is streamed to the cloud**.  
Unlike traditional surveillance or drone systems that continuously upload video, this system activates cloud streaming **only when a designated target person is detected**, thereby reducing unnecessary data transmission.

The project simulates a **drone-to-cloud pipeline** using a webcam, focusing on **edge-side decision making** rather than continuous cloud recording.

---

##  Key Idea
> **Cloud streaming is event-driven and target-triggered, not continuous.**

The camera remains active at all times, but data is streamed to the cloud **only after identity verification of the target person at the edge**.

---

## System Architecture
```
Camera (Drone / Webcam)
↓
Edge AI Processing
(YOLO + Face Verification + Temporal Voting)
↓
Decision Engine
(Target Detected?)
↓
Conditional Cloud Streaming
(Target Frames Only)
```

---

##  Features
- YOLOv8-based person detection
- Face-based identity verification
- Temporal voting (70% rule) for stability
- Target-triggered cloud streaming
- Edge-side event storage
- Simulated cloud storage using local directory
- Bandwidth-efficient edge filtering

---

##  Cloud Simulation
Cloud streaming is **simulated** using a local directory named `cloud/`.

- Frames are saved to the cloud **only when the target is confirmed**
- Audience and irrelevant frames are **dropped at the edge**
- This abstraction can be replaced with real cloud services (AWS, Firebase, REST APIs)

---
```
##  Project Structure

Ai Edge/
├── edge/ # Core edge AI logic
│ ├── edge_computing.py
│ ├── face_matcher.py
│ ├── face_test.py
│ └── test_yolo.py
│
├── targets/ # Target reference images
├── cloud/ # Simulated cloud storage (ignored by git)
├── events/ # Edge-side events (ignored by git)
├── dashboard/ # (Planned) analytics & monitoring
│
├── yolov8n.pt # YOLOv8 model
├── README.md
├── requirements.txt
└── .gitignore
```

---

## ▶️ How to Run
```bash
1️⃣ Create virtual environment

python -m venv .venv

2️⃣ Activate environment
# Windows
.venv\Scripts\activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run edge system
python -m edge.edge_computing
Press Q to exit.
```
## 📸 Demo Output

### Target-triggered Cloud Streaming
![Target Streaming](dashboard/Output/output-1.png)

This output shows:
- Edge-side identity verification
- Streaming starts only when target is detected
- Frames selectively streamed to cloud
## 📸 Demo Outputs

### 🎯 Target-Person Triggered Streaming
![Target Streaming](dashboard/Output/output(target).png)

This output demonstrates:
- Target face successfully trained at the edge
- Streaming starts **only when the target person is detected**
- Frames are selectively streamed to the cloud
- Streaming stops immediately when the target is lost

---

### 📱 Non-Target (Electronics) Event Handling
![Electronics Events](dashboard/Output/output(electronics).png)

This output demonstrates:
- Edge-side detection of non-target objects (electronics)
- Events are logged locally at the edge
- **No cloud streaming occurs** for non-target entities
- Unnecessary data is filtered before reaching the cloud

### ✅  Version Information
```
v1.0.0 — Stable Release
Target-triggered cloud streaming

Edge-side identity verification

Bandwidth-aware filtering
```
### ✅ Future Work (v2.0)
```
Dashboard analytics (bandwidth statistics)

Target-only cloud streaming refinement

Real cloud backend integration

Visualization dashboard

Multi-target support
```

### ✅ Academic Relevance
```
This project aligns with concepts in:

Edge Computing

Computer Vision

AI-based Surveillance

Bandwidth Optimization

Distributed Systems
```

### 👤 Author
Abhiram
Undergraduate, Computer Science Engineering


---

