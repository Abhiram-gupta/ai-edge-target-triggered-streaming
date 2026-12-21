# Local demo

## Website console

From `C:\AI\Ai Edge` in PowerShell, run

```powershell
cd "C:\AI\Ai Edge"
.\.venv\Scripts\python.exe -m edge.web_app
```

Open http://127.0.0.1:8766. Upload one or more reference photos, select one,
choose whether to log electronics, and press **Start detection**. The console
shows the annotated camera preview and recent events. Stop detection before
changing the configuration. Press Ctrl+C in PowerShell to close the console.
Uploaded references are stored in `instance/web/targets/`. Use photos of
people who have agreed to the demo.

Run these commands from the project folder in two PowerShell windows.

## Edge camera

```powershell
.\.venv\Scripts\python.exe -m edge.edge_computing
```

Use a clear reference photo with one face at `targets/target.jpg`.
Press **Q** in the preview to stop. The default camera is index 0.
Use `--camera 1` for another camera, or `--target path\to\photo.jpg` for another reference.

The demo checks individual person regions. Three positive checks among the
last five associated checks are required, and the current check must also
pass. Ambiguous matches are skipped. The default cosine similarity threshold
is 0.7. You can set it with `--threshold 0.75` and change the face-check
frequency with `--face-interval 3`. Calibrate with consenting target and
non-target examples under the demo lighting before relying on results.

Confirmed target crops are saved locally to `cloud/` at most once per second.
Other detected people overlapping the crop are masked where their boxes
intersect. Detection can miss people, so review saved images before sharing.
Electronic objects are logged locally after three consecutive frames, with
a five-second cooldown per class. Supported classes are cell phone, laptop,
TV, keyboard, mouse, and remote. Event images and JSON metadata go to `events/`.
Cloud storage is simulated on disk.

## Dashboard

```powershell
.\.venv\Scripts\python.exe -m edge.local_dashboard
```

Open http://127.0.0.1:8765 in a browser. The dashboard refreshes every three
seconds and displays recent events from this demo. Stop it with Ctrl+C.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

If setting up a fresh environment, install `requirements.txt` first.
The first run may need to download DeepFace model weights. The default YOLO
weights file is `yolov8s.pt`; use `--model yolov8n.pt` to try the smaller model.
