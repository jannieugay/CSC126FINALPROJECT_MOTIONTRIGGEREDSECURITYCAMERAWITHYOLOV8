"""
Motion Security Camera - Desktop Application (Tkinter GUI)
CSC 126 - Computer Vision Midterm Project

GUI front-end for motion_security.py. All detection logic (MOG2, contours,
Haar cascade, drawing, logging) is reused from that module.

Run:    python app.py
Build:  see build_exe.bat  (PyInstaller -> dist/MotionSecurityCamera.exe)
"""

import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from collections import deque
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# Allow importing motion_security whether run from root or app/
_APP_SUBDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
if os.path.isdir(_APP_SUBDIR) and _APP_SUBDIR not in sys.path:
    sys.path.insert(0, _APP_SUBDIR)

import motion_security as ms

try:
    import winsound          # Windows only
except ImportError:
    winsound = None

VIDEO_W = 480                # display width of the main video panel
MASK_W = 320                 # display width of the mask panel
BG = "#1e1e24"
PANEL = "#2a2a33"
FG = "#e8e8ee"
ACCENT = "#3ddc84"
DANGER = "#ff4d4d"


def app_dir():
    """Folder next to the .exe (when frozen) or next to this script."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def open_path(path):
    """Open a file or folder with the default OS program."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception as exc:
        messagebox.showerror("Open failed", str(exc))


def beep():
    if winsound is not None:
        threading.Thread(
            target=lambda: winsound.Beep(1000, 300), daemon=True).start()


class SecurityApp:
    def __init__(self, root):
        self.root = root
        root.title("Motion-Triggered Security Camera")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.output_dir = os.path.join(app_dir(), "output")

        # --- runtime state ---
        self.capture = None
        self.subtractor = None
        self.face_cascade = None
        self.yolo_model = None
        self.writer = None
        self.trail = deque(maxlen=ms.TRAIL_LENGTH)
        self.running = False
        self.paused = False
        self.frame_number = 0
        self.last_alert = 0.0
        self.alarm_until = 0.0
        self.fps = 0.0
        self.prev_time = time.time()
        self.source_fps = 0.0
        self.last_annotated = None
        self.snapshot_dir = None
        self.log_path = None
        self.alert_count = 0

        # --- tk variables ---
        self.source_mode = tk.StringVar(value="webcam")
        self.webcam_index = tk.StringVar(value="0")
        self.video_path = tk.StringVar(value="")
        self.min_area = tk.IntVar(value=1200)
        self.cooldown = tk.DoubleVar(value=3.0)
        default_weights = os.path.join(
            app_dir(), "runs", "detect", "security_yolo", "weights", "best.pt"
        )
        self.use_yolo = tk.BooleanVar(value=os.path.exists(default_weights))
        self.yolo_weights = tk.StringVar(value=default_weights)
        self.yolo_conf = tk.DoubleVar(value=0.40)
        self.use_faces = tk.BooleanVar(value=False)
        self.save_video = tk.BooleanVar(value=False)
        self.sound = tk.BooleanVar(value=True)
        self.show_mask = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Idle - choose a source and press Start")

        self._build_ui()
        self._show_placeholder()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=PANEL, foreground=FG)
        style.configure("TCheckbutton", background=PANEL, foreground=FG)
        style.configure("TRadiobutton", background=PANEL, foreground=FG)
        style.configure("TLabelframe", background=PANEL, foreground=FG)
        style.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT)
        style.configure("Treeview", background="#15151a", foreground=FG,
                        fieldbackground="#15151a", rowheight=22)
        style.configure("Treeview.Heading", background=PANEL, foreground=FG)

        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True, padx=10, pady=10)

        # ---------- left: controls ----------
        left = ttk.Frame(main, style="Panel.TFrame")
        left.grid(row=0, column=0, sticky="ns", padx=(0, 10))
        left.configure(padding=10)

        src = ttk.LabelFrame(left, text="Source", padding=8)
        src.pack(fill="x", pady=(0, 8))
        ttk.Radiobutton(src, text="Webcam", value="webcam",
                        variable=self.source_mode).grid(row=0, column=0, sticky="w")
        ttk.Entry(src, textvariable=self.webcam_index, width=4).grid(
            row=0, column=1, padx=6)
        ttk.Radiobutton(src, text="Video file", value="file",
                        variable=self.source_mode).grid(row=1, column=0, sticky="w")
        ttk.Button(src, text="Browse...", command=self.browse_video).grid(
            row=1, column=1, padx=6, pady=4)
        ttk.Label(src, textvariable=self.video_path, wraplength=200).grid(
            row=2, column=0, columnspan=2, sticky="w")

        det = ttk.LabelFrame(left, text="Detection", padding=8)
        det.pack(fill="x", pady=(0, 8))
        ttk.Label(det, text="Sensitivity (min area, lower = more sensitive)").pack(
            anchor="w")
        ttk.Scale(det, from_=200, to=10000, variable=self.min_area,
                  command=lambda v: self.min_area.set(int(float(v)))).pack(fill="x")
        ttk.Label(det, textvariable=self.min_area).pack(anchor="e")
        ttk.Label(det, text="Snapshot cooldown (seconds)").pack(anchor="w")
        ttk.Scale(det, from_=1, to=10, variable=self.cooldown,
                  command=lambda v: self.cooldown.set(round(float(v), 1))).pack(fill="x")
        ttk.Label(det, textvariable=self.cooldown).pack(anchor="e")

        opt = ttk.LabelFrame(left, text="Options", padding=8)
        opt.pack(fill="x", pady=(0, 8))
        ttk.Checkbutton(opt, text="YOLOv8 detection (best.pt)",
                        variable=self.use_yolo).pack(anchor="w")
        yolo_row = ttk.Frame(opt, style="Panel.TFrame")
        yolo_row.pack(fill="x", pady=(2, 4))
        ttk.Entry(yolo_row, textvariable=self.yolo_weights, width=20).pack(
            side="left", fill="x", expand=True)
        ttk.Button(yolo_row, text="...", width=3,
                   command=self.browse_weights).pack(side="left", padx=(4, 0))
        ttk.Label(opt, text="YOLOv8 confidence threshold").pack(anchor="w")
        ttk.Scale(opt, from_=0.1, to=0.9, variable=self.yolo_conf,
                  command=lambda v: self.yolo_conf.set(round(float(v), 2))).pack(fill="x")
        ttk.Label(opt, textvariable=self.yolo_conf).pack(anchor="e")
        ttk.Checkbutton(opt, text="Face detection (Haar cascade)",
                        variable=self.use_faces).pack(anchor="w")
        ttk.Checkbutton(opt, text="Save annotated video",
                        variable=self.save_video).pack(anchor="w")
        ttk.Checkbutton(opt, text="Sound alert (Windows)",
                        variable=self.sound).pack(anchor="w")
        ttk.Checkbutton(opt, text="Show foreground mask",
                        variable=self.show_mask,
                        command=self._toggle_mask).pack(anchor="w")

        btns = ttk.Frame(left, style="Panel.TFrame")
        btns.pack(fill="x", pady=(0, 8))
        self.start_btn = ttk.Button(btns, text="Start", command=self.start)
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        self.pause_btn = ttk.Button(btns, text="Pause", command=self.toggle_pause,
                                    state="disabled")
        self.pause_btn.grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        self.stop_btn = ttk.Button(btns, text="Stop", command=self.stop,
                                   state="disabled")
        self.stop_btn.grid(row=1, column=0, sticky="ew", padx=2, pady=2)
        self.shot_btn = ttk.Button(btns, text="Screenshot", command=self.manual_shot,
                                   state="disabled")
        self.shot_btn.grid(row=1, column=1, sticky="ew", padx=2, pady=2)
        btns.columnconfigure(0, weight=1)
        btns.columnconfigure(1, weight=1)

        ttk.Button(left, text="Open output folder",
                   command=self.open_output).pack(fill="x")

        # ---------- right: video + log ----------
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        self.banner = tk.Label(right, text="STATUS: CLEAR", bg="#1f6f43", fg="white",
                               font=("Segoe UI", 14, "bold"), pady=6)
        self.banner.pack(fill="x")

        videos = ttk.Frame(right)
        videos.pack(pady=8)
        self.video_label = tk.Label(videos, bg="black")
        self.video_label.grid(row=0, column=0, padx=(0, 6))
        self.mask_label = tk.Label(videos, bg="black")
        self.mask_label.grid(row=0, column=1)

        logbox = ttk.LabelFrame(right, text="Alert log (double-click to open snapshot)",
                                padding=6)
        logbox.pack(fill="both", expand=True)
        cols = ("time", "frame", "regions", "area", "snapshot")
        self.tree = ttk.Treeview(logbox, columns=cols, show="headings", height=6)
        for col, width in zip(cols, (140, 60, 70, 70, 220)):
            self.tree.heading(col, text=col.capitalize())
            self.tree.column(col, width=width, anchor="w")
        scroll = ttk.Scrollbar(logbox, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<Double-1>", self.open_selected_snapshot)

        tk.Label(self.root, textvariable=self.status, bg="#15151a", fg=FG,
                 anchor="w", padx=10).pack(fill="x", side="bottom")

    def _toggle_mask(self):
        if self.show_mask.get():
            self.mask_label.grid()
        else:
            self.mask_label.grid_remove()

    def _show_placeholder(self):
        h = int(VIDEO_W * 3 / 4)
        img = np.zeros((h, VIDEO_W, 3), dtype=np.uint8)
        cv2.putText(img, "No video", (VIDEO_W // 2 - 70, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (120, 120, 120), 2)
        self._set_image(self.video_label, img)
        mh = int(MASK_W * 3 / 4)
        self._set_image(self.mask_label, np.zeros((mh, MASK_W, 3), dtype=np.uint8))

    def _set_image(self, label, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        label.configure(image=photo)
        label.image = photo          # keep a reference

    def _set_banner(self, alarm):
        if alarm:
            self.banner.configure(text="INTRUDER DETECTED", bg=DANGER)
        else:
            self.banner.configure(text="STATUS: CLEAR", bg="#1f6f43")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def browse_video(self):
        path = filedialog.askopenfilename(
            title="Choose a video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if path:
            self.video_path.set(path)
            self.source_mode.set("file")

    def browse_weights(self):
        path = filedialog.askopenfilename(
            title="Choose YOLOv8 weights (.pt)",
            filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")])
        if path:
            self.yolo_weights.set(path)
            self.use_yolo.set(True)

    def open_output(self):
        os.makedirs(self.output_dir, exist_ok=True)
        open_path(self.output_dir)

    def open_selected_snapshot(self, _event):
        sel = self.tree.selection()
        if not sel or self.snapshot_dir is None:
            return
        name = self.tree.item(sel[0])["values"][4]
        path = os.path.join(self.snapshot_dir, str(name))
        if os.path.exists(path):
            open_path(path)

    def manual_shot(self):
        if self.last_annotated is not None:
            name = ms.save_snapshot(self.last_annotated, self.snapshot_dir,
                                    prefix="manual")
            self.status.set(f"Saved screenshot: {name}")

    def start(self):
        if self.running:
            return
        if self.source_mode.get() == "webcam":
            idx = self.webcam_index.get().strip()
            if not idx.isdigit():
                messagebox.showerror("Invalid source", "Webcam index must be a number.")
                return
            capture = cv2.VideoCapture(int(idx))
            label = f"webcam {idx}"
        else:
            path = self.video_path.get()
            if not path or not os.path.exists(path):
                messagebox.showerror("No video", "Choose a video file first.")
                return
            capture = cv2.VideoCapture(path)
            label = os.path.basename(path)

        if not capture.isOpened():
            messagebox.showerror("Cannot open source",
                                 f"Could not open {label}.")
            return

        self.capture = capture
        self.source_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        self.snapshot_dir, self.log_path = ms.prepare_output_folders(self.output_dir)
        self.subtractor = ms.create_background_subtractor()
        self.face_cascade = ms.load_face_cascade() if self.use_faces.get() else None
        self.yolo_model = (
            ms.load_yolo_model(self.yolo_weights.get().strip())
            if self.use_yolo.get() else None
        )
        self.trail.clear()
        self.writer = None
        self.frame_number = 0
        self.last_alert = 0.0
        self.alarm_until = 0.0
        self.fps = 0.0
        self.prev_time = time.time()
        self.paused = False
        self.running = True

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.pause_btn.configure(state="normal", text="Pause")
        self.shot_btn.configure(state="normal")
        self.status.set(f"Running on {label} - learning background...")
        self._tick()

    def toggle_pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self.pause_btn.configure(text="Resume" if self.paused else "Pause")
        self.status.set("Paused" if self.paused else "Running")

    def stop(self, message="Stopped"):
        self.running = False
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.pause_btn.configure(state="disabled", text="Pause")
        self.shot_btn.configure(state="disabled")
        self._set_banner(False)
        self.status.set(f"{message}. {self.alert_count} alert(s) this session. "
                        f"Results in: {self.output_dir}")

    def on_close(self):
        if self.running:
            self.stop()
        self.root.destroy()

    # ------------------------------------------------------------------
    # Main processing loop (runs via Tk's after(), no threads needed)
    # ------------------------------------------------------------------
    def _tick(self):
        if not self.running:
            return
        started = time.time()

        if not self.paused:
            ok, raw = self.capture.read()
            if not ok:
                self.stop("Video ended / camera error")
                return
            self._process(raw)

        # keep video files near real-time speed
        if self.source_fps > 0 and self.source_mode.get() == "file":
            delay = int(1000 / self.source_fps - (time.time() - started) * 1000)
        else:
            delay = 1
        self.root.after(max(delay, 1), self._tick)

    def _process(self, raw):
        self.frame_number += 1
        frame = ms.resize_frame(raw)
        gray = ms.preprocess(frame)
        mask = ms.get_motion_mask(self.subtractor, gray)

        regions = []
        if self.frame_number > ms.WARMUP_FRAMES:
            regions = ms.find_motion_regions(mask, int(self.min_area.get()))
        ms.update_trail(self.trail, regions)

        faces = []
        if self.face_cascade is not None and regions:
            faces = ms.detect_faces(
                self.face_cascade, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), regions)

        yolo_detections = []
        if self.yolo_model is not None:
            yolo_detections = ms.detect_yolo(
                self.yolo_model, frame, conf=float(self.yolo_conf.get()))

        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(now - self.prev_time, 1e-6))
        self.prev_time = now

        triggered = bool(regions) or bool(yolo_detections)
        if triggered:
            self.alarm_until = now + 1.0
            if now - self.last_alert >= float(self.cooldown.get()):
                self.last_alert = now
                saved = ms.draw_results(frame, regions, faces, self.trail, True,
                                        self.frame_number, self.fps, yolo_detections)
                name = ms.save_snapshot(saved, self.snapshot_dir)
                log_regions = regions if regions else [
                    ((x, y, w, h), w * h) for (x, y, w, h, _, _) in yolo_detections
                ]
                ms.log_event(self.log_path, self.frame_number, log_regions, name)
                self._add_log_row(log_regions, name)
                if self.sound.get():
                    beep()

        alarm = now < self.alarm_until
        annotated = ms.draw_results(frame, regions, faces, self.trail, alarm,
                                    self.frame_number, self.fps, yolo_detections)
        self.last_annotated = annotated

        if self.save_video.get():
            if self.writer is None:
                h, w = annotated.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.writer = cv2.VideoWriter(
                    os.path.join(self.output_dir, "annotated.mp4"), fourcc, 20.0, (w, h))
            self.writer.write(annotated)

        # ---- show on screen ----
        self._set_banner(alarm)
        self._set_image(self.video_label, annotated)
        if self.show_mask.get():
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mh = int(mask_bgr.shape[0] * MASK_W / mask_bgr.shape[1])
            self._set_image(self.mask_label, cv2.resize(mask_bgr, (MASK_W, mh)))

        if self.frame_number == ms.WARMUP_FRAMES + 1:
            self.status.set("Running - monitoring for motion")

    def _add_log_row(self, regions, snapshot_name):
        self.alert_count += 1
        largest = int(max(area for _, area in regions))
        self.tree.insert("", 0, values=(
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            self.frame_number, len(regions), largest, snapshot_name))


def main():
    root = tk.Tk()
    SecurityApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
