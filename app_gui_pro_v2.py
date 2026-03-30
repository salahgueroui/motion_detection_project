import os
import cv2
import csv
import json
import time
import threading
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk


class MotionDetectionProV2:
    def __init__(self, root):
        self.root = root
        self.root.title("Motion Detection Pro v2")
        self.root.geometry("1360x840")
        self.root.minsize(1180, 720)

        self.running = False
        self.worker_thread = None
        self.cap = None
        self.writer = None

        self.frame_lock = threading.Lock()
        self.latest_frame_bgr = None
        self.last_tk_image = None

        # ---------- Vars ----------
        self.source_type = tk.StringVar(value="webcam")
        self.video_path = tk.StringVar(value="")
        self.output_dir = tk.StringVar(value="outputs")

        self.min_area = tk.IntVar(value=1200)
        self.threshold = tk.IntVar(value=25)
        self.blur_kernel = tk.IntVar(value=21)
        self.dilate_iter = tk.IntVar(value=2)
        self.erode_iter = tk.IntVar(value=1)
        self.history = tk.IntVar(value=500)
        self.var_threshold = tk.DoubleVar(value=25.0)
        self.min_motion_frames = tk.IntVar(value=3)
        self.max_no_motion_frames = tk.IntVar(value=10)
        self.snapshot_cooldown = tk.DoubleVar(value=2.0)

        self.save_video = tk.BooleanVar(value=False)
        self.save_snapshots = tk.BooleanVar(value=False)
        self.use_roi = tk.BooleanVar(value=False)
        self.roi_str = tk.StringVar(value="100,80,500,300")

        # IMPORTANT:
        # Si activé => affichage du masque à la place de la caméra
        self.show_mask_only = tk.BooleanVar(value=False)

        # Runtime stats
        self.status_var = tk.StringVar(value="Arrêté")
        self.fps_var = tk.StringVar(value="0.00")
        self.box_var = tk.StringVar(value="0")
        self.area_var = tk.StringVar(value="0")
        self.event_var = tk.StringVar(value="-")
        self.session_var = tk.StringVar(value="00:00:00")

        self.left_canvas = None
        self.session_start_time = None

        self._setup_theme()
        self._build_ui()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._ui_refresh_loop()
        self._session_clock_loop()

    # ---------- Theme ----------
    def _setup_theme(self):
        self.root.configure(bg="#16181d")
        style = ttk.Style()
        style.theme_use("clam")

        bg = "#16181d"
        panel = "#1f232b"
        panel2 = "#262c36"
        fg = "#e8ecf1"
        muted = "#9aa4b2"
        accent = "#4f8cff"

        style.configure(".", background=bg, foreground=fg, fieldbackground=panel2)
        style.configure("TFrame", background=bg)
        style.configure("Panel.TFrame", background=panel)
        style.configure("Panel2.TFrame", background=panel2)

        style.configure("TLabel", background=bg, foreground=fg)
        style.configure("Muted.TLabel", background=bg, foreground=muted)
        style.configure("Panel.TLabel", background=panel, foreground=fg)
        style.configure("Title.TLabel", background=bg, foreground=fg, font=("Segoe UI", 16, "bold"))

        style.configure("TButton", background=panel2, foreground=fg, borderwidth=1, padding=6)
        style.map("TButton", background=[("active", accent)], foreground=[("active", "white")])

        style.configure("Accent.TButton", background=accent, foreground="white")
        style.map("Accent.TButton", background=[("active", "#3f74d4")])

        style.configure("TCheckbutton", background=bg, foreground=fg)
        style.configure("TRadiobutton", background=bg, foreground=fg)
        style.configure("TLabelframe", background=bg, foreground=fg)
        style.configure("TLabelframe.Label", background=bg, foreground=fg)
        style.configure("TEntry", fieldbackground=panel2, foreground=fg)
        style.configure("TNotebook", background=bg, borderwidth=0)
        style.configure("TNotebook.Tab", background=panel2, foreground=fg, padding=(10, 6))
        style.map("TNotebook.Tab", background=[("selected", accent)], foreground=[("selected", "white")])

    # ---------- UI ----------
    def _build_ui(self):
        root_wrap = ttk.Frame(self.root, padding=10)
        root_wrap.pack(fill="both", expand=True)

        # Topbar
        top = ttk.Frame(root_wrap)
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text="Motion Detection Pro v2", style="Title.TLabel").pack(side="left")
        ttk.Label(top, text="Python + OpenCV", style="Muted.TLabel").pack(side="left", padx=12)

        self.start_btn = ttk.Button(top, text="▶ Démarrer", style="Accent.TButton", command=self.start)
        self.stop_btn = ttk.Button(top, text="■ Stop", command=self.stop, state="disabled")
        self.start_btn.pack(side="right", padx=(6, 0))
        self.stop_btn.pack(side="right")

        # Main split
        left_wrap = ttk.Frame(root_wrap, style="Panel.TFrame")
        right = ttk.Frame(root_wrap, style="Panel.TFrame", padding=10)
        left_wrap.pack(side="left", fill="y", padx=(0, 8))
        right.pack(side="left", fill="both", expand=True)

        # Left scrollable
        self.left_canvas = tk.Canvas(left_wrap, bg="#16181d", highlightthickness=0, width=420)
        yscroll = ttk.Scrollbar(left_wrap, orient="vertical", command=self.left_canvas.yview)
        self.left_canvas.configure(yscrollcommand=yscroll.set)
        yscroll.pack(side="right", fill="y")
        self.left_canvas.pack(side="left", fill="y")

        left = ttk.Frame(self.left_canvas, style="Panel.TFrame", padding=10)
        left_window = self.left_canvas.create_window((0, 0), window=left, anchor="nw")

        left.bind("<Configure>", lambda e: self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all")))
        self.left_canvas.bind("<Configure>", lambda e: self.left_canvas.itemconfig(left_window, width=e.width))

        def bind_mw(_):
            self.left_canvas.bind_all("<MouseWheel>", on_mw)
            self.left_canvas.bind_all("<Button-4>", on_mw)
            self.left_canvas.bind_all("<Button-5>", on_mw)

        def unbind_mw(_):
            self.left_canvas.unbind_all("<MouseWheel>")
            self.left_canvas.unbind_all("<Button-4>")
            self.left_canvas.unbind_all("<Button-5>")

        def on_mw(event):
            if event.delta:
                self.left_canvas.yview_scroll(int(-event.delta / 120), "units")
            else:
                if event.num == 4:
                    self.left_canvas.yview_scroll(-1, "units")
                elif event.num == 5:
                    self.left_canvas.yview_scroll(1, "units")

        self.left_canvas.bind("<Enter>", bind_mw)
        self.left_canvas.bind("<Leave>", unbind_mw)

        # Notebook controls
        nb = ttk.Notebook(left)
        nb.pack(fill="both", expand=True)

        tab_source = ttk.Frame(nb)
        tab_detect = ttk.Frame(nb)
        tab_options = ttk.Frame(nb)
        tab_profile = ttk.Frame(nb)

        nb.add(tab_source, text="Source")
        nb.add(tab_detect, text="Détection")
        nb.add(tab_options, text="Options")
        nb.add(tab_profile, text="Profil")

        # Source tab
        box_s = ttk.LabelFrame(tab_source, text="Entrée vidéo", padding=10)
        box_s.pack(fill="x", padx=6, pady=6)

        ttk.Radiobutton(box_s, text="Webcam", variable=self.source_type, value="webcam",
                        command=self._toggle_source).grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Radiobutton(box_s, text="Fichier vidéo", variable=self.source_type, value="file",
                        command=self._toggle_source).grid(row=0, column=1, sticky="w", padx=4, pady=4)

        self.file_entry = ttk.Entry(box_s, textvariable=self.video_path, width=34, state="disabled")
        self.file_entry.grid(row=1, column=0, columnspan=2, sticky="we", padx=4, pady=4)
        self.browse_btn = ttk.Button(box_s, text="Parcourir", command=self._browse_video, state="disabled")
        self.browse_btn.grid(row=1, column=2, padx=4, pady=4)

        # Detect tab
        box_d = ttk.LabelFrame(tab_detect, text="Paramètres algorithme", padding=10)
        box_d.pack(fill="x", padx=6, pady=6)

        self._line_entry(box_d, "min_area", self.min_area)
        self._line_entry(box_d, "threshold", self.threshold)
        self._line_entry(box_d, "blur_kernel (impair)", self.blur_kernel)
        self._line_entry(box_d, "dilate_iter", self.dilate_iter)
        self._line_entry(box_d, "erode_iter", self.erode_iter)
        self._line_entry(box_d, "history", self.history)
        self._line_entry(box_d, "var_threshold", self.var_threshold)
        self._line_entry(box_d, "min_motion_frames", self.min_motion_frames)
        self._line_entry(box_d, "max_no_motion_frames", self.max_no_motion_frames)

        # Options tab
        box_o = ttk.LabelFrame(tab_options, text="Sortie / Affichage", padding=10)
        box_o.pack(fill="x", padx=6, pady=6)

        ttk.Checkbutton(box_o, text="Sauvegarder vidéo annotée", variable=self.save_video).pack(anchor="w", pady=3)
        ttk.Checkbutton(box_o, text="Sauvegarder snapshots", variable=self.save_snapshots).pack(anchor="w", pady=3)

        # CE QUE TU AS DEMANDÉ:
        ttk.Checkbutton(
            box_o,
            text="Afficher uniquement le masque (à la place de la caméra)",
            variable=self.show_mask_only
        ).pack(anchor="w", pady=3)

        row_cool = ttk.Frame(box_o)
        row_cool.pack(fill="x", pady=(6, 2))
        ttk.Label(row_cool, text="snapshot_cooldown").pack(side="left")
        ttk.Entry(row_cool, textvariable=self.snapshot_cooldown, width=10).pack(side="right")

        ttk.Checkbutton(box_o, text="Utiliser ROI", variable=self.use_roi).pack(anchor="w", pady=(10, 3))
        row_roi = ttk.Frame(box_o)
        row_roi.pack(fill="x", pady=(2, 2))
        ttk.Label(row_roi, text='ROI "x,y,w,h"').pack(side="left")
        ttk.Entry(row_roi, textvariable=self.roi_str, width=18).pack(side="right")

        row_out = ttk.Frame(box_o)
        row_out.pack(fill="x", pady=(8, 2))
        ttk.Label(row_out, text="Output").pack(side="left")
        ttk.Entry(row_out, textvariable=self.output_dir, width=18).pack(side="left", padx=6)
        ttk.Button(row_out, text="Ouvrir", command=self.open_output_dir).pack(side="left")

        # Profile tab
        box_p = ttk.LabelFrame(tab_profile, text="Profils JSON", padding=10)
        box_p.pack(fill="x", padx=6, pady=6)

        ttk.Button(box_p, text="💾 Sauvegarder profil", command=self.save_profile).pack(fill="x", pady=4)
        ttk.Button(box_p, text="📂 Charger profil", command=self.load_profile).pack(fill="x", pady=4)

        # Logs
        logs = ttk.LabelFrame(left, text="Logs", padding=8)
        logs.pack(fill="both", expand=True, padx=6, pady=6)

        self.log_text = tk.Text(logs, height=14, bg="#0f1115", fg="#e6edf3", insertbackground="white", wrap="word")
        self.log_text.pack(fill="both", expand=True)

        # Right side
        stat_row = ttk.Frame(right)
        stat_row.pack(fill="x", pady=(0, 8))

        self._stat_card(stat_row, "Status", self.status_var, 0)
        self._stat_card(stat_row, "FPS", self.fps_var, 1)
        self._stat_card(stat_row, "Boxes", self.box_var, 2)
        self._stat_card(stat_row, "Area", self.area_var, 3)
        self._stat_card(stat_row, "Session", self.session_var, 4)

        event_frame = ttk.Frame(right, style="Panel2.TFrame", padding=8)
        event_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(event_frame, text="Dernier event:", style="Panel.TLabel").pack(side="left")
        ttk.Label(event_frame, textvariable=self.event_var, style="Panel.TLabel").pack(side="left", padx=6)

        preview_container = ttk.Frame(right, style="Panel2.TFrame")
        preview_container.pack(fill="both", expand=True)
        self.video_canvas = tk.Canvas(preview_container, bg="black", highlightthickness=0)
        self.video_canvas.pack(fill="both", expand=True)

    def _line_entry(self, parent, label, var):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label).pack(side="left")
        ttk.Entry(row, textvariable=var, width=12).pack(side="right")

    def _stat_card(self, parent, title, var, col):
        card = ttk.Frame(parent, style="Panel2.TFrame", padding=8)
        card.grid(row=0, column=col, sticky="ew", padx=4)
        parent.columnconfigure(col, weight=1)
        ttk.Label(card, text=title, style="Panel.TLabel").pack(anchor="w")
        ttk.Label(card, textvariable=var, style="Panel.TLabel", font=("Segoe UI", 12, "bold")).pack(anchor="w")

    # ---------- Helpers ----------
    def log(self, msg):
        t = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert("end", f"[{t}] {msg}\n")
        self.log_text.see("end")

    def _toggle_source(self):
        is_file = self.source_type.get() == "file"
        self.file_entry.configure(state=("normal" if is_file else "disabled"))
        self.browse_btn.configure(state=("normal" if is_file else "disabled"))

    def _browse_video(self):
        path = filedialog.askopenfilename(
            title="Choisir une vidéo",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if path:
            self.video_path.set(path)

    def open_output_dir(self):
        out = self.output_dir.get().strip() or "outputs"
        os.makedirs(out, exist_ok=True)
        os.system(f'xdg-open "{out}" >/dev/null 2>&1 &')

    def _parse_roi(self, text, fw, fh):
        try:
            x, y, w, h = [int(v.strip()) for v in text.split(",")]
            x = max(0, min(x, fw - 1))
            y = max(0, min(y, fh - 1))
            w = max(1, min(w, fw - x))
            h = max(1, min(h, fh - y))
            return x, y, w, h
        except Exception:
            return 0, 0, fw, fh

    def _write_csv_header_if_needed(self, csv_path):
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["event_type", "start_time", "end_time", "duration_sec", "max_boxes", "max_motion_area"])

    def _append_csv_event(self, csv_path, st, et, dur, mb, ma):
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["MOTION_EVENT", st, et, f"{dur:.3f}", mb, f"{ma:.2f}"])

    def _push_frame(self, bgr):
        with self.frame_lock:
            self.latest_frame_bgr = bgr.copy()

    # ---------- Profiles ----------
    def _collect_profile(self):
        return {
            "source_type": self.source_type.get(),
            "video_path": self.video_path.get(),
            "output_dir": self.output_dir.get(),
            "min_area": self.min_area.get(),
            "threshold": self.threshold.get(),
            "blur_kernel": self.blur_kernel.get(),
            "dilate_iter": self.dilate_iter.get(),
            "erode_iter": self.erode_iter.get(),
            "history": self.history.get(),
            "var_threshold": self.var_threshold.get(),
            "min_motion_frames": self.min_motion_frames.get(),
            "max_no_motion_frames": self.max_no_motion_frames.get(),
            "snapshot_cooldown": self.snapshot_cooldown.get(),
            "save_video": self.save_video.get(),
            "save_snapshots": self.save_snapshots.get(),
            "use_roi": self.use_roi.get(),
            "roi_str": self.roi_str.get(),
            "show_mask_only": self.show_mask_only.get(),
        }

    def _apply_profile(self, d):
        self.source_type.set(d.get("source_type", "webcam"))
        self.video_path.set(d.get("video_path", ""))
        self.output_dir.set(d.get("output_dir", "outputs"))
        self.min_area.set(d.get("min_area", 1200))
        self.threshold.set(d.get("threshold", 25))
        self.blur_kernel.set(d.get("blur_kernel", 21))
        self.dilate_iter.set(d.get("dilate_iter", 2))
        self.erode_iter.set(d.get("erode_iter", 1))
        self.history.set(d.get("history", 500))
        self.var_threshold.set(d.get("var_threshold", 25.0))
        self.min_motion_frames.set(d.get("min_motion_frames", 3))
        self.max_no_motion_frames.set(d.get("max_no_motion_frames", 10))
        self.snapshot_cooldown.set(d.get("snapshot_cooldown", 2.0))
        self.save_video.set(d.get("save_video", False))
        self.save_snapshots.set(d.get("save_snapshots", False))
        self.use_roi.set(d.get("use_roi", False))
        self.roi_str.set(d.get("roi_str", "100,80,500,300"))
        self.show_mask_only.set(d.get("show_mask_only", False))
        self._toggle_source()

    def save_profile(self):
        path = filedialog.asksaveasfilename(
            title="Sauvegarder profil",
            defaultextension=".json",
            filetypes=[("JSON", "*.json")]
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._collect_profile(), f, indent=2, ensure_ascii=False)
        self.log(f"Profil sauvegardé: {path}")

    def load_profile(self):
        path = filedialog.askopenfilename(title="Charger profil", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._apply_profile(data)
            self.log(f"Profil chargé: {path}")
        except Exception as e:
            messagebox.showerror("Erreur", f"Lecture profil impossible:\n{e}")

    # ---------- Validation ----------
    def validate(self):
        try:
            if self.source_type.get() == "file":
                p = self.video_path.get().strip()
                if not p or not os.path.exists(p):
                    return False, "Fichier vidéo invalide."

            if self.min_area.get() < 1:
                return False, "min_area doit être >= 1."
            if self.threshold.get() < 0 or self.threshold.get() > 255:
                return False, "threshold doit être entre 0 et 255."
            if self.blur_kernel.get() < 1:
                return False, "blur_kernel doit être >= 1."
            if self.min_motion_frames.get() < 1 or self.max_no_motion_frames.get() < 1:
                return False, "min/max motion frames doivent être >= 1."
            if self.snapshot_cooldown.get() < 0:
                return False, "snapshot_cooldown doit être >= 0."

            if self.use_roi.get():
                parts = [x.strip() for x in self.roi_str.get().split(",")]
                if len(parts) != 4:
                    return False, 'ROI invalide. Format: "x,y,w,h"'
                [int(x) for x in parts]
            return True, ""
        except Exception as e:
            return False, f"Paramètres invalides: {e}"

    # ---------- Controls ----------
    def start(self):
        ok, msg = self.validate()
        if not ok:
            messagebox.showerror("Erreur", msg)
            return
        self.running = True
        self.session_start_time = time.time()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.status_var.set("Démarrage...")
        self.log("Démarrage...")
        self.worker_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.worker_thread.start()

    def stop(self):
        self.running = False
        self.status_var.set("Arrêt demandé...")
        self.log("Arrêt demandé...")

    def on_close(self):
        self.running = False
        time.sleep(0.2)
        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        try:
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass
        self.root.destroy()

    # ---------- Processing ----------
    def _process_loop(self):
        source = 0 if self.source_type.get() == "webcam" else self.video_path.get().strip()

        out_dir = self.output_dir.get().strip() or "outputs"
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, "motion_events.csv")
        self._write_csv_header_if_needed(csv_path)

        snap_dir = os.path.join(out_dir, "snapshots")
        if self.save_snapshots.get():
            os.makedirs(snap_dir, exist_ok=True)

        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            self.log("ERREUR: impossible d'ouvrir la source.")
            self.status_var.set("Erreur source")
            self.start_btn.configure(state="normal")
            self.stop_btn.configure(state="disabled")
            return

        fw = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        fh = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        if fps is None or fps <= 1 or fps != fps:
            fps = 20.0

        if self.use_roi.get():
            x_roi, y_roi, w_roi, h_roi = self._parse_roi(self.roi_str.get(), fw, fh)
        else:
            x_roi, y_roi, w_roi, h_roi = 0, 0, fw, fh

        self.writer = None
        if self.save_video.get():
            out_video = os.path.join(out_dir, f"motion_annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(out_video, fourcc, fps, (fw, fh))
            self.log(f"Sortie vidéo: {out_video}")

        bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=self.history.get(),
            varThreshold=self.var_threshold.get(),
            detectShadows=True
        )

        motion_active = False
        motion_start_str = ""
        motion_start_ts = 0.0
        motion_frames = 0
        no_motion_frames = 0
        event_max_boxes = 0
        event_max_area = 0.0
        last_snap_ts = 0.0

        total_frames = 0
        t0 = time.time()
        self.status_var.set("En cours")
        self.log(f"ROI: x={x_roi}, y={y_roi}, w={w_roi}, h={h_roi}")

        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                self.log("Fin du flux vidéo.")
                break

            total_frames += 1
            disp = frame.copy()

            # ROI
            roi = frame[y_roi:y_roi + h_roi, x_roi:x_roi + w_roi]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            k = self.blur_kernel.get()
            if k % 2 == 0:
                k += 1
            gray = cv2.GaussianBlur(gray, (k, k), 0)

            fg = bg_sub.apply(gray)
            _, th = cv2.threshold(fg, self.threshold.get(), 255, cv2.THRESH_BINARY)
            th = cv2.dilate(th, None, iterations=self.dilate_iter.get())
            th = cv2.erode(th, None, iterations=self.erode_iter.get())

            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            boxes = 0
            area_sum = 0.0
            for c in contours:
                a = cv2.contourArea(c)
                if a < self.min_area.get():
                    continue
                boxes += 1
                area_sum += a
                x, y, w, h = cv2.boundingRect(c)
                gx, gy = x + x_roi, y + y_roi
                if not self.show_mask_only.get():
                    cv2.rectangle(disp, (gx, gy), (gx + w, gy + h), (0, 255, 0), 2)

            # LOGIQUE DEMANDÉE:
            # Si show_mask_only = True => on affiche uniquement le masque (plein écran preview)
            if self.show_mask_only.get():
                full_mask = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                full_mask[:, :] = 0
                full_mask[y_roi:y_roi + h_roi, x_roi:x_roi + w_roi] = th
                disp = cv2.cvtColor(full_mask, cv2.COLOR_GRAY2BGR)
            else:
                # mode caméra normale + ROI rectangle
                cv2.rectangle(disp, (x_roi, y_roi), (x_roi + w_roi, y_roi + h_roi), (255, 0, 0), 2)

            # Debounce events
            is_motion_now = boxes > 0
            if is_motion_now:
                motion_frames += 1
                no_motion_frames = 0
            else:
                no_motion_frames += 1
                motion_frames = max(0, motion_frames - 1)

            if (not motion_active) and (motion_frames >= self.min_motion_frames.get()):
                motion_active = True
                motion_start_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                motion_start_ts = time.time()
                event_max_boxes = boxes
                event_max_area = area_sum
                self.event_var.set(f"START {motion_start_str}")
                self.log(f"EVENT START {motion_start_str}")

            if motion_active:
                event_max_boxes = max(event_max_boxes, boxes)
                event_max_area = max(event_max_area, area_sum)

                if self.save_snapshots.get():
                    now_ts = time.time()
                    if now_ts - last_snap_ts >= self.snapshot_cooldown.get():
                        snap_path = os.path.join(snap_dir, f"motion_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg")
                        cv2.imwrite(snap_path, disp)
                        last_snap_ts = now_ts

            if motion_active and (no_motion_frames >= self.max_no_motion_frames.get()):
                end_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                dur = time.time() - motion_start_ts
                self._append_csv_event(csv_path, motion_start_str, end_str, dur, event_max_boxes, event_max_area)
                self.event_var.set(f"END {end_str}")
                self.log(f"EVENT END {end_str} | {dur:.2f}s")
                motion_active = False
                motion_start_str = ""
                motion_start_ts = 0.0
                motion_frames = 0
                no_motion_frames = 0
                event_max_boxes = 0
                event_max_area = 0.0

            status = "MOUVEMENT" if (motion_active or is_motion_now) else "CALME"
            elapsed = max(time.time() - t0, 1e-6)
            live_fps = total_frames / elapsed

            # Texte overlay
            c = (0, 0, 255) if status == "MOUVEMENT" else (255, 255, 255)
            cv2.putText(disp, f"Status: {status}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, c, 2)
            cv2.putText(disp, f"Boxes: {boxes}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(disp, f"Area: {area_sum:.0f}", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(disp, f"FPS: {live_fps:.2f}", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            self.status_var.set(status)
            self.fps_var.set(f"{live_fps:.2f}")
            self.box_var.set(str(boxes))
            self.area_var.set(f"{area_sum:.0f}")

            if self.writer is not None:
                self.writer.write(disp)

            self._push_frame(disp)

        # Close open event on end
        if motion_active:
            end_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            dur = time.time() - motion_start_ts
            self._append_csv_event(csv_path, motion_start_str, end_str, dur, event_max_boxes, event_max_area)
            self.log(f"EVENT END(forced) {end_str}")

        try:
            if self.cap is not None:
                self.cap.release()
        except Exception:
            pass
        try:
            if self.writer is not None:
                self.writer.release()
        except Exception:
            pass

        self.cap = None
        self.writer = None
        self.running = False
        self.status_var.set("Arrêté")
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.log("Détection arrêtée.")

    # ---------- UI refresh ----------
    def _ui_refresh_loop(self):
        with self.frame_lock:
            frame = self.latest_frame_bgr
            self.latest_frame_bgr = None

        if frame is not None:
            self._draw_frame(self.video_canvas, frame)

        self.root.after(30, self._ui_refresh_loop)

    def _draw_frame(self, canvas, bgr):
        cw = max(canvas.winfo_width(), 2)
        ch = max(canvas.winfo_height(), 2)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

        im = Image.fromarray(resized)
        imgtk = ImageTk.PhotoImage(im)
        self.last_tk_image = imgtk

        canvas.delete("all")
        x = (cw - nw) // 2
        y = (ch - nh) // 2
        canvas.create_image(x, y, anchor="nw", image=imgtk)

    def _session_clock_loop(self):
        if self.running and self.session_start_time is not None:
            sec = int(time.time() - self.session_start_time)
            hh = sec // 3600
            mm = (sec % 3600) // 60
            ss = sec % 60
            self.session_var.set(f"{hh:02d}:{mm:02d}:{ss:02d}")
        else:
            if not self.running:
                self.session_var.set("00:00:00")
        self.root.after(500, self._session_clock_loop)


def main():
    root = tk.Tk()
    app = MotionDetectionProV2(root)
    root.mainloop()


if __name__ == "__main__":
    main()