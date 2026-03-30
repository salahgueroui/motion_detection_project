import cv2
import argparse
import os
import csv
import time
from datetime import datetime


def ensure_dir(path: str):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def parse_source(source_arg: str):
    return int(source_arg) if source_arg.isdigit() else source_arg


def parse_roi(roi_str: str, frame_w: int, frame_h: int):
    """
    Parse ROI string format: "x,y,w,h"
    Returns (x, y, w, h) clamped to frame bounds.
    If empty or invalid, returns full frame ROI.
    """
    if not roi_str:
        return 0, 0, frame_w, frame_h
    try:
        x, y, w, h = [int(v.strip()) for v in roi_str.split(",")]
        x = max(0, min(x, frame_w - 1))
        y = max(0, min(y, frame_h - 1))
        w = max(1, min(w, frame_w - x))
        h = max(1, min(h, frame_h - y))
        return x, y, w, h
    except Exception:
        print("[WARN] ROI invalide. Utilisation de l'image complète.")
        return 0, 0, frame_w, frame_h


def create_video_writer(output_path: str, fps: float, width: int, height: int):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(output_path, fourcc, fps, (width, height))


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ts_filename():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def write_csv_header_if_needed(csv_path: str):
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["event_type", "start_time", "end_time", "duration_sec", "max_boxes", "max_motion_area"])


def append_csv_event(csv_path: str, event_type: str, start_t: str, end_t: str, duration: float, max_boxes: int, max_area: float):
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([event_type, start_t, end_t, f"{duration:.3f}", max_boxes, f"{max_area:.2f}"])


def main():
    parser = argparse.ArgumentParser(description="Projet avancé: Détection de mouvement en vidéo (Python + OpenCV)")
    parser.add_argument("--source", type=str, default="0", help='Source vidéo: "0" webcam ou chemin vidéo')
    parser.add_argument("--min-area", type=int, default=1200, help="Aire minimale contour mouvement")
    parser.add_argument("--threshold", type=int, default=25, help="Seuil binaire")
    parser.add_argument("--blur-kernel", type=int, default=21, help="Kernel Gaussian (impair)")
    parser.add_argument("--dilate-iter", type=int, default=2, help="Itérations de dilatation")
    parser.add_argument("--erode-iter", type=int, default=1, help="Itérations d'érosion")
    parser.add_argument("--history", type=int, default=500, help="Historique MOG2")
    parser.add_argument("--var-threshold", type=float, default=25.0, help="VarThreshold MOG2")
    parser.add_argument("--show-mask", action="store_true", help="Afficher masque binaire")
    parser.add_argument("--save-video", action="store_true", help="Sauvegarder vidéo annotée")
    parser.add_argument("--save-snapshots", action="store_true", help="Sauvegarder snapshots lors d'alertes")
    parser.add_argument("--snapshot-cooldown", type=float, default=2.0, help="Cooldown en secondes entre snapshots")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Dossier de sortie")
    parser.add_argument("--roi", type=str, default="", help='Zone d’intérêt: "x,y,w,h" (optionnel)')
    parser.add_argument("--min-motion-frames", type=int, default=3, help="Nb min frames consécutives pour valider START")
    parser.add_argument("--max-no-motion-frames", type=int, default=10, help="Nb frames sans mouvement pour valider END")
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    snapshots_dir = os.path.join(args.output_dir, "snapshots")
    if args.save_snapshots:
        ensure_dir(snapshots_dir)

    csv_path = os.path.join(args.output_dir, "motion_events.csv")
    write_csv_header_if_needed(csv_path)

    source = parse_source(args.source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Impossible d'ouvrir la source: {args.source}")
        return

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 1 or fps != fps:
        fps = 20.0

    x_roi, y_roi, w_roi, h_roi = parse_roi(args.roi, frame_w, frame_h)

    writer = None
    if args.save_video:
        video_path = os.path.join(args.output_dir, f"motion_annotated_{ts_filename()}.mp4")
        writer = create_video_writer(video_path, fps, frame_w, frame_h)
        print(f"[INFO] Sauvegarde vidéo: {video_path}")

    bg_sub = cv2.createBackgroundSubtractorMOG2(
        history=args.history,
        varThreshold=args.var_threshold,
        detectShadows=True
    )

    motion_active = False
    motion_start_str = ""
    motion_start_ts = 0.0
    motion_frames = 0
    no_motion_frames = 0

    event_max_boxes = 0
    event_max_area = 0.0

    last_snapshot_ts = 0.0
    total_frames = 0
    t0 = time.time()

    print("[INFO] Démarré. Appuyez sur 'q' pour quitter.")
    print(f"[INFO] ROI: x={x_roi}, y={y_roi}, w={w_roi}, h={h_roi}")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("[INFO] Fin de flux / lecture impossible.")
            break

        total_frames += 1
        display = frame.copy()

        # Dessin ROI
        cv2.rectangle(display, (x_roi, y_roi), (x_roi + w_roi, y_roi + h_roi), (255, 0, 0), 2)
        roi = frame[y_roi:y_roi + h_roi, x_roi:x_roi + w_roi]

        # Preprocess
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        k = args.blur_kernel if args.blur_kernel % 2 == 1 else args.blur_kernel + 1
        gray = cv2.GaussianBlur(gray, (k, k), 0)

        fg = bg_sub.apply(gray)
        _, th = cv2.threshold(fg, args.threshold, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, None, iterations=args.dilate_iter)
        th = cv2.erode(th, None, iterations=args.erode_iter)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detected_boxes = 0
        current_total_area = 0.0

        for c in contours:
            area = cv2.contourArea(c)
            if area < args.min_area:
                continue
            detected_boxes += 1
            current_total_area += area
            x, y, w, h = cv2.boundingRect(c)

            # Remap coordonnées ROI -> frame globale
            gx, gy = x + x_roi, y + y_roi
            cv2.rectangle(display, (gx, gy), (gx + w, gy + h), (0, 255, 0), 2)

        is_motion_now = detected_boxes > 0

        # Debounce logique START / END
        if is_motion_now:
            motion_frames += 1
            no_motion_frames = 0
        else:
            no_motion_frames += 1
            motion_frames = max(0, motion_frames - 1)

        # START event
        if (not motion_active) and (motion_frames >= args.min_motion_frames):
            motion_active = True
            motion_start_str = now_str()
            motion_start_ts = time.time()
            event_max_boxes = detected_boxes
            event_max_area = current_total_area
            print(f"[EVENT] START {motion_start_str}")

        # En cours d'événement: update max stats
        if motion_active:
            event_max_boxes = max(event_max_boxes, detected_boxes)
            event_max_area = max(event_max_area, current_total_area)

            # Snapshot avec cooldown
            if args.save_snapshots:
                now_ts = time.time()
                if now_ts - last_snapshot_ts >= args.snapshot_cooldown:
                    snap_name = f"motion_{ts_filename()}.jpg"
                    snap_path = os.path.join(snapshots_dir, snap_name)
                    cv2.imwrite(snap_path, display)
                    last_snapshot_ts = now_ts

        # END event
        if motion_active and (no_motion_frames >= args.max_no_motion_frames):
            end_str = now_str()
            duration = time.time() - motion_start_ts
            append_csv_event(
                csv_path=csv_path,
                event_type="MOTION_EVENT",
                start_t=motion_start_str,
                end_t=end_str,
                duration=duration,
                max_boxes=event_max_boxes,
                max_area=event_max_area
            )
            print(f"[EVENT] END {end_str} | duration={duration:.2f}s | max_boxes={event_max_boxes}")
            motion_active = False
            motion_start_str = ""
            motion_start_ts = 0.0
            motion_frames = 0
            no_motion_frames = 0
            event_max_boxes = 0
            event_max_area = 0.0

        # Overlay infos
        status = "MOUVEMENT" if motion_active or is_motion_now else "CALME"
        color = (0, 0, 255) if (motion_active or is_motion_now) else (255, 255, 255)

        elapsed = max(time.time() - t0, 1e-6)
        live_fps = total_frames / elapsed

        cv2.putText(display, f"Status: {status}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.putText(display, f"Boxes: {detected_boxes}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display, f"Area: {current_total_area:.0f}", (10, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(display, f"FPS: {live_fps:.2f}", (10, 114), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Motion Detection Advanced", display)
        if args.show_mask:
            cv2.imshow("Motion Mask (ROI)", th)

        if writer is not None:
            writer.write(display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    # Si mouvement encore actif à la fin, fermer proprement l'événement
    if motion_active:
        end_str = now_str()
        duration = time.time() - motion_start_ts
        append_csv_event(
            csv_path=csv_path,
            event_type="MOTION_EVENT",
            start_t=motion_start_str,
            end_t=end_str,
            duration=duration,
            max_boxes=event_max_boxes,
            max_area=event_max_area
        )
        print(f"[EVENT] END(forced) {end_str} | duration={duration:.2f}s")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print("[INFO] Terminé.")


if __name__ == "__main__":
    main()