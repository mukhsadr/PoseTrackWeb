#!/usr/bin/env python3
from pathlib import Path
import shutil
import tempfile
import subprocess

import gradio as gr
import cv2
from PIL import Image

try:
    from ultralytics import YOLO
except Exception as e:  # pragma: no cover
    YOLO = None
    IMPORT_ERR = e
else:
    IMPORT_ERR = None


MODELS = [
    "yolov8n.pt",
    "yolov8s.pt",
    "yolov8n-pose.pt",
    "yolov8s-pose.pt",
]


def _latest_file(folder: Path, suffixes):
    files = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def _video_to_mp4(src: Path) -> Path | None:
    if src.suffix.lower() == ".mp4":
        return src
    # Try ffmpeg first (best browser compatibility: H.264 + yuv420p).
    out_path = src.with_suffix(".preview.mp4")
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_path.exists():
            return out_path
    except Exception:
        pass

    # Fallback: OpenCV re-encode.
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 240:
        fps = 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        return None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (w, h))
    ok_any = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        ok_any = True
    cap.release()
    writer.release()
    if not ok_any or not out_path.exists():
        return None
    return out_path


def _video_to_gif(src: Path) -> Path | None:
    out_gif = src.with_suffix(".preview.gif")
    # Try ffmpeg first.
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vf",
            "fps=10,scale=960:-1:flags=lanczos",
            str(out_gif),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and out_gif.exists():
            return out_gif
    except Exception:
        pass
    # Fallback: build GIF with OpenCV + PIL.
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return None
    frames = []
    max_frames = 180
    step = 2  # reduce size
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
            if len(frames) >= max_frames:
                break
        idx += 1
    cap.release()
    if not frames:
        return None
    try:
        frames[0].save(
            out_gif,
            save_all=True,
            append_images=frames[1:],
            duration=100,
            loop=0,
            optimize=False,
        )
        return out_gif if out_gif.exists() else None
    except Exception:
        return None
    return None


def run_yolo(file_obj, mode, model_name, conf, iou, imgsz):
    if YOLO is None:
        return None, None, None, None, f"ultralytics import failed: {IMPORT_ERR}"

    if file_obj is None:
        return None, None, None, None, "Please upload an image or video first."

    source_path = Path(file_obj)
    if not source_path.exists():
        return None, None, None, None, f"File not found: {source_path}"

    project_dir = Path(tempfile.gettempdir()) / "gradio_yolo_runs"
    run_name = f"run_{next(tempfile._get_candidate_names())}"

    model = YOLO(model_name)

    kwargs = {
        "source": str(source_path),
        "save": True,
        "project": str(project_dir),
        "name": run_name,
        "conf": float(conf),
        "iou": float(iou),
        "imgsz": int(imgsz),
        "verbose": False,
    }

    if mode == "track":
        kwargs["tracker"] = "bytetrack.yaml"

    # run
    if mode == "predict":
        model.predict(**kwargs)
    else:
        model.track(**kwargs)

    save_dir = project_dir / run_name

    out_video = _latest_file(save_dir, {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm"})
    out_image = _latest_file(save_dir, {".jpg", ".jpeg", ".png", ".bmp"})

    # Copy output to stable tmp paths for Gradio display.
    stable_dir = Path(tempfile.gettempdir()) / "gradio_yolo_outputs"
    stable_dir.mkdir(parents=True, exist_ok=True)

    shown_video = None
    shown_gif = None
    shown_image = None
    shown_file = None

    if out_video is not None:
        copied_video = stable_dir / f"{run_name}{out_video.suffix.lower()}"
        shutil.copy2(out_video, copied_video)
        shown_file = copied_video
        preview_video = _video_to_mp4(copied_video)
        shown_video = preview_video if preview_video is not None else copied_video
        shown_gif = _video_to_gif(shown_video if shown_video is not None else copied_video)

    if out_image is not None:
        shown_image = stable_dir / f"{run_name}{out_image.suffix.lower()}"
        shutil.copy2(out_image, shown_image)
        if shown_file is None:
            shown_file = shown_image

    summary = [
        f"Mode: {mode}",
        f"Model: {model_name}",
        f"Input: {source_path}",
        f"Saved run dir: {save_dir}",
    ]
    if shown_video:
        summary.append(f"Output video: {shown_video}")
    if shown_gif:
        summary.append(f"Output GIF preview: {shown_gif}")
    if shown_image:
        summary.append(f"Output image: {shown_image}")
    if shown_file:
        summary.append(f"Download file: {shown_file}")

    gif_html = None
    if shown_gif:
        gif_html = f'<div><img src="file={shown_gif}" style="max-width:100%;height:auto;border:1px solid #ccc"/></div>'
    return (
        str(shown_video) if shown_video else None,
        str(shown_gif) if shown_gif else (str(shown_image) if shown_image else None),
        gif_html,
        str(shown_file) if shown_file else None,
        "\n".join(summary),
    )


def build_ui():
    with gr.Blocks(title="PitchPose Studio") as demo:
        gr.Markdown("## PitchPose Studio\nSimple web app for pose tracking and detection.")
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                with gr.Accordion("Input & Controls", open=False):
                    in_file = gr.File(label="Upload image or video", type="filepath")
                    mode = gr.Dropdown(["predict", "track"], value="track", label="Mode")
                    model = gr.Dropdown(MODELS, value="yolov8n.pt", label="Model")
                    conf = gr.Slider(0.05, 0.9, value=0.25, step=0.01, label="Confidence")
                    iou = gr.Slider(0.1, 0.9, value=0.5, step=0.01, label="IoU")
                    imgsz = gr.Slider(320, 1280, value=960, step=32, label="Image Size")
                run_btn = gr.Button("Run Tracking", variant="primary")
            with gr.Column(scale=3, min_width=720):
                # Put working preview first (GIF) at the top.
                out_gif_html = gr.HTML(label="Animated GIF Preview")
                out_image = gr.Image(label="Output GIF/Image Preview", type="filepath")
                out_file = gr.File(label="Output File (download)")
                with gr.Accordion("Output Video (optional)", open=False):
                    out_video = gr.Video(label="Output Video")
                out_text = gr.Textbox(label="Run Log", lines=8)

        run_btn.click(
            fn=run_yolo,
            inputs=[in_file, mode, model, conf, iou, imgsz],
            outputs=[out_video, out_image, out_gif_html, out_file, out_text],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="127.0.0.1", server_port=7878)
