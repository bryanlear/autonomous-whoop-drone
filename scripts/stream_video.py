from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KP_LIVE = REPO_ROOT / "fpv-perception-pipeline/goggles3-analog-main/kepyur/.work/build/kp_live"
DEFAULT_DETECTOR_CKPT = REPO_ROOT / "fpv-perception-pipeline/detector/unreal/ckpt_best.pkl"
FPV_RACING_DIR = REPO_ROOT / "fpv-perception-pipeline/fpv-racing"

DEFAULT_FREQ_MHZ = 5732.0  # VTX R3
DEFAULT_RATE = 2  # 20 MS/s

KPF1_MAGIC = b"KPF1"
KPF1_STRUCT = struct.Struct("<4sIIIQ")
KPF1_HEADER_SIZE = KPF1_STRUCT.size  # 24 bytes
MAX_PIXELS = 1024 * 1024

DETECTOR_W = 320
DETECTOR_H = 180
PIPELINE_F_PX = 112.03197848828416  # (320 / 2) / tan(110 deg / 2)
PIPELINE_CX = (DETECTOR_W - 1) / 2.0  # 159.5
PIPELINE_CY = (DETECTOR_H - 1) / 2.0  # 89.5

def monotonic_raw_s() -> float:
    """Matches kp_live's std::chrono::steady_clock on macOS (CLOCK_MONOTONIC_RAW)."""
    clk = getattr(time, "CLOCK_MONOTONIC_RAW", time.CLOCK_MONOTONIC)
    return time.clock_gettime(clk)

@dataclass(frozen=True)
class VideoFrame:
    seq: int
    decode_s: float  # kp_live decode completion time (CLOCK_MONOTONIC_RAW, seconds)
    host_s: float  # Python read completion time (CLOCK_MONOTONIC_RAW, seconds)
    rgb: np.ndarray  # (H, W, 3) uint8 RGB, contiguous

    @property
    def pipe_latency_ms(self) -> float:
        return (self.host_s - self.decode_s) * 1000.0

# analog RGB --> unit8 RGB for detector
class FramePreprocessor:
    def __init__(self, calib_path: str | Path | None = None, width: int = DETECTOR_W, height: int = DETECTOR_H):
        self.width = width
        self.height = height
        self._calib = None
        self._maps: tuple[np.ndarray, np.ndarray] | None = None
        self._map_src_shape: tuple[int, int] | None = None
        if calib_path is not None:
            data = np.load(calib_path)
            self._calib = (
                np.asarray(data["K"], dtype=np.float64),
                np.asarray(data["dist"], dtype=np.float64),
                bool(data["fisheye"]) if "fisheye" in data else False,
            )

    def _ensure_maps(self, src_h: int, src_w: int) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        if self._maps is not None and self._map_src_shape == (src_h, src_w):
            return self._maps
        assert self._calib is not None
        K, dist, fisheye = self._calib
        scale_f = self.width / DETECTOR_W
        K_new = np.array(
            [
                [PIPELINE_F_PX * scale_f, 0.0, (self.width - 1) / 2.0],
                [0.0, PIPELINE_F_PX * scale_f, (self.height - 1) / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        if fisheye:
            m1, m2 = cv2.fisheye.initUndistortRectifyMap(
                K, dist, np.eye(3), K_new, (self.width, self.height), cv2.CV_16SC2
            )
        else:
            m1, m2 = cv2.initUndistortRectifyMap(
                K, dist, np.eye(3), K_new, (self.width, self.height), cv2.CV_16SC2
            )
        self._maps = (m1, m2)
        self._map_src_shape = (src_h, src_w)
        return self._maps

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        if self._calib is not None:
            import cv2

            m1, m2 = self._ensure_maps(h, w)
            return np.ascontiguousarray(cv2.remap(rgb, m1, m2, interpolation=cv2.INTER_LINEAR))

        target_ar = self.width / self.height
        src_ar = w / h
        if src_ar < target_ar:
            crop_h = max(1, int(round(w / target_ar)))
            y0 = (h - crop_h) // 2
            cropped = rgb[y0 : y0 + crop_h, :, :]
        elif src_ar > target_ar:
            crop_w = max(1, int(round(h * target_ar)))
            x0 = (w - crop_w) // 2
            cropped = rgb[:, x0 : x0 + crop_w, :]
        else:
            cropped = rgb

        try:
            import cv2

            out = cv2.resize(cropped, (self.width, self.height), interpolation=cv2.INTER_AREA)
            return np.ascontiguousarray(out)
        except ImportError:
            from PIL import Image

            img = Image.fromarray(cropped).resize((self.width, self.height), Image.Resampling.BILINEAR)
            return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

def _read_exact(stream, buf: bytearray) -> bool:
    mv = memoryview(buf)
    got = 0
    total = len(buf)
    while got < total:
        n = stream.readinto(mv[got:])
        if not n:
            return False
        got += n
    return True

class VideoStream:
    def __init__(
        self,
        freq_mhz: float = DEFAULT_FREQ_MHZ,
        kp_live: str | Path = DEFAULT_KP_LIVE,
        rate: int = DEFAULT_RATE,
        verbose_stderr: bool = False,
    ):
        self.freq_mhz = float(freq_mhz)
        self.kp_live = Path(kp_live)
        self.rate = int(rate)
        self.verbose_stderr = verbose_stderr

        self.error: Exception | None = None
        self._lock = threading.Lock()
        self._latest: VideoFrame | None = None
        self._status: dict[str, Any] = {}
        self._frames_read = 0
        self._seq_skipped = 0
        self._last_seq: int | None = None
        self._last_stderr: list[str] = []

        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None

    def start(self) -> "VideoStream":
        if not self.kp_live.exists():
            raise FileNotFoundError(
                f"kp_live binary not found at {self.kp_live}. Run kepyur/build.sh first."
            )
        cmd = [
            str(self.kp_live),
            "--watch",
            f"{self.freq_mhz:.3f}",
            "--rate",
            str(self.rate),
            "--frames",
            "--framed",
            "--control",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stdout_thread = threading.Thread(target=self._run_stdout, name="kp-stdout", daemon=True)
        self._stderr_thread = threading.Thread(target=self._run_stderr, name="kp-stderr", daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()
        return self

    def tune(self, freq_mhz: float) -> None:
        proc = self._proc
        if proc and proc.stdin and proc.poll() is None:
            proc.stdin.write(f"watch {freq_mhz:.3f}\n".encode("ascii"))
            proc.stdin.flush()
            self.freq_mhz = float(freq_mhz)

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin:
                    try:
                        proc.stdin.write(b"quit\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    proc.stdin.close()
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
        if self._stdout_thread:
            self._stdout_thread.join(timeout=1.0)
        if self._stderr_thread:
            self._stderr_thread.join(timeout=1.0)

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None and (
            self._stdout_thread is not None and self._stdout_thread.is_alive()
        )

    def latest(self) -> VideoFrame | None:
        with self._lock:
            return self._latest

    def status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def stats(self) -> tuple[int, int]:
        """Returns (frames_read, seq_skipped_by_kp_live)."""
        with self._lock:
            return self._frames_read, self._seq_skipped

    def recent_logs(self) -> list[str]:
        with self._lock:
            return list(self._last_stderr)

    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    def _run_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        out = self._proc.stdout
        hdr_buf = bytearray(KPF1_HEADER_SIZE)
        payload_buf = bytearray()
        try:
            while not self._stop.is_set():
                if not _read_exact(out, hdr_buf):
                    break
                magic, w, h, seq, t_us = KPF1_STRUCT.unpack(hdr_buf)
                if magic != KPF1_MAGIC or w == 0 or h == 0 or w * h > MAX_PIXELS:
                    raise RuntimeError(f"Corrupt KPF1 header: magic={magic!r} size={w}x{h}")
                need = w * h * 4
                if len(payload_buf) != need:
                    payload_buf = bytearray(need)
                if not _read_exact(out, payload_buf):
                    break
                host_s = monotonic_raw_s()

                rgb = np.ascontiguousarray(
                    np.frombuffer(payload_buf, dtype=np.uint8).reshape(h, w, 4)[:, :, :3]
                )
                frame = VideoFrame(seq=seq, decode_s=t_us / 1e6, host_s=host_s, rgb=rgb)
                with self._lock:
                    if self._last_seq is not None and seq > self._last_seq + 1:
                        self._seq_skipped += seq - self._last_seq - 1
                    self._last_seq = seq
                    self._frames_read += 1
                    self._latest = frame
        except Exception as exc:
            if not self._stop.is_set():
                self.error = exc

    def _run_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            for raw in self._proc.stderr:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("{"):
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    with self._lock:
                        self._status = parsed
                    if self.verbose_stderr:
                        print(line, file=sys.stderr, flush=True)
                else:
                    with self._lock:
                        self._last_stderr.append(line)
                        if len(self._last_stderr) > 30:
                            del self._last_stderr[:-30]
                    if self.verbose_stderr or "open failed" in line or "[kepyur E]" in line or "[E]" in line:
                        print(line, file=sys.stderr, flush=True)
        except Exception:
            pass


def _load_pipeline(ckpt_path: Path):
    if str(FPV_RACING_DIR) not in sys.path:
        sys.path.insert(0, str(FPV_RACING_DIR))
    import jax
    from fpv.perception.detector import load_detector
    from fpv.perception.geometry import gate_pose

    det = load_detector(ckpt_path)
    pose_fn = jax.jit(gate_pose)
    dummy = np.zeros((1, DETECTOR_H, DETECTOR_W, 3), dtype=np.uint8)
    out = det(dummy)
    _ = np.asarray(pose_fn(out["corners"][0])["dist"])
    return det, pose_fn

def _draw_detections(rgb_320x180: np.ndarray, corners: np.ndarray, conf: np.ndarray, dists: np.ndarray, thresh: float):
    import cv2

    bgr = cv2.cvtColor(rgb_320x180, cv2.COLOR_RGB2BGR)
    vis = cv2.resize(bgr, (DETECTOR_W * 3, DETECTOR_H * 3), interpolation=cv2.INTER_NEAREST)
    for k in range(len(conf)):
        c = float(conf[k])
        if c < thresh:
            continue
        pts = np.round(corners[k] * 3.0).astype(np.int32)
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        for p in pts:
            cv2.circle(vis, tuple(p), 4, (0, 200, 255), -1)
        cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
        label = f"{c:.2f} | {float(dists[k]):.2f}m"
        cv2.putText(vis, label, (max(4, cx - 40), max(16, cy)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return vis

def main() -> None:
    p = argparse.ArgumentParser(description="Stream analog FPV frames from kp_live into fpv-perception-pipeline")
    p.add_argument("--freq", type=float, default=DEFAULT_FREQ_MHZ, help="VTX frequency in MHz (default: 5732)")
    p.add_argument("--rate", type=int, default=DEFAULT_RATE, help="kp_live rate_sel (2 = 20 MS/s, 1 = 40 MS/s)")
    p.add_argument("--kp-live", type=Path, default=DEFAULT_KP_LIVE, help="Path to patched kp_live binary")
    p.add_argument("--calib", type=Path, default=None, help="Optional .npz camera calibration (K, dist[, fisheye])")
    p.add_argument("--show", action="store_true", help="Display live preview window (requires opencv-python)")
    p.add_argument("--detect", action="store_true", help="Run fpv-perception-pipeline GateDetector live")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_DETECTOR_CKPT, help="Gate detector checkpoint .pkl")
    p.add_argument("--thresh", type=float, default=0.3, help="Detection confidence threshold")
    p.add_argument("--save-dir", type=Path, default=None, help="Directory to record raw PNG frames + timestamps.csv")
    p.add_argument("--save-every", type=int, default=1, help="Save 1 of every N received frames when --save-dir is set")
    p.add_argument("-v", "--verbose", action="store_true", help="Echo kp_live stderr logs")
    args = p.parse_args()

    pre = FramePreprocessor(args.calib)
    det = pose_fn = None
    if args.detect:
        print(f"Loading & JIT-compiling gate detector from {args.ckpt} ...")
        det, pose_fn = _load_pipeline(args.ckpt)
        print("Detector ready.")

    cv2 = None
    win_name = "Air75 -> GateDetector (320x180)" if args.detect else "Air75 Raw Analog (kp_live)"
    if args.show:
        import cv2 as _cv2

        cv2 = _cv2
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        wait_img = np.zeros((480, 720, 3), dtype=np.uint8)
        cv2.putText(
            wait_img,
            f"Waiting for kp_live @ {args.freq:.1f} MHz...",
            (30, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 255),
            2,
        )
        cv2.imshow(win_name, wait_img)
        cv2.waitKey(1)

    csv_file = None
    csv_writer = None
    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        csv_file = open(args.save_dir / "frames.csv", "w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(("seq", "decode_s", "host_s", "width", "height", "file"))
        csv_file.flush()

    stream = VideoStream(args.freq, args.kp_live, args.rate, verbose_stderr=args.verbose).start()
    print(f"Streaming kp_live @ {args.freq:.1f} MHz (rate={args.rate}) ... Ctrl-C or 'q' to stop", flush=True)

    last_seen_seq = -1
    seen_total = 0
    t_report = time.monotonic()
    frames_in_win = 0
    saved_idx = 0
    infer_ms_ema = 0.0

    try:
        while stream.alive():
            f = stream.latest()
            now = time.monotonic()
            if f is None or f.seq == last_seen_seq:
                if now - t_report >= 1.0:
                    st = stream.status()
                    v = st.get("video", {})
                    snr = st.get("snr_db", -1.0)
                    err = st.get("rx_error") or st.get("last_fault") or ""
                    status_msg = (
                        f"waiting (read={stream.stats()[0]}) state={st.get('rx_state', 'starting')} "
                        f"fs={st.get('fs', 0)/1e6:.0f}M snr={snr:.1f}dB locked={v.get('locked')} "
                        f"restarts={st.get('restarts', 0)}"
                        + (f" err={err}" if err else "")
                    )
                    print(status_msg, flush=True)
                    if cv2 is not None and f is None:
                        wait_img = np.zeros((480, 720, 3), dtype=np.uint8)
                        cv2.putText(wait_img, f"Waiting @ {args.freq:.1f} MHz", (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                        cv2.putText(wait_img, status_msg[:75], (30, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                        cv2.imshow(win_name, wait_img)
                    t_report = now
                if cv2 is not None and (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
                time.sleep(0.001)
                continue

            last_seen_seq = f.seq
            seen_total += 1
            frames_in_win += 1

            if csv_writer is not None and (seen_total % max(1, args.save_every) == 0):
                fname = f"frame_{f.seq:06d}.png"
                out_path = args.save_dir / fname
                if cv2 is not None:
                    cv2.imwrite(str(out_path), cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR))
                else:
                    from PIL import Image

                    Image.fromarray(f.rgb).save(out_path)
                csv_writer.writerow((f.seq, f"{f.decode_s:.6f}", f"{f.host_s:.6f}", f.rgb.shape[1], f.rgb.shape[0], fname))
                saved_idx += 1

            det_rgb = pre(f.rgb) if (args.detect or args.show) else None

            if args.detect and det is not None and pose_fn is not None and det_rgb is not None:
                t0 = time.perf_counter()
                out = det(det_rgb[None])
                corners = out["corners"][0]  # (6, 4, 2)
                conf = out["conf"][0]  # (6,)
                pose = pose_fn(corners)
                dists = np.asarray(pose["dist"])
                infer_ms = (time.perf_counter() - t0) * 1000.0
                infer_ms_ema = infer_ms if infer_ms_ema == 0.0 else 0.8 * infer_ms_ema + 0.2 * infer_ms

                if cv2 is not None:
                    vis = _draw_detections(det_rgb, corners, conf, dists, args.thresh)
                    cv2.putText(
                        vis,
                        f"pipe {f.pipe_latency_ms:.1f}ms | det {infer_ms_ema:.1f}ms",
                        (10, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2,
                    )
                    cv2.imshow(win_name, vis)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        break
            elif cv2 is not None and det_rgb is not None:
                vis = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    vis,
                    f"seq {f.seq} | pipe {f.pipe_latency_ms:.1f}ms",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow(win_name, vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            if now - t_report >= 1.0:
                fps = frames_in_win / (now - t_report)
                total_read, skipped = stream.stats()
                st = stream.status()
                v = st.get("video", {})
                snr = st.get("snr_db", -1.0)
                det_info = f" det={infer_ms_ema:.1f}ms" if args.detect else ""
                save_info = f" saved={saved_idx}" if args.save_dir else ""
                print(
                    f"rx={fps:4.1f}fps shape={f.rgb.shape} pipe={f.pipe_latency_ms:4.1f}ms "
                    f"read={total_read} skipped={skipped} locked={v.get('locked')} snr={snr:.1f}dB "
                    f"restarts={st.get('restarts', 0)}{det_info}{save_info}",
                    flush=True,
                )
                frames_in_win = 0
                t_report = now
    except KeyboardInterrupt:
        pass
    finally:
        rc = stream.returncode()
        logs = stream.recent_logs()
        stream.stop()
        if csv_file is not None:
            csv_file.close()
        if cv2 is not None:
            cv2.destroyAllWindows()

    if stream.error:
        raise SystemExit(f"Video stream error: {stream.error}")
    if rc not in (None, 0) and seen_total == 0:
        tail = "\n".join(logs[-10:])
        raise SystemExit(f"kp_live exited early (code {rc}):\n{tail}")

if __name__ == "__main__":
    main()
