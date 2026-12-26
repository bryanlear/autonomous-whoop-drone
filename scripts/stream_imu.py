import argparse
import csv
import math
from pathlib import Path
import threading
import time
import serial

DEFAULT_PORT = "/dev/cu.usbmodem2003645000001" #override with --port
DEFAULT_OUT_DIR = Path("live_IMU_telemetry")
ACC_LSB_PER_G = 2048.0  
GYRO_LSB_PER_DPS = 16.4 
G_TO_MPS2 = 9.80665
DPS_TO_RADS = math.pi / 180.0
HEADER = ("host_s", "elapsed_ms", "ax_mps2", "ay_mps2", "az_mps2", "gx_rads", "gy_rads", "gz_rads")

def parse_line(line: str):
    parts = line.strip().split(",")
    if len(parts) != 7:
        return None
    try:
        elapsed_ms, ax, ay, az, gx, gy, gz = map(int, parts)
    except ValueError:
        return None
    return (
        elapsed_ms,
        ax * G_TO_MPS2 / ACC_LSB_PER_G,
        ay * G_TO_MPS2 / ACC_LSB_PER_G,
        az * G_TO_MPS2 / ACC_LSB_PER_G,
        gx * DPS_TO_RADS / GYRO_LSB_PER_DPS,
        gy * DPS_TO_RADS / GYRO_LSB_PER_DPS,
        gz * DPS_TO_RADS / GYRO_LSB_PER_DPS,)

# Keep in memory
class IMUStream:
    def __init__(self, port: str = DEFAULT_PORT, csv_path: str | Path | None = DEFAULT_OUT_DIR / "imu_live.csv"):
        self.port = port
        self.csv_path = Path(csv_path) if csv_path is not None else None
        self.error: Exception | None = None
        self._lock = threading.Lock()
        self._latest = None 
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def latest(self):
        with self._lock:
            return self._latest

    def _run(self):
        if self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        f = open(self.csv_path, "w", newline="") if self.csv_path else None
        writer = csv.writer(f) if f else None
        if writer:
            writer.writerow(HEADER)
            f.flush()
        try:
            with serial.Serial(self.port, 115200, timeout=0.5) as ser:
                ser.reset_input_buffer()
                while not self._stop.is_set() and not ser.readline():
                    pass
                while not self._stop.is_set():
                    parsed = parse_line(ser.readline().decode("ascii", errors="ignore"))
                    if not parsed:
                        continue
                    t = time.monotonic()
                    elapsed_ms, ax, ay, az, gx, gy, gz = parsed
                    with self._lock:
                        self._latest = (t, elapsed_ms, (ax, ay, az), (gx, gy, gz))
                    if writer:
                        writer.writerow((
                            f"{t:.6f}", elapsed_ms,
                            f"{ax:.6f}", f"{ay:.6f}", f"{az:.6f}",
                            f"{gx:.6f}", f"{gy:.6f}", f"{gz:.6f}",
                        ))
                        f.flush()
        except Exception as exc:
            self.error = exc
        finally:
            if f:
                f.close()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stream EdgeTX USB-VCP IMU data to CSV")
    p.add_argument("--port", default=DEFAULT_PORT)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--out", default="imu_live.csv")
    args = p.parse_args()

    out_path = args.out_dir / args.out
    stream = IMUStream(args.port, out_path).start()
    print(f"Streaming {args.port} -> {out_path} (Ctrl-C to stop)")
    try:
        while stream._thread.is_alive():
            time.sleep(0.2)
    except KeyboardInterrupt:
        stream.stop()
    if stream.error:
        raise SystemExit(f"Serial error: {stream.error}")
