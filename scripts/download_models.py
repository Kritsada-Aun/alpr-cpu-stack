import shutil
import subprocess
import sys
from pathlib import Path

import onnxruntime as ort

OUT_DIR = Path("/out") if Path("/out").exists() else Path("/app/models/detector")
TARGET_PATH = OUT_DIR / "plate_det.onnx"
MODEL_NAME = "yolo-v9-t-384-license-plate-end2end"


def main() -> None:
    TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[1/3] Installing open-image-models...")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "open-image-models"]
    )

    print(f"[2/3] Downloading {MODEL_NAME}...")
    from open_image_models import LicensePlateDetector

    detector = LicensePlateDetector(detection_model=MODEL_NAME)

    found_path: Path | None = None
    for attr in ("model_path", "_model_path"):
        val = getattr(detector, attr, None)
        if val and Path(val).is_file():
            found_path = Path(val)
            break

    if found_path is None:
        for base in (Path("/root"), Path("/tmp"), Path("/usr/local")):
            if base.exists():
                candidates = list(base.rglob("*.onnx"))
                if candidates:
                    found_path = max(candidates, key=lambda p: p.stat().st_size)
                    break

    if found_path is None or not found_path.is_file():
        raise FileNotFoundError("Could not locate downloaded .onnx file")

    shutil.copy2(found_path, TARGET_PATH)
    size_mb = TARGET_PATH.stat().st_size / (1024 * 1024)
    print(f"[3/3] Copied to {TARGET_PATH} ({size_mb:.2f} MB)")

    sess = ort.InferenceSession(str(TARGET_PATH), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    print(f"Verified ONNX model successfully! Input: {inp.name} {inp.shape} ({inp.type})")


if __name__ == "__main__":
    main()