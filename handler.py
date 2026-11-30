"""Sheet Player music reader: a RunPod serverless worker around homr (open-source OMR, AGPL-3.0).

Input:  {"image": "<base64 JPEG or PNG>", "title": true}   or   {"warm": true} (starts the worker, does nothing)
Output: {"musicxml": "<MusicXML text>", "staffs": [[cls, cx, cy, w, h], ...], "tempo": 98 | null, "ms": 1234, "homr": "0.7.1"}
staffs: one entry per detected staff, normalized 0..1 to the picture (cls 1 = part of a grand staff).
"""
import base64
import os
import re
import shutil
import tempfile
import time
import traceback
from importlib.metadata import version


def cpu_limit() -> int:
    """The number of CPUs this container may use. os.cpu_count() gives the whole host, which is too many."""
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            return max(1, round(int(quota) / int(period)))
    except Exception:
        pass
    try:
        quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if quota > 0:
            return max(1, round(quota / period))
    except Exception:
        pass
    return max(1, len(os.sched_getaffinity(0)))


THREADS = int(os.environ.get("SP_THREADS") or cpu_limit())
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, str(THREADS))

import onnxruntime as ort  # noqa: E402

_Session = ort.InferenceSession


class _LimitedSession(_Session):
    """Every model runs with THREADS threads. Too many threads on a small container make homr much slower."""

    def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
        if sess_options is None:
            sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = THREADS
        sess_options.inter_op_num_threads = 1
        super().__init__(path_or_bytes, sess_options, *args, **kwargs)


ort.InferenceSession = _LimitedSession

import cv2  # noqa: E402
import runpod  # noqa: E402
from homr.main import ProcessingConfig, download_weights, process_image
from homr.music_xml_generator import XmlGeneratorArguments
import homr.title_detection as title_detection
from homr.title_detection import download_ocr_weights

ort.set_default_logger_severity(3)
cv2.setNumThreads(THREADS)
print(f"Sheet Player reader: {THREADS} threads (host has {os.cpu_count()} CPUs)", flush=True)
download_weights(False, False, False)  # no work when the image already has the models
download_ocr_weights()

# The text reader (OCR) looks at the area above the first line of music to find the title.
# We keep what it reads there, because the tempo ("J = 96-100") is printed in the same area.
OCR_TEXT: list[str] = []


class _KeepText:
    def __init__(self, reader):
        self.reader = reader

    def __call__(self, *args, **kwargs):
        res = self.reader(*args, **kwargs)
        OCR_TEXT.extend(str(t) for t in (getattr(res, "txts", None) or []))
        return res


title_detection._reader = _KeepText(title_detection._reader)
TEMPO_EQ = re.compile(r"=\s*(\d{2,3})(?:\s*[-\u2013\u2014~]\s*(\d{2,3}))?")
TEMPO_RANGE = re.compile(r"\b(\d{2,3})\s*[-\u2013\u2014]\s*(\d{2,3})\b")


def find_tempo(texts: list[str]) -> int | None:
    """Quarter notes per minute from a printed tempo like "J = 96-100" (gives 98). None when there is none."""
    for pattern in (TEMPO_EQ, TEMPO_RANGE):
        for t in texts:
            m = pattern.search(t.replace("\u00a0", " "))
            if not m:
                continue
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else a
            if 30 <= a <= 240 and 30 <= b <= 240 and abs(b - a) <= 40:
                return round((a + b) / 2)
    return None


HOMR_VERSION = version("homr")
MAX_BYTES = 15 * 1024 * 1024


def read_page(data: bytes, title: bool) -> dict:
    work = tempfile.mkdtemp(prefix="sp-")
    try:
        ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        path = os.path.join(work, "page" + ext)
        with open(path, "wb") as f:
            f.write(data)
        OCR_TEXT.clear()
        config = ProcessingConfig(False, False, True, False, -1, False, False, False, title)
        xml_path = process_image(path, config, XmlGeneratorArguments(False, None, None))
        with open(xml_path, encoding="utf-8") as f:
            musicxml = f.read()
        staffs = []
        txt = os.path.join(work, "page.txt")
        if os.path.exists(txt):
            with open(txt) as f:
                for line in f:
                    p = line.split()
                    if len(p) == 5:
                        staffs.append([int(p[0])] + [round(float(v), 5) for v in p[1:]])
        return {"musicxml": musicxml, "staffs": staffs, "tempo": find_tempo(OCR_TEXT), "text": OCR_TEXT[:20]}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def handler(job):
    t0 = time.time()
    inp = job.get("input") or {}
    if inp.get("warm"):
        return {"warm": True, "threads": THREADS}  # the app starts the worker early, while the user takes the photo
    b64 = inp.get("image")
    if not isinstance(b64, str) or not b64:
        return {"error": "No picture was sent."}
    if "," in b64[:100]:
        b64 = b64.split(",", 1)[1]  # a data: URL
    try:
        data = base64.b64decode(b64, validate=False)
    except Exception:
        return {"error": "The picture data is damaged."}
    if len(data) > MAX_BYTES:
        return {"error": "The picture is too big (more than 15 MB)."}
    try:
        out = read_page(data, bool(inp.get("title", True)))
    except Exception as e:  # homr raises when it finds no staffs
        traceback.print_exc()
        return {"error": "No music was found in this picture. " + str(e)[:300]}
    out["ms"] = int((time.time() - t0) * 1000)
    out["homr"] = HOMR_VERSION
    return out


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
