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
# The note reader (TrOmr) reads one staff at a time and does not use many CPUs well.
# So we read READERS staffs at the same time, each with its own copy of the model.
READERS = int(os.environ.get("SP_READERS") or max(1, min(4, THREADS // 2)))
READER_THREADS = max(1, THREADS // READERS)
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, str(THREADS))

import threading  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import onnxruntime as ort  # noqa: E402

_Session = ort.InferenceSession
_local = threading.local()  # per thread: how many threads a new model may use, and its model copy


class _LimitedSession(_Session):
    """Every model gets a fixed number of threads. Too many threads on a small container make homr much slower."""

    def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
        if sess_options is None:
            sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = getattr(_local, "threads", THREADS)
        sess_options.inter_op_num_threads = 1
        super().__init__(path_or_bytes, sess_options, *args, **kwargs)


ort.InferenceSession = _LimitedSession

import cv2  # noqa: E402
import runpod  # noqa: E402
from homr.main import ProcessingConfig, download_weights, process_image
from homr.music_xml_generator import XmlGeneratorArguments
import homr.title_detection as title_detection
from homr.title_detection import download_ocr_weights

import homr.bounding_boxes as bounding_boxes  # noqa: E402
import homr.main as homr_main  # noqa: E402
import homr.segmentation.inference_segnet as inference_segnet  # noqa: E402
import homr.staff_parsing as staff_parsing  # noqa: E402
import homr.staff_parsing_tromr as staff_parsing_tromr  # noqa: E402
import numpy as np  # noqa: E402
from homr.transformer.configs import Config, default_config  # noqa: E402
from homr.transformer.staff2score import Staff2Score  # noqa: E402
from homr.transformer.vocabulary import EncodedSymbol, is_upper_or_has_no_position  # noqa: E402

ort.set_default_logger_severity(3)
cv2.setNumThreads(THREADS)
print(f"Sheet Player reader: {THREADS} threads, {READERS} staff readers (host has {os.cpu_count()} CPUs)", flush=True)
download_weights(False, False, False)  # no work when the image already has the models
download_ocr_weights()


# --- Speed 1: a faster "can these two shapes touch" test. homr calls it about 2 million times per page.
# Same result as homr's own test, without the slow isinstance() checks.
def _can_shapes_possibly_touch(self, other) -> bool:
    (x1, y1), (w1, h1), _ = self.box
    rotated = other.__dict__.get("rotated_box")  # a BoundingBox has it, an AngledBoundingBox does not
    (x2, y2), (w2, h2), _ = rotated if rotated is not None else other.box
    reach = (w1 if w1 > h1 else h1) + (w2 if w2 > h2 else h2)
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 <= reach


bounding_boxes.AngledBoundingBox._can_shapes_possibly_touch = _can_shapes_possibly_touch


CPU_CONFIG = Config()  # the same settings process_image uses with no GPU
CPU_CONFIG.use_gpu_inference = False
CPU_CONFIG.use_coreml_encoder = False


# --- Speed 2: read several staffs at the same time. Each reader thread has its own model copy,
# because one model copy keeps state between steps (io_binding) and is not safe to share.
def _thread_model() -> Staff2Score:
    model = getattr(_local, "model", None)
    if model is None:
        _local.threads = READER_THREADS
        model = _local.model = Staff2Score(CPU_CONFIG)
    return model


def _predict_best(org_image, staff, config) -> list[EncodedSymbol]:
    result = _thread_model().predict(org_image)
    if staff.is_grandstaff:
        return result
    return [r for r in result if is_upper_or_has_no_position(r.position)]


staff_parsing_tromr.predict_best = _predict_best
_pool = ThreadPoolExecutor(max_workers=READERS, thread_name_prefix="staff")


def parse_staffs(debug, staffs, image, config, selected_staff=-1, page_to_input_image=staff_parsing.identity):
    """homr 0.7.1 parse_staffs, with the staffs read in parallel. The result is the same."""
    sp = staff_parsing
    parts = [tuple(range(len(row.staffs))) for row in staffs]
    if len({len(staff.staffs) for staff in staffs}) > 1:
        assigned = sp._assign_parts(staffs)
        if assigned is None:
            sp.eprint("The layout changes on the page, reading every staff on its own")
            staffs = [single for staff in staffs for single in staff.break_apart()]
            parts = [(0,)] * len(staffs)
        else:
            sp.eprint("Staffs are hidden in some systems, parts of the systems:", assigned)
            parts = assigned
    number_of_voices = max(len(staff.staffs) for staff in staffs)
    layout = next(sp._layout(row) for row in staffs if len(row.staffs) == number_of_voices)
    i = 0
    jobs = {}
    regions = sp.StaffRegions(staffs)
    for voice in range(number_of_voices):
        for staff_index, row in enumerate(staffs):
            if voice not in parts[staff_index]:
                continue
            if selected_staff >= 0 and staff_index != selected_staff:
                i += 1
                continue
            staff = row.staffs[parts[staff_index].index(voice)]
            jobs[(staff_index, voice)] = _pool.submit(
                sp.parse_staff_image, debug, i, staff, image, regions, config, page_to_input_image
            )
            i += 1
    results = {}
    for key, job in jobs.items():
        result_staff = job.result()
        if len(result_staff) > 0:
            results[key] = result_staff

    voices = []
    for voice in range(number_of_voices):
        result_for_voice = []
        for staff_index, slots in enumerate(parts):
            symbols = results.get((staff_index, voice))
            shown = [results[(staff_index, v)] for v in slots if (staff_index, v) in results]
            if voice not in slots and len(shown) > 0:
                symbols = sp._measure_rests_like(shown[0], layout[voice])
            if symbols is None:
                continue
            result_for_voice.extend(symbols)
            result_for_voice.append(EncodedSymbol("newline"))
        voices.append(sp._clean_up_voice(result_for_voice))
    return voices


homr_main.parse_staffs = parse_staffs


# --- Speed 3: load every model now, while the worker starts, and not during the first scan.
def _load_models() -> None:
    t = time.time()
    inference_segnet._segnet_inference = inference_segnet.Segnet(False)
    inference_segnet._segnet_inference.run(np.full((1, 3, 320, 320), 255, dtype=np.float32))
    blank = np.full((default_config.max_height, default_config.max_width), 255, dtype=np.uint8)
    barrier = threading.Barrier(READERS)

    def load_one():
        barrier.wait(timeout=60)  # one model copy for each reader thread
        _thread_model().predict(blank)

    for job in [_pool.submit(load_one) for _ in range(READERS)]:
        job.result()
    print(f"Models loaded in {time.time() - t:.1f} s", flush=True)


_load_models()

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
