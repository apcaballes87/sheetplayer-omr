"""Sheet Player music reader: a RunPod serverless worker around homr (open-source OMR, AGPL-3.0).

Input:  {"image": "<base64 JPEG or PNG>", "title": true}
Output: {"musicxml": "<MusicXML text>", "staffs": [[cls, cx, cy, w, h], ...], "ms": 1234, "homr": "0.7.1"}
staffs: one entry per detected staff, normalized 0..1 to the picture (cls 1 = part of a grand staff).
"""
import base64
import os
import shutil
import tempfile
import time
import traceback
from importlib.metadata import version

import onnxruntime as ort
import runpod
from homr.main import ProcessingConfig, download_weights, process_image
from homr.music_xml_generator import XmlGeneratorArguments
from homr.title_detection import download_ocr_weights

ort.set_default_logger_severity(3)
download_weights(False, False, False)  # no work when the image already has the models
download_ocr_weights()
HOMR_VERSION = version("homr")
MAX_BYTES = 15 * 1024 * 1024


def read_page(data: bytes, title: bool) -> dict:
    work = tempfile.mkdtemp(prefix="sp-")
    try:
        ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        path = os.path.join(work, "page" + ext)
        with open(path, "wb") as f:
            f.write(data)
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
        return {"musicxml": musicxml, "staffs": staffs}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def handler(job):
    t0 = time.time()
    inp = job.get("input") or {}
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
