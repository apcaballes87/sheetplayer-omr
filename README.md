# sheetplayer-omr

The music reader for [Sheet Player](https://apcaballes87.github.io/sheetplayer/). It is a RunPod serverless worker around [homr](https://github.com/liebharc/homr), an open-source optical music recognition program.

- Input: `{"input": {"image": "<base64 JPEG or PNG>", "title": true}}`
- Output: `{"musicxml": "...", "staffs": [[cls, cx, cy, w, h], ...], "ms": 1234, "homr": "0.7.1"}`

GitHub Actions builds the image `ghcr.io/apcaballes87/sheetplayer-omr` on every push to `main`.

## License

AGPL-3.0, the same as homr. This repository is the full source of the worker.
