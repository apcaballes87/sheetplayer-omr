# Sheet Player music reader (RunPod serverless, CPU). homr is AGPL-3.0: https://github.com/liebharc/homr
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
# Download the models into the image, so a cold start needs no download
RUN homr --init
COPY handler.py .
CMD ["python", "-u", "handler.py"]
