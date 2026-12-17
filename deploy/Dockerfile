# Road-feature segmentation service: FastAPI (real time) and batch video job, GPU.
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
ENV MODEL_URI=/models/model.pt HALF=1 PYTHONUNBUFFERED=1
EXPOSE 8080
# Default: the real-time API. Batch: docker run ... python -m app.batch_video --input ... --output ...
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8080"]
