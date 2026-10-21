FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 wget curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "\
import basicsr,pathlib;p=pathlib.Path(basicsr.__file__).parent/'data'/'degradations.py';\
t=p.read_text();p.write_text(t.replace('from torchvision.transforms.functional_tensor import rgb_to_grayscale','from torchvision.transforms.functional import rgb_to_grayscale')) if 'functional_tensor' in t else None"

COPY backend/ .
COPY frontend/ ./frontend/
RUN mkdir -p models

EXPOSE $PORT
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080}
