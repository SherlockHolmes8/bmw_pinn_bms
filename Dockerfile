FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install lean runtime-only dependencies (zero PyTorch/PyBaMM bloat in production)
RUN pip install --no-cache-dir \
    "numpy>=1.26.0" \
    "onnxruntime>=1.19.0" \
    "fastapi>=0.115.0" \
    "uvicorn[standard]>=0.32.0" \
    "pydantic>=2.9.0"

# Copy only production serving code and final 2-Node ONNX artifacts
COPY src/api ./src/api
COPY src/physics/thermal_observer.py ./src/physics/thermal_observer.py
COPY models_saved/pi_gru_2node_v1.onnx ./models_saved/pi_gru_2node_v1.onnx
COPY models_saved/pi_gru_2node_v1_meta.json ./models_saved/pi_gru_2node_v1_meta.json

# Run as non-root user
RUN useradd --create-home --shell /bin/bash bmsuser \
    && chown -R bmsuser:bmsuser /app
USER bmsuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]