FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements-api.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-api.txt && python -m pip check
COPY src/ ./src/
RUN mkdir -p /app/models
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
