# Serving image for the API or the app (Render uses render.yaml; this is for running anywhere else).
#   docker build -t balaji-forecast .
#   docker run -p 8000:8000 balaji-forecast                                   # API
#   docker run -p 8501:8501 balaji-forecast streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

COPY config/ config/
COPY src/ src/
COPY api/ api/
COPY app/ app/
COPY artifacts/ artifacts/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
