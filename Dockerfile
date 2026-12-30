FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir '.[dev]'
EXPOSE 8501
CMD ["streamlit","run","src/apex_mm/dashboard/kalshi.py","--server.address=0.0.0.0"]
