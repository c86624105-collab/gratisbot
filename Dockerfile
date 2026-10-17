FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bot ./bot
COPY providers.yaml .
RUN useradd -m botuser && mkdir -p /app/data && chown botuser /app/data
USER botuser
CMD ["python", "-m", "bot.main"]
