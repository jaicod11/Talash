FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY talash ./talash
RUN pip install --no-cache-dir .

# config.yaml, profile.md and .env are mounted at runtime (see docker-compose.yml)
EXPOSE 8000
CMD ["talash", "-c", "/app/config.yaml", "serve", "--host", "0.0.0.0", "--port", "8000"]
