FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install . && useradd --create-home app
USER app
EXPOSE 8000
# Set ANTHROPIC_API_KEY at runtime to use Claude; without it the mock provider is used.
CMD ["uvicorn", "--factory", "orchestrator.api:create_app", "--host", "0.0.0.0", "--port", "8000"]
