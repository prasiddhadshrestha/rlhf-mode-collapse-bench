FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data/public ./data/public
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "-q"]
