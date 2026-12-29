FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# 先装依赖，利用 Docker 层缓存
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

COPY README.md ./
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-cache

# 资料和索引不放进镜像，运行时挂载到 /app/data
EXPOSE 8765
CMD ["/app/.venv/bin/kaistudy", "serve", "--http", "--host", "0.0.0.0"]
