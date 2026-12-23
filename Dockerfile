# The web app. Build from the project root:  docker build -t skia . && docker run -p 7860:7860 skia
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# CPU build of PyTorch: about a tenth of the size of the default one.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[data,ml,fit,app]"
COPY models ./models
RUN useradd -m skia && mkdir -p /app/data && chown -R skia /app
USER skia
ENV NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl
EXPOSE 7860
CMD ["uvicorn", "skia.server:app", "--host", "0.0.0.0", "--port", "7860"]
