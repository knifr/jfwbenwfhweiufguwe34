FROM python:3.11-slim

# ffmpeg нужен для распознавания, эффектов и обложек
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# deno: JavaScript-рантайм, без которого yt-dlp не расшифровывает ссылки YouTube
COPY --from=denoland/deno:bin /deno /usr/local/bin/deno

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY bot.py network.py ./
COPY webapp ./webapp
COPY data ./data

ENV PYTHONUNBUFFERED=1

# yt-dlp обновляем при каждом старте: YouTube и TikTok регулярно меняются, старая версия
# перестаёт скачивать. Если обновление не удалось (нет сети), стартуем с тем, что есть.
CMD ["sh", "-c", "pip install -U --no-cache-dir 'yt-dlp[default]' || true; exec python bot.py"]
