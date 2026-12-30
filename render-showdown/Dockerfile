# Showdown personnel + bot dans un seul service Render.
# Render : Runtime "Docker", Dockerfile Path "render-showdown/Dockerfile", Root Directory vide.
FROM node:22-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Version de Showdown fixée : celle utilisée pour l'entraînement
ARG SHOWDOWN_COMMIT=3d04c821e98f0eb57591433cd517e0a25963319e
RUN git init -q pokemon-showdown && cd pokemon-showdown \
    && git remote add origin https://github.com/smogon/pokemon-showdown.git \
    && git fetch -q --depth 1 origin "$SHOWDOWN_COMMIT" \
    && git checkout -q FETCH_HEAD \
    && npm install

COPY api_render/requirements.txt api_render/requirements-bot.txt api_render/
RUN python3 -m venv venv && venv/bin/pip install --no-cache-dir -r api_render/requirements-bot.txt

COPY src src
COPY api_render api_render
COPY render-showdown render-showdown
COPY showdown/pokebot-local.ts render-showdown/pokebot-autobattle.ts pokemon-showdown/server/chat-plugins/

RUN cd pokemon-showdown \
    && cat config/config-example.js ../render-showdown/config.js > config/config.js \
    && node build

CMD ["venv/bin/python", "-u", "render-showdown/start.py"]
