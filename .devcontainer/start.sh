#!/usr/bin/env bash
# Lance le bot en arrière-plan à chaque démarrage du Codespace. Journal : bot.log
if [ -z "$SHOWDOWN_PASSWORD" ]; then
  echo "Secret SHOWDOWN_PASSWORD absent : bot non lancé." | tee bot.log
  exit 0
fi
setsid nohup python -u -m src.play --official --username AndysBot \
  --model checkpoints/rich_v4.zip --battles 1000 > bot.log 2>&1 &
echo "AndysBot lancé (voir bot.log)."
