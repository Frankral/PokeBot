"""Lance Showdown sur le port donné par Render, puis le bot connecté à ce serveur.

Si l'un des deux s'arrête, le programme s'arrête et Render redémarre le service.
"""

import asyncio
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PORT = os.environ.get("PORT", "10000")
SHOWDOWN = Path(os.environ.get("SHOWDOWN_DIR", ROOT / "pokemon-showdown"))
os.environ.setdefault("BOT_USERNAME", "PokeBot")
os.environ["BOT_SERVER"] = "local"
os.environ["SHOWDOWN_PORT"] = PORT


def wait_for_server(server: subprocess.Popen, timeout: int = 180):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            sys.exit("Showdown s'est arrêté au démarrage.")
        try:
            socket.create_connection(("127.0.0.1", int(PORT)), timeout=1).close()
            return
        except OSError:
            time.sleep(1)
    sys.exit("Showdown ne répond pas.")


async def main(server: subprocess.Popen):
    from api_render import bot
    from api_render.main import BOT, input_size, load_weights, think

    name = bot.settings()[0]
    task = asyncio.create_task(bot.run(think, input_size(load_weights()), BOT))
    print(f"Bot prêt : défie « {name} » en [Gen 9] Random Battle.", flush=True)
    while server.poll() is None and not task.done():
        await asyncio.sleep(5)
    sys.exit("Showdown ou le bot s'est arrêté.")


if __name__ == "__main__":
    # Mémoire de Node limitée : le service gratuit n'a que 512 Mo, bot compris
    env = {**os.environ}
    env.setdefault("NODE_OPTIONS", "--max-old-space-size=256 --max-semi-space-size=2")
    server = subprocess.Popen(
        ["node", "pokemon-showdown", "start", "--skip-build", PORT], cwd=SHOWDOWN, env=env
    )
    try:
        wait_for_server(server)
        asyncio.run(main(server))
    finally:
        server.terminate()
