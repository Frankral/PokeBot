"""Interface Gradio (locale ou Hugging Face Spaces)."""

import gradio as gr

from src.env import BASE_OBS_SIZE, N_ACTIONS, OBS_SIZE
from src.features import MOVE_FEATURES
from src.model import load_model, predict

EFFECTIVENESS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def recommend(hp_self, hp_opp, p1, m1, p2, m2, p3, m3, p4, m4):
    # Scénario simplifié : pas de STAB, pas de banc, les 6 Pokémon en vie de chaque côté
    obs = [hp_self, hp_opp]
    for power, mult in ((p1, m1), (p2, m2), (p3, m3), (p4, m4)):
        obs += [power / 100.0, float(mult), 0.0]
    obs += [1.0, 1.0]
    obs += [0.0, 1.0, 1.0] * 6
    obs += [0.0, 0.0, 0.0]
    assert len(obs) == BASE_OBS_SIZE

    mask = [False] * 6 + [True] * (N_ACTIONS - 6)
    try:
        if load_model().observation_space.shape[0] == OBS_SIZE:
            obs += [0.0] * (OBS_SIZE - BASE_OBS_SIZE)
            for i, (power, mult) in enumerate(((p1, m1), (p2, m2), (p3, m3), (p4, m4))):
                start = BASE_OBS_SIZE + i * MOVE_FEATURES
                obs[start] = min(power * float(mult) / 250.0, 2.0)  # dégâts estimés
                obs[start + 2] = 1.0  # précision
                obs[start + 4] = 1.0  # attaque physique
        action = predict(obs, mask)
    except Exception as error:  # noqa: BLE001 - affiché dans l'interface
        return f"Modèle indisponible : {error}"
    return f"Le bot recommande l'attaque n°{action - 5}"


inputs = [gr.Slider(0, 1, value=1.0, label="Tes PV"), gr.Slider(0, 1, value=1.0, label="PV adverses")]
for i in range(1, 5):
    inputs.append(gr.Number(value=80, label=f"Puissance attaque {i}"))
    inputs.append(gr.Dropdown(EFFECTIVENESS, value=1.0, label=f"Efficacité attaque {i}"))

demo = gr.Interface(
    fn=recommend,
    inputs=inputs,
    outputs=gr.Textbox(label="Décision"),
    title="Bot Pokémon IA (PPO)",
    description="Choix d'une attaque par le modèle entraîné.",
)

if __name__ == "__main__":
    demo.launch()
