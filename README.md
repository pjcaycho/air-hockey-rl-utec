# Air Hockey RL · UTEC

Implementación final del proyecto integrador de Aprendizaje por Refuerzo. Simula air hockey robótico uno contra uno en el modo Tournament de Robot Air Hockey Challenge. Compara DQN discreto y PPO continuo, con recompensas dispersa y densa, autojuego y control residual.

## Cuaderno principal

[Abrir en Google Colab](https://colab.research.google.com/github/pjcaycho/air-hockey-rl-utec/blob/main/Air_Hockey_RL_UTEC_Colab.ipynb)

Selecciona **Entorno de ejecución → Ejecutar todo**. La demo usa CPU. El cuaderno descarga y verifica el código y los pesos de la [versión `colab-v2`](https://github.com/pjcaycho/air-hockey-rl-utec/releases/tag/colab-v2). La instalación se hace una vez por sesión. El piloto de reentrenamiento es opcional y usa una semilla fija.

## Entorno reproducible

La campaña usó Python 3.11, MuJoCo 3.3.1 y Stable-Baselines3 2.7.1. El archivo de bloqueo describe el entorno CPU utilizado en Linux.

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt
    python -m pip install --no-deps "git+https://github.com/AirHockeyChallenge/air_hockey_challenge.git@34729081d4327141dcf560c0fb8274cd4882e82c"

## Ejecución

Puedes ejecutar un piloto para comprobar la instalación.

    python -m air_hockey.entrenamiento piloto --out runs/piloto

Estos comandos entrenan una condición de la campaña y evalúan sus partidos.

    python -m air_hockey.entrenamiento entrenar --condicion ppo_selfplay_dense --semilla 101 --pasos 150000 --out runs/ppo-101
    python -m air_hockey.entrenamiento evaluar --run runs/ppo-101

El experimento principal usa las semillas 101, 202 y 303 en DQN disperso y denso, PPO disperso y denso, y PPO denso con autojuego. La variante residual usa 50 000 pasos. La evaluación nominal se realiza en CPU con rivales reservados, ambos lados y semillas de partido 20 000–20 004. Las pruebas de robustez usan las semillas 21 000–21 004.

## Módulos

- `entorno.py` adapta Tournament a Gymnasium y controla los robots.
- `recompensa.py` define las funciones de recompensa.
- `entrenamiento.py` configura PPO y DQN, el búfer de DQN, el autojuego y los checkpoints.
- `evaluacion.py` ejecuta las jugadas y los partidos.
- `resultados.py` verifica y analiza las métricas.
- `demo.py` ejecuta los pesos congelados que descarga el cuaderno de Colab.
