import numpy as np


def jugar(modelo, env, *, semilla, lado, saque, capturar=None):
    observacion, _ = env.reset(seed=semilla, options={'lado': lado, 'saque': saque})
    retorno = 0.0
    recortes = 0
    if capturar is not None:
        capturar(env.render())
    while True:
        accion, _ = modelo.predict(observacion, deterministic=True)
        if env.algoritmo == 'dqn':
            accion = int(np.asarray(accion).item())
        observacion, recompensa, terminado, truncado, info = env.step(accion)
        retorno += recompensa
        recortes += int(info['recortes'][lado])
        if capturar is not None:
            capturar(env.render())
        if terminado or truncado:
            return {**info, 'semilla_jugada': semilla, 'retorno': retorno, 'recortes_aprendiz': recortes}

def jugar_partido(modelo, env, *, semilla, lado):
    """Usa los mismos saques, límite y marcador que la evaluación reservada."""
    rng = np.random.default_rng(semilla)
    marcador = [0, 0]
    jugadas = []
    for punto in range(12):
        semilla_jugada = int(rng.integers(2**32, dtype=np.uint64))
        item = jugar(modelo, env, semilla=semilla_jugada, lado=lado, saque=(lado + semilla + punto) % 2)
        if item['gol']:
            marcador[0 if item['gol'] > 0 else 1] += 1
        jugadas.append(item)
        if max(marcador) >= 3:
            break
    return marcador, jugadas
