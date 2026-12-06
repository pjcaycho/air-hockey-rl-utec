from collections import deque
from itertools import product

import gymnasium as gym
import numpy as np

from .recompensa import recompensas_de_jugada


ACCIONES_DQN = np.asarray(list(product((-1.0, 0.0, 1.0), repeat=2)), dtype=np.float32)
CONDICIONES = {
    'dqn_dense': ('dqn', 'dense', False),
    'ppo_dense': ('ppo', 'dense', False),
    'ppo_selfplay_dense': ('ppo', 'dense', True),
    'ppo_selfplay_residual': ('ppo', 'dense', True),
    'ppo_selfplay_residual_escalado': ('ppo', 'dense', True),
    'dqn_sparse': ('dqn', 'sparse', False),
    'ppo_sparse': ('ppo', 'sparse', False),
}
RIVAL_ENTRENAMIENTO = 'devolucion'
RIVALES_VALIDACION = ('defensa', 'presion')
RIVALES_PRUEBA = ('bloqueo', 'contraataque')


def gol_desde_el_lado(antes, despues, faltas_antes, faltas_despues, xy, largo, ancho_gol, lado, terminado):
    if not terminado or tuple(faltas_despues) != tuple(faltas_antes):
        return 0
    x, y = xy
    if abs(x) <= largo / 2 or abs(y) > ancho_gol / 2:
        return 0
    anotador = 0 if x > 0 else 1
    if despues[anotador] != antes[anotador] + 1:
        raise RuntimeError('El cruce de gol y el marcador oficial discrepan.')
    return 1 if lado == anotador else -1


class SimuladorTournament:
    def __init__(self, *, escala_rozamiento=1.0, velocidad=0.80, referencia_suave=False, escalado_articular=False):
        import mujoco
        from air_hockey_challenge.framework import AirHockeyChallengeWrapper
        from air_hockey_challenge.utils.kinematics import forward_kinematics, jacobian

        self.mujoco = mujoco
        self.wrapper = AirHockeyChallengeWrapper('tournament', interpolation_order=3)
        self.base = self.wrapper.base_env
        self.info = self.wrapper.env_info
        if self.info['n_agents'] != 2:
            raise RuntimeError('El entorno debe exponer dos jugadores.')
        self.dt = float(self.info['dt'])
        self.largo = float(self.info['table']['length'])
        self.ancho = float(self.info['table']['width'])
        self.ancho_gol = float(self.info['table']['goal_width'])
        self.velocidad = float(velocidad)
        self.fk, self.jacobian = forward_kinematics, jacobian
        robot = self.info['robot']
        self.modelo_robot = robot['robot_model']
        self.datos_robot = mujoco.MjData(self.modelo_robot)
        self.altura = float(robot['ee_desired_height'])
        self.centro = np.asarray([(np.linalg.inv(frame) @ [0, 0, 0, 1])[0] for frame in robot['base_frame']])
        borde = float(self.info['mallet']['radius']) + 0.025
        self.x_min = self.centro - self.largo / 2 + borde
        self.x_max = self.centro - borde
        self.y_limite = self.ancho / 2 - borde
        limites_q = np.asarray(robot['joint_pos_limit'])
        limites_v = np.asarray(robot['joint_vel_limit'])
        q_margen = 0.025 * (limites_q[1] - limites_q[0])
        self.q_min, self.q_max = limites_q[0] + q_margen, limites_q[1] - q_margen
        self.v_min, self.v_max = 0.90 * limites_v[0], 0.90 * limites_v[1]
        self.indices_q = self.info['joint_pos_ids']
        self.referencia_suave = referencia_suave
        self.escalado_articular = escalado_articular
        self._renderer = None
        self._observaciones = None
        self._rozamiento = self._ajustar_rozamiento(escala_rozamiento)

    def _ajustar_rozamiento(self, escala):
        modelo = self.base._model
        grados = [int(modelo.joint(name).dofadr[0]) for name in ('puck_x', 'puck_y')]
        datos = {}
        for atributo in ('dof_damping', 'dof_frictionloss'):
            vector = getattr(modelo, atributo)
            original = vector[grados].copy()
            if np.any(original > 0):
                vector[grados] = original * escala
                datos[atributo] = {'nominal': original.tolist(), 'efectivo': vector[grados].tolist()}
        if not datos and escala != 1:
            raise RuntimeError('El modelo no expone resistencia planar del disco en sus articulaciones.')
        return datos

    @staticmethod
    def separar(observacion):
        datos = np.asarray(observacion, dtype=np.float32)
        if datos.shape != (46,) or not np.isfinite(datos).all():
            raise RuntimeError(f'Observación inválida del Challenge: {datos.shape}')
        return datos.reshape(2, 23).copy()

    def reset(self, semilla, saque):
        estado_global = np.random.get_state()
        try:
            np.random.seed(semilla)
            self.base.score[:] = (0, 0)
            self.base.faults[:] = (0, 0)
            self.base.start_side = 1 if saque == 0 else -1
            self._observaciones = self.separar(self.wrapper.reset())
            if self.referencia_suave:
                self.q_ref = self._observaciones[:, self.indices_q].astype(np.float64)
                self.v_ref = np.zeros_like(self.q_ref)
        finally:
            np.random.set_state(estado_global)
        return self._observaciones

    def disco(self):
        data = self.base._data
        return float(data.joint('puck_x').qpos[0]), float(data.joint('puck_y').qpos[0])

    def pala(self, lado):
        q = self._observaciones[lado, self.indices_q].astype(np.float64)
        posicion, _ = self.fk(self.modelo_robot, self.datos_robot, q)
        return posicion

    def comando(self, lado, u):
        u = np.clip(np.asarray(u, dtype=np.float64), -1, 1)
        if u.shape != (2,) or not np.isfinite(u).all():
            raise ValueError('La acción planar debe contener dos números finitos.')
        if self.referencia_suave:
            return self.comando_suave(lado, u)
        q = self._observaciones[lado, self.indices_q].astype(np.float64)
        posicion, _ = self.fk(self.modelo_robot, self.datos_robot, q)
        xy = posicion[:2] + self.velocidad * self.dt * u / max(1.0, np.linalg.norm(u))
        region = [np.clip(xy[0], self.x_min[lado], self.x_max[lado]), np.clip(xy[1], -self.y_limite, self.y_limite)]
        objetivo = np.asarray([*region, self.altura])
        desplazamiento = np.clip(objetivo - posicion, -0.025, 0.025)
        matriz = self.jacobian(self.modelo_robot, self.datos_robot, q)
        error = np.concatenate((desplazamiento, np.zeros(3)))
        regularizado = matriz @ matriz.T + 0.04 ** 2 * np.eye(6)
        try:
            delta = matriz.T @ np.linalg.solve(regularizado, error)
        except np.linalg.LinAlgError:
            return np.stack((q, np.zeros_like(q))), True
        limitado = np.clip(delta / self.dt, self.v_min, self.v_max)
        q_destino = np.clip(q + self.dt * limitado, self.q_min, self.q_max)
        recorte = not (np.allclose(xy, region) and np.allclose(q_destino, q + delta))
        return np.stack((q_destino, (q_destino - q) / self.dt)), recorte

    def comando_suave(self, lado, u):
        q, velocidad_actual = self.q_ref[lado], self.v_ref[lado]
        posicion, _ = self.fk(self.modelo_robot, self.datos_robot, q)
        xy = posicion[:2] + self.velocidad * self.dt * u / max(1.0, np.linalg.norm(u))
        limites_xy = np.clip(xy, [self.x_min[lado], -self.y_limite], [self.x_max[lado], self.y_limite])
        ganancia_z = 10 if self.escalado_articular else 8
        velocidad_z = np.clip(ganancia_z * (self.altura - posicion[2]), -0.20, 0.20)
        objetivo = np.r_[(limites_xy - posicion[:2]) / self.dt, velocidad_z, np.zeros(3)]
        matriz = self.jacobian(self.modelo_robot, self.datos_robot, q)
        amortiguacion = 0.035 if self.escalado_articular else 0.06
        regularizado = matriz @ matriz.T + amortiguacion ** 2 * np.eye(6)
        velocidad = matriz.T @ np.linalg.solve(regularizado, objetivo)
        inferior = np.maximum(self.v_min, ganancia_z * (self.q_min - q))
        superior = np.minimum(self.v_max, ganancia_z * (self.q_max - q))
        if self.escalado_articular:
            # Un factor común conserva la dirección al aplicar los límites articulares.
            disponible = np.maximum(0, np.where(velocidad >= 0, superior, -inferior))
            factor = min(1.0, np.min(disponible / np.maximum(1e-10, np.abs(velocidad))))
            acotada = factor * velocidad
            cambio = acotada - velocidad_actual
            fraccion = min(1.0, 22 * self.dt / max(1e-10, np.max(np.abs(cambio))))
            nueva = velocidad_actual + fraccion * cambio
        else:
            acotada = np.clip(velocidad, inferior, superior)
            nueva = velocidad_actual + np.clip(acotada - velocidad_actual, -12 * self.dt, 12 * self.dt)
        posicion_deseada = np.clip(q + 0.5 * self.dt * (velocidad_actual + nueva), self.q_min, self.q_max)
        recorte = not (np.allclose(xy, limites_xy) and np.allclose(velocidad, acotada))
        self.q_ref[lado], self.v_ref[lado] = posicion_deseada, nueva
        return np.stack((posicion_deseada, nueva)), recorte

    def step(self, acciones):
        comandos = [self.comando(lado, accion) for lado, accion in enumerate(acciones)]
        observacion, _, terminado, info = self.wrapper.step(np.stack([comando for comando, _ in comandos]))
        self._observaciones = self.separar(observacion)
        return self._observaciones, bool(terminado), {
            'score': tuple(info['score']), 'faults': tuple(info['faults']),
            'recortes': tuple(recorte for _, recorte in comandos),
        }

    def render(self):
        if self._renderer is None:
            self._renderer = self.mujoco.Renderer(self.base._model, height=360, width=640)
        camara = self.mujoco.MjvCamera()
        camara.lookat[:] = (0, 0, 0.05)
        camara.distance, camara.azimuth, camara.elevation = 2.9, 90, -75
        self._renderer.update_scene(self.base._data, camera=camara)
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        self.base.stop()


def rival_heuristico(nombre, obs, simulador, lado):
    parametros = {
        'devolucion': (0.20, 0.06, 0.20), 'defensa': (0.29, 0.08, 0.13),
        'presion': (0.12, 0.04, 0.26), 'bloqueo': (0.33, 0.05, 0.10),
        'contraataque': (0.23, 0.035, 0.29),
    }
    if nombre == 'quieto':
        return np.zeros(2, dtype=np.float32)
    espera, tolerancia, golpe = parametros[nombre]
    x, y = obs[:2]
    vx, vy = obs[3:5]
    px, py = simulador.pala(lado)[:2]
    centro = simulador.centro[lado]
    if x >= centro - 0.04:
        objetivo_x, objetivo_y = centro - espera, y + vy * 0.12
    elif px < x - 0.045 and abs(y - py) < tolerancia:
        objetivo_x, objetivo_y = x + golpe, y
    else:
        objetivo_x, objetivo_y = x - 0.105, y + vy * (0.025 if vx < 0 else 0.0)
    objetivo_x = np.clip(objetivo_x, simulador.x_min[lado], simulador.x_max[lado])
    objetivo_y = np.clip(objetivo_y, -simulador.y_limite, simulador.y_limite)
    return np.clip((np.array([objetivo_x, objetivo_y]) - [px, py]) * 18, -1, 1).astype(np.float32)


def accion_dirigida(obs, simulador, lado):
    """Alinea la pala detrás del disco antes de empujar hacia la portería."""
    disco = obs[:2].astype(np.float64)
    velocidad = obs[3:5]
    pala = simulador.pala(lado)[:2]
    centro = simulador.centro[lado]
    objetivo = np.array([centro - 0.50, 0.0])
    if disco[0] < centro - 0.035:
        disco += np.clip(0.06 * velocidad, -0.055, 0.055)
        disco[1] = np.clip(disco[1], -simulador.y_limite, simulador.y_limite)
        direccion = np.array([centro + simulador.largo / 2, 0.0]) - disco
        direccion /= np.linalg.norm(direccion)
        separacion = disco - pala
        longitudinal = float(separacion @ direccion)
        lateral = abs(separacion[0] * direccion[1] - separacion[1] * direccion[0])
        if 0.035 < longitudinal < 0.24 and lateral < 0.025:
            objetivo = disco + 0.16 * direccion
        else:
            objetivo = disco - 0.135 * direccion
    objetivo[0] = np.clip(objetivo[0], simulador.x_min[lado], simulador.x_max[lado])
    objetivo[1] = np.clip(objetivo[1], -simulador.y_limite, simulador.y_limite)
    comando = (objetivo - pala) * 18
    return (comando / max(1.0, np.linalg.norm(comando))).astype(np.float32)


def accion_residual(accion, obs, simulador, lado):
    """PPO corrige el control dirigido con hasta 0.25 por eje."""
    return np.clip(accion_dirigida(obs, simulador, lado) + 0.25 * accion, -1, 1).astype(np.float32)


class RivalesHistoricos:
    def __init__(self):
        self.copias = deque(maxlen=4)

    def agregar(self, ruta):
        from stable_baselines3 import PPO
        self.copias.append((ruta.stem, PPO.load(ruta, device='cpu')))

    def elegir(self, rng):
        if not self.copias or rng.random() < 0.25:
            return RIVAL_ENTRENAMIENTO, None
        return self.copias[int(rng.integers(len(self.copias)))]


class EntornoAirHockey(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, algoritmo, recompensa, *, rival=RIVAL_ENTRENAMIENTO, rivales=None, horizonte=800,
                 escala_rozamiento=1.0, render_mode=None, simulador=None, control='planar'):
        if algoritmo not in ('ppo', 'dqn') or recompensa not in ('dense', 'sparse'):
            raise ValueError('Combinación de algoritmo y recompensa inválida.')
        if control not in ('planar', 'residual', 'residual_escalado') or (control != 'planar' and algoritmo != 'ppo'):
            raise ValueError('Control incompatible con el algoritmo.')
        escalado = control == 'residual_escalado'
        self.sim = simulador if simulador is not None else SimuladorTournament(
            escala_rozamiento=escala_rozamiento, velocidad=0.70 if escalado else 0.80,
            referencia_suave=control != 'planar', escalado_articular=escalado)
        self.algoritmo, self.recompensa = algoritmo, recompensa
        self.control = control
        self.rival_configurado, self.rivales = rival, rivales
        self.horizonte, self.render_mode = horizonte, render_mode
        self.action_space = gym.spaces.Discrete(len(ACCIONES_DQN)) if algoritmo == 'dqn' else gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (23,), dtype=np.float32)
        self._jugando = False

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opciones = options or {}
        self.lado = int(opciones['lado']) if 'lado' in opciones else int(self.np_random.integers(2))
        self.saque = int(opciones['saque']) if 'saque' in opciones else int(self.np_random.integers(2))
        if self.lado not in (0, 1) or self.saque not in (0, 1):
            raise ValueError('El lado y el saque deben ser 0 o 1.')
        semilla_sim = int(self.np_random.integers(2**32, dtype=np.uint64))
        self.obs = self.sim.reset(semilla_sim, self.saque)
        self.x_anterior = self.sim.disco()[0]
        self.marcador = self.faltas = (0, 0)
        self.cruzo_al_otro_lado = False
        self.t = 0
        self._jugando = True
        self.rival, self.modelo_rival = self.rivales.elegir(self.np_random) if self.rivales else (self.rival_configurado, None)
        return self.obs[self.lado].copy(), {'lado': self.lado, 'saque': self.saque, 'rival': self.rival}

    def step(self, action):
        if not self._jugando:
            raise RuntimeError('Llama a reset antes de iniciar otra jugada.')
        if not self.action_space.contains(action):
            raise ValueError(f'Acción fuera del espacio: {action!r}')
        otro = 1 - self.lado
        acciones = [None, None]
        acciones[self.lado] = ACCIONES_DQN[int(action)] if self.algoritmo == 'dqn' else action
        if self.control != 'planar':
            acciones[self.lado] = accion_residual(action, self.obs[self.lado], self.sim, self.lado)
        if self.modelo_rival is None:
            acciones[otro] = rival_heuristico(self.rival, self.obs[otro], self.sim, otro)
        else:
            acciones[otro], _ = self.modelo_rival.predict(self.obs[otro], deterministic=True)
            if self.control != 'planar':
                acciones[otro] = accion_residual(acciones[otro], self.obs[otro], self.sim, otro)
        self.obs, terminado, info = self.sim.step(acciones)
        self.t += 1
        xy = self.sim.disco()
        marcador, faltas = info['score'], info['faults']
        gol = gol_desde_el_lado(self.marcador, marcador, self.faltas, faltas, xy, self.sim.largo, self.sim.ancho_gol, self.lado, terminado)
        dispersa, densa = recompensas_de_jugada(self.x_anterior, xy[0], gol, 1 - 2 * self.lado, largo=self.sim.largo)
        truncado = self.t >= self.horizonte and not terminado
        if gol:
            causa = 'gol'
        elif faltas != self.faltas:
            causa = 'falta'
        elif terminado:
            causa = 'salida' if abs(xy[0]) > self.sim.largo / 2 or abs(xy[1]) > self.sim.ancho / 2 else 'atasco'
        else:
            causa = 'limite' if truncado else ''
        falta_propia = faltas[self.lado] > self.faltas[self.lado]
        x_aprendiz = (1 - 2 * self.lado) * xy[0]
        self.cruzo_al_otro_lado |= x_aprendiz >= 0.15
        recompensa = densa if self.recompensa == 'dense' else dispersa
        if self.control != 'planar':
            disco_propio = x_aprendiz < -0.15
            recompensa -= 0.0002 * disco_propio + 0.25 * falta_propia
        self.x_anterior, self.marcador, self.faltas = xy[0], marcador, faltas
        self._jugando = not (terminado or truncado)
        info.update(gol=gol, causa=causa, lado=self.lado, saque=self.saque, rival=self.rival,
                    reward_sparse=dispersa, reward_dense=densa, falta_propia=falta_propia,
                    cruzo_al_otro_lado=bool(self.cruzo_al_otro_lado),
                    puck_x=xy[0], puck_y=xy[1], pasos=self.t)
        return self.obs[self.lado].copy(), recompensa, terminado, truncado, info

    def render(self):
        return self.sim.render() if self.render_mode == 'rgb_array' else None

    def close(self):
        self.sim.close()
