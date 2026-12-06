import argparse
import contextlib
import importlib.metadata
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO

from .entorno import (
    CONDICIONES,
    RIVALES_PRUEBA,
    RIVALES_VALIDACION,
    EntornoAirHockey,
    RivalesHistoricos,
    rival_heuristico,
)
from .evaluacion import jugar, jugar_partido


def guardar_json(ruta, valor):
    ruta.write_text(json.dumps(valor, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def agregar_registro(ruta, **datos):
    with ruta.open('a', encoding='utf-8') as salida:
        salida.write(json.dumps(datos, ensure_ascii=False) + '\n')


class RegistroGradientes:
    def __init__(self, ruta, intervalo=100):
        self.ruta = ruta
        self.intervalo = intervalo
        self.actualizacion = 0

    @contextlib.contextmanager
    def medir(self, pasos):
        original = torch.nn.utils.clip_grad_norm_

        def medir_recorte(*args, **kwargs):
            norma = original(*args, **kwargs)
            self.actualizacion += 1
            if not torch.isfinite(norma).item():
                raise FloatingPointError(f'Gradiente no finito a los {pasos} pasos.')
            if self.actualizacion % self.intervalo == 0:
                agregar_registro(self.ruta, paso=pasos, actualizacion=self.actualizacion, norma=float(norma))
            return norma

        torch.nn.utils.clip_grad_norm_ = medir_recorte
        try:
            yield
        finally:
            torch.nn.utils.clip_grad_norm_ = original


class MedirEntrenamiento:
    def train(self, *args, **kwargs):
        gradientes = getattr(self, 'registro_gradientes', None)
        contexto = gradientes.medir(self.num_timesteps) if gradientes else contextlib.nullcontext()
        with contexto:
            super().train(*args, **kwargs)
        al_actualizar = getattr(self, 'al_actualizar', None)
        if al_actualizar:
            al_actualizar(self)


class DQNConRegistro(MedirEntrenamiento, DQN):
    pass


class PPOConRegistro(MedirEntrenamiento, PPO):
    pass


def crear_agente(algoritmo, env, semilla, *, piloto=False, clip_range=0.20, dispositivo='cpu'):
    comun = dict(seed=semilla, device=dispositivo, learning_rate=3e-4, gamma=0.99, verbose=0)
    if algoritmo == 'dqn':
        return DQNConRegistro('MlpPolicy', env, **comun,
                              policy_kwargs={'net_arch': [256, 256]}, buffer_size=4096 if piloto else 200_000,
                              batch_size=32 if piloto else 256, learning_starts=64 if piloto else 5_000,
                              train_freq=4, gradient_steps=1, target_update_interval=100 if piloto else 2_000,
                              exploration_fraction=0.20, exploration_final_eps=0.05, max_grad_norm=10)
    return PPOConRegistro('MlpPolicy', env, **comun,
                          policy_kwargs={'net_arch': {'pi': [256, 256], 'vf': [256, 256]}},
                          n_steps=128 if piloto else 1_000, batch_size=64 if piloto else 250,
                          n_epochs=2 if piloto else 10, gae_lambda=0.95, clip_range=clip_range,
                          vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5)


def guardar_validacion(modelo, algoritmo, premio, paso, ruta, *, horizonte=800, piloto=False, env=None, existentes=(), control='planar'):
    rivales = RIVALES_VALIDACION[:1] if piloto else RIVALES_VALIDACION
    semillas = range(10_000, 10_001 if piloto else 10_003)
    propio = env is None
    if propio:
        env = EntornoAirHockey(algoritmo, premio, horizonte=horizonte, control=control)
    try:
        for rival in rivales:
            env.rival_configurado = rival
            for index, semilla in enumerate(semillas):
                for lado in (0, 1):
                    if (rival, lado, semilla) in existentes:
                        continue
                    item = jugar(modelo, env, semilla=semilla, lado=lado, saque=(lado + index) % 2)
                    agregar_registro(ruta, paso=paso, **item)
    finally:
        if propio:
            env.close()


def entrenar(condicion, semilla, presupuesto, ruta, *, piloto=False, clip_range=0.20, dispositivo='cpu'):
    algoritmo, premio, autojuego = CONDICIONES[condicion]
    control = {
        'ppo_selfplay_residual': 'residual',
        'ppo_selfplay_residual_escalado': 'residual_escalado',
    }.get(condicion, 'planar')
    if dispositivo == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA no está disponible en la instalación actual de PyTorch.')
    intervalo = 256 if piloto else 25_000
    if presupuesto < intervalo or presupuesto % intervalo:
        raise ValueError(f'El presupuesto debe ser múltiplo de {intervalo}.')
    horizonte = 64 if piloto else 800
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=False)
    modelos = ruta / 'checkpoints'
    modelos.mkdir()
    identificador = condicion if clip_range == 0.20 else f'{condicion}_clip_{clip_range:.2f}'
    configuracion = dict(condicion=identificador, semilla=semilla, presupuesto=presupuesto, algoritmo=algoritmo,
                         recompensa=premio, autojuego=autojuego, clip_range=clip_range, horizonte=horizonte, control=control,
                         piloto=piloto, dispositivo=dispositivo, job_id=os.environ.get('SLURM_JOB_ID'),
                         versiones={p: importlib.metadata.version(p) for p in ('gymnasium', 'stable-baselines3', 'torch', 'mujoco')})
    guardar_json(ruta / 'config.json', configuracion)
    rivales = RivalesHistoricos() if autojuego else None
    env = EntornoAirHockey(algoritmo, premio, rivales=rivales, horizonte=horizonte, control=control)
    env_validacion = None
    vistos = set()
    duracion_eval = 0.0
    inicio = time.perf_counter()
    try:
        env_validacion = EntornoAirHockey(algoritmo, premio, horizonte=horizonte, control=control)
        modelo = crear_agente(algoritmo, env, semilla, piloto=piloto, clip_range=clip_range, dispositivo=dispositivo)
        modelo.registro_gradientes = RegistroGradientes(ruta / 'gradientes.jsonl', intervalo=8 if piloto else 100)

        def guardar_checkpoint(agente):
            nonlocal duracion_eval
            paso = agente.num_timesteps
            if paso in vistos or paso % intervalo:
                return
            destino = modelos / f'paso_{paso:07d}.zip'
            temporal = destino.with_stem(destino.stem + '_temporal')
            agente.save(temporal, exclude=['al_actualizar', 'registro_gradientes'])
            temporal.replace(destino)
            if rivales is not None and paso > 0:
                rivales.agregar(destino)
            inicio_eval = time.perf_counter()
            guardar_validacion(agente, algoritmo, premio, paso, ruta / 'validacion.jsonl', horizonte=horizonte, piloto=piloto, env=env_validacion)
            duracion_eval += time.perf_counter() - inicio_eval
            metricas = {key: float(value) for key, value in agente.logger.name_to_value.items()
                        if key.startswith('train/') and isinstance(value, (float, int, np.number))}
            agregar_registro(ruta / 'entrenamiento.jsonl', paso=paso, **metricas)
            vistos.add(paso)

        # SB3 crea el logger al iniciar learn(); la primera validación se registra aparte.
        inicio_eval = time.perf_counter()
        guardar_validacion(modelo, algoritmo, premio, 0, ruta / 'validacion.jsonl', horizonte=horizonte, piloto=piloto, env=env_validacion)
        duracion_eval += time.perf_counter() - inicio_eval
        vistos.add(0)
        modelo.al_actualizar = guardar_checkpoint

        from stable_baselines3.common.callbacks import BaseCallback

        class RegistroEpisodios(BaseCallback):
            def _on_step(self):
                for info, termino in zip(self.locals['infos'], self.locals['dones']):
                    if termino:
                        datos = {key: info[key] for key in ('gol', 'causa', 'lado', 'saque', 'rival', 'pasos', 'falta_propia')}
                        agregar_registro(ruta / 'episodios.jsonl', paso=self.num_timesteps, **datos)
                return True

        modelo.learn(total_timesteps=presupuesto, callback=RegistroEpisodios())
        if presupuesto not in vistos:
            raise RuntimeError('Falta el checkpoint posterior a la última actualización.')
        duracion = time.perf_counter() - inicio
        resumen = dict(pasos=modelo.num_timesteps, segundos=duracion, segundos_evaluacion=duracion_eval,
                       pasos_por_segundo=presupuesto / max(duracion - duracion_eval, 1e-9),
                       actualizaciones=modelo.registro_gradientes.actualizacion, checkpoints=sorted(vistos))
        guardar_json(ruta / 'recursos.json', resumen)
        print(json.dumps({**configuracion, **resumen}, ensure_ascii=False), flush=True)
        return resumen
    finally:
        if env_validacion is not None:
            env_validacion.close()
        env.close()


def cargar_checkpoint(ruta, paso=None):
    ruta = Path(ruta)
    config = json.loads((ruta / 'config.json').read_text(encoding='utf-8'))
    nombre = f'paso_{paso:07d}.zip' if paso is not None else max((ruta / 'checkpoints').glob('paso_*.zip')).name
    clase = DQN if config['algoritmo'] == 'dqn' else PPO
    return config, clase.load(ruta / 'checkpoints' / nombre, device='cpu')


def recuperar_validacion(ruta):
    ruta = Path(ruta)
    if (ruta / 'recursos.json').is_file():
        return
    config, modelo = cargar_checkpoint(ruta)
    paso = config['presupuesto']
    if modelo.num_timesteps != paso:
        raise RuntimeError('El checkpoint disponible no alcanzó el presupuesto completo.')
    registro = ruta / 'validacion.jsonl'
    combinaciones = set(product(RIVALES_VALIDACION, (0, 1), range(10_000, 10_003)))

    def verificar_registros():
        conjuntos = {}
        for linea in registro.read_text(encoding='utf-8').splitlines():
            fila = json.loads(linea)
            clave = (fila['rival'], fila['lado'], fila['semilla_jugada'])
            claves = conjuntos.setdefault(fila['paso'], set())
            if clave not in combinaciones or clave in claves:
                raise ValueError('La validación contiene episodios fuera del protocolo o duplicados.')
            claves.add(clave)
        return conjuntos

    conjuntos = verificar_registros()
    if any(conjuntos.get(p) != combinaciones for p in range(0, paso, 25_000)):
        raise ValueError('Hay checkpoints intermedios de validación incompletos.')
    guardar_validacion(modelo, config['algoritmo'], config['recompensa'], paso, registro,
                       horizonte=config['horizonte'], existentes=conjuntos.get(paso, ()),
                       control=config.get('control', 'planar'))
    if verificar_registros().get(paso) != combinaciones:
        raise RuntimeError('La validación final no quedó completa.')
    guardar_json(ruta / 'recursos.json', {'pasos': paso, 'checkpoints': list(range(0, paso + 1, 25_000)),
                 'validacion_recuperada': True, 'segundos': None, 'pasos_por_segundo': None})
    print(f'Validación recuperada: {ruta}, {paso} pasos de entrenamiento.', flush=True)


def evaluar(ruta, paso=None):
    ruta = Path(ruta)
    config, modelo = cargar_checkpoint(ruta, paso)
    paso = modelo.num_timesteps
    encabezado = dict(condicion=config['condicion'], semilla_entrenamiento=config['semilla'], paso=paso)
    salida = ruta / f'prueba_{paso:07d}.jsonl'
    if salida.is_file():
        raise FileExistsError(salida)
    provisional = salida.with_suffix(f'.{os.getpid()}.tmp')
    with provisional.open('x', encoding='utf-8'):
        pass
    for escenario, escala in (('nominal', 1), ('rozamiento_bajo', 0.8), ('rozamiento_alto', 1.2)):
        env = EntornoAirHockey(config['algoritmo'], config['recompensa'], escala_rozamiento=escala,
                               control=config.get('control', 'planar'))
        try:
            for rival in RIVALES_PRUEBA:
                env.rival_configurado = rival
                for lado in (0, 1):
                    for index, semilla in enumerate(range(21_000, 21_005)):
                        item = jugar(modelo, env, semilla=semilla, lado=lado, saque=(lado + index) % 2)
                        agregar_registro(provisional, tipo='robustez', escenario=escenario, **encabezado, **item)
                    if escenario != 'nominal':
                        continue
                    for semilla in range(20_000, 20_005):
                        marcador, jugadas = jugar_partido(modelo, env, semilla=semilla, lado=lado)
                        for punto, item in enumerate(jugadas, 1):
                            agregar_registro(provisional, tipo='punto', semilla_partido=semilla, punto=punto, **encabezado, **item)
                        agregar_registro(provisional, tipo='partido', semilla_partido=semilla, lado=lado, rival=rival,
                                         goles_favor=marcador[0], goles_contra=marcador[1], **encabezado)
        finally:
            env.close()
    provisional.replace(salida)


def probar_mejora(variante, salida, *, ruta=None, paso=50_000):
    """Compara 24 jugadas nuevas frente a los mismos rivales y saques."""
    if variante in ('dirigido', 'dirigido_escalado'):
        class PoliticaNula:
            def predict(self, observacion, deterministic=True):
                return np.zeros(2, dtype=np.float32), None

        modelo = PoliticaNula()
        control = 'residual_escalado' if variante == 'dirigido_escalado' else 'residual'
    else:
        esperado = {'residual': 'residual', 'residual_escalado': 'residual_escalado', 'directo': 'planar'}[variante]
        if ruta is None:
            raise ValueError('Indica la ruta del checkpoint para evaluar PPO.')
        cfg, modelo = cargar_checkpoint(ruta, paso)
        control = cfg.get('control', 'planar')
        if cfg['algoritmo'] != 'ppo' or control != esperado or modelo.num_timesteps != paso:
            raise ValueError(f'El checkpoint no corresponde a {variante} a los {paso} pasos.')
    salida = Path(salida)
    if salida.exists():
        raise FileExistsError(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    provisional = salida.with_suffix(f'.{os.getpid()}.tmp')
    env = EntornoAirHockey('ppo', 'dense', control=control)
    try:
        for rival, lado, saque, semilla in product(RIVALES_PRUEBA, (0, 1), (0, 1), range(22_100, 22_103)):
            env.rival_configurado = rival
            jugada = jugar(modelo, env, semilla=semilla, lado=lado, saque=saque)
            agregar_registro(provisional, variante=variante, checkpoint=None if ruta is None else paso, **jugada)
    finally:
        env.close()
    provisional.replace(salida)


def piloto_fisico():
    env = EntornoAirHockey('ppo', 'dense', rival='quieto', horizonte=12)
    try:
        opciones = {'lado': 0, 'saque': 0}
        primera, _ = env.reset(seed=707, options=opciones)
        repetida, _ = env.reset(seed=707, options=opciones)
        np.testing.assert_allclose(primera, repetida, rtol=0, atol=1e-7)
        for lado in (0, 1):
            for anotador in (0, 1):
                env.reset(seed=707, options={'lado': lado, 'saque': lado})
                data = env.sim.base._data
                sentido = 1 if anotador == 0 else -1
                data.joint('puck_x').qpos[:] = sentido * (env.sim.largo / 2 - 0.02)
                data.joint('puck_x').qvel[:] = sentido * 2.0
                data.joint('puck_y').qpos[:] = 0.0
                env.sim.mujoco.mj_forward(env.sim.base._model, data)
                env.x_anterior = env.sim.disco()[0]
                _, _, termino, truncado, info = env.step(np.zeros(2, dtype=np.float32))
                assert termino and not truncado and info['causa'] == 'gol', info
                assert info['reward_sparse'] == (1 if anotador == lado else -1), info
        print('Simulación: reset reproducible y cuatro combinaciones de lado y gol verificadas.', flush=True)
    finally:
        env.close()


def diagnosticar(ruta):
    ruta = Path(ruta)
    ruta.mkdir(parents=True, exist_ok=False)
    jugadas = []
    inicio = time.perf_counter()
    for indice in range(8):
        lado = indice % 2
        saque = (indice // 2) % 2
        env = EntornoAirHockey('ppo', 'dense', rival='defensa' if indice < 4 else 'presion')
        try:
            obs, _ = env.reset(seed=702 + indice, options={'lado': lado, 'saque': saque})
            x_inicio = env.sim.disco()[0]
            cruzo = False
            while True:
                accion = rival_heuristico('devolucion', obs, env.sim, lado)
                obs, _, terminado, truncado, info = env.step(accion)
                cruzo = cruzo or x_inicio * info['puck_x'] < 0
                if terminado or truncado:
                    jugadas.append({**info, 'cruzo_mitad': bool(cruzo), 'semilla': 702 + indice})
                    break
        finally:
            env.close()
    segundos_jugadas = time.perf_counter() - inicio
    deslizado = []
    for escala in (0.8, 1.0, 1.2):
        env = EntornoAirHockey('ppo', 'dense', rival='quieto', escala_rozamiento=escala, horizonte=20)
        try:
            env.reset(seed=707, options={'lado': 0, 'saque': 0})
            data = env.sim.base._data
            data.joint('puck_x').qpos[:] = -0.36
            data.joint('puck_y').qpos[:] = 0.23
            data.joint('puck_x').qvel[:] = 0.8
            env.sim.mujoco.mj_forward(env.sim.base._model, data)
            env.x_anterior = env.sim.disco()[0]
            for _ in range(10):
                _, _, termino, truncado, _ = env.step(np.zeros(2, dtype=np.float32))
                if termino or truncado:
                    break
            deslizado.append(dict(escala=escala, velocidad=float(data.joint('puck_x').qvel[0]),
                                  parametros=env.sim._rozamiento))
        finally:
            env.close()
    velocidades = [i['velocidad'] for i in deslizado]
    resultado = dict(jugadas=jugadas, segundos_jugadas=segundos_jugadas, rozamiento=deslizado,
                     goles=sum(abs(j['gol']) for j in jugadas),
                     cruces=sum(j['cruzo_mitad'] for j in jugadas),
                     rozamiento_ordenado=velocidades[0] > velocidades[1] > velocidades[2])
    guardar_json(ruta / 'diagnostico.json', resultado)
    resumen = {clave: resultado[clave] for clave in ('goles', 'cruces', 'rozamiento_ordenado', 'segundos_jugadas')}
    print(json.dumps({**resumen, 'velocidades_rozamiento': velocidades}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description='Ejecuta el código exportado del notebook Tournament.')
    sub = parser.add_subparsers(dest='comando', required=True)
    piloto = sub.add_parser('piloto')
    piloto.add_argument('--out', type=Path, required=True)
    piloto.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    entren = sub.add_parser('entrenar')
    entren.add_argument('--condicion', choices=CONDICIONES, required=True)
    entren.add_argument('--semilla', type=int, required=True)
    entren.add_argument('--pasos', type=int, default=150_000)
    entren.add_argument('--clip-range', type=float, default=0.20)
    entren.add_argument('--out', type=Path, required=True)
    entren.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    prueba = sub.add_parser('evaluar')
    prueba.add_argument('--run', type=Path, required=True)
    prueba.add_argument('--paso', type=int)
    mejora = sub.add_parser('probar-mejora')
    mejora.add_argument('--variante',
                        choices=('directo', 'dirigido', 'residual', 'dirigido_escalado', 'residual_escalado'),
                        required=True)
    mejora.add_argument('--run', type=Path)
    mejora.add_argument('--paso', type=int, default=50_000)
    mejora.add_argument('--out', type=Path, required=True)
    recuperar = sub.add_parser('recuperar-validacion')
    recuperar.add_argument('--run', type=Path, required=True)
    diagnostico = sub.add_parser('diagnosticar')
    diagnostico.add_argument('--out', type=Path, required=True)
    lote_local = sub.add_parser('lote-local')
    lote_local.add_argument('--condiciones', nargs='+', choices=CONDICIONES, required=True)
    lote_local.add_argument('--semilla', type=int, default=303)
    lote_local.add_argument('--pasos', type=int, default=150_000)
    lote_local.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    lote_local.add_argument('--out', type=Path, required=True)
    lote_local.add_argument('--fase', choices=('entrenar', 'evaluar'), default='entrenar')
    lote_local.add_argument('--esperar-horas', type=float, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.comando == 'piloto':
        args.out.mkdir(parents=True, exist_ok=False)
        piloto_fisico()
        for condicion in ('dqn_sparse', 'ppo_dense', 'ppo_selfplay_dense'):
            entrenar(condicion, 707, 512, args.out / condicion, piloto=True, dispositivo=args.device)
    elif args.comando == 'entrenar':
        entrenar(args.condicion, args.semilla, args.pasos, args.out, clip_range=args.clip_range, dispositivo=args.device)
    elif args.comando == 'evaluar':
        evaluar(args.run, args.paso)
    elif args.comando == 'probar-mejora':
        probar_mejora(args.variante, args.out, ruta=args.run, paso=args.paso)
    elif args.comando == 'recuperar-validacion':
        recuperar_validacion(args.run)
    elif args.comando == 'diagnosticar':
        diagnosticar(args.out)
    elif args.comando == 'lote-local':
        if args.fase == 'evaluar' and args.esperar_horas > 0:
            objetivo = time.monotonic() + args.esperar_horas * 3600
            pendientes = {condicion for condicion in args.condiciones}
            while pendientes:
                for condicion in tuple(pendientes):
                    resumen = args.out / condicion / 'recursos.json'
                    if resumen.is_file():
                        try:
                            pasos = json.loads(resumen.read_text(encoding='utf-8'))['pasos']
                        except json.JSONDecodeError:
                            continue
                        if pasos == args.pasos:
                            pendientes.remove(condicion)
                if pendientes and time.monotonic() >= objetivo:
                    raise TimeoutError(f'El entrenamiento sigue pendiente para {sorted(pendientes)}.')
                if pendientes:
                    time.sleep(45)
        for condicion in args.condiciones:
            ruta = args.out / condicion
            print(f'{args.fase}: {condicion} (semilla {args.semilla})', flush=True)
            if args.fase == 'entrenar':
                entrenar(condicion, args.semilla, args.pasos, ruta, dispositivo=args.device)
            else:
                evaluar(ruta, args.pasos)


if __name__ == "__main__":
    main()
