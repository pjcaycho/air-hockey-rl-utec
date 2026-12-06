import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .entorno import EntornoAirHockey
from .entrenamiento import crear_agente
from .evaluacion import jugar, jugar_partido


MODELOS = {
    'ppo_selfplay_dense': ('ppo', 303, 150_000, 'planar'),
    'ppo_dense': ('ppo', 303, 150_000, 'planar'),
    'dqn_dense': ('dqn', 303, 150_000, 'planar'),
    'ppo_selfplay_residual': ('ppo', 202, 50_000, 'residual'),
}


def reproducir(ruta_pesos, condicion, rival, semilla, lado, saque=0, *, partido=False):
    algoritmo, semilla_entrenamiento, _, control = MODELOS[condicion]
    torch.set_num_threads(1)
    env = EntornoAirHockey(algoritmo, 'dense', rival=rival, control=control)
    try:
        modelo = crear_agente(algoritmo, env, semilla_entrenamiento, dispositivo='cpu')
        with np.load(Path(ruta_pesos) / f'{condicion}.npz', allow_pickle=False) as pesos:
            estado = {nombre: torch.from_numpy(pesos[nombre]) for nombre in pesos}
        modelo.policy.load_state_dict(estado)
        if partido:
            marcador, jugadas = jugar_partido(modelo, env, semilla=semilla, lado=lado)
            return {'marcador': marcador, 'jugadas': jugadas}
        return jugar(modelo, env, semilla=semilla, lado=lado, saque=saque)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description='Reproduce una política congelada en Tournament.')
    parser.add_argument('--pesos', type=Path, required=True)
    parser.add_argument('--condicion', choices=MODELOS, default='ppo_selfplay_residual')
    parser.add_argument('--rival', choices=['bloqueo', 'contraataque'], default='contraataque')
    parser.add_argument('--semilla', type=int, default=22_102)
    parser.add_argument('--lado', type=int, choices=[0, 1], default=1)
    parser.add_argument('--saque', type=int, choices=[0, 1], default=0)
    parser.add_argument('--partido', action='store_true')
    args = parser.parse_args()
    resultado = reproducir(args.pesos, args.condicion, args.rival, args.semilla, args.lado, args.saque, partido=args.partido)
    print(json.dumps(resultado, ensure_ascii=False))


if __name__ == '__main__':
    main()
