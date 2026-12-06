from pathlib import Path


def resumen_mejora(directorio='runs_mejora'):
    """Cuenta goles, faltas y despejes en las 24 jugadas fijadas para la mejora."""
    import json
    from itertools import product
    import pandas as pd

    casos = set(product(('bloqueo', 'contraataque'), (0, 1), (0, 1), range(22_100, 22_103)))
    resultados = []
    for archivo in sorted(Path(directorio).glob('semilla-*/job-*/prueba_*.jsonl')):
        jugadas = [json.loads(linea) for linea in archivo.read_text(encoding='utf-8').splitlines()]
        claves = {(j['rival'], j['lado'], j['saque'], j['semilla_jugada']) for j in jugadas}
        variante = archivo.stem.removeprefix('prueba_')
        if (len(jugadas) != len(casos) or claves != casos or
                any(j['variante'] != variante for j in jugadas)):
            raise ValueError(f'Cuadrícula incompleta o duplicada en {archivo}.')
        semilla = int(archivo.parent.parent.name.split('-')[-1])
        propios = [j for j in jugadas if j['lado'] == j['saque']]
        resultados.append(dict(variante=variante, semilla=0 if variante.startswith('dirigido') else semilla,
                               jugadas=len(jugadas), goles_favor=sum(j['gol'] == 1 for j in jugadas),
                               goles_contra=sum(j['gol'] == -1 for j in jugadas),
                               faltas_propias=sum(j['falta_propia'] for j in jugadas),
                               saques_propios=len(propios),
                               saques_cruzados=sum(j['cruzo_al_otro_lado'] for j in propios)))
    tabla = pd.DataFrame(resultados)
    if not tabla.empty and tabla.duplicated(['variante', 'semilla']).any():
        raise ValueError('Hay más de una prueba completa para la misma variante y semilla.')
    return tabla


def cobertura_principal(directorio='.', paso=150_000):
    """Comprueba el presupuesto, la cuadrícula de validación y la prueba de cada réplica."""
    import json
    from collections import Counter

    import pandas as pd

    condiciones = ('dqn_dense', 'ppo_dense', 'ppo_selfplay_dense', 'dqn_sparse', 'ppo_sparse')
    esperados = {punto: 12 for punto in range(0, paso + 1, 25_000)}
    filas = {(condicion, semilla): dict(entrenada=False, evaluada=False)
             for condicion in condiciones for semilla in (101, 202, 303)}
    for recursos in Path(directorio).rglob('recursos.json'):
        ruta = recursos.parent
        cfg = json.loads((ruta / 'config.json').read_text(encoding='utf-8'))
        marca = cfg['condicion'], cfg['semilla']
        if cfg.get('piloto', False) or marca not in filas or cfg['presupuesto'] != paso:
            continue
        final = json.loads(recursos.read_text(encoding='utf-8'))
        registros = (json.loads(linea) for linea in (ruta / 'validacion.jsonl').read_text(encoding='utf-8').splitlines())
        cuadricula = Counter(item['paso'] for item in registros)
        if cuadricula != esperados or final['pasos'] != paso:
            raise ValueError(f'Registros incompletos o duplicados para {marca}.')
        if filas[marca]['entrenada']:
            raise ValueError(f'Hay dos corridas completas para {marca}.')
        prueba = ruta / f'prueba_{paso:07d}.jsonl'
        evaluada = False
        if prueba.is_file():
            registros = (json.loads(linea) for linea in prueba.read_text(encoding='utf-8').splitlines())
            resultados = Counter((item['tipo'], item.get('escenario')) for item in registros)
            evaluada = (resultados['partido', None] == 20 and
                         all(resultados['robustez', e] == 20 for e in ('nominal', 'rozamiento_bajo', 'rozamiento_alto')))
        filas[marca] = dict(entrenada=True, evaluada=evaluada)
    return pd.DataFrame([dict(condicion=c, semilla=s, **estado) for (c, s), estado in filas.items()])


def curvas_validacion(directorio, *, incluir_pilotos=False):
    import json

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.stats import t

    filas = []
    incluidas = set()
    for archivo in sorted(Path(directorio).rglob('validacion.jsonl')):
        configuracion = json.loads((archivo.parent / 'config.json').read_text(encoding='utf-8'))
        if configuracion.get('control', 'planar') != 'planar' or (configuracion.get('piloto') and not incluir_pilotos):
            continue
        if not (archivo.parent / 'recursos.json').exists():
            continue
        identidad = (configuracion['condicion'], configuracion['semilla'])
        if identidad in incluidas:
            raise ValueError(f'Hay dos corridas completas para {identidad}. Selecciona un intento antes de agregar.')
        incluidas.add(identidad)
        for linea in archivo.read_text(encoding='utf-8').splitlines():
            filas.append({**json.loads(linea), 'condicion': configuracion['condicion'], 'semilla': configuracion['semilla']})
    if not filas:
        raise ValueError('No hay registros de validación de corridas completadas en ese directorio.')
    datos = pd.DataFrame(filas)
    datos['punto'] = (datos['gol'] + 1) / 2
    datos['retorno_comun'] = datos['gol']
    datos['sin_gol'] = (datos['gol'] == 0).astype(float)
    por_semilla = datos.groupby(['condicion', 'semilla', 'paso'], as_index=False)[
        ['punto', 'retorno_comun', 'sin_gol']].mean()
    figura, ejes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for eje, (columna, titulo) in zip(ejes, [('punto', 'Puntos de validación'), ('retorno_comun', 'Retorno disperso común')]):
        resumen = por_semilla.groupby(['condicion', 'paso'])[columna].agg(['mean', 'std', 'count']).reset_index()
        for condicion, grupo in resumen.groupby('condicion'):
            pasos = grupo['paso'].to_numpy()
            medias = grupo['mean'].to_numpy()
            n = grupo['count'].to_numpy()
            amplitud = t.ppf(0.975, n - 1) * grupo['std'].to_numpy() / np.sqrt(n)
            linea, = eje.plot(pasos, medias, label=condicion)
            eje.fill_between(pasos, medias-amplitud, medias+amplitud, alpha=0.14, color=linea.get_color())
            for _, serie in por_semilla[por_semilla['condicion'] == condicion].groupby('semilla'):
                eje.plot(serie['paso'], serie[columna], color=linea.get_color(), alpha=0.22, linewidth=0.6)
        eje.set(title=titulo, xlabel='Pasos de interacción')
    ejes[0].legend(fontsize=8)
    return figura, por_semilla


def detalle_partidos(directorio, paso):
    """Lee únicamente pruebas con los 20 emparejamientos predefinidos."""
    import json

    import pandas as pd

    emparejamientos = {(rival, lado, semilla) for rival in ('bloqueo', 'contraataque')
                       for lado in (0, 1) for semilla in range(20_000, 20_005)}
    resultados = []
    for archivo in sorted(Path(directorio).rglob(f'prueba_{paso:07d}.jsonl')):
        filas = [json.loads(linea) for linea in archivo.read_text(encoding='utf-8').splitlines()]
        partidos = [fila for fila in filas if fila['tipo'] == 'partido']
        observados = {(p['rival'], p['lado'], p['semilla_partido']) for p in partidos}
        if len(partidos) != len(emparejamientos) or observados != emparejamientos:
            raise ValueError(f'Cuadrícula de partidos incompleta o duplicada en {archivo}.')
        resultados.extend(partidos)
    if not resultados:
        raise ValueError(f'No se encontraron pruebas de 20 partidos completas para {paso} pasos.')
    datos = pd.DataFrame(resultados)
    clave = ['condicion', 'semilla_entrenamiento', 'rival', 'lado', 'semilla_partido']
    if datos.duplicated(clave).any():
        raise ValueError('Hay intentos duplicados de alguna condición y semilla de entrenamiento.')
    datos['victoria'] = (datos['goles_favor'] > datos['goles_contra']).astype(float)
    datos['empate'] = (datos['goles_favor'] == datos['goles_contra']).astype(float)
    datos['derrota'] = 1 - datos['victoria'] - datos['empate']
    return datos


def resumen_partidos(directorio, paso):
    import numpy as np
    from scipy.stats import t

    datos = detalle_partidos(directorio, paso)
    por_semilla = datos.groupby(['condicion', 'semilla_entrenamiento'], as_index=False)[
        ['victoria', 'empate', 'goles_favor', 'goles_contra']].mean()
    tabla = por_semilla.groupby('condicion')['victoria'].agg(['mean', 'std', 'count'])
    tabla['ic95'] = t.ppf(.975, tabla['count'] - 1) * tabla['std'] / np.sqrt(tabla['count'])
    totales = datos.groupby('condicion')[['victoria', 'empate', 'derrota', 'goles_favor', 'goles_contra']].sum()
    tabla = tabla.join(totales.astype(int))
    pareados = por_semilla.pivot(index='semilla_entrenamiento', columns='condicion', values='victoria')
    if {'ppo_selfplay_dense', 'ppo_dense'}.issubset(pareados):
        pareados['diferencia_autojuego'] = pareados['ppo_selfplay_dense'] - pareados['ppo_dense']
    return tabla, pareados


def efecto_autojuego(pareados):
    from scipy.stats import t

    if 'diferencia_autojuego' not in pareados:
        return None
    diferencias = pareados['diferencia_autojuego'].dropna()
    n = len(diferencias)
    if n == 0:
        return None
    media = diferencias.mean()
    margen = t.ppf(.975, n - 1) * diferencias.std() / n**0.5 if n > 1 else float('nan')
    return dict(n=n, diferencia_pp=100 * media, inferior_pp=100 * (media - margen),
                superior_pp=100 * (media + margen))


def figura_partidos(directorio, paso):
    import matplotlib.pyplot as plt

    datos = detalle_partidos(directorio, paso)
    nombres = {
        'dqn_sparse': 'DQN · dispersa', 'dqn_dense': 'DQN · densa',
        'ppo_sparse': 'PPO · dispersa', 'ppo_dense': 'PPO · densa',
        'ppo_selfplay_dense': 'PPO · autojuego',
    }
    resultados = datos.groupby(['semilla_entrenamiento', 'condicion'])[
        ['victoria', 'empate', 'derrota']].sum().unstack()
    figura, ejes = plt.subplots(1, len(resultados), figsize=(4.4 * len(resultados), 3.7),
                                sharex=True, sharey=True, squeeze=False, layout='constrained')
    for eje, (semilla, valores) in zip(ejes[0], resultados.iterrows()):
        acumulado = 0
        for columna, etiqueta, color in (
            ('victoria', 'Victorias', '#247665'), ('empate', 'Empates', '#cbd5e1'), ('derrota', 'Derrotas', '#af573c'),
        ):
            conteos = valores[columna].reindex(nombres).fillna(0).to_numpy()
            barras = eje.barh(list(nombres.values()), conteos, left=acumulado, label=etiqueta, color=color)
            eje.bar_label(barras, labels=[str(int(n)) if n else '' for n in conteos], label_type='center',
                          color='#243143' if columna == 'empate' else 'white', fontsize=9)
            acumulado = acumulado + conteos
        eje.set(title=f'Semilla {semilla}', xlabel='Partidos', xlim=(0, 20), xticks=(0, 5, 10, 15, 20))
        eje.grid(axis='x', alpha=.25)
        eje.set_axisbelow(True)
    ejes[0, 0].invert_yaxis()
    ejes[0, -1].legend(loc='lower center', bbox_to_anchor=(.5, 1.13), ncol=3, frameon=False)
    return figura


def contrastes_eficiencia(por_semilla, presupuesto):
    """Calcula AUC de validación al mismo presupuesto y estima efectos pareados."""
    import numpy as np
    import pandas as pd
    from scipy.stats import t

    if presupuesto <= 0 or presupuesto % 25_000:
        raise ValueError('Selecciona un presupuesto positivo que coincida con un checkpoint.')
    comparaciones = (
        ('ppo_selfplay_dense', 'ppo_dense'), ('ppo_dense', 'ppo_sparse'),
        ('dqn_dense', 'dqn_sparse'), ('ppo_dense', 'dqn_dense'), ('ppo_dense', 'ppo_dense_clip_0.10'),
    )
    pasos_esperados = np.arange(0, presupuesto+1, 25_000)
    areas = {}
    for (condicion, semilla), grupo in por_semilla.groupby(['condicion', 'semilla']):
        registro = grupo[grupo['paso'] <= presupuesto].sort_values('paso')
        if not np.array_equal(registro['paso'].to_numpy(), pasos_esperados):
            continue
        puntos = registro['punto'].to_numpy()
        areas[condicion, semilla] = float(np.mean((puntos[:-1] + puntos[1:]) / 2))

    resultados = []
    for variante, referencia in comparaciones:
        diferencias = {semilla: area - areas[referencia, semilla] for (condicion, semilla), area in areas.items()
                       if condicion == variante and (referencia, semilla) in areas}
        if not diferencias:
            continue
        datos = np.array(list(diferencias.values()))
        n = len(datos)
        media = float(datos.mean())
        error = float(t.ppf(.975, n-1)*datos.std(ddof=1)/np.sqrt(n)) if n > 1 else float('nan')
        resultados.append(dict(variante=variante, referencia=referencia, presupuesto=presupuesto,
                               n=n, diferencia_auc=media, ic95=error, diferencias_semilla=diferencias))
    return pd.DataFrame(resultados)


def contraste_rozamiento(directorio, paso):
    import json

    import numpy as np
    import pandas as pd
    from scipy.stats import t

    filas = []
    for archivo in sorted(Path(directorio).rglob(f'prueba_{paso:07d}.jsonl')):
        jugadas = (json.loads(linea) for linea in archivo.read_text(encoding='utf-8').splitlines())
        filas.extend(jugada for jugada in jugadas if jugada['tipo'] == 'robustez')
    if not filas:
        raise ValueError('No hay pruebas de robustez en el paso seleccionado.')
    datos = pd.DataFrame(filas)
    clave = ['condicion', 'semilla_entrenamiento', 'rival', 'lado', 'semilla_jugada']
    if datos.duplicated(clave + ['escenario']).any():
        raise ValueError('Hay jugadas duplicadas para el mismo escenario.')
    datos['punto'] = (datos['gol'] + 1) / 2
    panel = datos.pivot(index=clave, columns='escenario', values='punto')
    cols = ['nominal', 'rozamiento_bajo', 'rozamiento_alto']
    if not set(cols).issubset(panel):
        raise ValueError('Falta al menos un escenario de robustez.')
    panel = panel.dropna(subset=cols).reset_index()
    for escenario in cols[1:]:
        panel[escenario] = panel[escenario] - panel['nominal']
    por_semilla = panel.groupby(['condicion', 'semilla_entrenamiento'])[cols[1:]].agg(['mean', 'count'])
    resultados = []
    for escenario in cols[1:]:
        completos = por_semilla[escenario].loc[por_semilla[escenario]['count'] == 20, 'mean']
        for condicion, diferencias in completos.groupby('condicion'):
            n = len(diferencias)
            error = float(t.ppf(.975, n-1)*diferencias.std()/np.sqrt(n)) if n > 1 else float('nan')
            resultados.append(dict(condicion=condicion, escenario=escenario, n=n,
                                   cambio_pp=100*diferencias.mean(), ic95_pp=100*error))
    return pd.DataFrame(resultados)


def diagnostico_entrenamiento(directorio='.'):
    import json

    import numpy as np
    import pandas as pd

    resultados = []
    for archivo in sorted(Path(directorio).rglob('gradientes.jsonl')):
        ruta = archivo.parent
        if not (ruta / 'recursos.json').is_file():
            continue
        cfg = json.loads((ruta / 'config.json').read_text(encoding='utf-8'))
        if cfg.get('piloto') or cfg.get('control', 'planar') != 'planar':
            continue
        recursos = json.loads((ruta / 'recursos.json').read_text(encoding='utf-8'))
        normas = np.array([json.loads(linea)['norma'] for linea in archivo.read_text(encoding='utf-8').splitlines()])
        if normas.size == 0 or not np.isfinite(normas).all():
            raise ValueError(f'Normas de gradiente ausentes o no finitas en {ruta}.')
        resultados.append(dict(condicion=cfg['condicion'], semilla=cfg['semilla'],
                               dispositivo=cfg['dispositivo'], pasos=recursos['pasos'],
                               muestras_gradiente=normas.size, norma_mediana=float(np.median(normas)),
                               norma_p95=float(np.percentile(normas, 95)),
                               pasos_por_segundo=recursos.get('pasos_por_segundo')))
    return pd.DataFrame(resultados)
