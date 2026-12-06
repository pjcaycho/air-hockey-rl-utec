def recompensas_de_jugada(x_anterior, x_nuevo, gol, sentido, largo=1.948, peso=0.5):
    """Recibe posiciones en el marco de la mesa y un gol ya verificado desde el lado aprendiz."""
    if gol not in (-1, 0, 1) or sentido not in (-1, 1) or largo <= 0 or peso < 0:
        raise ValueError("Verifica el gol, el sentido, el largo y el peso de progreso.")
    limite = largo / 2
    anterior = max(-limite, min(limite, sentido * x_anterior))
    actual = max(-limite, min(limite, sentido * x_nuevo))
    progreso = (actual - anterior) / largo
    return float(gol), float(gol + peso * progreso)
