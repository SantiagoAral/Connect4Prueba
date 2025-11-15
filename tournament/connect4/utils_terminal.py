# connect4/utils_terminal.py
import numpy as np

# Colores ANSI para la terminal
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"

def print_board_terminal(board: np.ndarray):
    """
    Imprime el tablero de Connect 4 en formato ASCII/color terminal.
    -1 = X (Rojo)
     1 = O (Amarillo)
     0 = .
    """
    symbols = {
        -1: RED + "X" + RESET,
         1: YELLOW + "O" + RESET,
         0: "."
    }

    print("\n  0 1 2 3 4 5 6")   # columnas
    print(" -----------------")
    for row in board:
        print(" " + " ".join(symbols[int(c)] for c in row))
    print(" -----------------\n")
