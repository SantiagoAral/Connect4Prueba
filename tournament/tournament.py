# tournament.py
from typing import Callable
from connect4.dtos import Game, Match, Participant, Versus
from connect4.connect_state import ConnectState
from connect4.utils_terminal import print_board_terminal
import numpy as np
import os

def next_power_of_two(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()

def make_initial_matches(players: list[Participant], shuffle: bool, seed: int) -> Versus:
    players = players[:]  # copy
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(players)
    size = next_power_of_two(len(players))
    players += [None] * (size - len(players))
    return [(players[i], players[i+1]) for i in range(0, len(players), 2)]

def play_round(versus: Versus, play, best_of, first_player_distribution, seed):
    winners = []
    for a, b in versus:
        if a is None and b is None:
            raise ValueError("Invalid match: two BYEs")
        if a is None:
            winners.append(b)
        elif b is None:
            winners.append(a)
        else:
            winners.append(play(a, b, best_of, first_player_distribution, seed))
    return winners

def pair_next_round(winners: list[Participant]) -> Versus:
    return [(winners[i], winners[i+1]) for i in range(0, len(winners), 2)]

def play(a: Participant, b: Participant, best_of: int, fp_dist: float, seed: int = 911) -> Participant:
    a_name, a_policy = a
    b_name, b_policy = b

    a_wins = b_wins = draws = 0
    games_to_win = best_of // 2 + 1

    rng = np.random.default_rng(seed)
    games = []

    print(f"\n===== MATCH: {a_name} VS {b_name} =====\n")

    while a_wins < games_to_win and b_wins < games_to_win:

        print(f"\n--- Nueva partida ---\n")
        if rng.random() < fp_dist:
            first, second = (a_name, a_policy()), (b_name, b_policy())
        else:
            first, second = (b_name, b_policy()), (a_name, a_policy())

        first[1].mount()
        second[1].mount()

        state = ConnectState()
        game_history = Game()

        print("Tablero inicial:")
        print_board_terminal(state.board)

        while not state.is_final():
            current_name, current_policy = first if state.player == -1 else second

            action = current_policy.act(state.board)

            print(f"{current_name} juega columna {action}")
            game_history.append((state.board.copy().tolist(), int(action)))

            state = state.transition(int(action))
            print_board_terminal(state.board)

        winner = state.get_winner()
        games.append(game_history)

        if winner == -1:
            print(f"Ganador de la partida: {first[0]}")
            if first[0] == a_name:
                a_wins += 1
            else:
                b_wins += 1

        elif winner == 1:
            print(f"Ganador de la partida: {second[0]}")
            if second[0] == a_name:
                a_wins += 1
            else:
                b_wins += 1

        else:
            print("Empate.")
            draws += 1

        print(f"Puntuación actual: {a_name} {a_wins} - {b_name} {b_wins} (empates {draws})")

    match = Match(
        player_a=a_name,
        player_b=b_name,
        player_a_wins=a_wins,
        player_b_wins=b_wins,
        draws=draws,
        games=games,
    )

    os.makedirs("versus", exist_ok=True)
    with open(f"versus/match_{a_name}_vs_{b_name}.json", "w") as f:
        f.write(match.model_dump_json(indent=4))

    print(f"\n>>> GANADOR DEL MATCH: {a_name if a_wins > b_wins else b_name}\n")

    return a if a_wins > b_wins else b

def run_tournament(players: list[Participant], play, best_of=7, first_player_distribution=0.5, shuffle=True, seed=911):
    versus = make_initial_matches(players, shuffle, seed)

    print("\n========= INICIANDO TORNEO =========\n")
    print("Ronda inicial:", versus)

    while True:
        winners = play_round(versus, play, best_of, first_player_distribution, seed)
        print("\nGanadores de la ronda:", winners)

        if len(winners) == 1:
            print("\n===== CAMPEÓN DEL TORNEO =====")
            print(winners[0])
            return winners[0]

        versus = pair_next_round(winners)
        print("\nSiguiente ronda:", versus)
