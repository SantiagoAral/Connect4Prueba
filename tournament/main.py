# main.py
from connect4.policy import Policy
from connect4.utils import find_importable_classes
from tournament import run_tournament, play
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shuffle", action="store_true", help="Shuffle initial brackets")
    args = parser.parse_args()
    participants = find_importable_classes("groups", Policy)
    players = list(participants.items())
    champion = run_tournament(players, play, shuffle=args.shuffle)
    print("Champion:", champion)

