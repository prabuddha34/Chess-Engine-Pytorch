"""Play against legends: replays what they really played in the same position.
Put one file per player in legends/, e.g. legends/fischer.pgn
"""
import os
import random
from collections import Counter, defaultdict

import chess.pgn

FOLDER = "legends"
_books = {}


def available():
    if not os.path.isdir(FOLDER):
        return []
    return sorted(f[:-4] for f in os.listdir(FOLDER) if f.endswith(".pgn"))


def _load(name):
    book = defaultdict(Counter)  # position -> {move: times played}
    path = os.path.join(FOLDER, name + ".pgn")
    with open(path, encoding="utf-8", errors="ignore") as f:
        while (game := chess.pgn.read_game(f)) is not None:
            if name in game.headers.get("White", "").lower():
                colour = chess.WHITE
            elif name in game.headers.get("Black", "").lower():
                colour = chess.BLACK
            else:
                continue
            board = game.board()
            for move in game.mainline_moves():
                if board.turn == colour:
                    book[board.epd()][move] += 1
                board.push(move)
    return book


def legend_move(name, board):
    """A move this legend played here, or None if never reached."""
    if name not in available():
        return None
    if name not in _books:
        _books[name] = _load(name)
    seen = _books[name].get(board.epd())
    if not seen:
        return None
    moves = [m for m in seen if m in board.legal_moves]
    return random.choices(moves, [seen[m] for m in moves])[0] if moves else None