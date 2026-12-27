import os
import random

import chess
import torch
import torch.nn as nn
import torch.optim as optim
from flask import Flask, jsonify, request

from legends import available, legend_move

# search depth and training settings
depth = 2
epochs = 200
N = 5000
FILE = "chess_model_sucks_lol.pth"

# use the GPU if there is one, otherwise the CPU
device1 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device1}")


# neural network
class ChessNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


model = ChessNet().to(device1)


# turn the board into numbers for the network
def encode(board):
    x = torch.zeros(12, 8, 8)

    for sq, p in board.piece_map().items():
        r = 7 - chess.square_rank(sq)
        c = chess.square_file(sq)
        channel = p.piece_type - 1
        if p.color == chess.BLACK:
            channel += 6
        x[channel, r, c] = 1

    return x


# piece values
values = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0
}


def score(board):
    return sum(
        len(board.pieces(p, chess.WHITE)) * v
        - len(board.pieces(p, chess.BLACK)) * v
        for p, v in values.items()
    )


def evaluateWork(board):
    if board.is_checkmate():
        return -100000 if board.turn == chess.WHITE else 100000

    if board.is_game_over():
        return 0

    with torch.no_grad():
        x = encode(board).unsqueeze(0).to(device1)
        return model(x).item()


def train():
    print("Training...")

    X = []
    Y = []

    # make training data
    for i in range(N):
        b = chess.Board()

        for j in range(random.randint(0, 20)):
            if b.is_game_over():
                break
            b.push(random.choice(list(b.legal_moves)))

        X.append(encode(b))
        Y.append(score(b))

    X = torch.stack(X).to(device1)
    Y = torch.tensor(Y, dtype=torch.float32).reshape(-1, 1).to(device1)

    optimizer = optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    for i in range(epochs):
        output = model(X)
        loss = loss_fn(output, Y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print("Epoch:", i + 1, "Loss:", loss.item())

    torch.save(model.state_dict(), FILE)
    print("Model saved.")


if os.path.exists(FILE):
    model.load_state_dict(torch.load(FILE, map_location=device1))
    print("Model loaded.")
else:
    train()

model.eval()


# minimax with alpha-beta pruning: White wants the highest score, Black the lowest
def minimax(board, depth, alpha, beta, maximizing):
    if depth == 0 or board.is_game_over():
        return evaluateWork(board), None

    best = -float("inf") if maximizing else float("inf")
    best_move = None

    for move in board.legal_moves:
        board.push(move)
        value, _ = minimax(board, depth - 1, alpha, beta, not maximizing)
        board.pop()

        if maximizing:
            if value > best:
                best = value
                best_move = move
            alpha = max(alpha, best)
        else:
            if value < best:
                best = value
                best_move = move
            beta = min(beta, best)

        if beta <= alpha:
            break

    return best, best_move


def ai_move(board):
    value, move = minimax(board, depth, -float("inf"), float("inf"), False)
    print("AI:", move, "Score:", round(value, 2))
    return move


# web app
app = Flask(__name__)

board = chess.Board()
opponent = None


@app.route("/")
def home():
    global board, opponent
    opponent = request.args.get("legend")
    board = chess.Board()

    # add the opponent buttons to the page
    buttons = "".join(
        f'<a href="/?legend={name}" style="margin:0 8px">{name.title()}</a>'
        for name in available()
    )
    menu = (
        '<div style="position:fixed;top:0;left:0;right:0;padding:10px;'
        'background:#222;color:#fff;text-align:center;z-index:9999">'
        f'Playing: <b>{(opponent or "engine").title()}</b> | Choose: '
        f'<a href="/" style="margin:0 8px">Engine</a>{buttons}</div>'
        '<style>a[href^="/"]{color:#7cf}body{padding-top:50px}</style>'
    )

    with open("index1.html", encoding="utf-8") as f:
        page = f.read()

    if "</body>" in page:
        return page.replace("</body>", menu + "</body>")
    return page + menu


@app.route("/board")
def get_board():
    return jsonify({
        "fen": board.fen(),
        "game_over": board.is_game_over(),
        "result": board.result()
    })


@app.route("/move", methods=["POST"])
@app.route("/moves", methods=["POST"])
def player_move():
    move = chess.Move.from_uci(request.json["move"])

    if move not in board.legal_moves:
        return jsonify({"error": "Illegal move"}), 400

    board.push(move)
    ai = None

    if not board.is_game_over():
        ai = legend_move(opponent, board) if opponent else None

        if ai:
            print("Legend move:", ai)
        else:
            ai = ai_move(board)

        if ai:
            board.push(ai)

    return jsonify({
        "fen": board.fen(),
        "ai_move": str(ai) if ai else None,
        "game_over": board.is_game_over(),
        "result": board.result()
    })


@app.route("/new", methods=["POST"])
def new_game():
    global board
    board = chess.Board()
    return jsonify({"fen": board.fen(), "game_over": False})


if __name__ == "__main__":
    for name in available():
        print("Loading", name, "...")
        legend_move(name, chess.Board())
    print("All legends ready!")
    app.run()