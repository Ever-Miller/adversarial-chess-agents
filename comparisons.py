from problems import Board
from algorithms import *
from itertools import combinations
from multiprocessing import Pool
import random
import os
import sys
import matplotlib
if "--save" in sys.argv:
  matplotlib.use("Agg")
import matplotlib.pyplot as plt

white = 0
black = 1
both = 2

AGENTS = [
  (MiniMaxAgentV1, "mm", 0),
  (MiniMaxAgentV6, "mm", 1),
  (MiniMaxAgentV7, "mm", 2),
  (MonteCarloAgentV1, "mc", 3),
  (MonteCarloAgentV2, "mc", 4),
  (RLAgentV2, "rl", 5)
]

# npy file setup
# [combo_index (15)][opening position (0) or random position (1)][game number]
# Each entry is the winning agent's id (0-5), DRAW, or UNPLAYED.
# (Older versions used 2 for a draw, which clashed with MiniMaxAgentV7's id,
# and skipped 0 as unplayed, which hid MiniMaxAgentV1's wins.)
DRAW = -1
UNPLAYED = -2
MAX_GAMES = 100

with open(os.path.join("openings", "eco_fens.txt"), "r") as f:
  lines = [l.strip() for l in f if l.strip()]

# play one game and return the winner's id or DRAW
# job = (combo index, phase, game number, seed)
def play_game(job: tuple) -> tuple:
  i, phase, n, seed = job
  pair = list(combinations(AGENTS, 2))[i]

  # swap colors every game, each random opening is played once with each color
  white_side, black_side = pair if n % 2 == 0 else pair[::-1]
  opening = random.Random(seed * 100000 + i * 1000 + n // 2).choice(lines)
  random.seed(seed * 100000 + i * 1000 + n)
  np.random.seed(seed * 100000 + i * 1000 + n)

  board = Board() if phase == 0 else Board(fen=opening)
  weights = PositionWeightVectors.load_all(model="V2").weights
  players = [white_side[0](white), black_side[0](black)]
  flags = [white_side[1], black_side[1]]

  # play out the game
  while True:
    agent, flag = players[board.side], flags[board.side]
    if flag == "mm":
      agent.search_position(3, board)
    elif flag == "mc":
      agent.search_position(board)
    else:
      agent.search_position(3, board, weights)

    if agent.best_move == None:
      agent.best_move = 0

    if not board.make_move(agent.best_move, all_moves):
      break

  if board.winner == 2:
    result = DRAW
  else:
    result = white_side[2] if board.winner == white else black_side[2]
  return i, phase, n, result

# code to run the tournaments
# n_start: games from the starting position, n_random: games from random openings.
# pairs without MCTS are deterministic, so they only have two different games
# from the starting position, one with each color
def run_tournaments(n_start=10, n_random=40, seed=1, combos=None, path="tourney.npy") -> None:
  pairs = list(combinations(AGENTS, 2))
  games = np.full((len(pairs), 2, MAX_GAMES), UNPLAYED, dtype=np.int16)

  jobs = []
  for i, (a, b) in enumerate(pairs):
    if combos is not None and i not in combos:
      continue
    has_mcts = "mc" in (a[1], b[1])
    jobs += [(i, 0, n, seed) for n in range(n_start if has_mcts else min(2, n_start))]
    jobs += [(i, 1, n, seed) for n in range(n_random)]

  # one game per process
  with Pool() as pool:
    for done, (i, phase, n, result) in enumerate(pool.imap_unordered(play_game, jobs), 1):
      games[i][phase][n] = result
      a, b = pairs[i]
      winner = "draw" if result == DRAW else next(x[0].__name__ for x in (a, b) if x[2] == result)
      print(f"{done}/{len(jobs)}  {a[0].__name__} vs {b[0].__name__}: {winner}", flush=True)
      np.save(path, games)

  
def show_tourney_results() -> None:
  games = np.load("tourney.npy")

  phase_names = ("opening position", "random position")
  agent_ids = [a[2] for a in AGENTS]
  agent_names = ["MiniMaxAgentV1", "MiniMaxAgentV6", "MiniMaxAgentV7", "MonteCarloAgentV1", "MonteCarloAgentV2", "RLAgentV2"]

  n = len(agent_ids)

  # build value arrays
  E = np.zeros((2, n, n))
  for combo_idx, (i,j) in enumerate(combinations(agent_ids, 2)):
      for phase in (0,1):
          res = games[combo_idx, phase]
          res = res[res != UNPLAYED]  # drop unplayed
          if len(res)==0:
              continue
          total   = len(res)
          wins_i  = np.count_nonzero(res == i)
          wins_j  = np.count_nonzero(res == j)
          draws   = np.count_nonzero(res == DRAW)
          E[phase, i, j] = min(1, (wins_i + 0.5*draws) / total)
          E[phase, j, i] = min(1, (wins_j + 0.5*draws) / total)

  # plot
  fig, axes = plt.subplots(1, 2, figsize=(12,5), constrained_layout=True)
  for phase, ax in enumerate(axes):
      im = ax.imshow(E[phase], vmin=0, vmax=1, cmap='coolwarm')
      ax.set_title(phase_names[phase])
      ax.set_xticks(np.arange(n));  ax.set_yticks(np.arange(n))
      ax.set_xticklabels(agent_names, rotation=45, ha='right')
      ax.set_yticklabels(agent_names)
      # annotate
      for i in range(n):
          for j in range(n):
              val = E[phase,i,j]*100
              color = 'white' if abs(E[phase,i,j]-0.5)>0.25 else 'black'
              ax.text(j, i, f"{val:4.1f}%", ha='center', va='center', color=color, fontsize=8)

  # colorbar
  cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
  cbar.set_label("Expected score for row‑agent")

  if "--save" in sys.argv:
    plt.savefig("tourney_results.png", dpi=150)
  else:
    plt.show()


if __name__ == "__main__":
  if "--save" in sys.argv:
    show_tourney_results()
    sys.exit()
  query = int(input("Run Tournament (0) or see results (1) ").strip())
  if query == 0:
    run_tournaments()
  else:
    show_tourney_results()
