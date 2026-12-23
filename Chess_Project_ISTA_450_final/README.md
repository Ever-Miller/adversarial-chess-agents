# Adversarial Chess Agents

A chess engine written from scratch in Python on bitboards, plus three families of agents that play it: alpha-beta **Minimax** (seven versions, each adding one search or evaluation technique), **Monte Carlo Tree Search**, and a **reinforcement-learning agent** whose evaluation function is learned by self-play with TD-Leaf(λ). Built as the course project for ISTA 450 (Artificial Intelligence), University of Arizona.

**Result:** in a round-robin from random opening positions at search depth 3, the two strongest hand-tuned Minimax agents score 86% and 79%, the learned RL agent 73%, the basic Minimax V1 44%, and the MCTS agents 9–11%. The RL agent, trained only by self-play, beat both MCTS agents in every game (40–0) and Minimax V1 36–0 with 4 draws. It still loses more often than it wins against the best hand-tuned agents.

## What's inside

| File | What it holds |
| --- | --- |
| `problems.py` | The engine: bitboard `Board` class, magic bitboard attack tables, legal move generation, Zobrist hashing, transposition tables, checkmate, stalemate, fifty-move and repetition rules |
| `algorithms.py` | All agents (Minimax V1–V7, MCTS V1–V2, `RLAgentV2`) and the TD-Leaf(λ) training loop `trainRL` |
| `comparisons.py` | Round-robin tournament between agents and the results heatmap |
| `demo.py` | OpenCV board to play against any agent, or watch two agents play, from the start, a random opening or a puzzle |
| `RLweightsV2.npy`, `RLvisitsV2.npy` | Trained weights for the RL agent, and how many positions updated each weight vector |
| `openings/eco_fens.txt` | Opening positions used for random starts |

## The agents

**Minimax (negamax with alpha-beta pruning).** Each version keeps the previous one and adds one idea:

| Version | Adds |
| --- | --- |
| V1 | Negamax with alpha-beta, material + piece-square evaluation |
| V2 | Quiescence search (keeps searching captures past the depth limit, so the agent doesn't stop mid-exchange) |
| V3 | Move ordering by captures (most valuable victim, least valuable attacker) |
| V4 | Killer-move and history heuristics for ordering quiet moves |
| V5 | Principal-variation table and iterative deepening |
| V6 | Transposition table with Zobrist hashing |
| V7 | Richer evaluation: pawn structure (doubled, isolated, passed), open files, piece mobility, king shield |

**Monte Carlo Tree Search.** UCB1 selection, 100 iterations per move, random rollouts cut off at 50 plies. V1 scores an unfinished rollout as a draw; V2 scores it with a hand-written evaluation.

**RL agent (TD-Leaf(λ)).** The agent uses the same 3-ply search as Minimax V6, but its evaluation is a linear function of features, with weights learned from self-play:

- **Features:** piece counts, piece-square occupancy for each piece type, mobility, pawn structure and king shield. Each one is White's value minus Black's, so both sides share the same weights.
- **Game phases:** one weight vector each for the opening, middlegame and endgame, chosen from the material on the board.
- **Self-play:** games start from random openings with a 2-ply search, and 5% of moves are random for variety.
- **Learning rule:** the value of a position is `tanh(w · x)`, where `x` holds the features of the *leaf*, the quiet position at the end of the search's best line. After each game, every value is moved towards the values that came after it and the final result (λ = 0.7).
- **Step size:** positions in one game are nearly identical, so their updates add up. The step is divided by the summed squared length of the feature vectors, which stops it from overshooting.
- **Training run:** 80,000 games, about 10 million positions. The saved weights are the average over the second half of the run.

## Results

Every pair of agents played from the standard starting position and from random openings, swapping colours, at search depth 3 (MCTS: 100 iterations per move). Each random opening is played once with each colour. Score = wins + ½ draws.

![Tournament results](tourney_results.png)

Average score against the other five agents, from random opening positions:

| Agent | Average score |
| --- | --- |
| Minimax V7 | 85.5% |
| Minimax V6 | 78.5% |
| **RL (TD-Leaf)** | **72.5%** |
| Minimax V1 | 43.5% |
| MCTS V2 | 11.1% |
| MCTS V1 | 8.9% |

The RL agent, opponent by opponent (random openings):

| Opponent | RL wins | RL losses | Draws | RL score |
| --- | --- | --- | --- | --- |
| Minimax V7 | 2 | 23 | 15 | 23.8% |
| Minimax V6 | 9 | 14 | 17 | 43.8% |
| Minimax V1 | 36 | 0 | 4 | 95.0% |
| MCTS V2 | 16 | 0 | 0 | 100% |
| MCTS V1 | 16 | 0 | 0 | 100% |

Takeaways:

- **Self-play can learn a useful evaluation from scratch.** The RL agent and Minimax V6 run the same search, so their match compares only the evaluation functions. A larger test with a C port of the engine (600 games, same weights and evaluation) puts the RL agent at 34% against V6's evaluation, so the 40-game result above is probably a little generous.
- **Quiescence search matters.** V1 and V6 use the same evaluation, but V1 stops in the middle of trades. While V6's quiescence search was broken (see the end of this page), it beat V1 only 51–31 with 18 draws. With it working, V6 wins 35–1 with 4 draws.
- **Search beats sampling at this budget.** Every Minimax version and the RL agent won all of their games against MCTS. With 100 random rollouts per move, MCTS rarely finds tactics that a 3-ply search sees directly.
- **V7's extra evaluation terms may help a little.** V7 beat V6 10–5 with 25 draws, too close to be sure over 40 games.

Games per pair: 40 from random openings between Minimax and RL agents (37 for V1 vs MCTS V2), 16–40 for the lopsided pairs against MCTS, and 100 for MCTS V1 vs V2, which was not affected by the later fixes and keeps its original games.

## Running it

Requires Python 3.10+ and NumPy 2.0+ (the code uses `np.bitwise_count`).

```bash
pip install -r requirements.txt
python demo.py            # play or watch agents (opens a window)
python comparisons.py     # run the tournament (0, takes hours) or show the heatmap (1)
python comparisons.py --save   # save the heatmap to tourney_results.png without a window
```

To retrain the RL agent from scratch, run this from Python (it overwrites the saved weights):

```python
from algorithms import reset_vals, trainRL

reset_vals()
trainRL(num_games=80000)
```

This is slow in pure Python, so the saved weights were trained with a C port of the same loop, which is not included here. The two were checked against each other: from the same openings they played the same games and made the same weight updates.

## Limitations

- **Shallow search.** The engine is pure Python, so the tournament uses depth 3. Deeper searches would likely change the rankings.
- **Minimax V2 and V3 can be very slow.** Quiescence search without killer and history ordering can take minutes on some positions at depth 3. V4 and later usually take under a second.
- **Minimax V1 has a known bug.** Its search returns the score of the last move it tried instead of the best one (`return score` instead of `return alpha`), so it is probably weaker than a correct version would be.
- **The learned square values are noisy.** There are 1,152 piece-square weights and each game gives only one result, so two training runs agree only moderately on them (correlation about 0.4). Training four times longer barely changed playing strength.
- **The evaluation is linear** in hand-made features, so it cannot learn interactions between them.

## Changes after the course

The course version is in the git history (commit `08fe2a4`). In December 2026 the engine and RL agent were revised, with help from Claude (Anthropic) to find the problems, rewrite the training rule and train the new weights:

- **Quiescence search now works.** `make_move` played captures but never returned whether they were legal, so quiescence search skipped every one. This affected Minimax V2–V7 and the RL agent.
- **The RL training rule was replaced.** The old rule updated the root position's features instead of the leaf's, took steps large enough to overshoot, and divided features by their length, which penalised active pieces. In a like-for-like test from scratch (10,000 games), the old rule scored 0% against the hand-tuned evaluation and the new one 32%.
- **Each player has its own transposition table.** Before, two agents in the same game could read each other's scores.
- **The tournament was re-run** with these fixes, and its result codes were corrected (a draw used to share Minimax V7's id).
