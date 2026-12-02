import type { Cell, EnvConfig, GridLayout, ParamValues, RunSettings } from '../types';
import { emptyLayout } from './gridworld';

/**
 * Build a layout from ASCII rows.
 *   .  empty      #  wall      S  start     G  goal      L  lava     C  cliff
 *   I  ice        w  wind ↑1   W  wind ↑2   A/B teleport sources, a/b their targets
 */
export function fromAscii(rows: string[], overrides: Partial<GridLayout> = {}, teleports: Record<string, number> = {}): GridLayout {
  const h = rows.length;
  const w = rows[0].length;
  const base = emptyLayout(w, h);
  const cells: Cell[] = [];
  const targets: Record<string, number> = {};
  rows.forEach((row, r) => {
    [...row].forEach((ch, c) => {
      if (ch >= 'a' && ch <= 'z' && ch !== 'w') targets[ch] = r * w + c;
    });
  });
  rows.forEach((row) => {
    for (const ch of row) {
      switch (ch) {
        case '#':
          cells.push({ t: 'wall' });
          break;
        case 'S':
          cells.push({ t: 'start' });
          break;
        case 'G':
          cells.push({ t: 'goal' });
          break;
        case 'L':
          cells.push({ t: 'lava' });
          break;
        case 'C':
          cells.push({ t: 'cliff' });
          break;
        case 'I':
          cells.push({ t: 'ice' });
          break;
        case 'w':
          cells.push({ t: 'wind', dir: 0, strength: 1 });
          break;
        case 'W':
          cells.push({ t: 'wind', dir: 0, strength: 2 });
          break;
        default:
          if (ch >= 'A' && ch <= 'Z') {
            const tgt = targets[ch.toLowerCase()];
            cells.push({ t: 'teleport', target: tgt, reward: teleports[ch] ?? 0, label: ch });
          } else if (ch >= 'a' && ch <= 'z') {
            cells.push({ t: 'empty', label: ch.toUpperCase() + '′' });
          } else cells.push({ t: 'empty' });
      }
    }
  });
  return { ...base, ...overrides, w, h, cells };
}

export interface SlotPreset {
  algoId: string;
  params: ParamValues;
}

export interface Level {
  id: string;
  name: string;
  challenge: string;
  /** what happens in this level, in plain words */
  about: string;
  /** what sets it apart from the other levels */
  special: string;
  /** a few concrete things to try */
  howTo: string[];
  env: EnvConfig;
  run: RunSettings;
  A: SlotPreset;
  B: SlotPreset;
}

const grid = (layout: GridLayout): EnvConfig => ({ kind: 'grid', layout });

const blockingRow = (gapLeft: boolean) => (gapLeft ? '.########' : '########.');
const mazeRows = (gapLeft: boolean) => ['........G', '.........', '.........', blockingRow(gapLeft), '.........', '...S.....'];
const shiftingMaze = (() => {
  const L = fromAscii(mazeRows(false), { stepReward: -1, bumpReward: -1, goalReward: 0 });
  const after = fromAscii(mazeRows(true));
  const set: [number, Cell][] = [];
  for (let c = 0; c < 9; c++) set.push([3 * 9 + c, after.cells[3 * 9 + c]]);
  return { ...L, events: [{ atEpisode: 40, set }] };
})();

export const LEVELS: Level[] = [
  {
    id: 'bandit-alley',
    name: 'Bandit Alley',
    challenge: 'Ten slot machines with hidden payouts. Beat ε-greedy with UCB.',
    about: 'Ten slot machines, each with a hidden average payout. Every turn the agent pulls one lever and gets a random reward. Its job is to find the best machine while wasting as few pulls as possible.',
    special: 'There is no map and no movement: every turn is the same single choice. That makes it the purest test of the explore-or-exploit dilemma. Keep pulling the machine that looks best, or try others that might be better?',
    howTo: ['Press Start and watch the bars: each one is the agent’s current guess of a machine’s payout.', 'Tick “Reveal true means” in the Slot machines panel to show the real payouts as dashed lines.', 'Switch to 2P Versus to race ε-greedy against UCB, then open the Regret chart: lower is better.'],
    env: { kind: 'bandit', bandit: { k: 10, dist: 'gaussian', steps: 1000 } },
    run: { episodes: 1, maxSteps: 1000, seed: 7, avgSeeds: 100 },
    A: { algoId: 'eps-greedy', params: { epsilon: 0.1 } },
    B: { algoId: 'ucb', params: { c: 2 } },
  },
  {
    id: 'classic-5x5',
    name: 'Classic 5×5',
    challenge: 'Teleports A (+10) and B (+5), no exit. Watch value iteration find the far-sighted policy.',
    about: 'A 5×5 grid from the textbook with two magic squares. Leaving square A teleports you to A′ for +10 points, and B sends you to B′ for +5. Bumping into the edge costs 1 point. There is no exit, so the game never ends.',
    special: 'The planning methods (value and policy iteration) know these rules in advance, so they calculate instead of exploring. It is the clearest place to watch values spread across a grid, one sweep at a time.',
    howTo: ['Press Start: the highlighted row is the sweep updating one square at a time.', 'Lower the discount γ and watch the agent stop caring about the faraway +10.', 'Switch to Q-learning to see how much slower learning is without knowing the rules.'],
    env: grid(
      fromAscii(['.A.B.', '.....', '...b.', '.....', '.a...'], { stepReward: 0, bumpReward: -1, randomStart: true }, { A: 10, B: 5 }),
    ),
    run: { episodes: 150, maxSteps: 60, seed: 1, avgSeeds: 1 },
    A: { algoId: 'value-iteration', params: { gamma: 0.9 } },
    B: { algoId: 'policy-iteration', params: { gamma: 0.9 } },
  },
  {
    id: 'cliff-walk',
    name: 'Cliff Walk',
    challenge: 'SARSA vs Q-learning: the safe path or the optimal one along the edge?',
    about: 'Walk from S to the flag along the bottom of a 4×12 grid. Every step costs 1 point. Stepping onto the cliff costs 100 points and sends you back to the start.',
    special: 'The shortest path runs right along the cliff edge, where one random exploring move means a fall. Methods that account for their own random moves (SARSA) pick a safer, longer path than methods that ignore them (Q-learning).',
    howTo: ['Drag the timeline to the last episode to see the path SARSA settled on.', 'Swap the cartridge to Q-learning: the faded arrows show the old policy, the outlined squares show what changed.', 'Set ε to 0 for both and watch the difference disappear.'],
    env: grid(fromAscii(['............', '............', '............', 'SCCCCCCCCCCG'], { stepReward: -1, bumpReward: -1, goalReward: 0, cliffReward: -100 })),
    run: { episodes: 500, maxSteps: 300, seed: 3, avgSeeds: 1 },
    A: { algoId: 'sarsa', params: { alpha: 0.5, epsilon: 0.1, gamma: 0.99 } },
    B: { algoId: 'qlearning', params: { alpha: 0.5, epsilon: 0.1, gamma: 0.99 } },
  },
  {
    id: 'windy-valley',
    name: 'Windy Valley',
    challenge: 'An upward wind pushes the agent off course. How does SARSA cope?',
    about: 'Reach the flag in a 7×10 valley while wind in the middle columns pushes you up one or two squares every step. Each step costs 1 point.',
    special: 'Moves don’t land where you aim. The agent has to learn to aim below the goal and let the wind carry it there.',
    howTo: ['Press Start and watch the first episodes wander for hundreds of steps.', 'Open the Steps chart: episode length drops as the agent learns to use the wind.', 'Paint extra wind with the Level editor and see the path change.'],
    env: grid(
      fromAscii(['...wwwWWw.', '...wwwWWw.', '...wwwWWw.', 'S..wwwWGw.', '...wwwWWw.', '...wwwWWw.', '...wwwWWw.'], {
        stepReward: -1,
        bumpReward: -1,
        goalReward: 0,
      }),
    ),
    run: { episodes: 200, maxSteps: 2000, seed: 5, avgSeeds: 1 },
    A: { algoId: 'sarsa', params: { alpha: 0.5, epsilon: 0.1, gamma: 0.99 } },
    B: { algoId: 'expected-sarsa', params: { alpha: 0.5, epsilon: 0.1, gamma: 0.99 } },
  },
  {
    id: 'ice-rink',
    name: 'Ice Rink',
    challenge: 'Ice cells make you slide at random. Planning with the true model vs learning by falling.',
    about: 'A 6×6 rink with lava pits. On ice squares your move goes in a random direction half the time. Lava ends the game at −20 points; the flag is worth +10.',
    special: 'It is the only grid level where moves are random, so the best plan keeps away from lava even if that costs extra steps.',
    howTo: ['Value iteration plans with the exact slip chances: press Start to see its safe route.', 'Switch to Q-learning to learn the same route by trial and error.', 'Change “Slip on ice” in the Level editor and watch the arrows reroute.'],
    env: grid(
      fromAscii(['S.II..', '.#II.L', '..I...', 'L.II#.', '..II..', '.L..IG'], { stepReward: -1, bumpReward: -1, goalReward: 10, lavaReward: -20, iceSlip: 0.5 }),
    ),
    run: { episodes: 400, maxSteps: 100, seed: 11, avgSeeds: 1 },
    A: { algoId: 'value-iteration', params: { gamma: 0.95 } },
    B: { algoId: 'qlearning', params: { alpha: 0.2, epsilon: 0.1, gamma: 0.95 } },
  },
  {
    id: 'long-hallway',
    name: 'Long Hallway',
    challenge: 'One reward at the far end. Raise n (or λ) and watch credit travel back faster.',
    about: 'One corridor of 19 squares. Steps are free and the only reward is +10 at the far end.',
    special: 'The reward is far away and nothing along the way gives a hint, so it tests how fast credit travels back from the goal to the start.',
    howTo: ['Compare n = 1 with n = 8 in 2P Versus.', 'Watch the blue color creep back from the flag; it moves faster with bigger n.', 'Try SARSA(λ) and watch the glowing trail behind the robot.'],
    env: grid(fromAscii(['S.................G'], { stepReward: 0, bumpReward: 0, goalReward: 10 })),
    run: { episodes: 60, maxSteps: 400, seed: 2, avgSeeds: 1 },
    A: { algoId: 'nstep-sarsa', params: { n: 1, alpha: 0.5, epsilon: 0.1, gamma: 0.95 } },
    B: { algoId: 'nstep-sarsa', params: { n: 8, alpha: 0.5, epsilon: 0.1, gamma: 0.95 } },
  },
  {
    id: 'shifting-maze',
    name: 'Shifting Maze',
    challenge: 'At episode 40 the wall moves and the short route closes. Dyna-Q with n = 0 vs n = 50.',
    about: 'Find the flag in a maze. At episode 40 the wall moves: the short route closes and a longer one opens.',
    special: 'The world changes in the middle of the game, so the agent must notice that what it learned is now wrong. Methods that replay memories (Dyna-Q) relearn much faster.',
    howTo: ['Compare planning steps n = 0 and n = 50 in 2P Versus.', 'Jump to episode 40 on the timeline and watch the Steps chart spike.', 'Raise exploration ε and see whether recovery gets quicker.'],
    env: grid(shiftingMaze),
    run: { episodes: 120, maxSteps: 600, seed: 4, avgSeeds: 1 },
    A: { algoId: 'dyna-q', params: { planning: 0, alpha: 0.1, epsilon: 0.1, gamma: 0.95 } },
    B: { algoId: 'dyna-q', params: { planning: 50, alpha: 0.1, epsilon: 0.1, gamma: 0.95 } },
  },
  {
    id: 'pole-balance',
    name: 'Pole Balance',
    challenge: 'Keep a pole upright on a moving cart. Neural networks needed: DQN vs PPO.',
    about: 'Balance a pole on a cart by pushing the cart left or right. You earn 1 point for every step the pole stays up, up to 500. The episode ends if the pole tips past 12° or the cart rolls off the track.',
    special: 'Unlike the grids, the situation is four exact numbers (position, speed, angle and spin), so there is no table of squares to fill in. The agent needs a small neural network to generalize, and the panel under the arena shows what that network is thinking.',
    howTo: ['Training takes a few seconds; then press Start to replay any episode.', 'Drag the timeline to the last episodes and compare with episode 1.', 'Watch the policy map: every point is a pole angle and spin, colored by which way the network would push.'],
    env: { kind: 'cartpole', cartpole: { gust: 0, poleLength: 1 } },
    run: { episodes: 250, maxSteps: 500, seed: 1, avgSeeds: 1 },
    A: { algoId: 'dqn', params: {} },
    B: { algoId: 'ppo', params: {} },
  },
  {
    id: 'gusty-pole',
    name: 'Gusty Pole',
    challenge: 'The same balancing act, but random gusts shove the cart every step.',
    about: 'The same pole-balancing task, except a random gust of wind pushes the cart a little every step.',
    special: 'The same push can now lead to different results, so the network has to learn to recover from surprises instead of repeating one exact sequence of moves.',
    howTo: ['Race DQN against PPO in 2P Versus: both face exactly the same gusts.', 'Raise the gust strength in the CartPole panel and see which method copes.', 'Switch to Pole Balance to see how much the wind costs.'],
    env: { kind: 'cartpole', cartpole: { gust: 0.35, poleLength: 1 } },
    run: { episodes: 250, maxSteps: 500, seed: 2, avgSeeds: 1 },
    A: { algoId: 'ppo', params: {} },
    B: { algoId: 'dqn', params: {} },
  },
];

export const getLevel = (id: string) => LEVELS.find((l) => l.id === id) ?? LEVELS[2];
