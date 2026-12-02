import type { AlgoMeta, GridAgent, ParamValues, StepInfo, Transition } from '../../types';
import type { Rng } from '../../rng';
import { ACTIONS } from '../../envs/gridworld';
import { argmaxRandom, epsGreedy, num, rowMax, scheduledEps } from '../common';
import { qBackup, qLearningMeta, tdEquation } from './td';

/** Double Q-learning (Sutton & Barto §6.7). The board and behavior policy use the mean estimate. */
export class DoubleQAgent implements GridAgent {
  private readonly first: Float32Array;
  private readonly second: Float32Array;
  private readonly mean: Float32Array;
  private readonly values: Float32Array;
  private epsilon: number;
  lastExplore = false;

  constructor(states: number, private params: ParamValues, private readonly rng: Rng) {
    const initial = num(params, 'q0', 0);
    this.first = new Float32Array(states * ACTIONS).fill(initial);
    this.second = this.first.slice();
    this.mean = this.first.slice();
    this.values = new Float32Array(states).fill(initial);
    this.epsilon = scheduledEps(params, 0);
  }

  setParams(params: ParamValues) {
    this.params = params;
  }

  beginEpisode(episode: number) {
    this.epsilon = scheduledEps(this.params, episode);
  }

  act(state: number) {
    const choice = epsGreedy(this.mean, state * ACTIONS, ACTIONS, this.epsilon, this.rng);
    this.lastExplore = choice.explore;
    return choice.a;
  }

  update(s: number, a: number, tr: Transition): StepInfo {
    const updateFirst = this.rng.next() < 0.5;
    const selected = updateFirst ? this.first : this.second;
    const evaluator = updateFirst ? this.second : this.first;
    let target = tr.reward;
    if (!tr.done) {
      const offset = tr.next * ACTIONS;
      const best = argmaxRandom(selected, offset, ACTIONS, this.rng);
      target += num(this.params, 'gamma', 0.9) * evaluator[offset + best];
    }

    const index = s * ACTIONS + a;
    const delta = target - selected[index];
    selected[index] += num(this.params, 'alpha', 0.5) * delta;
    this.mean[index] = (selected[index] + evaluator[index]) / 2;
    this.values[s] = rowMax(this.mean, s * ACTIONS, ACTIONS);
    return { line: 'double-update', s, target, delta };
  }

  endEpisode() {}

  tables() {
    return { Q: this.mean, V: this.values };
  }
}

export const doubleQMeta: AlgoMeta = {
  ...qLearningMeta,
  id: 'double-q',
  name: 'Double Q-learning',
  short: 'DOUBLE Q',
  equation: tdEquation({ id: 'boot-double', tex: "Q_j(S',\\arg\\max_a Q_i(S',a))" }, 'Q_i(S,A)'),
  pseudocode: [
    { id: 'double-init', text: 'Initialize both tables to Q₀', indent: 0, params: ['q0'] },
    { id: 'loop-ep', text: 'Loop for each episode:', indent: 0 },
    { id: 'first-q', text: 'S ← start', indent: 1 },
    { id: 'loop-step', text: 'Loop for each step of episode:', indent: 1 },
    { id: 'double-choose', text: 'A ← ε-greedy on the mean of the two tables at S', indent: 2, params: ['epsilon'] },
    { id: 'act', text: 'Take action A, observe R, S′', indent: 2 },
    { id: 'double-select', text: 'Flip a fair coin to choose table i. Call the other table j.', indent: 2 },
    { id: 'double-target', text: 'Start T at R. If S′ is nonterminal, add γ·Qⱼ(S′, argmaxₐ Qᵢ(S′,a))', indent: 2, params: ['gamma'] },
    { id: 'double-update', text: 'Qᵢ(S,A) ← Qᵢ(S,A) + α[T − Qᵢ(S,A)]', indent: 2, params: ['alpha'] },
    { id: 'advance-q', text: 'S ← S′', indent: 2 },
    { id: 'until', text: 'until S is terminal', indent: 1 },
  ],
  backup: {
    ...qBackup,
    arcs: [{ id: 'arc-next', over: ['a1L', 'a1', 'a1R'], label: 'argmax Qᵢ' }],
    caption: 'Table i picks the next action. Table j supplies its value.',
  },
  summary: 'Keeps two estimates for every move. A coin flip assigns one table to choose the best next move and the other to score it. This reduces optimism from lucky rewards.',
  watchFor: ['The board shows the mean of the two tables. Only one table changes at each step.', 'Compare the early values with Q-learning on a slippery grid using the same seed.'],
  reference: 'Sutton & Barto §6.7',
  traits: { ...qLearningMeta.traits, target: 'the second estimate of the move ranked best by the first', learns: 'two action-value tables per grid' },
};
