import type { AlgoMeta, DeepAgent, NetInfo, ParamDef, ParamValues, PseudoLine } from '../../types';
import type { Rng } from '../../rng';
import { Adam, initParams, MLP, paramCount, type NetSpec } from '../../nn/mlp';
import { CARTPOLE_ACTIONS, OBS } from '../../envs/cartpole';
import { bool, num } from '../common';
import { qBackup } from '../tabular/td';

const L = (id: string, text: string, indent: number, params?: string[]): PseudoLine => ({ id, text, indent, params });
const A = CARTPOLE_ACTIONS;
const LEARNING_STARTS = 500;

/**
 * Deep Q-Network (Mnih et al. 2015) with experience replay and a target network, optional
 * Double DQN targets (van Hasselt et al. 2016). Q-learning (Sutton & Barto §6.5) with the table
 * replaced by a neural network, trained on Huber loss.
 */
export class DQNAgent implements DeepAgent {
  readonly outKind = 'q' as const;
  readonly nets: NetInfo[];
  lastExplore = false;
  readonly lastOut = new Float32Array(3);
  private p: ParamValues = {};
  private spec: NetSpec;
  private online: MLP;
  private target: MLP;
  private opt: Adam;
  private grad: Float32Array;
  // replay buffer (ring)
  private cap: number;
  private size = 0;
  private head = 0;
  private bS: Float32Array;
  private bS2: Float32Array;
  private bA: Uint8Array;
  private bR: Float32Array;
  private bD: Uint8Array;
  private steps = 0;
  private epLoss = 0;
  private epUpdates = 0;

  constructor(params: ParamValues, private readonly rng: Rng) {
    this.p = params;
    const h = Math.max(4, Math.round(num(params, 'hidden', 32)));
    this.spec = { sizes: [OBS, h, h, A], act: 'relu' };
    const theta = initParams(this.spec, rng);
    this.online = new MLP(this.spec, theta);
    this.target = new MLP(this.spec, theta.slice());
    this.opt = new Adam(theta.length, num(params, 'lr', 1e-3));
    this.grad = new Float32Array(theta.length);
    this.cap = Math.max(100, Math.round(num(params, 'buffer', 10000)));
    this.bS = new Float32Array(this.cap * OBS);
    this.bS2 = new Float32Array(this.cap * OBS);
    this.bA = new Uint8Array(this.cap);
    this.bR = new Float32Array(this.cap);
    this.bD = new Uint8Array(this.cap);
    this.nets = [{ name: 'Q-network', role: 'q', sizes: this.spec.sizes, act: 'relu', offset: 0, size: paramCount(this.spec) }];
  }

  setParams(p: ParamValues) {
    this.p = p;
    this.opt.lr = num(p, 'lr', 1e-3);
  }

  private epsilon(): number {
    const end = num(this.p, 'epsilon', 0.05);
    const decay = Math.max(1, num(this.p, 'epsDecay', 4000));
    return Math.max(end, 1 - (1 - end) * (this.steps / decay));
  }

  beginEpisode() {
    this.epLoss = 0;
    this.epUpdates = 0;
  }

  act(s: Float32Array): number {
    const q = this.online.forward(s, 1);
    this.lastOut[0] = q[0];
    this.lastOut[1] = q[1];
    this.lastOut[2] = Math.max(q[0], q[1]);
    const greedy = q[1] > q[0] ? 1 : 0;
    const coin = this.rng.next();
    if (coin < this.epsilon()) {
      const a = this.rng.int(A);
      this.lastExplore = a !== greedy;
      return a;
    }
    this.lastExplore = false;
    return greedy;
  }

  observe(s: Float32Array, a: number, r: number, s2: Float32Array, terminal: boolean): string {
    const i = this.head;
    this.bS.set(s, i * OBS);
    this.bS2.set(s2, i * OBS);
    this.bA[i] = a;
    this.bR[i] = r;
    // a time-limit cut is not a real terminal: keep bootstrapping from s'
    this.bD[i] = terminal ? 1 : 0;
    this.head = (this.head + 1) % this.cap;
    this.size = Math.min(this.cap, this.size + 1);
    this.steps++;
    let line = 'store';
    const every = Math.max(1, Math.round(num(this.p, 'trainEvery', 1)));
    if (this.size >= Math.min(LEARNING_STARTS, this.cap) && this.steps % every === 0) {
      this.train();
      line = 'learn';
    }
    if (this.steps % Math.max(1, Math.round(num(this.p, 'targetEvery', 200))) === 0) {
      this.target.params.set(this.online.params);
      line = 'sync';
    }
    return line;
  }

  private train() {
    const B = Math.max(4, Math.round(num(this.p, 'batch', 32)));
    const gamma = num(this.p, 'gamma', 0.99);
    const double = bool(this.p, 'double');
    const S = new Float32Array(B * OBS);
    const S2 = new Float32Array(B * OBS);
    const idx = new Int32Array(B);
    for (let b = 0; b < B; b++) {
      const k = this.rng.int(this.size);
      idx[b] = k;
      S.set(this.bS.subarray(k * OBS, k * OBS + OBS), b * OBS);
      S2.set(this.bS2.subarray(k * OBS, k * OBS + OBS), b * OBS);
    }
    // next-state values: target net evaluates; Double DQN lets the online net choose the action
    let choose: Float32Array | null = null;
    if (double) choose = this.online.forward(S2, B).slice();
    const qT = this.target.forward(S2, B);
    const y = new Float32Array(B);
    for (let b = 0; b < B; b++) {
      const k = idx[b];
      let next: number;
      if (choose) next = qT[b * A + (choose[b * A + 1] > choose[b * A] ? 1 : 0)];
      else next = Math.max(qT[b * A], qT[b * A + 1]);
      y[b] = this.bR[k] + (this.bD[k] ? 0 : gamma * next);
    }
    const q = this.online.forward(S, B);
    const g = new Float32Array(B * A);
    let loss = 0;
    for (let b = 0; b < B; b++) {
      const a = this.bA[idx[b]];
      const d = q[b * A + a] - y[b];
      // Huber loss: quadratic near zero, linear beyond |d| > 1
      loss += Math.abs(d) <= 1 ? 0.5 * d * d : Math.abs(d) - 0.5;
      g[b * A + a] = Math.max(-1, Math.min(1, d)) / B;
    }
    this.grad.fill(0);
    this.online.backward(g, this.grad);
    this.opt.step(this.online.params, this.grad, 10);
    this.epLoss += loss / B;
    this.epUpdates++;
  }

  endEpisode() {}

  snapshot(): Float32Array {
    return this.online.params.slice();
  }

  metrics(): Record<string, number> {
    return {
      loss: this.epUpdates ? this.epLoss / this.epUpdates : NaN,
      epsilon: this.epsilon(),
      buffer: this.size / this.cap,
    };
  }
}

const P = (d: Partial<ParamDef> & Pick<ParamDef, 'id' | 'label' | 'scale' | 'default' | 'explainUp' | 'explainDown'>): ParamDef => ({ affects: [], ...d });

export const deepCommonParams = {
  lr: (def: number) =>
    P({
      id: 'lr',
      label: 'Learning rate',
      symbol: 'α',
      scale: 'log',
      min: 1e-4,
      max: 1e-2,
      default: def,
      explainUp: 'Bigger steps for the network: faster learning, but it can become unstable and forget what it knew.',
      explainDown: 'Smaller steps: steadier, but it needs many more episodes.',
    }),
  gamma: P({
    id: 'gamma',
    label: 'Discount',
    symbol: 'γ',
    scale: 'linear',
    min: 0.8,
    max: 0.999,
    step: 0.001,
    default: 0.99,
    explainUp: 'Higher γ: it plans for balancing far into the future.',
    explainDown: 'Lower γ: it only cares about the next few steps, which is often too short-sighted to keep the pole up.',
  }),
  hidden: P({
    id: 'hidden',
    label: 'Neurons per layer',
    scale: 'int',
    min: 8,
    max: 128,
    step: 8,
    default: 32,
    explainUp: 'Bigger network: can represent more complex behaviour, but trains more slowly. Fixed for the whole run.',
    explainDown: 'Smaller network: fast and simple, maybe too simple to balance well. Fixed for the whole run.',
  }),
};

export const dqnMeta: AlgoMeta = {
  id: 'dqn',
  name: 'DQN',
  short: 'DQN',
  family: 'deep',
  envKind: 'cartpole',
  needsModel: false,
  params: [
    deepCommonParams.lr(1e-3),
    deepCommonParams.gamma,
    P({
      id: 'epsilon',
      label: 'Final exploration',
      symbol: 'ε',
      scale: 'linear',
      min: 0,
      max: 0.5,
      step: 0.01,
      default: 0.05,
      explainUp: 'More random moves even late in training: keeps exploring, but wobbles more.',
      explainDown: 'Almost always trusts its network once exploration has faded.',
      affects: ['viz:explore'],
    }),
    P({
      id: 'epsDecay',
      label: 'Exploration fade (steps)',
      scale: 'int',
      min: 500,
      max: 20000,
      step: 500,
      default: 4000,
      explainUp: 'Fades exploration slowly: tries more things before committing.',
      explainDown: 'Stops exploring quickly: commits early, sometimes to a bad habit.',
      affects: ['viz:explore'],
    }),
    P({
      id: 'targetEvery',
      label: 'Target sync (steps)',
      scale: 'int',
      min: 10,
      max: 2000,
      step: 10,
      default: 200,
      explainUp: 'The frozen copy used for targets updates rarely: stable targets, slower learning.',
      explainDown: 'The copy updates often: faster, but the network chases its own moving targets and can diverge.',
    }),
    P({
      id: 'buffer',
      label: 'Replay memory',
      scale: 'int',
      min: 1000,
      max: 50000,
      step: 1000,
      default: 10000,
      explainUp: 'Remembers more past moves: more varied practice, slower to forget old mistakes. Fixed for the run.',
      explainDown: 'Short memory: practises mostly on recent moves, which can make learning swing back and forth. Fixed for the run.',
    }),
    P({
      id: 'batch',
      label: 'Batch size',
      scale: 'int',
      min: 8,
      max: 128,
      step: 8,
      default: 32,
      explainUp: 'Learns from more remembered moves at once: smoother updates, more computation.',
      explainDown: 'Fewer moves per update: noisier but cheaper.',
    }),
    P({
      id: 'double',
      label: 'Double DQN',
      scale: 'bool',
      default: false,
      explainUp: 'On: the online network picks the next action and the target network scores it, which removes the habit of overestimating values.',
      explainDown: 'Off: classic DQN, which tends to be over-optimistic about its Q-values.',
    }),
    deepCommonParams.hidden,
  ],
  equation: [
    { id: 'loss', tex: 'L(\\theta)=' },
    { id: 'lb', tex: '\\Big(' },
    { id: 'R', tex: 'r' },
    { id: 'plus2', tex: '+' },
    { id: 'gamma', tex: '\\gamma', param: 'gamma' },
    { id: 'boot-max', tex: "\\max_{a'} Q_{\\theta^-}(s',a')", param: 'targetEvery' },
    { id: 'minus', tex: '-' },
    { id: 'old2', tex: 'Q_{\\theta}(s,a)' },
    { id: 'rb', tex: '\\Big)^2' },
    { id: 'replay', tex: ',\\;\\;(s,a,r,s\')\\sim\\mathcal{D}', param: 'buffer' },
    { id: 'alpha', tex: ',\\;\\;\\theta\\leftarrow\\theta-\\alpha\\nabla_\\theta L', param: 'lr' },
    { id: 'policy', tex: '\\quad a\\sim\\varepsilon\\text{-greedy}(Q_\\theta)', param: 'epsilon' },
  ],
  pseudocode: [
    L('init', 'Initialize Q-network θ randomly; target network θ⁻ ← θ; replay memory D', 0, ['hidden', 'buffer']),
    L('loop-ep', 'Loop for each episode:', 0),
    L('first', 's ← start', 1),
    L('loop-step', 'Loop for each step:', 1),
    L('choose', 'a ← ε-greedy(Q_θ(s, ·))', 2, ['epsilon', 'epsDecay']),
    L('act', 'Take a, observe r, s′', 2),
    L('store', 'Store (s, a, r, s′) in D', 2, ['buffer']),
    L('learn', 'Sample a batch from D; y = r + γ·maxₐ′ Q_θ⁻(s′, a′); step θ to shrink (y − Q_θ(s,a))²', 2, ['batch', 'gamma', 'lr', 'double']),
    L('sync', 'Every C steps: θ⁻ ← θ', 2, ['targetEvery']),
  ],
  backup: {
    nodes: [...qBackup.nodes, { id: 'model', kind: 'model', x: 86, y: 34, label: 'D' }],
    edges: qBackup.edges,
    dashed: [['model', 's1']],
    arcs: qBackup.arcs,
    caption: 'Q-learning’s backup, estimated by a neural network and replayed from a memory D of past transitions.',
  },
  summary:
    'Q-learning with the table replaced by a neural network, so it can handle states that are real numbers (position, speed, angle). Two tricks keep it stable: it learns from random batches of remembered moves, and its targets come from a frozen copy of the network that is refreshed every C steps.',
  watchFor: [
    'The policy map shows which way the network pushes for every pole angle and spin. Watch it organise itself into two clean halves.',
    'DQN is famously unstable on CartPole: it often finds a good policy and then forgets it. Compare a few seeds, or turn on Double DQN.',
    'Set the target sync very low (10) and watch the return curve become erratic.',
  ],
  reference: 'Mnih et al. (2015); Sutton & Barto §16.5',
  traits: {
    target: 'the best next action’s value, estimated by a slowly updated copy of its own network',
    onPolicy: false,
    model: 'none',
    timing: 'after every step, on a random batch of remembered transitions',
    learns: 'a neural network that outputs Q(s,a)',
  },
};
