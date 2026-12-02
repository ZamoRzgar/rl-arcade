import type { AlgoMeta, DeepAgent, NetInfo, ParamDef, ParamValues, PseudoLine } from '../../types';
import type { Rng } from '../../rng';
import { Adam, initParams, MLP, paramCount, type NetSpec } from '../../nn/mlp';
import { CARTPOLE_ACTIONS, OBS } from '../../envs/cartpole';
import { num } from '../common';
import { deepCommonParams } from './dqn';

const L = (id: string, text: string, indent: number, params?: string[]): PseudoLine => ({ id, text, indent, params });
const A = CARTPOLE_ACTIONS;

/**
 * Proximal Policy Optimization with the clipped surrogate objective (Schulman et al. 2017) and
 * generalized advantage estimation (Schulman et al. 2016). Separate actor (softmax policy) and
 * critic (state value) networks. Policy-gradient background: Sutton & Barto §13.
 */
export class PPOAgent implements DeepAgent {
  readonly outKind = 'policy' as const;
  readonly nets: NetInfo[];
  lastExplore = false;
  readonly lastOut = new Float32Array(3);
  private p: ParamValues;
  private actor: MLP;
  private critic: MLP;
  private optA: Adam;
  private optC: Adam;
  private gA: Float32Array;
  private gC: Float32Array;
  // rollout storage
  private rS: number[] = [];
  private rA: number[] = [];
  private rLogp: number[] = [];
  private rV: number[] = [];
  private rR: number[] = [];
  /** 0 = continues, 1 = terminal (pole fell), 2 = cut by the time limit (bootstrap from rBoot) */
  private rEnd: number[] = [];
  private rBoot: number[] = [];
  private lastLogp = 0;
  private stats = { policyLoss: NaN, valueLoss: NaN, entropy: NaN, clipFrac: NaN, kl: NaN, updates: 0 };

  constructor(params: ParamValues, private readonly rng: Rng) {
    this.p = params;
    const h = Math.max(4, Math.round(num(params, 'hidden', 32)));
    const aSpec: NetSpec = { sizes: [OBS, h, h, A], act: 'tanh' };
    const cSpec: NetSpec = { sizes: [OBS, h, h, 1], act: 'tanh' };
    // a near-zero last layer starts the policy close to 50/50
    this.actor = new MLP(aSpec, initParams(aSpec, rng, 0.01));
    this.critic = new MLP(cSpec, initParams(cSpec, rng, 1));
    this.optA = new Adam(paramCount(aSpec), num(params, 'lr', 2.5e-3));
    this.optC = new Adam(paramCount(cSpec), num(params, 'lr', 2.5e-3));
    this.gA = new Float32Array(paramCount(aSpec));
    this.gC = new Float32Array(paramCount(cSpec));
    this.nets = [
      { name: 'Actor (policy)', role: 'policy', sizes: aSpec.sizes, act: 'tanh', offset: 0, size: paramCount(aSpec) },
      { name: 'Critic (value)', role: 'value', sizes: cSpec.sizes, act: 'tanh', offset: paramCount(aSpec), size: paramCount(cSpec) },
    ];
  }

  setParams(p: ParamValues) {
    this.p = p;
    this.optA.lr = num(p, 'lr', 2.5e-3);
    this.optC.lr = num(p, 'lr', 2.5e-3);
  }

  beginEpisode() {}

  private probs(logits: ArrayLike<number>, off: number, out: Float32Array) {
    const m = Math.max(logits[off], logits[off + 1]);
    const e0 = Math.exp(logits[off] - m);
    const e1 = Math.exp(logits[off + 1] - m);
    out[0] = e0 / (e0 + e1);
    out[1] = e1 / (e0 + e1);
  }

  act(s: Float32Array): number {
    const logits = this.actor.forward(s, 1);
    const pr = new Float32Array(2);
    this.probs(logits, 0, pr);
    const v = this.critic.forward(s, 1)[0];
    const a = this.rng.next() < pr[1] ? 1 : 0;
    this.lastOut[0] = pr[0];
    this.lastOut[1] = pr[1];
    this.lastOut[2] = v;
    this.lastLogp = Math.log(Math.max(1e-8, pr[a]));
    this.lastExplore = pr[a] < 0.5;
    return a;
  }

  observe(s: Float32Array, a: number, r: number, s2: Float32Array, terminal: boolean, timeout: boolean): string {
    for (let i = 0; i < OBS; i++) this.rS.push(s[i]);
    this.rA.push(a);
    this.rLogp.push(this.lastLogp);
    this.rV.push(this.lastOut[2]);
    this.rR.push(r);
    this.rEnd.push(terminal ? 1 : timeout ? 2 : 0);
    this.rBoot.push(timeout && !terminal ? this.critic.forward(s2, 1)[0] : 0);
    const T = Math.max(32, Math.round(num(this.p, 'rollout', 512)));
    if (this.rA.length >= T) {
      const lastV = terminal ? 0 : this.critic.forward(s2, 1)[0];
      this.update(lastV);
      return 'update';
    }
    return 'collect';
  }

  /** GAE(λ) advantages, then several epochs of clipped-surrogate updates on shuffled minibatches. */
  private update(lastV: number) {
    const gamma = num(this.p, 'gamma', 0.99);
    const lambda = num(this.p, 'gaeLambda', 0.95);
    const clip = num(this.p, 'clip', 0.2);
    const entC = num(this.p, 'entropy', 0.01);
    const epochs = Math.max(1, Math.round(num(this.p, 'epochs', 4)));
    const mb = Math.max(8, Math.round(num(this.p, 'minibatch', 64)));
    const T = this.rA.length;
    const adv = new Float32Array(T);
    const ret = new Float32Array(T);
    let nextAdv = 0;
    let nextV = lastV;
    for (let t = T - 1; t >= 0; t--) {
      const end = this.rEnd[t];
      if (end === 1) {
        nextV = 0;
        nextAdv = 0;
      } else if (end === 2) {
        nextV = this.rBoot[t];
        nextAdv = 0;
      }
      const delta = this.rR[t] + gamma * nextV - this.rV[t];
      adv[t] = delta + gamma * lambda * nextAdv;
      ret[t] = adv[t] + this.rV[t];
      nextAdv = adv[t];
      nextV = this.rV[t];
    }
    let mean = 0;
    for (let t = 0; t < T; t++) mean += adv[t];
    mean /= T;
    let sd = 0;
    for (let t = 0; t < T; t++) sd += (adv[t] - mean) ** 2;
    sd = Math.sqrt(sd / T) + 1e-8;
    for (let t = 0; t < T; t++) adv[t] = (adv[t] - mean) / sd;

    const order = Int32Array.from({ length: T }, (_, i) => i);
    const pr = new Float32Array(2);
    let pl = 0;
    let vl = 0;
    let ent = 0;
    let clipped = 0;
    let kl = 0;
    let count = 0;
    for (let ep = 0; ep < epochs; ep++) {
      for (let i = T - 1; i > 0; i--) {
        const j = this.rng.int(i + 1);
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }
      for (let start = 0; start < T; start += mb) {
        const B = Math.min(mb, T - start);
        const S = new Float32Array(B * OBS);
        for (let b = 0; b < B; b++) {
          const k = order[start + b];
          for (let i = 0; i < OBS; i++) S[b * OBS + i] = this.rS[k * OBS + i];
        }
        // actor
        const logits = this.actor.forward(S, B);
        const gL = new Float32Array(B * A);
        for (let b = 0; b < B; b++) {
          const k = order[start + b];
          this.probs(logits, b * A, pr);
          const a = this.rA[k];
          const logp = Math.log(Math.max(1e-8, pr[a]));
          const ratio = Math.exp(logp - this.rLogp[k]);
          const At = adv[k];
          const unclipped = ratio * At;
          const clippedObj = Math.max(1 - clip, Math.min(1 + clip, ratio)) * At;
          const active = (At >= 0 && ratio < 1 + clip) || (At < 0 && ratio > 1 - clip);
          if (!active) clipped++;
          pl += -Math.min(unclipped, clippedObj);
          kl += this.rLogp[k] - logp;
          const H = -(pr[0] * Math.log(Math.max(1e-8, pr[0])) + pr[1] * Math.log(Math.max(1e-8, pr[1])));
          ent += H;
          // d(−objective)/d logp, then chain through log-softmax; entropy bonus pushes toward 50/50
          const gLogp = active ? -At * ratio : 0;
          for (let j = 0; j < A; j++) {
            const dlogp = (j === a ? 1 : 0) - pr[j];
            const dH = -pr[j] * (Math.log(Math.max(1e-8, pr[j])) + H);
            gL[b * A + j] = (gLogp * dlogp - entC * dH) / B;
          }
          count++;
        }
        this.gA.fill(0);
        this.actor.backward(gL, this.gA);
        this.optA.step(this.actor.params, this.gA, 0.5);
        // critic
        const v = this.critic.forward(S, B);
        const gV = new Float32Array(B);
        for (let b = 0; b < B; b++) {
          const k = order[start + b];
          const d = v[b] - ret[k];
          vl += 0.5 * d * d;
          gV[b] = d / B;
        }
        this.gC.fill(0);
        this.critic.backward(gV, this.gC);
        this.optC.step(this.critic.params, this.gC, 0.5);
      }
    }
    this.stats = {
      policyLoss: pl / count,
      valueLoss: vl / count,
      entropy: ent / count,
      clipFrac: clipped / count,
      kl: kl / count,
      updates: this.stats.updates + 1,
    };
    this.rS = [];
    this.rA = [];
    this.rLogp = [];
    this.rV = [];
    this.rR = [];
    this.rEnd = [];
    this.rBoot = [];
  }

  endEpisode() {}

  snapshot(): Float32Array {
    const out = new Float32Array(this.actor.params.length + this.critic.params.length);
    out.set(this.actor.params, 0);
    out.set(this.critic.params, this.actor.params.length);
    return out;
  }

  metrics(): Record<string, number> {
    return {
      loss: this.stats.policyLoss,
      valueLoss: this.stats.valueLoss,
      entropy: this.stats.entropy,
      clipFrac: this.stats.clipFrac,
      kl: this.stats.kl,
    };
  }
}

const P = (d: Partial<ParamDef> & Pick<ParamDef, 'id' | 'label' | 'scale' | 'default' | 'explainUp' | 'explainDown'>): ParamDef => ({ affects: [], ...d });

export const ppoMeta: AlgoMeta = {
  id: 'ppo',
  name: 'PPO',
  short: 'PPO',
  family: 'deep',
  envKind: 'cartpole',
  needsModel: false,
  params: [
    deepCommonParams.lr(2.5e-3),
    deepCommonParams.gamma,
    P({
      id: 'clip',
      label: 'Clip range',
      symbol: 'ε',
      scale: 'linear',
      min: 0.02,
      max: 0.5,
      step: 0.01,
      default: 0.2,
      explainUp: 'Wider clip: each update may change the policy a lot. Faster, but it can overshoot and collapse.',
      explainDown: 'Narrow clip: only small, careful policy changes per update. Safe but slow.',
    }),
    P({
      id: 'gaeLambda',
      label: 'GAE λ',
      symbol: 'λ',
      scale: 'linear',
      min: 0,
      max: 1,
      step: 0.01,
      default: 0.95,
      explainUp: 'Closer to 1: judges actions by long stretches of real rewards. Less bias, more noise.',
      explainDown: 'Closer to 0: judges actions mostly by the critic’s one-step guess. Less noise, more bias.',
    }),
    P({
      id: 'entropy',
      label: 'Curiosity bonus',
      symbol: 'c',
      scale: 'linear',
      min: 0,
      max: 0.05,
      step: 0.001,
      default: 0.01,
      explainUp: 'Rewards keeping its options open (staying near 50/50), so it explores for longer.',
      explainDown: 'No bonus: it may become certain too early and stop exploring.',
      affects: ['viz:explore'],
    }),
    P({
      id: 'rollout',
      label: 'Steps per update',
      scale: 'int',
      min: 128,
      max: 2048,
      step: 64,
      default: 512,
      explainUp: 'Collects more experience before each update: better estimates, fewer updates.',
      explainDown: 'Updates more often from less experience: quicker reactions, noisier updates.',
    }),
    P({
      id: 'epochs',
      label: 'Passes per update',
      scale: 'int',
      min: 1,
      max: 10,
      step: 1,
      default: 4,
      explainUp: 'Squeezes more learning out of each batch of experience, until clipping stops it.',
      explainDown: 'One pass: closer to a plain policy gradient.',
    }),
    P({
      id: 'minibatch',
      label: 'Minibatch size',
      scale: 'int',
      min: 16,
      max: 256,
      step: 16,
      default: 64,
      explainUp: 'Bigger chunks: smoother gradient steps, fewer of them.',
      explainDown: 'Smaller chunks: more, noisier gradient steps.',
    }),
    deepCommonParams.hidden,
  ],
  equation: [
    { id: 'lclip', tex: 'L(\\theta)=' },
    { id: 'min', tex: '\\mathbb{E}\\Big[\\min\\big(' },
    { id: 'ratio-adv', tex: '\\rho_t\\,\\hat A_t' },
    { id: 'clip', tex: ',\\;\\mathrm{clip}(\\rho_t,1{-}\\epsilon,1{+}\\epsilon)\\,\\hat A_t', param: 'clip' },
    { id: 'close', tex: '\\big)\\Big]' },
    { id: 'entropy', tex: '+\\,c\\,\\mathcal{H}[\\pi_\\theta]', param: 'entropy' },
    { id: 'rho', tex: ',\\;\\;\\rho_t=\\tfrac{\\pi_\\theta(a_t|s_t)}{\\pi_{\\text{old}}(a_t|s_t)}' },
    { id: 'gae', tex: ',\\;\\;\\hat A_t=\\textstyle\\sum_k(\\gamma\\lambda)^k\\delta_{t+k}', param: 'gaeLambda' },
  ],
  pseudocode: [
    L('init', 'Initialize actor π_θ (policy net) and critic V_w (value net)', 0, ['hidden']),
    L('loop', 'Loop:', 0),
    L('collect', 'Run π_θ for N steps; store s, a, r, log π_old(a|s), V(s)', 1, ['rollout']),
    L('gae', 'Advantages Â with GAE: how much better each action was than the critic expected', 1, ['gamma', 'gaeLambda']),
    L('update', 'For K passes over shuffled minibatches:', 1, ['epochs', 'minibatch']),
    L('actor', 'raise min(ρÂ, clip(ρ, 1−ε, 1+ε)Â) + c·entropy with gradient ascent on θ', 2, ['clip', 'entropy', 'lr']),
    L('critic', 'lower (V_w(s) − return)² with gradient descent on w', 2, ['lr']),
  ],
  backup: {
    nodes: [
      { id: 's0', kind: 'state', x: 50, y: 8 },
      { id: 'a0', kind: 'action', x: 50, y: 24 },
      { id: 's1', kind: 'state', x: 50, y: 40 },
      { id: 'a1', kind: 'action', x: 50, y: 56 },
      { id: 'dots', kind: 'dots', x: 50, y: 72 },
      { id: 'sn', kind: 'state', x: 50, y: 88 },
      { id: 'model', kind: 'model', x: 84, y: 48, label: 'V' },
    ],
    edges: [['s0', 'a0'], ['a0', 's1'], ['s1', 'a1'], ['a1', 'dots'], ['dots', 'sn']],
    dashed: [['model', 'sn']],
    arcs: [{ id: 'arc-lambda', over: ['a1', 'dots', 'sn'], label: 'γλ-mix' }],
    caption: 'A λ-weighted mix of real rewards and the critic’s estimates scores each action; the policy moves toward better ones, but only a little at a time.',
  },
  summary:
    'An actor-critic method with a safety belt. It collects a batch of experience, works out which actions turned out better than the critic expected, and nudges the policy toward them. The clip stops any single update from changing the policy too much, which makes it very stable.',
  watchFor: [
    'The policy map shows π(push right) for every pole angle and spin. Watch it sharpen from grey into two confident halves.',
    'Set the clip range to 0.5 and the passes to 10: learning gets faster but less steady.',
  ],
  reference: 'Schulman et al. (2017); Sutton & Barto §13.5',
  traits: {
    target: 'making better-than-expected actions more likely, with each update clipped to a small step',
    onPolicy: true,
    model: 'none',
    timing: 'in batches: collect N steps, then several passes of updates',
    learns: 'a policy network (actor) and a value network (critic)',
  },
};
