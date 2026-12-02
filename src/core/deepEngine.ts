import type { Experiment, NetInfo, ParamValues } from './types';
import { deriveSeed, Rng } from './rng';
import { CartPoleEnv, OBS } from './envs/cartpole';
import { getAlgo, resolveParams } from './registry';
import { convergenceEpisode, finalScore } from './metrics';

/**
 * Runs a deep-RL experiment on CartPole headlessly and records what the UI needs to replay it:
 * the trajectory (states, actions, network outputs), a snapshot of every network's weights at the
 * start of each episode, and per-episode training statistics. Same determinism rules as the
 * tabular engine: env stream forked per episode, agent stream separate.
 */

export interface DeepRunResult {
  kind: 'deep';
  algoId: string;
  outKind: 'q' | 'policy';
  nets: NetInfo[];
  /** floats per weight snapshot */
  P: number;
  E: number;
  maxSteps: number;
  returns: Float32Array;
  lengths: Int32Array;
  epStart: Int32Array;
  /** per step: state before acting (4 floats) */
  stS: Float32Array;
  stA: Int8Array;
  /** per step: network outputs at decision time (3 floats; see DeepAgent.lastOut) */
  stOut: Float32Array;
  stExplore: Uint8Array;
  stLine: Uint8Array;
  stForce: Float32Array;
  /** state after the last step of each episode (4 floats each) */
  endState: Float32Array;
  /** (E+1)·P: weights at the start of each episode, plus the final ones */
  snaps: Float32Array;
  metrics: Record<string, Float32Array>;
  score: number;
  converged: number;
  avgReturns: Float32Array;
  avgLengths: Float32Array;
  seedsUsed: number;
  elapsedMs: number;
  totalSteps: number;
  truncatedSteps: boolean;
}

/** Total environment steps a single deep run may take (keeps reruns to a few seconds). */
export const DEEP_STEP_CAP = 60_000;

const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());

class GrowF32 {
  a: Float32Array;
  n = 0;
  constructor(cap = 4096) {
    this.a = new Float32Array(cap);
  }
  push(...vs: number[]) {
    if (this.n + vs.length > this.a.length) {
      const next = new Float32Array(Math.max(this.a.length * 2, this.n + vs.length));
      next.set(this.a);
      this.a = next;
    }
    for (const v of vs) this.a[this.n++] = v;
  }
  done() {
    return this.a.slice(0, this.n);
  }
}

function runOnce(exp: Experiment, seed: number, record: boolean, onProgress?: (f: number) => void): DeepRunResult {
  if (exp.env.kind !== 'cartpole') throw new Error('runDeep needs a cartpole experiment');
  const t0 = now();
  const def = getAlgo(exp.algoId);
  if (!def.deep) throw new Error(`${def.meta.name} cannot play CartPole`);
  const env = new CartPoleEnv(exp.env.cartpole);
  const root = new Rng(seed);
  const envRoot = root.fork('env');
  let params: ParamValues = resolveParams(exp.algoId, exp.params);
  const agent = def.deep(exp.env.cartpole, params, root.fork('agent'));
  const tweaks = new Map<number, ParamValues>();
  for (const t of exp.tweaks) tweaks.set(t.at, { ...(tweaks.get(t.at) ?? {}), ...t.params });
  const E = Math.max(1, Math.floor(exp.run.episodes));
  const M = Math.max(10, Math.floor(exp.run.maxSteps));
  const lineIndex = new Map(def.meta.pseudocode.map((l, i) => [l.id, i]));

  const first = agent.snapshot();
  const P = first.length;
  const snaps = new GrowF32(record ? P * Math.min(E + 1, 400) : 1);
  if (record) snaps.push(...first);
  const returns = new Float32Array(E);
  const lengths = new Int32Array(E);
  const epStart = new Int32Array(E + 1);
  const endState = new Float32Array(E * OBS);
  const stS = new GrowF32();
  const stOut = new GrowF32();
  const stForce = new GrowF32();
  const stA: number[] = [];
  const stExplore: number[] = [];
  const stLine: number[] = [];
  const metrics: Record<string, number[]> = {};
  let total = 0;
  let E_run = E;
  let truncatedSteps = false;
  let lastPing = now();

  for (let e = 0; e < E; e++) {
    const tw = tweaks.get(e);
    if (tw) {
      params = { ...params, ...tw };
      agent.setParams(params);
    }
    const envRng = envRoot.fork(e);
    const s = env.reset(envRng);
    agent.beginEpisode(e);
    epStart[e] = total;
    let ret = 0;
    let k = 0;
    for (; k < M; k++) {
      const before = s.slice();
      const a = agent.act(s);
      if (record) {
        stS.push(before[0], before[1], before[2], before[3]);
        stOut.push(agent.lastOut[0], agent.lastOut[1], agent.lastOut[2]);
        stA.push(a);
        stExplore.push(agent.lastExplore ? 1 : 0);
      }
      const tr = env.step(s, a, envRng);
      const timeout = !tr.done && k === M - 1;
      const line = agent.observe(before, a, tr.reward, s, tr.done, timeout);
      if (record) {
        stForce.push(tr.force);
        stLine.push(lineIndex.get(line) ?? 255);
      }
      ret += tr.reward;
      total++;
      if (tr.done) {
        k++;
        break;
      }
      if (total >= DEEP_STEP_CAP) {
        k++;
        break;
      }
    }
    agent.endEpisode();
    returns[e] = ret;
    lengths[e] = k;
    endState.set(s, e * OBS);
    const m = agent.metrics();
    for (const key of Object.keys(m)) (metrics[key] ??= []).push(m[key]);
    if (record) snaps.push(...agent.snapshot());
    if (onProgress && now() - lastPing > 120) {
      lastPing = now();
      onProgress((e + 1) / E);
    }
    if (total >= DEEP_STEP_CAP) {
      E_run = e + 1;
      truncatedSteps = e + 1 < E;
      break;
    }
  }
  epStart[E_run] = total;
  const ret = returns.slice(0, E_run);
  const metricArrays: Record<string, Float32Array> = {};
  for (const [k, v] of Object.entries(metrics)) metricArrays[k] = Float32Array.from(v.slice(0, E_run));
  return {
    kind: 'deep',
    algoId: exp.algoId,
    outKind: agent.outKind,
    nets: agent.nets,
    P,
    E: E_run,
    maxSteps: M,
    returns: ret,
    lengths: lengths.slice(0, E_run),
    epStart: epStart.slice(0, E_run + 1),
    stS: stS.done(),
    stA: Int8Array.from(stA),
    stOut: stOut.done(),
    stExplore: Uint8Array.from(stExplore),
    stLine: Uint8Array.from(stLine),
    stForce: stForce.done(),
    endState: endState.slice(0, E_run * OBS),
    snaps: record ? snaps.done() : first,
    metrics: metricArrays,
    score: finalScore(ret),
    converged: convergenceEpisode(ret),
    avgReturns: ret,
    avgLengths: Float32Array.from(lengths.slice(0, E_run)),
    seedsUsed: 1,
    elapsedMs: now() - t0,
    totalSteps: total,
    truncatedSteps,
  };
}

export function runDeep(exp: Experiment, onProgress?: (f: number) => void): DeepRunResult {
  const seeds = Math.max(1, Math.min(5, Math.floor(exp.run.avgSeeds)));
  const report = (i: number) => (f: number) => onProgress?.((i + f) / seeds);
  const main = runOnce(exp, exp.run.seed, true, report(0));
  if (seeds > 1) {
    const sumR = Float32Array.from(main.returns);
    const sumL = Float32Array.from(main.lengths);
    const n = new Float32Array(main.E).fill(1);
    for (let i = 1; i < seeds; i++) {
      const r = runOnce(exp, deriveSeed(exp.run.seed, i), false, report(i));
      for (let e = 0; e < Math.min(main.E, r.E); e++) {
        sumR[e] += r.returns[e];
        sumL[e] += r.lengths[e];
        n[e]++;
      }
    }
    for (let e = 0; e < main.E; e++) {
      sumR[e] /= n[e];
      sumL[e] /= n[e];
    }
    main.avgReturns = sumR;
    main.avgLengths = sumL;
    main.seedsUsed = seeds;
    main.score = finalScore(sumR);
    main.converged = convergenceEpisode(sumR);
  }
  return main;
}

/** Sweep summary for deep runs (single seed: these are expensive). */
export function runDeepLight(exp: Experiment): { score: number; returns: Float32Array; converged: number } {
  const r = runOnce(exp, exp.run.seed, false);
  return { score: r.score, returns: r.returns, converged: r.converged };
}
