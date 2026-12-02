import type { DeepRunResult } from '../core/engine';
import { MLP } from '../core/nn/mlp';
import { OBS, THETA_LIMIT } from '../core/envs/cartpole';

/** Everything needed to draw a deep run at (episode, step). */
export interface DeepFrame {
  ep: number;
  t: number;
  len: number;
  state: Float32Array;
  prevState: Float32Array;
  action: number;
  /** [Q(left), Q(right), maxQ] or [π(left), π(right), V(s)] */
  out: Float32Array;
  force: number;
  explore: boolean;
  line: number;
  done: boolean;
  /** the episode ended before the step limit: the pole fell or the cart left the track */
  fell: boolean;
}

export function buildDeepFrame(r: DeepRunResult, epIn: number, tIn: number): DeepFrame {
  const ep = Math.max(0, Math.min(r.E - 1, epIn));
  const len = r.lengths[ep] ?? 0;
  const t = Math.max(0, Math.min(len, tIn));
  const start = r.epStart[ep];
  const at = (j: number) => r.stS.slice(j * OBS, j * OBS + OBS);
  const done = t >= len;
  const state = done ? r.endState.slice(ep * OBS, ep * OBS + OBS) : at(start + t);
  const prevState = t > 0 ? at(start + t - 1) : state;
  const j = done ? start + len - 1 : start + t;
  return {
    ep,
    t,
    len,
    state,
    prevState,
    action: len > 0 ? r.stA[j] : -1,
    out: len > 0 ? r.stOut.slice(j * 3, j * 3 + 3) : new Float32Array(3),
    force: len > 0 ? r.stForce[j] : 0,
    explore: len > 0 && r.stExplore[j] === 1,
    line: t > 0 ? r.stLine[start + t - 1] : -1,
    done,
    fell: done && len < r.maxSteps,
  };
}

/** Weights of the decision network (Q-net or actor) at the start of episode `ep`. */
export function decisionParams(r: DeepRunResult, ep: number): Float32Array {
  const e = Math.max(0, Math.min(r.E, ep));
  const net = r.nets[0];
  return r.snaps.subarray(e * r.P + net.offset, e * r.P + net.offset + net.size);
}

export const MAP_N = 36;
export const MAP_THETA = THETA_LIMIT;
export const MAP_OMEGA = 2;

const mapCache = new WeakMap<DeepRunResult, Map<number, Float32Array>>();

/**
 * The policy over a slice of state space: pole angle θ (x axis) × spin θ̇ (y axis), with the cart
 * centred and still. Each value in [−1, 1]: +1 = certainly push right, −1 = certainly push left.
 * DQN: tanh of the Q-gap scaled by the largest gap on the map; PPO: 2·π(right) − 1.
 */
export function policyMap(r: DeepRunResult, ep: number): Float32Array {
  let byEp = mapCache.get(r);
  if (!byEp) {
    byEp = new Map();
    mapCache.set(r, byEp);
  }
  const hit = byEp.get(ep);
  if (hit) return hit;
  const net = r.nets[0];
  const mlp = new MLP({ sizes: net.sizes, act: net.act }, decisionParams(r, ep));
  const n = MAP_N;
  const x = new Float32Array(n * n * OBS);
  for (let i = 0; i < n; i++) {
    const omega = MAP_OMEGA * (1 - (2 * i) / (n - 1));
    for (let k = 0; k < n; k++) {
      const theta = MAP_THETA * ((2 * k) / (n - 1) - 1);
      const o = (i * n + k) * OBS;
      x[o + 2] = theta;
      x[o + 3] = omega;
    }
  }
  const y = mlp.forward(x, n * n);
  const out = new Float32Array(n * n);
  if (r.outKind === 'policy') {
    for (let c = 0; c < n * n; c++) {
      const m = Math.max(y[c * 2], y[c * 2 + 1]);
      const e0 = Math.exp(y[c * 2] - m);
      const e1 = Math.exp(y[c * 2 + 1] - m);
      out[c] = (2 * e1) / (e0 + e1) - 1;
    }
  } else {
    let maxGap = 1e-6;
    for (let c = 0; c < n * n; c++) maxGap = Math.max(maxGap, Math.abs(y[c * 2 + 1] - y[c * 2]));
    for (let c = 0; c < n * n; c++) out[c] = Math.tanh((2.5 * (y[c * 2 + 1] - y[c * 2])) / maxGap);
  }
  byEp.set(ep, out);
  if (byEp.size > 400) byEp.delete(byEp.keys().next().value as number);
  return out;
}

/** Share of the map where two policies would push in opposite directions. */
export function mapDisagreement(a: Float32Array, b: Float32Array): number {
  let n = 0;
  for (let i = 0; i < a.length; i++) if (Math.sign(a[i]) !== Math.sign(b[i]) && Math.abs(a[i]) > 0.05 && Math.abs(b[i]) > 0.05) n++;
  return n / a.length;
}

/** Activations of every layer of the decision network for one state. */
export function activationsFor(r: DeepRunResult, ep: number, state: Float32Array): Float32Array[] {
  const net = r.nets[0];
  const mlp = new MLP({ sizes: net.sizes, act: net.act }, decisionParams(r, ep));
  mlp.forward(state, 1);
  return mlp.activations();
}
