import { describe, expect, it } from 'vitest';
import { Adam, initParams, MLP, paramCount, type NetSpec } from '../../src/core/nn/mlp';
import { Rng } from '../../src/core/rng';
import { CartPoleEnv, THETA_LIMIT } from '../../src/core/envs/cartpole';
import { runDeep } from '../../src/core/deepEngine';
import { mean } from '../../src/core/metrics';
import type { Experiment } from '../../src/core/types';

function gradCheck(act: 'relu' | 'tanh') {
  const spec: NetSpec = { sizes: [3, 5, 4, 2], act };
  const rng = new Rng(3);
  const params = initParams(spec, rng);
  const net = new MLP(spec, params);
  const B = 3;
  const x = Float32Array.from({ length: B * 3 }, () => rng.next() * 2 - 1);
  const w = Float32Array.from({ length: B * 2 }, () => rng.next() * 2 - 1);
  // loss = Σ w ⊙ output, so dLoss/dOutput = w
  const loss = () => {
    const y = net.forward(x, B);
    let s = 0;
    for (let i = 0; i < y.length; i++) s += w[i] * y[i];
    return s;
  };
  loss();
  const grad = new Float32Array(paramCount(spec));
  net.backward(w, grad);
  let worst = 0;
  for (let i = 0; i < params.length; i += 3) {
    const keep = params[i];
    const h = 1e-2;
    params[i] = keep + h;
    const up = loss();
    params[i] = keep - h;
    const down = loss();
    params[i] = keep;
    const numeric = (up - down) / (2 * h);
    worst = Math.max(worst, Math.abs(numeric - grad[i]) / Math.max(1e-2, Math.abs(numeric) + Math.abs(grad[i])));
  }
  return worst;
}

describe('neural network', () => {
  it('backprop matches finite differences (tanh)', () => {
    expect(gradCheck('tanh')).toBeLessThan(2e-2);
  });
  it('backprop matches finite differences (relu)', () => {
    expect(gradCheck('relu')).toBeLessThan(2e-2);
  });
  it('Adam fits a line', () => {
    const spec: NetSpec = { sizes: [1, 8, 1], act: 'tanh' };
    const net = new MLP(spec, initParams(spec, new Rng(1)));
    const opt = new Adam(paramCount(spec), 0.02);
    const g = new Float32Array(paramCount(spec));
    const xs = Float32Array.from({ length: 16 }, (_, i) => i / 8 - 1);
    let err = 0;
    for (let it = 0; it < 600; it++) {
      const y = net.forward(xs, 16);
      const gy = new Float32Array(16);
      err = 0;
      for (let i = 0; i < 16; i++) {
        const d = y[i] - (0.8 * xs[i] + 0.1);
        err += d * d;
        gy[i] = (2 * d) / 16;
      }
      g.fill(0);
      net.backward(gy, g);
      opt.step(net.params, g);
    }
    expect(err / 16).toBeLessThan(1e-3);
  });
});

describe('CartPole', () => {
  it('a constant push makes the pole fall within 100 steps', () => {
    const env = new CartPoleEnv({ gust: 0, poleLength: 1 });
    const rng = new Rng(1);
    const s = env.reset(rng);
    let steps = 0;
    for (; steps < 500; steps++) if (env.step(s, 1, rng).done) break;
    expect(steps).toBeLessThan(100);
    expect(Math.abs(s[2]) > THETA_LIMIT || Math.abs(s[0]) > 2.4).toBe(true);
  });
  it('a simple angle-feedback controller balances for 500 steps', () => {
    const env = new CartPoleEnv({ gust: 0, poleLength: 1 });
    const rng = new Rng(2);
    const s = env.reset(rng);
    let steps = 0;
    for (; steps < 500; steps++) if (env.step(s, s[2] + 0.5 * s[3] > 0 ? 1 : 0, rng).done) break;
    expect(steps).toBe(500);
  });
});

const exp = (algoId: string, episodes: number, seed = 1): Experiment => ({
  env: { kind: 'cartpole', cartpole: { gust: 0, poleLength: 1 } },
  algoId,
  params: {},
  run: { episodes, maxSteps: 500, seed, avgSeeds: 1 },
  tweaks: [],
});

describe('deep agents learn CartPole (default settings)', () => {
  for (const id of ['dqn', 'ppo']) {
    it(`${id}: the last 20 episodes last far longer than the first 20`, () => {
      const r = runDeep(exp(id, 200));
      const first = mean(r.returns, 0, 20);
      const last = mean(r.returns, r.E - 20, r.E);
      // eslint-disable-next-line no-console
      console.log(`${id}: first20=${first.toFixed(1)} last20=${last.toFixed(1)} steps=${r.totalSteps} ${r.elapsedMs.toFixed(0)}ms`);
      // PPO reliably solves it; DQN is famously less stable on CartPole, so we only ask for clear progress
      if (id === 'ppo') expect(last).toBeGreaterThan(300);
      else expect(last).toBeGreaterThan(2 * first);
    });
  }
  it('is deterministic', () => {
    const a = runDeep(exp('dqn', 15, 4));
    const b = runDeep(exp('dqn', 15, 4));
    expect(Array.from(a.returns)).toEqual(Array.from(b.returns));
    expect(Array.from(a.snaps.slice(-50))).toEqual(Array.from(b.snaps.slice(-50)));
  });
});
