import type { Rng } from '../rng';

/**
 * Cart-pole balancing (Barto, Sutton & Anderson 1983; the classic control task, same equations
 * and constants as Gymnasium's CartPole-v1). State: [x, ẋ, θ, θ̇]. Actions: 0 push left, 1 push right.
 * Reward +1 for every step the pole stays up. The episode ends when |θ| > 12° or |x| > 2.4.
 *
 * Extras for the sandbox:
 * - `gust`: a random sideways force (uniform in ±gust·10 N) added every step, drawn from the
 *   environment stream so it is identical across runs with the same seed.
 * - `poleLength`: full pole length in metres (default 1.0 = Gymnasium's half-length 0.5).
 * Exactly one random number is drawn per step (the gust), and four at reset.
 */
export interface CartPoleConfig {
  gust: number;
  poleLength: number;
}

export const CARTPOLE_ACTIONS = 2;
export const OBS = 4;
export const THETA_LIMIT = (12 * 2 * Math.PI) / 360;
export const X_LIMIT = 2.4;

const GRAVITY = 9.8;
const MASS_CART = 1.0;
const MASS_POLE = 0.1;
const TOTAL_MASS = MASS_CART + MASS_POLE;
const FORCE = 10;
const TAU = 0.02;

export class CartPoleEnv {
  constructor(readonly cfg: CartPoleConfig) {}

  reset(rng: Rng): Float32Array {
    const s = new Float32Array(OBS);
    for (let i = 0; i < OBS; i++) s[i] = (rng.next() * 2 - 1) * 0.05;
    return s;
  }

  /** Advance one step in place. Returns reward and whether the pole fell / cart left the track. */
  step(s: Float32Array, a: number, rng: Rng): { reward: number; done: boolean; force: number } {
    const u = rng.next();
    const half = Math.max(0.1, this.cfg.poleLength) / 2;
    const poleMassLength = MASS_POLE * half;
    const force = (a === 1 ? FORCE : -FORCE) + (u * 2 - 1) * this.cfg.gust * FORCE;
    const [x, xDot, theta, thetaDot] = [s[0], s[1], s[2], s[3]];
    const cos = Math.cos(theta);
    const sin = Math.sin(theta);
    const temp = (force + poleMassLength * thetaDot * thetaDot * sin) / TOTAL_MASS;
    const thetaAcc = (GRAVITY * sin - cos * temp) / (half * (4 / 3 - (MASS_POLE * cos * cos) / TOTAL_MASS));
    const xAcc = temp - (poleMassLength * thetaAcc * cos) / TOTAL_MASS;
    // explicit Euler, as in Gymnasium
    s[0] = x + TAU * xDot;
    s[1] = xDot + TAU * xAcc;
    s[2] = theta + TAU * thetaDot;
    s[3] = thetaDot + TAU * thetaAcc;
    const done = Math.abs(s[0]) > X_LIMIT || Math.abs(s[2]) > THETA_LIMIT;
    return { reward: 1, done, force };
  }
}
