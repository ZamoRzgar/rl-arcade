import type { Rng } from '../rng';

/**
 * A tiny fully-connected network with hand-written backprop, small enough to read and to visualize.
 * Hidden layers use ReLU or tanh; the last layer is linear.
 * Parameter layout, layer by layer: W (out × in, row-major) then b (out).
 */
export interface NetSpec {
  sizes: number[];
  act: 'relu' | 'tanh';
}

export function paramCount(spec: NetSpec): number {
  let n = 0;
  for (let l = 0; l + 1 < spec.sizes.length; l++) n += spec.sizes[l + 1] * spec.sizes[l] + spec.sizes[l + 1];
  return n;
}

/** Offsets of W and b for each layer. */
export function layout(spec: NetSpec): { w: number; b: number; inp: number; out: number }[] {
  const out: { w: number; b: number; inp: number; out: number }[] = [];
  let off = 0;
  for (let l = 0; l + 1 < spec.sizes.length; l++) {
    const inp = spec.sizes[l];
    const o = spec.sizes[l + 1];
    out.push({ w: off, b: off + o * inp, inp, out: o });
    off += o * inp + o;
  }
  return out;
}

/**
 * Uniform fan-in initialization (He for ReLU, Xavier-like for tanh). The output layer is scaled by
 * `lastScale` so policies start close to uniform and value heads start close to zero.
 */
export function initParams(spec: NetSpec, rng: Rng, lastScale = 1): Float32Array {
  const p = new Float32Array(paramCount(spec));
  const L = layout(spec);
  L.forEach((ly, i) => {
    const gain = spec.act === 'relu' ? Math.sqrt(6 / ly.inp) : Math.sqrt(3 / ly.inp);
    const k = i === L.length - 1 ? gain * lastScale : gain;
    for (let j = 0; j < ly.out * ly.inp; j++) p[ly.w + j] = (rng.next() * 2 - 1) * k;
    // biases start at zero
  });
  return p;
}

export class MLP {
  readonly L: ReturnType<typeof layout>;
  /** activations per layer for the last forward pass: acts[0] = input, acts[l+1] = output of layer l */
  private acts: Float32Array[] = [];
  private batch = 0;
  constructor(readonly spec: NetSpec, public params: Float32Array) {
    this.L = layout(spec);
  }

  private ensure(batch: number) {
    if (this.acts.length && this.acts[0].length >= batch * this.spec.sizes[0]) return;
    this.acts = this.spec.sizes.map((s) => new Float32Array(Math.max(1, batch) * s));
  }

  /** Forward pass for `batch` rows of input. Returns a view of the output activations. */
  forward(x: ArrayLike<number>, batch: number): Float32Array {
    this.ensure(batch);
    this.batch = batch;
    const p = this.params;
    const a0 = this.acts[0];
    const nIn = this.spec.sizes[0];
    for (let i = 0; i < batch * nIn; i++) a0[i] = x[i];
    const last = this.L.length - 1;
    this.L.forEach((ly, l) => {
      const inp = this.acts[l];
      const out = this.acts[l + 1];
      for (let r = 0; r < batch; r++) {
        const io = r * ly.inp;
        const oo = r * ly.out;
        for (let o = 0; o < ly.out; o++) {
          let s = p[ly.b + o];
          const wo = ly.w + o * ly.inp;
          for (let i = 0; i < ly.inp; i++) s += p[wo + i] * inp[io + i];
          out[oo + o] = l === last ? s : this.spec.act === 'relu' ? (s > 0 ? s : 0) : Math.tanh(s);
        }
      }
    });
    return this.acts[this.acts.length - 1].subarray(0, batch * this.spec.sizes[this.spec.sizes.length - 1]);
  }

  /** Activations of every layer from the last forward pass (row 0), for visualization. */
  activations(): Float32Array[] {
    return this.acts.map((a, i) => a.slice(0, this.spec.sizes[i]));
  }

  /**
   * Backward pass for the last forward. `gOut` is dLoss/dOutput (batch × out).
   * Gradients are ADDED into `grad` (same layout as params); the caller zeroes it.
   */
  backward(gOut: ArrayLike<number>, grad: Float32Array) {
    const p = this.params;
    const batch = this.batch;
    let g = Float32Array.from({ length: batch * this.spec.sizes[this.spec.sizes.length - 1] }, (_, i) => gOut[i]);
    for (let l = this.L.length - 1; l >= 0; l--) {
      const ly = this.L[l];
      const inp = this.acts[l];
      const gPrev = new Float32Array(batch * ly.inp);
      for (let r = 0; r < batch; r++) {
        const io = r * ly.inp;
        const oo = r * ly.out;
        for (let o = 0; o < ly.out; o++) {
          const go = g[oo + o];
          if (go === 0) continue;
          grad[ly.b + o] += go;
          const wo = ly.w + o * ly.inp;
          for (let i = 0; i < ly.inp; i++) {
            grad[wo + i] += go * inp[io + i];
            gPrev[io + i] += go * p[wo + i];
          }
        }
      }
      if (l > 0) {
        // through the hidden activation of layer l-1's output (= acts[l])
        for (let k = 0; k < gPrev.length; k++) {
          const a = inp[k];
          gPrev[k] *= this.spec.act === 'relu' ? (a > 0 ? 1 : 0) : 1 - a * a;
        }
      }
      g = gPrev;
    }
  }
}

/** Adam (Kingma & Ba, 2015) with optional global-norm gradient clipping. */
export class Adam {
  private m: Float32Array;
  private v: Float32Array;
  private t = 0;
  constructor(n: number, public lr: number, private readonly b1 = 0.9, private readonly b2 = 0.999, private readonly eps = 1e-8) {
    this.m = new Float32Array(n);
    this.v = new Float32Array(n);
  }
  step(params: Float32Array, grad: Float32Array, clip = 0): number {
    let norm = 0;
    for (let i = 0; i < grad.length; i++) norm += grad[i] * grad[i];
    norm = Math.sqrt(norm);
    const scale = clip > 0 && norm > clip ? clip / norm : 1;
    this.t++;
    const c1 = 1 - Math.pow(this.b1, this.t);
    const c2 = 1 - Math.pow(this.b2, this.t);
    for (let i = 0; i < params.length; i++) {
      const g = grad[i] * scale;
      this.m[i] = this.b1 * this.m[i] + (1 - this.b1) * g;
      this.v[i] = this.b2 * this.v[i] + (1 - this.b2) * g * g;
      params[i] -= (this.lr * (this.m[i] / c1)) / (Math.sqrt(this.v[i] / c2) + this.eps);
    }
    return norm;
  }
}
