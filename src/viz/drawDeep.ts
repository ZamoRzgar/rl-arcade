import type { DeepRunResult } from '../core/engine';
import { layout } from '../core/nn/mlp';
import { THETA_LIMIT, X_LIMIT } from '../core/envs/cartpole';
import type { DeepFrame } from './deepFrame';
import { decisionParams, MAP_N, MAP_OMEGA, MAP_THETA } from './deepFrame';
import { diverging, mix, rgba, type RGB, type Theme } from './theme';

export interface CartDrawOptions {
  frame: DeepFrame;
  ghost: DeepFrame | null;
  res: DeepRunResult;
  poleLength: number;
  theme: Theme;
  width: number;
  height: number;
  frac: number;
  playerColor: RGB;
  hoverParam: string | null;
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** The cart-pole scene: track with danger zones, cart, pole, push arrow, plus the network's two outputs. */
export function drawCartPole(ctx: CanvasRenderingContext2D, o: CartDrawOptions) {
  const { frame: f, theme: th, width: W, height: H } = o;
  ctx.fillStyle = rgba(th.screen);
  ctx.fillRect(0, 0, W, H);
  const margin = 24;
  const groundY = Math.round(H * 0.7);
  const pxPerM = (W - 2 * margin) / (2 * X_LIMIT);
  const X = (x: number) => margin + (x + X_LIMIT) * pxPerM;
  const poleLen = Math.min(groundY - 30, o.poleLength * pxPerM * 0.95);

  // sky grid
  ctx.strokeStyle = rgba(th.line, 0.5);
  ctx.lineWidth = 1;
  for (let gx = margin; gx <= W - margin; gx += pxPerM / 2) {
    ctx.beginPath();
    ctx.moveTo(Math.round(gx) + 0.5, 8);
    ctx.lineTo(Math.round(gx) + 0.5, groundY);
    ctx.stroke();
  }
  // track and danger zones
  ctx.fillStyle = rgba(th.neg, 0.18);
  ctx.fillRect(0, 8, margin, groundY - 8);
  ctx.fillRect(W - margin, 8, margin, groundY - 8);
  ctx.fillStyle = rgba(th.wall);
  ctx.fillRect(0, groundY, W, 4);
  ctx.fillStyle = rgba(th.line);
  for (let gx = 0; gx < W; gx += 12) ctx.fillRect(gx, groundY + 6, 6, 3);
  ctx.fillStyle = rgba(th.neg, 0.9);
  ctx.fillRect(margin - 2, groundY - 18, 3, 22);
  ctx.fillRect(W - margin - 1, groundY - 18, 3, 22);

  const drawCart = (st: Float32Array, prev: Float32Array, color: RGB, alpha: number, fell: boolean, force: number, action: number, explore: boolean) => {
    const x = lerp(prev[0], st[0], o.frac);
    const th0 = lerp(prev[2], st[2], o.frac);
    const cx = X(x);
    const cartW = Math.max(40, pxPerM * 0.5);
    const cartH = Math.max(18, cartW * 0.42);
    const cy = groundY - cartH - 6;
    // wheels
    ctx.fillStyle = rgba(th.text, 0.6 * alpha);
    ctx.fillRect(cx - cartW / 2 + 6, groundY - 8, 8, 8);
    ctx.fillRect(cx + cartW / 2 - 14, groundY - 8, 8, 8);
    // body
    ctx.fillStyle = rgba(color, alpha);
    ctx.fillRect(cx - cartW / 2, cy, cartW, cartH);
    ctx.fillStyle = rgba(th.bg, 0.5 * alpha);
    ctx.fillRect(cx - cartW / 2 + 4, cy + 4, cartW - 8, 3);
    // pole
    const px = cx;
    const py = cy + 2;
    const tipX = px + Math.sin(th0) * poleLen;
    const tipY = py - Math.cos(th0) * poleLen;
    ctx.strokeStyle = rgba(fell ? th.bad : th.yellow, alpha);
    ctx.lineWidth = Math.max(5, pxPerM * 0.06);
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(px, py);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
    ctx.fillStyle = rgba(th.text, alpha);
    ctx.beginPath();
    ctx.arc(px, py, 4, 0, Math.PI * 2);
    ctx.fill();
    // push arrow
    if (action >= 0 && alpha > 0.8) {
      const dir = action === 1 ? 1 : -1;
      const ax = cx - dir * (cartW / 2 + 6);
      const ay = cy + cartH / 2;
      ctx.strokeStyle = rgba(explore ? th.neg : th.yellow, 0.95);
      ctx.fillStyle = ctx.strokeStyle;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(ax - dir * 26, ay);
      ctx.lineTo(ax - dir * 6, ay);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(ax, ay);
      ctx.lineTo(ax - dir * 9, ay - 6);
      ctx.lineTo(ax - dir * 9, ay + 6);
      ctx.closePath();
      ctx.fill();
      // gust: the part of the force that is not the motor
      const gust = force - (action === 1 ? 10 : -10);
      if (Math.abs(gust) > 0.5) {
        const gy = cy - 14;
        const gl = Math.min(60, Math.abs(gust) * 6);
        const gd = Math.sign(gust);
        ctx.strokeStyle = rgba(th.ice, 0.75);
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(cx - gd * gl, gy);
        ctx.lineTo(cx + gd * 6, gy);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    return { px, py };
  };

  // the ±12° limit wedge around the pole
  const curX = X(lerp(f.prevState[0], f.state[0], o.frac));
  const pivotY = groundY - Math.max(18, Math.max(40, pxPerM * 0.5) * 0.42) - 4;
  ctx.fillStyle = rgba(th.good, 0.06);
  ctx.beginPath();
  ctx.moveTo(curX, pivotY);
  ctx.arc(curX, pivotY, poleLen + 10, -Math.PI / 2 - THETA_LIMIT, -Math.PI / 2 + THETA_LIMIT);
  ctx.closePath();
  ctx.fill();

  if (o.ghost) drawCart(o.ghost.state, o.ghost.prevState, o.theme.ghost, 0.45, o.ghost.fell, 0, -1, false);
  drawCart(f.state, f.prevState, o.playerColor, 1, f.fell, f.force, f.done ? -1 : f.action, f.explore);

  // readouts
  ctx.font = `16px ${th.fontData}`;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'top';
  ctx.fillStyle = rgba(th.dim);
  const deg = (f.state[2] * 180) / Math.PI;
  ctx.fillText(`angle ${deg >= 0 ? '+' : ''}${deg.toFixed(1)}°   cart ${f.state[0] >= 0 ? '+' : ''}${f.state[0].toFixed(2)} m`, 10, 10);
  if (f.done) {
    ctx.textAlign = 'right';
    ctx.fillStyle = rgba(f.fell ? th.bad : th.good);
    ctx.fillText(f.fell ? (Math.abs(f.state[0]) > X_LIMIT ? 'OFF THE TRACK' : 'POLE FELL') : 'SURVIVED THE FULL EPISODE', W - 10, 10);
  }

  // network outputs as two bars under the track
  const by = groundY + 18;
  const bh = H - by - 8;
  if (bh > 18) {
    const isQ = o.res.outKind === 'q';
    const vals = [f.out[0], f.out[1]];
    let lo = 0;
    let hi = 1;
    if (isQ) {
      lo = Math.min(vals[0], vals[1]) - 1;
      hi = Math.max(vals[0], vals[1]) + 1e-6;
    }
    const barW = (W - 3 * 12) / 2;
    ['◀ push left', 'push right ▶'].forEach((label, i) => {
      const x0 = 12 + i * (barW + 12);
      const k = Math.max(0, Math.min(1, (vals[i] - lo) / (hi - lo)));
      ctx.fillStyle = rgba(th.panel);
      ctx.fillRect(x0, by, barW, bh);
      const chosen = !f.done && f.action === i;
      ctx.fillStyle = rgba(chosen ? th.yellow : mix(th.screen, th.pos, 0.6), chosen ? 0.85 : 0.9);
      ctx.fillRect(x0, by, barW * k, bh);
      ctx.fillStyle = rgba(th.text);
      ctx.textAlign = i === 0 ? 'left' : 'right';
      ctx.textBaseline = 'middle';
      const txt = isQ ? `${label}  Q = ${vals[i].toFixed(1)}` : `${label}  ${(vals[i] * 100).toFixed(0)}%`;
      ctx.fillText(txt, i === 0 ? x0 + 8 : x0 + barW - 8, by + bh / 2);
    });
  }
}

/** Policy map: θ on the x axis, θ̇ on the y axis, colored by which way the network pushes. */
export function drawPolicyMap(ctx: CanvasRenderingContext2D, map: Float32Array, other: Float32Array | null, th: Theme, size: number, cur: Float32Array | null) {
  const n = MAP_N;
  const c = size / n;
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < n; k++) {
      const v = map[i * n + k];
      ctx.fillStyle = rgba(diverging(th, v, 1));
      ctx.fillRect(Math.floor(k * c), Math.floor(i * c), Math.ceil(c), Math.ceil(c));
    }
  }
  if (other) {
    ctx.fillStyle = rgba(th.text, 0.85);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < n; k++) {
        const a = map[i * n + k];
        const b = other[i * n + k];
        if (Math.sign(a) !== Math.sign(b) && Math.abs(a) > 0.05 && Math.abs(b) > 0.05) ctx.fillRect(k * c + c / 2 - 1, i * c + c / 2 - 1, 2, 2);
      }
    }
  }
  // axes
  ctx.strokeStyle = rgba(th.text, 0.35);
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(size / 2 + 0.5, 0);
  ctx.lineTo(size / 2 + 0.5, size);
  ctx.moveTo(0, size / 2 + 0.5);
  ctx.lineTo(size, size / 2 + 0.5);
  ctx.stroke();
  // current state marker
  if (cur) {
    const px = ((cur[2] / MAP_THETA + 1) / 2) * size;
    const py = ((1 - cur[3] / MAP_OMEGA) / 2) * size;
    if (px >= 0 && px <= size && py >= 0 && py <= size) {
      ctx.strokeStyle = rgba(th.yellow);
      ctx.lineWidth = 2;
      ctx.strokeRect(px - 5, py - 5, 10, 10);
    }
  }
}

/** The decision network: neurons colored by activation for the current state, strongest weights drawn. */
export function drawNetwork(ctx: CanvasRenderingContext2D, r: DeepRunResult, ep: number, acts: Float32Array[], th: Theme, W: number, H: number) {
  const net = r.nets[0];
  const params = decisionParams(r, ep);
  const L = layout({ sizes: net.sizes, act: net.act });
  const cols = net.sizes.length;
  const colX = (l: number) => 34 + (l * (W - 68)) / (cols - 1);
  const rowY = (l: number, i: number) => {
    const n = net.sizes[l];
    const gap = Math.min(18, (H - 30) / n);
    return H / 2 - ((n - 1) * gap) / 2 + i * gap;
  };
  ctx.fillStyle = rgba(th.screen);
  ctx.fillRect(0, 0, W, H);
  // edges: draw only the strongest 12% of each layer
  L.forEach((ly, l) => {
    const n = ly.out * ly.inp;
    const mags: number[] = [];
    for (let j = 0; j < n; j++) mags.push(Math.abs(params[ly.w + j]));
    const sorted = [...mags].sort((a, b) => b - a);
    const cut = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.12))];
    const top = sorted[0] || 1;
    for (let o = 0; o < ly.out; o++) {
      for (let i = 0; i < ly.inp; i++) {
        const w = params[ly.w + o * ly.inp + i];
        if (Math.abs(w) < cut) continue;
        ctx.strokeStyle = rgba(w >= 0 ? th.pos : th.neg, 0.12 + 0.5 * (Math.abs(w) / top));
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(colX(l), rowY(l, i));
        ctx.lineTo(colX(l + 1), rowY(l + 1, o));
        ctx.stroke();
      }
    }
  });
  // neurons
  const inputLabels = ['x', 'ẋ', 'θ', 'θ̇'];
  net.sizes.forEach((n, l) => {
    const a = acts[l];
    let scale = 1;
    if (l === 0) scale = 1;
    else if (l === cols - 1 || net.act === 'relu') {
      scale = 1e-6;
      for (let i = 0; i < n; i++) scale = Math.max(scale, Math.abs(a[i]));
    }
    for (let i = 0; i < n; i++) {
      const v = l === 0 ? Math.tanh(a[i] * 2) : a[i] / scale;
      const x = colX(l);
      const y = rowY(l, i);
      const rad = l === 0 || l === cols - 1 ? 7 : 4.5;
      ctx.fillStyle = rgba(diverging(th, v, 1));
      ctx.strokeStyle = rgba(th.text, 0.5);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(x, y, rad, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      if (l === 0) {
        ctx.fillStyle = rgba(th.dim);
        ctx.font = `15px ${th.fontData}`;
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(inputLabels[i] ?? '', x - 11, y);
      }
      if (l === cols - 1) {
        ctx.fillStyle = rgba(th.dim);
        ctx.font = `15px ${th.fontData}`;
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(n === 2 ? (i === 0 ? 'left' : 'right') : 'V', x + 11, y);
      }
    }
  });
}
