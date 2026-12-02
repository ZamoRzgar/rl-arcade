import { useEffect, useRef } from 'react';
import type { DeepRunResult } from '../core/engine';
import { useStore } from '../state/store';
import { activationsFor, buildDeepFrame, mapDisagreement, policyMap } from '../viz/deepFrame';
import { drawNetwork, drawPolicyMap } from '../viz/drawDeep';
import { readTheme } from '../viz/theme';

/** "Inside the network": the policy map and a live view of the decision network's neurons. */
export function DeepInside() {
  const mode = useStore((s) => s.mode);
  const editSlot = useStore((s) => s.editSlot);
  const slots = useStore((s) => s.slots);
  const baseline = useStore((s) => s.baseline);
  const ep = useStore((s) => s.ep);
  const i = mode === 'versus' ? editSlot : 0;
  const res = slots[i].res;
  const other = mode === 'versus' ? slots[i === 0 ? 1 : 0].res : baseline?.res ?? null;
  if (!res || res.kind !== 'deep') return null;
  const otherDeep = other && other.kind === 'deep' ? other : null;
  const e = Math.min(ep, res.E);
  const disagree = otherDeep ? mapDisagreement(policyMap(res, e), policyMap(otherDeep, Math.min(ep, otherDeep.E))) : null;
  const who = mode === 'versus' ? `P${i + 1}` : 'current run';
  return (
    <div className="deep-inside">
      <div className="deep-card">
        <div className="arena-head">
          <span className="who">Policy map · {who}</span>
          <span className="status">{res.outKind === 'q' ? 'which Q is bigger' : 'chance of pushing right'}</span>
        </div>
        <PolicyMapCanvas res={res} other={otherDeep} />
        <p className="small muted map-note">
          Each point is a pole angle (left ↔ right) and spin (up = tipping right). <span style={{ color: 'var(--val-pos)' }}>Blue</span> = push right,{' '}
          <span style={{ color: 'var(--val-neg)' }}>pink</span> = push left. The yellow square is the pole right now.
          {disagree !== null && (
            <>
              {' '}
              White dots: where the {mode === 'versus' ? 'other player' : 'baseline'} would push the other way ({Math.round(disagree * 100)}% of the map).
            </>
          )}
        </p>
      </div>
      <div className="deep-card">
        <div className="arena-head">
          <span className="who">The network · {res.nets[0].name}</span>
          <span className="status">{res.nets[0].sizes.join(' → ')} neurons</span>
        </div>
        <NetworkCanvas res={res} />
        <p className="small muted map-note">
          Inputs on the left (cart position x, speed ẋ, pole angle θ, spin θ̇), outputs on the right. Circles light up with each neuron’s activity for the current
          moment; lines show the strongest connections (blue positive, pink negative). Weights are as of the start of episode {e + 1}.
        </p>
      </div>
    </div>
  );
}

function PolicyMapCanvas({ res, other }: { res: DeepRunResult; other: DeepRunResult | null }) {
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current;
    if (!c) return;
    const size = 216;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    c.width = size * dpr;
    c.height = size * dpr;
    c.style.width = `${size}px`;
    c.style.height = `${size}px`;
    const ctx = c.getContext('2d')!;
    let raf = 0;
    let key = '';
    const loop = () => {
      const s = useStore.getState();
      const k = `${s.ep}|${s.t}`;
      if (k !== key) {
        key = k;
        const e = Math.min(s.ep, res.E);
        const f = buildDeepFrame(res, s.ep, s.t);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawPolicyMap(ctx, policyMap(res, e), other ? policyMap(other, Math.min(s.ep, other.E)) : null, readTheme(), size, f.state);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [res, other]);
  return (
    <div className="map-wrap">
      <span className="axis-y" aria-hidden="true">
        spin θ̇
      </span>
      <div className="screen" style={{ width: 216 }}>
        <canvas ref={cv} role="img" aria-label="Policy map over pole angle and spin" />
      </div>
      <span className="axis-x" aria-hidden="true">
        ← tilted left · angle θ · tilted right →
      </span>
    </div>
  );
}

function NetworkCanvas({ res }: { res: DeepRunResult }) {
  const wrap = useRef<HTMLDivElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = cv.current;
    const w = wrap.current;
    if (!c || !w) return;
    const ctx = c.getContext('2d')!;
    let raf = 0;
    let key = '';
    const loop = () => {
      const s = useStore.getState();
      const W = Math.max(220, Math.floor(w.clientWidth));
      const H = 236;
      const k = `${s.ep}|${s.t}|${W}`;
      if (k !== key) {
        key = k;
        const dpr = Math.min(2, window.devicePixelRatio || 1);
        if (c.width !== W * dpr) {
          c.width = W * dpr;
          c.height = H * dpr;
          c.style.width = `${W}px`;
          c.style.height = `${H}px`;
        }
        const e = Math.min(s.ep, res.E);
        const f = buildDeepFrame(res, s.ep, s.t);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawNetwork(ctx, res, e, activationsFor(res, e, f.state), readTheme(), W, H);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [res]);
  return (
    <div ref={wrap} className="screen" style={{ width: '100%' }}>
      <canvas ref={cv} role="img" aria-label="The neural network's neurons and strongest connections" />
    </div>
  );
}
