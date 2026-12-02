import { getLevel } from '../core/envs/presets';
import { useStore } from '../state/store';

/** Plain-language explanation of the current level: what it is, what sets it apart, how to play it. */
export function LevelInfo() {
  const levelId = useStore((s) => s.levelId);
  const level = getLevel(levelId);
  return (
    <section className="panel level-info" aria-labelledby="level-info-title">
      <h2 className="section-title" id="level-info-title">
        About this level <span className="tag">{level.name}</span>
      </h2>
      <div className="level-info-grid">
        <div>
          <h3>What happens here</h3>
          <p>{level.about}</p>
        </div>
        <div>
          <h3>What makes it different</h3>
          <p>{level.special}</p>
        </div>
        <div>
          <h3>How to play it</h3>
          <ol>
            {level.howTo.map((h) => (
              <li key={h}>{h}</li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}
