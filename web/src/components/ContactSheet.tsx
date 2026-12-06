import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router';
import { API_BASE } from '../api/client';
import type { Explorer, ExplorerRecord } from '../api/types';
import { pct } from '../lib/format';

export type Outcome = 'correct' | 'abstained' | 'wrong';
export const outcomeOf = (r: ExplorerRecord): Outcome => (!r.accepted ? 'abstained' : r.correct ? 'correct' : 'wrong');

const TILE = 48;
const COLS = 24;
const OUTCOME_LABEL: Record<Outcome, string> = {
  correct: 'Answered, correct',
  abstained: 'Abstained → human',
  wrong: 'Answered, wrong',
};

/**
 * Every held-out slice as one contact sheet (a single sprite image from /explorer/atlas.png). Wrong answers get a
 * red frame, abstentions an amber one; filters dim everything else. Hover for a loupe, click to inspect.
 */
export function ContactSheet({ explorer }: { explorer: Explorer }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [atlas, setAtlas] = useState<HTMLImageElement | null>(null);
  const [filter, setFilter] = useState<Outcome | 'all'>('all');
  const [hover, setHover] = useState<{ r: ExplorerRecord; x: number; y: number } | null>(null);
  const navigate = useNavigate();
  const recs = explorer.records;
  const rows = Math.ceil(recs.length / COLS);
  const counts = useMemo(() => {
    const c: Record<Outcome, number> = { correct: 0, abstained: 0, wrong: 0 };
    recs.forEach((r) => c[outcomeOf(r)]++);
    return c;
  }, [recs]);

  useEffect(() => {
    const img = new Image();
    img.onload = () => setAtlas(img);
    img.src = `${API_BASE}/explorer/atlas.png?v=${explorer.model.sha256.slice(0, 8)}`;
  }, [explorer.model.sha256]);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx) return;
    const W = COLS * TILE;
    const H = rows * TILE;
    ctx.clearRect(0, 0, W, H);
    if (atlas) ctx.drawImage(atlas, 0, 0);
    recs.forEach((r, i) => {
      const x = (i % COLS) * TILE;
      const y = Math.floor(i / COLS) * TILE;
      const o = outcomeOf(r);
      if (!atlas) {
        ctx.fillStyle = '#1b1b19';
        ctx.fillRect(x + 1, y + 1, TILE - 2, TILE - 2);
      }
      if (filter !== 'all' && o !== filter) {
        ctx.fillStyle = 'rgba(10,10,9,0.82)';
        ctx.fillRect(x, y, TILE, TILE);
        return;
      }
      if (o !== 'correct') {
        ctx.strokeStyle = o === 'wrong' ? '#ff6b5e' : '#ffb547';
        ctx.lineWidth = 2.5;
        ctx.strokeRect(x + 1.5, y + 1.5, TILE - 3, TILE - 3);
      }
      // hairline gutter, like cut film
      ctx.strokeStyle = 'rgba(0,0,0,0.9)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x + 0.5, y + 0.5, TILE - 1, TILE - 1);
    });
  }, [atlas, recs, rows, filter]);

  const at = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const col = Math.floor(((e.clientX - rect.left) / rect.width) * COLS);
    const row = Math.floor(((e.clientY - rect.top) / rect.height) * rows);
    const i = row * COLS + col;
    return { r: recs[i], x: e.clientX - rect.left, y: e.clientY - rect.top, w: rect.width };
  };

  const errors = counts.wrong + recs.filter((r) => !r.accepted && !r.correct).length;
  const caught = recs.filter((r) => !r.accepted && !r.correct).length;

  return (
    <div className="sheet">
      <div className="sheet__bar" role="toolbar" aria-label="Filter slices by outcome">
        <button type="button" className="chip" aria-pressed={filter === 'all'} onClick={() => setFilter('all')}>
          All <span className="num">{recs.length}</span>
        </button>
        {(Object.keys(OUTCOME_LABEL) as Outcome[]).map((o) => (
          <button key={o} type="button" className={`chip chip--out-${o}`} aria-pressed={filter === o} onClick={() => setFilter(filter === o ? 'all' : o)}>
            <i aria-hidden="true" />
            {OUTCOME_LABEL[o]} <span className="num">{counts[o]}</span>
          </button>
        ))}
      </div>
      <div className="sheet__frame">
        <canvas
          ref={canvasRef}
          width={COLS * TILE}
          height={rows * TILE}
          role="img"
          aria-label={`${recs.length} held-out test slices: ${counts.correct} answered correctly, ${counts.abstained} abstained, ${counts.wrong} answered wrongly. Of ${errors} slices where the top class is wrong, ${caught} were abstained on.`}
          onMouseMove={(e) => {
            const h = at(e);
            setHover(h.r ? { r: h.r, x: h.x, y: h.y } : null);
          }}
          onMouseLeave={() => setHover(null)}
          onClick={(e) => {
            const h = at(e);
            if (h.r) navigate(`/explorer?slice=${h.r.id}`);
          }}
        />
        {hover && (
          <div className="loupe" style={{ left: hover.x, top: hover.y }} aria-hidden="true">
            <img src={`${API_BASE}/explorer/${hover.r.id}/image.png?v=${explorer.model.sha256.slice(0, 8)}`} alt="" width={168} height={168} />
            <div className="loupe__meta">
              <b>#{hover.r.id}</b> · {hover.r.patient}
              <br />
              truth {hover.r.truth}
              <br />
              {hover.r.accepted ? `said ${hover.r.pred} · ${pct(hover.r.confidence)}` : `abstained · {${hover.r.conformal_set.join(', ')}}`}
              <br />
              <span className={`loupe__out loupe__out--${outcomeOf(hover.r)}`}>{OUTCOME_LABEL[outcomeOf(hover.r)]}</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
