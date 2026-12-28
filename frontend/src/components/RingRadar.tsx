import { useEffect, useRef } from 'react';
import { RingPosition } from '../types';

interface RingRadarProps {
  positions: RingPosition[];
  currentTime: number;
  size?: number;
  showHeatmap?: boolean;
  centerA?: number;
  centerB?: number;
}

export function RingRadar({ positions, currentTime, size = 220, showHeatmap = false, centerA = 50, centerB = 50 }: RingRadarProps) {
  const ref = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Mat background
    ctx.fillStyle = '#090e1a';
    ctx.fillRect(0, 0, size, size);

    const pad = 16;
    const inner = size - pad * 2;

    // Heatmap density grid
    if (showHeatmap && positions.length > 0) {
      const cells = 12;
      const cs = inner / cells;
      const gA = Array.from({ length: cells }, () => new Array(cells).fill(0));
      const gB = Array.from({ length: cells }, () => new Array(cells).fill(0));
      let maxV = 1;
      for (const p of positions) {
        const ax = Math.min(cells - 1, Math.max(0, Math.floor(p.a[0] * cells)));
        const ay = Math.min(cells - 1, Math.max(0, Math.floor(p.a[1] * cells)));
        const bx = Math.min(cells - 1, Math.max(0, Math.floor(p.b[0] * cells)));
        const by = Math.min(cells - 1, Math.max(0, Math.floor(p.b[1] * cells)));
        gA[ay][ax] += 1;
        gB[by][bx] += 1;
        maxV = Math.max(maxV, gA[ay][ax], gB[by][bx]);
      }
      for (let y = 0; y < cells; y++) {
        for (let x = 0; x < cells; x++) {
          const va = gA[y][x] / maxV;
          const vb = gB[y][x] / maxV;
          if (va > 0.08) {
            ctx.fillStyle = `rgba(255, 59, 79, ${va * 0.55})`;
            ctx.fillRect(pad + x * cs, pad + y * cs, cs, cs);
          }
          if (vb > 0.08) {
            ctx.fillStyle = `rgba(59, 130, 246, ${vb * 0.55})`;
            ctx.fillRect(pad + x * cs, pad + y * cs, cs, cs);
          }
        }
      }
    }

    // Ring borders & center zone
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 2;
    ctx.strokeRect(pad, pad, inner, inner);

    ctx.strokeStyle = 'rgba(148,163,184,0.18)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, inner * 0.24, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Corner triangles
    ctx.fillStyle = '#ff3b4f';
    ctx.beginPath(); ctx.moveTo(pad, pad); ctx.lineTo(pad + 14, pad); ctx.lineTo(pad, pad + 14); ctx.fill();
    ctx.fillStyle = '#3b82f6';
    ctx.beginPath(); ctx.moveTo(size - pad, size - pad); ctx.lineTo(size - pad - 14, size - pad); ctx.lineTo(size - pad, size - pad - 14); ctx.fill();

    // Recent trajectory trail (last 4 seconds)
    const recent = positions.filter((p) => p.t <= currentTime && p.t >= currentTime - 4);
    if (recent.length > 1) {
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = 'rgba(255,59,79,0.5)';
      ctx.beginPath();
      recent.forEach((p, i) => {
        const x = pad + p.a[0] * inner;
        const y = pad + p.a[1] * inner;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      ctx.strokeStyle = 'rgba(59,130,246,0.5)';
      ctx.beginPath();
      recent.forEach((p, i) => {
        const x = pad + p.b[0] * inner;
        const y = pad + p.b[1] * inner;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Current fighter markers
    const cur = positions.find((p) => p.t >= currentTime) || positions[positions.length - 1];
    if (cur) {
      const ax = pad + cur.a[0] * inner;
      const ay = pad + cur.a[1] * inner;
      const bx = pad + cur.b[0] * inner;
      const by = pad + cur.b[1] * inner;

      // Range connector
      ctx.beginPath();
      ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
      ctx.strokeStyle = cur.state === 'clinch' ? '#f59e0b' : cur.state === 'in_range' ? '#00e676' : '#64748b';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Red fighter dot
      ctx.beginPath(); ctx.arc(ax, ay, 6, 0, Math.PI * 2);
      ctx.fillStyle = '#ff3b4f'; ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();

      // Blue fighter dot
      ctx.beginPath(); ctx.arc(bx, by, 6, 0, Math.PI * 2);
      ctx.fillStyle = '#3b82f6'; ctx.fill();
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
    }
  }, [positions, currentTime, size, showHeatmap]);

  return (
    <div className="flex flex-col items-center gap-2">
      <canvas ref={ref} style={{ width: size, height: size }} className="rounded-lg border border-slateborder" />
      <div className="flex w-full items-center justify-between px-1 font-mono text-[10px]">
        <span className="text-redcorner">RED CTRL {centerA}%</span>
        <span className="text-slate-500">2D HOMOGRAPHY</span>
        <span className="text-bluecorner">BLUE CTRL {centerB}%</span>
      </div>
    </div>
  );
}
