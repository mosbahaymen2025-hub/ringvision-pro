import { OverlayToggles, PunchEvent, RingPosition } from '../types';

/**
 * Draw either the broadcast-grade simulated dual-camera sparring feed OR the transparent
 * CV telemetry overlay layer (skeletons, hitboxes, glove trails, ReID boxes, impact flashes)
 * aligned to the exact playhead timestamp `t`.
 */
export function renderCameraView(
  ctx: CanvasRenderingContext2D,
  w: number,
  h: number,
  cam: 'front' | 'back',
  t: number,
  pos: RingPosition | undefined,
  events: PunchEvent[],
  overlays: OverlayToggles,
  drawBackgroundScene: boolean,
  shirtA = '#e11d48',
  shirtB = '#2563eb'
): void {
  ctx.clearRect(0, 0, w, h);

  const ax = pos ? pos.a[0] : 0.42;
  const ay = pos ? pos.a[1] : 0.5;
  const bx = pos ? pos.b[0] : 0.58;
  const by = pos ? pos.b[1] : 0.5;

  // Map calibrated top-down ring (0..1) into opposite camera perspective views
  const mapToCam = (rx: number, ry: number) => {
    const mx = cam === 'front' ? rx : 1 - rx;
    const my = cam === 'front' ? ry : 1 - ry;
    const depth = 0.72 + my * 0.42;
    const sx = w * (0.14 + mx * 0.72);
    const sy = h * (0.52 + my * 0.36);
    return { x: sx, y: sy, scale: depth };
  };

  if (drawBackgroundScene) {
    // Deep broadcast arena backdrop + overhead spotlight cones
    const bg = ctx.createLinearGradient(0, 0, 0, h);
    bg.addColorStop(0, '#070b14');
    bg.addColorStop(0.55, '#0f172a');
    bg.addColorStop(1, '#090e1a');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle overhead spotlights
    const spot = ctx.createRadialGradient(w * 0.5, h * 0.08, 10, w * 0.5, h * 0.45, w * 0.65);
    spot.addColorStop(0, 'rgba(148, 163, 184, 0.18)');
    spot.addColorStop(1, 'rgba(6, 9, 15, 0)');
    ctx.fillStyle = spot;
    ctx.fillRect(0, 0, w, h);

    // Perspective boxing ring canvas
    ctx.beginPath();
    ctx.moveTo(w * 0.19, h * 0.5);
    ctx.lineTo(w * 0.81, h * 0.5);
    ctx.lineTo(w * 0.96, h * 0.92);
    ctx.lineTo(w * 0.04, h * 0.92);
    ctx.closePath();
    const mat = ctx.createLinearGradient(0, h * 0.5, 0, h * 0.92);
    mat.addColorStop(0, '#131d31');
    mat.addColorStop(1, '#1b2842');
    ctx.fillStyle = mat;
    ctx.fill();
    ctx.strokeStyle = 'rgba(148,163,184,0.22)';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Center logo ring circle
    ctx.beginPath();
    ctx.ellipse(w * 0.5, h * 0.70, w * 0.11, h * 0.045, 0, 0, Math.PI * 2);
    ctx.strokeStyle = 'rgba(255,59,79,0.22)';
    ctx.lineWidth = 2;
    ctx.stroke();

    // Ring posts & ropes
    const ropeY = [0.24, 0.32, 0.40, 0.48];
    ropeY.forEach((ry, idx) => {
      ctx.beginPath();
      ctx.moveTo(w * 0.04, h * (ry + 0.04));
      ctx.lineTo(w * 0.19, h * ry);
      ctx.lineTo(w * 0.81, h * ry);
      ctx.lineTo(w * 0.96, h * (ry + 0.04));
      ctx.strokeStyle = idx === 0 ? 'rgba(255,59,79,0.45)' : idx === 3 ? 'rgba(59,130,246,0.45)' : 'rgba(226,232,240,0.28)';
      ctx.lineWidth = 1.8;
      ctx.stroke();
    });
    // Corner pads
    const leftCorner = cam === 'front' ? '#ef4444' : '#3b82f6';
    const rightCorner = cam === 'front' ? '#3b82f6' : '#ef4444';
    ctx.fillStyle = leftCorner;
    ctx.fillRect(w * 0.18, h * 0.22, 10, h * 0.29);
    ctx.fillStyle = rightCorner;
    ctx.fillRect(w * 0.81 - 10, h * 0.22, 10, h * 0.29);
  }

  // Active punch event within ±0.26s window for animated extension & impact flash
  const activeEv = events.find((e) => !e.deleted && Math.abs(e.timestamp - t) < 0.24);
  const punchProgress = activeEv ? Math.max(0, 1 - Math.abs(activeEv.timestamp - t) / 0.24) : 0;

  const pA = mapToCam(ax, ay);
  const pB = mapToCam(bx, by);
  const drawOrder = pA.y <= pB.y
    ? [{ id: 'A' as const, p: pA, opp: pB, color: shirtA, label: 'A · RED' }, { id: 'B' as const, p: pB, opp: pA, color: shirtB, label: 'B · BLUE' }]
    : [{ id: 'B' as const, p: pB, opp: pA, color: shirtB, label: 'B · BLUE' }, { id: 'A' as const, p: pA, opp: pB, color: shirtA, label: 'A · RED' }];

  for (const f of drawOrder) {
    const sc = f.p.scale;
    const bh = h * 0.44 * sc;
    const bw = bh * 0.42;
    const dir = f.opp.x >= f.p.x ? 1 : -1;
    const isPunching = activeEv && activeEv.fighter_id === f.id;
    const isHit = activeEv && activeEv.landed && activeEv.fighter_id !== f.id && punchProgress > 0.52;
    const headSnap = isHit && activeEv.target_zone === 'head' ? -dir * 8 * punchProgress : 0;

    // Ground contact shadow
    if (drawBackgroundScene) {
      ctx.beginPath();
      ctx.ellipse(f.p.x, f.p.y, bw * 0.45, 7 * sc, 0, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(0,0,0,0.45)';
      ctx.fill();
    }

    // Joint coordinates (normalized to fighter feet)
    const hipY = f.p.y - bh * 0.46;
    const shY = f.p.y - bh * 0.78;
    const headY = f.p.y - bh * 0.90;
    const headX = f.p.x + headSnap;
    const leadBob = Math.sin(t * 7 + (f.id === 'A' ? 0 : 1.5)) * 3 * sc;

    // Extend active punch wrist toward opponent head or body hitbox
    let leadWristX = f.p.x + dir * bw * 0.34;
    let leadWristY = shY + bh * 0.08 + leadBob;
    let rearWristX = f.p.x + dir * bw * 0.14;
    let rearWristY = shY + bh * 0.14 - leadBob;

    if (isPunching && activeEv) {
      const targetY = activeEv.target_zone === 'head' ? f.opp.y - h * 0.44 * f.opp.scale * 0.89 : f.opp.y - h * 0.44 * f.opp.scale * 0.58;
      const reach = Math.min(Math.abs(f.opp.x - f.p.x) * 0.9, bw * 1.65);
      const tx = f.p.x + dir * reach;
      const arcY = activeEv.punch_type === 'uppercut' ? (1 - punchProgress) * 28 : activeEv.punch_type === 'hook' ? -Math.sin(punchProgress * Math.PI) * 14 : 0;
      const px = leadWristX + (tx - leadWristX) * punchProgress;
      const py = leadWristY + (targetY - leadWristY) * punchProgress + arcY;
      if (activeEv.hand === 'left') {
        leadWristX = px;
        leadWristY = py;
      } else {
        rearWristX = px;
        rearWristY = py;
      }
    }

    const ls = { x: f.p.x - dir * bw * 0.16, y: shY };
    const rs = { x: f.p.x + dir * bw * 0.16, y: shY };
    const lh = { x: f.p.x - dir * bw * 0.12, y: hipY };
    const rh = { x: f.p.x + dir * bw * 0.12, y: hipY };
    const la = { x: f.p.x - dir * bw * 0.18, y: f.p.y };
    const ra = { x: f.p.x + dir * bw * 0.18, y: f.p.y };
    const le = { x: (ls.x + leadWristX) * 0.5 - dir * 8 * sc, y: (ls.y + leadWristY) * 0.5 + 10 * sc };
    const re = { x: (rs.x + rearWristX) * 0.5 + dir * 4 * sc, y: (rs.y + rearWristY) * 0.5 + 10 * sc };

    // Draw stylized boxer silhouette in demo mode
    if (drawBackgroundScene) {
      // Shorts / legs
      ctx.strokeStyle = '#1e293b';
      ctx.lineWidth = 11 * sc;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(lh.x, lh.y); ctx.lineTo(la.x, la.y - 4);
      ctx.moveTo(rh.x, rh.y); ctx.lineTo(ra.x, ra.y - 4);
      ctx.stroke();

      // Jersey / torso
      ctx.fillStyle = f.color;
      ctx.globalAlpha = 0.88;
      ctx.beginPath();
      ctx.roundRect(f.p.x - bw * 0.24, shY - 2, bw * 0.48, hipY - shY + 6, 8 * sc);
      ctx.fill();
      ctx.globalAlpha = 1;

      // Head
      ctx.beginPath();
      ctx.arc(headX, headY, 13 * sc, 0, Math.PI * 2);
      ctx.fillStyle = '#cbd5e1';
      ctx.fill();

      // Arms
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 6 * sc;
      ctx.beginPath();
      ctx.moveTo(ls.x, ls.y); ctx.lineTo(le.x, le.y); ctx.lineTo(leadWristX, leadWristY);
      ctx.moveTo(rs.x, rs.y); ctx.lineTo(re.x, re.y); ctx.lineTo(rearWristX, rearWristY);
      ctx.stroke();

      // Padded boxing gloves
      ctx.fillStyle = f.id === 'A' ? '#ff3b4f' : '#3b82f6';
      ctx.beginPath(); ctx.arc(leadWristX, leadWristY, 8 * sc, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.arc(rearWristX, rearWristY, 8 * sc, 0, Math.PI * 2); ctx.fill();
    }

    // Glove Trail Overlay
    if (overlays.gloveTrails && isPunching && activeEv) {
      const gx = activeEv.hand === 'left' ? leadWristX : rearWristX;
      const gy = activeEv.hand === 'left' ? leadWristY : rearWristY;
      const sx = f.p.x + dir * bw * 0.12;
      const sy = shY + bh * 0.1;
      const grad = ctx.createLinearGradient(sx, sy, gx, gy);
      grad.addColorStop(0, 'rgba(255,255,255,0)');
      grad.addColorStop(1, f.id === 'A' ? 'rgba(255,59,79,0.95)' : 'rgba(59,130,246,0.95)');
      ctx.strokeStyle = grad;
      ctx.lineWidth = 6 * sc;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.quadraticCurveTo((sx + gx) * 0.5, Math.min(sy, gy) - (activeEv.punch_type === 'hook' ? 18 : 4), gx, gy);
      ctx.stroke();
    }

    // Skeleton Overlay
    if (overlays.skeleton) {
      const boneColor = f.id === 'A' ? '#ff6b7a' : '#60a5fa';
      ctx.strokeStyle = boneColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ls.x, ls.y); ctx.lineTo(rs.x, rs.y);
      ctx.lineTo(rh.x, rh.y); ctx.lineTo(lh.x, lh.y); ctx.closePath();
      ctx.moveTo(ls.x, ls.y); ctx.lineTo(le.x, le.y); ctx.lineTo(leadWristX, leadWristY);
      ctx.moveTo(rs.x, rs.y); ctx.lineTo(re.x, re.y); ctx.lineTo(rearWristX, rearWristY);
      ctx.moveTo(lh.x, lh.y); ctx.lineTo(la.x, la.y);
      ctx.moveTo(rh.x, rh.y); ctx.lineTo(ra.x, ra.y);
      ctx.stroke();
      ctx.fillStyle = '#00e676';
      [[headX, headY], [ls.x, ls.y], [rs.x, rs.y], [le.x, le.y], [re.x, re.y], [leadWristX, leadWristY], [rearWristX, rearWristY], [lh.x, lh.y], [rh.x, rh.y]].forEach(([x, y]) => {
        ctx.beginPath(); ctx.arc(x, y, 2.8, 0, Math.PI * 2); ctx.fill();
      });
    }

    // Hitboxes Overlay
    if (overlays.hitboxes) {
      ctx.setLineDash([4, 3]);
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = isHit && activeEv?.target_zone === 'head' ? '#00e676' : 'rgba(248,250,252,0.55)';
      ctx.strokeRect(headX - 18 * sc, headY - 18 * sc, 36 * sc, 36 * sc);
      ctx.strokeStyle = isHit && activeEv?.target_zone === 'body' ? '#00e676' : 'rgba(148,163,184,0.45)';
      ctx.strokeRect(f.p.x - bw * 0.27, shY, bw * 0.54, hipY - shY + 6);
      ctx.setLineDash([]);
    }

    // Anti-swap ReID Box Overlay
    if (overlays.reidBoxes) {
      ctx.strokeStyle = f.id === 'A' ? '#ff3b4f' : '#3b82f6';
      ctx.lineWidth = 1.5;
      const bx1 = f.p.x - bw * 0.48;
      const by1 = headY - 22 * sc;
      const boxW = bw * 0.96;
      const boxH = f.p.y - by1 + 6;
      ctx.strokeRect(bx1, by1, boxW, boxH);
      ctx.fillStyle = f.id === 'A' ? 'rgba(255,59,79,0.88)' : 'rgba(59,130,246,0.88)';
      ctx.fillRect(bx1, by1 - 16, 78, 16);
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 10px JetBrains Mono, monospace';
      ctx.fillText(`ID:${f.id} ReID 98%`, bx1 + 4, by1 - 4);
    }

    // Impact Flash Ring
    if (isHit && activeEv) {
      const ix = activeEv.target_zone === 'head' ? headX : f.p.x;
      const iy = activeEv.target_zone === 'head' ? headY : (shY + hipY) * 0.5;
      ctx.beginPath();
      ctx.arc(ix, iy, (1 - punchProgress) * 42 + 12, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(0, 230, 118, ${punchProgress * 0.95})`;
      ctx.lineWidth = 3;
      ctx.stroke();
    }
  }

  // Occlusion Fallback / Physics HUD Banner inside canvas
  if (overlays.physicsHud && activeEv) {
    const isOccluded = activeEv.occlusion_recovered && activeEv.view_source !== cam && activeEv.view_source !== 'fused';
    ctx.fillStyle = 'rgba(6, 9, 15, 0.82)';
    ctx.fillRect(10, h - 42, 268, 32);
    ctx.strokeStyle = activeEv.landed ? '#00e676' : '#64748b';
    ctx.lineWidth = 1;
    ctx.strokeRect(10, h - 42, 268, 32);
    ctx.fillStyle = activeEv.landed ? '#00e676' : '#cbd5e1';
    ctx.font = 'bold 11px JetBrains Mono, monospace';
    ctx.fillText(
      `${activeEv.fighter_id === 'A' ? 'RED' : 'BLUE'} ${activeEv.punch_type.toUpperCase()} · ${activeEv.landed ? 'LANDED' : 'MISS'} · ${activeEv.target_zone.toUpperCase()}`,
      18,
      h - 22
    );
    if (isOccluded) {
      ctx.fillStyle = 'rgba(245, 158, 11, 0.92)';
      ctx.fillRect(w - 228, 10, 218, 22);
      ctx.fillStyle = '#06090f';
      ctx.font = 'bold 10px JetBrains Mono, monospace';
      ctx.fillText(`OCCLUDED → FALLBACK ${activeEv.view_source.toUpperCase()}`, w - 220, 25);
    }
  }
}
