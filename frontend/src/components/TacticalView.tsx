import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { FighterStats, SessionResults } from '../types';
import { RingRadar } from './RingRadar';

interface TacticalViewProps {
  results: SessionResults;
  currentTime: number;
  onJumpToTime: (t: number) => void;
}

function SilhouetteHeatmap({ stats, accent }: { stats: FighterStats; accent: string }) {
  const z = stats.zone_counts;
  return (
    <div className="flex flex-col items-center rounded-xl border border-slateborder bg-obsidian/70 p-3">
      <div className="mb-1 text-[11px] font-bold uppercase tracking-wider" style={{ color: accent }}>
        {stats.name} Landed Map
      </div>
      <svg viewBox="0 0 200 220" className="h-52 w-48">
        {/* Stylized Head & Torso target silhouette */}
        <ellipse cx="100" cy="44" rx="28" ry="34" fill="#111827" stroke="#334155" strokeWidth="2" />
        <path
          d="M54 90 Q100 76 146 90 L152 178 Q100 190 48 178 Z"
          fill="#111827"
          stroke="#334155"
          strokeWidth="2"
        />
        {/* Anatomical zone dividers */}
        <line x1="72" y1="44" x2="128" y2="44" stroke="#1e293b" strokeDasharray="3 3" />
        <line x1="100" y1="84" x2="100" y2="182" stroke="#1e293b" strokeDasharray="3 3" />

        {/* Heat dots from exact landed placements */}
        {stats.placement_points.map((pt, i) => (
          <circle
            key={i}
            cx={pt.x * 200}
            cy={pt.y * 235}
            r="9"
            fill={accent}
            fillOpacity="0.28"
          />
        ))}
        {stats.placement_points.map((pt, i) => (
          <circle key={`c-${i}`} cx={pt.x * 200} cy={pt.y * 235} r="2.8" fill={accent} fillOpacity="0.95" />
        ))}
      </svg>
      <div className="grid w-full grid-cols-2 gap-1 font-mono text-[10px] text-slate-400">
        <span>Chin: <strong className="text-white">{z.chin || 0}</strong></span>
        <span>Temples: <strong className="text-white">{(z.left_temple || 0) + (z.right_temple || 0)}</strong></span>
        <span>Ribs: <strong className="text-white">{(z.left_ribs || 0) + (z.right_ribs || 0)}</strong></span>
        <span>Body Ctr: <strong className="text-white">{z.solar_plexus || 0}</strong></span>
      </div>
    </div>
  );
}

export function TacticalView({ results, currentTime, onJumpToTime }: TacticalViewProps) {
  const { summary } = results;

  return (
    <div className="space-y-4">
      {/* Row 1: Ring Control Heatmap + Anatomical Punch Placement Heatmaps */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="flex flex-col items-center rounded-xl border border-slateborder bg-slatecard p-4 lg:col-span-4">
          <h3 className="mb-2 w-full text-xs font-bold uppercase tracking-wider text-white">Ring Control Density Heatmap</h3>
          <RingRadar
            positions={results.ring_positions}
            currentTime={currentTime}
            size={248}
            showHeatmap
            centerA={summary.fighters.A.center_control_pct}
            centerB={summary.fighters.B.center_control_pct}
          />
          <p className="mt-2 text-center text-[11px] text-slate-400">
            Projected via 4-corner floor homography (`cv2.findHomography` / DLT). Red controls center {summary.fighters.A.center_control_pct}%.
          </p>
        </div>

        <div className="rounded-xl border border-slateborder bg-slatecard p-4 lg:col-span-8">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-white">Punch Placement Silhouette Heatmaps</h3>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <SilhouetteHeatmap stats={summary.fighters.A} accent="#ff3b4f" />
            <SilhouetteHeatmap stats={summary.fighters.B} accent="#3b82f6" />
          </div>
        </div>
      </div>

      {/* Row 2: Round-by-Round Comparison + Cumulative Momentum */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slateborder bg-slatecard p-4">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-white">Round-by-Round Volume & Accuracy Decay</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary.rounds}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="round" tickFormatter={(v) => `R${v}`} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#06090f', borderColor: '#334155', fontSize: 12 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="a_landed" name={`${results.fighters_meta.A.name} Landed`} fill="#ff3b4f" radius={[3, 3, 0, 0]} />
                <Bar dataKey="b_landed" name={`${results.fighters_meta.B.name} Landed`} fill="#3b82f6" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slateborder bg-slatecard p-4">
          <h3 className="mb-3 text-xs font-bold uppercase tracking-wider text-white">Momentum Curve (Net Landed Lead: Red − Blue)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={summary.output_bins}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="label" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                <Tooltip contentStyle={{ backgroundColor: '#06090f', borderColor: '#334155', fontSize: 12 }} />
                <Area type="monotone" dataKey="momentum" name="Net Lead" stroke="#00e676" fill="#00e676" fillOpacity={0.18} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Row 3: Exchange-by-Exchange Breakdown */}
      <div className="rounded-xl border border-slateborder bg-slatecard p-4">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-xs font-bold uppercase tracking-wider text-white">Exchange-by-Exchange Breakdown</h3>
          <span className="font-mono text-[10px] text-slate-400">{summary.exchanges.length} multi-shot exchanges detected</span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead className="border-b border-slateborder text-[10px] uppercase text-slate-400">
              <tr>
                <th className="py-2 pr-4">#</th>
                <th className="py-2 pr-4">Window</th>
                <th className="py-2 pr-4">Shots</th>
                <th className="py-2 pr-4">Initiated</th>
                <th className="py-2 pr-4">First Landed</th>
                <th className="py-2 pr-4">Counter By</th>
                <th className="py-2 pr-4">Score (R-B)</th>
                <th className="py-2 pr-4">Winner</th>
                <th className="py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slateborder/50">
              {summary.exchanges.map((ex) => (
                <tr key={ex.id} className="hover:bg-slate-900/60">
                  <td className="py-2 pr-4 text-slate-400">{ex.index}</td>
                  <td className="py-2 pr-4 tabular text-slate-200">{ex.start.toFixed(1)}s – {ex.end.toFixed(1)}s</td>
                  <td className="py-2 pr-4">{ex.shots}</td>
                  <td className={`py-2 pr-4 font-bold ${ex.initiator === 'A' ? 'text-redcorner' : 'text-bluecorner'}`}>
                    {ex.initiator === 'A' ? 'RED' : 'BLUE'}
                  </td>
                  <td className="py-2 pr-4 text-slate-300">
                    {ex.first_landed_by ? (ex.first_landed_by === 'A' ? 'RED' : 'BLUE') : '—'}
                  </td>
                  <td className="py-2 pr-4 text-landed">
                    {ex.counter_by ? (ex.counter_by === 'A' ? 'RED' : 'BLUE') : '—'}
                  </td>
                  <td className="py-2 pr-4 tabular">{ex.a_landed} – {ex.b_landed}</td>
                  <td className={`py-2 pr-4 font-bold ${ex.winner === 'A' ? 'text-redcorner' : ex.winner === 'B' ? 'text-bluecorner' : 'text-slate-400'}`}>
                    {ex.winner === 'A' ? 'RED' : ex.winner === 'B' ? 'BLUE' : 'EVEN'}
                  </td>
                  <td className="py-2">
                    <button
                      onClick={() => onJumpToTime(ex.start)}
                      className="rounded border border-slateborder bg-obsidian px-2 py-0.5 text-[10px] text-slate-200 hover:border-landed hover:text-landed"
                    >
                      Inspect
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
