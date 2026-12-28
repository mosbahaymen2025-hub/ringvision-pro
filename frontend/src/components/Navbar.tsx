import { Activity, BarChart3, CheckSquare, Download, Radio, Sliders, Upload } from 'lucide-react';
import { api } from '../api';
import { Capabilities, ViewTab } from '../types';

interface SessionItem {
  session_id: string;
  title: string;
  status: string;
  progress?: number;
  mode: string;
  has_front_video: boolean;
  has_back_video: boolean;
}

interface NavbarProps {
  activeTab: ViewTab;
  onTabChange: (tab: ViewTab) => void;
  sessionId: string;
  sessionTitle: string;
  sessions: SessionItem[];
  onSwitchSession: (sid: string) => void;
  mode: string;
  capabilities: Capabilities | null;
  verifiedPct: number;
  estimatedAccuracy: number;
  modelLabel?: string | null;
}

export function Navbar({
  activeTab,
  onTabChange,
  sessionId,
  sessionTitle,
  sessions,
  onSwitchSession,
  mode,
  capabilities,
  verifiedPct,
  estimatedAccuracy,
  modelLabel,
}: NavbarProps) {
  const tabs: { id: ViewTab; label: string; icon: typeof Activity }[] = [
    { id: 'setup', label: 'Setup Wizard', icon: Upload },
    { id: 'dashboard', label: 'Live Telemetry', icon: Activity },
    { id: 'review', label: 'QA Review', icon: CheckSquare },
    { id: 'tactical', label: 'Tactical & Heatmaps', icon: BarChart3 },
  ];

  return (
    <header className="sticky top-0 z-40 border-b border-slateborder bg-obsidian/95 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1600px] items-center justify-between gap-4 px-4">
        {/* Brand */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-redcorner to-bluecorner shadow-lg">
            <Radio className="h-4 w-4 text-white" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <span className="text-sm font-extrabold tracking-wider text-white uppercase">RingVision <span className="text-redcorner">Pro</span></span>
              <span
                className={`hidden rounded border px-1.5 py-0.5 font-mono text-[10px] font-bold sm:inline-block ${
                  sessionId === 'demo-sparring-01' || mode === 'demo'
                    ? 'border-clinch/50 bg-clinch/15 text-amber-300'
                    : 'border-landed/50 bg-landed/15 text-landed'
                }`}
              >
                {sessionId === 'demo-sparring-01' || mode === 'demo'
                  ? 'DEMO SESSION'
                  : `ACTIVE MATCH · LIVE CV (${(capabilities?.device || 'cpu').toUpperCase()})`}
              </span>
              {modelLabel && (
                <span
                  className="hidden rounded border border-slateborder bg-slatecard px-1.5 py-0.5 font-mono text-[10px] font-bold text-slate-300 lg:inline-block"
                  title="Active ML punch classifier"
                >
                  MODEL {modelLabel}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <span className="truncate text-[11px] text-slate-300 font-medium">{sessionTitle}</span>
              {sessions.length > 1 && (
                <select
                  value={sessionId}
                  onChange={(e) => onSwitchSession(e.target.value)}
                  className="max-w-[170px] rounded border border-slateborder bg-slatecard px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                  title="Switch analyzed session"
                >
                  {sessions.map((s) => (
                    <option key={s.session_id} value={s.session_id}>
                      {s.session_id === 'demo-sparring-01'
                        ? 'Demo Session'
                        : `${s.session_id} (${s.status === 'completed' ? s.mode : `${s.status} ${typeof s.progress === 'number' ? `${s.progress}%` : ''}`.trim()})`}
                    </option>
                  ))}
                </select>
              )}
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex items-center gap-1 rounded-lg border border-slateborder bg-slatecard p-1">
          {tabs.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                onClick={() => onTabChange(id)}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? 'bg-slate-800 text-white shadow-inner ring-1 ring-slate-600/60'
                    : 'text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span className="hidden md:inline">{label}</span>
              </button>
            );
          })}
        </nav>

        {/* Status & Export */}
        <div className="flex items-center gap-2">
          <div className="hidden items-center gap-2 rounded-md border border-slateborder bg-slatecard px-2.5 py-1 text-[11px] xl:flex">
            <Sliders className="h-3 w-3 text-landed" />
            <span className="text-slate-400">Est. Acc</span>
            <span className="font-mono font-bold text-landed tabular">{estimatedAccuracy}%</span>
            <span className="text-slate-600">|</span>
            <span className="text-slate-400">QA</span>
            <span className="font-mono text-slate-200 tabular">{verifiedPct}%</span>
          </div>

          <div className="group relative">
            <button className="flex items-center gap-1.5 rounded-md border border-slateborder bg-slatecard px-3 py-1.5 text-xs font-semibold text-slate-200 hover:border-slate-500">
              <Download className="h-3.5 w-3.5 text-landed" />
              Export
            </button>
            <div className="invisible absolute right-0 top-full mt-1 w-44 rounded-lg border border-slateborder bg-slatecard p-1 shadow-2xl opacity-0 transition group-hover:visible group-hover:opacity-100">
              <a
                href={api.exportUrl(sessionId, 'json')}
                download
                className="block rounded px-3 py-2 text-xs text-slate-200 hover:bg-slate-800"
              >
                Export Match JSON
              </a>
              <a
                href={api.exportUrl(sessionId, 'csv')}
                download
                className="block rounded px-3 py-2 text-xs text-slate-200 hover:bg-slate-800"
              >
                Export Event Log CSV
              </a>
              <a
                href={api.exportUrl(sessionId, 'report')}
                target="_blank"
                rel="noreferrer"
                className="block rounded px-3 py-2 text-xs text-landed hover:bg-slate-800"
              >
                Broadcast HTML Report
              </a>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
