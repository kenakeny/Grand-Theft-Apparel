import { analyzeCatalogTokens, getEditorRank } from "../lib/telemetry";

function LatencyPulseCard({ runs }) {
  const hasRuns = runs.length > 0;
  const series = runs.slice(-10);

  if (!hasRuns) {
    return (
      <article className="telemetry-card" aria-labelledby="telemetry-latency-title">
        <div className="panel-head">
          <h3 id="telemetry-latency-title">Latency pulse</h3>
          <span className="telemetry-pill tabular">0 runs</span>
        </div>

        <div className="pulse-empty">
          <p className="empty-state-title">Run an inference to chart latency</p>
          <p className="empty-state-sub">
            Each live caption, duel, and batch run plots its response time here.
          </p>
        </div>

        <dl className="metric-trio tabular">
          <div>
            <dt>Min</dt>
            <dd>—</dd>
          </div>
          <div>
            <dt>Avg</dt>
            <dd>—</dd>
          </div>
          <div>
            <dt>Latest</dt>
            <dd>—</dd>
          </div>
        </dl>
      </article>
    );
  }

  const values = series.map((entry) => entry.ms);
  const minMs = Math.min(...values);
  const avgMs = values.reduce((a, b) => a + b, 0) / values.length;
  const lastMs = values[values.length - 1];
  const maxMs = Math.max(...values, 1);

  const width = 280;
  const height = 84;
  const padX = 8;
  const barGap = 6;
  const count = series.length;
  const barWidth = Math.max(12, Math.floor((width - padX * 2 - barGap * (count - 1)) / count));

  const points = series
    .map((entry, idx) => {
      const x = padX + idx * (barWidth + barGap) + barWidth / 2;
      const y = height - 12 - Math.round((entry.ms / maxMs) * (height - 26));
      return `${x},${y}`;
    })
    .join(" ");

  return (
    <article className="telemetry-card" aria-labelledby="telemetry-latency-title">
      <div className="panel-head">
        <h3 id="telemetry-latency-title">Latency pulse</h3>
        <span className="telemetry-pill tabular">
          {runs.length} {runs.length === 1 ? "run" : "runs"}
        </span>
      </div>

      <svg
        className="pulse-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Latency sparkline across ${series.length} runs, average ${avgMs.toFixed(1)} milliseconds`}
      >
        {series.map((entry, idx) => {
          const x = padX + idx * (barWidth + barGap);
          const barH = Math.max(8, Math.round((entry.ms / maxMs) * (height - 26)));
          const y = height - 10 - barH;
          const isLatest = idx === series.length - 1;
          return (
            <rect
              key={`${entry.label}-${idx}`}
              x={x}
              y={y}
              width={barWidth}
              height={barH}
              rx="3"
              fill={isLatest ? "#F48FB1" : "#C5B4F0"}
            >
              <title>{`${entry.model}: ${entry.ms.toFixed(1)} ms`}</title>
            </rect>
          );
        })}
        <polyline
          fill="none"
          stroke="#1E152A"
          strokeWidth="1.75"
          strokeLinecap="round"
          strokeLinejoin="round"
          points={points}
        />
      </svg>

      <dl className="metric-trio tabular">
        <div>
          <dt>Min</dt>
          <dd>{minMs.toFixed(1)} ms</dd>
        </div>
        <div>
          <dt>Avg</dt>
          <dd>{avgMs.toFixed(1)} ms</dd>
        </div>
        <div>
          <dt>Latest</dt>
          <dd>{lastMs.toFixed(1)} ms</dd>
        </div>
      </dl>
    </article>
  );
}

function CatalogSignalCard({ attributes, activeCaption }) {
  const analysis = analyzeCatalogTokens(attributes, activeCaption);
  const radius = 30;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - analysis.coveragePct / 100);

  return (
    <article className="telemetry-card" aria-labelledby="telemetry-signal-title">
      <div className="panel-head">
        <h3 id="telemetry-signal-title">Catalog signal</h3>
        <span className="telemetry-pill tabular">
          {analysis.filledCount}/{analysis.totalFields} fields
        </span>
      </div>

      <div className="signal-body">
        <svg
          className="ring-svg"
          viewBox="0 0 80 80"
          role="img"
          aria-label={`Catalog coverage ${analysis.coveragePct} percent`}
        >
          <circle cx="40" cy="40" r={radius} fill="none" stroke="#EFE7F2" strokeWidth="7" />
          <circle
            cx="40"
            cy="40"
            r={radius}
            fill="none"
            stroke="#86D9C4"
            strokeWidth="7"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            transform="rotate(-90 40 40)"
          />
          <text x="40" y="44" textAnchor="middle" className="ring-text">
            {analysis.coveragePct}%
          </text>
        </svg>

        <div className="signal-details">
          <p className="signal-summary tabular">
            {activeCaption
              ? `${analysis.matchedCount} of ${analysis.filledCount} active tags echoed in proof`
              : `${analysis.filledCount} of ${analysis.totalFields} catalog fields populated`}
          </p>
          <div className="signal-chips">
            {analysis.tokens.length > 0 ? (
              analysis.tokens.map((token) => (
                <span
                  key={token.name}
                  className={`signal-chip${token.matched ? " is-hit" : ""}`}
                >
                  {token.value}
                </span>
              ))
            ) : (
              <span className="signal-empty">Add catalog fields above to track coverage.</span>
            )}
          </div>
        </div>
      </div>
    </article>
  );
}

function EditorialScoreboardCard({ xp, streak, leaderboard }) {
  const { current, next, progress } = getEditorRank(xp);
  const leaders = Object.entries(leaderboard || {})
    .map(([name, stats]) => ({
      name,
      wins: stats.wins || 0,
      avgMs: stats.count ? stats.totalMs / stats.count : null,
    }))
    .sort((a, b) => b.wins - a.wins || (a.avgMs ?? 99999) - (b.avgMs ?? 99999))
    .slice(0, 3);

  return (
    <article className="telemetry-card" aria-labelledby="telemetry-score-title">
      <div className="panel-head">
        <h3 id="telemetry-score-title">Editorial scoreboard</h3>
        <span className="streak-pill tabular">Streak {streak}</span>
      </div>

      <div className="xp-block">
        <div className="xp-head">
          <span className="xp-rank">{current.name}</span>
          <span className="xp-numbers tabular">
            {xp} XP {next ? `/ ${next.minXp}` : "· Max rank"}
          </span>
        </div>
        <div
          className="xp-track"
          role="progressbar"
          aria-valuenow={progress}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-label="Progress to next editor rank"
        >
          <div className="xp-fill" style={{ width: `${progress}%` }} />
        </div>
      </div>

      <div className="leaderboard">
        <p className="leaderboard-label">Model leaderboard</p>
        {leaders.length > 0 ? (
          <ul className="leaderboard-list">
            {leaders.map((entry) => (
              <li key={entry.name}>
                <span className="leader-name">{entry.name}</span>
                <span className="leader-stats tabular">
                  {entry.wins} {entry.wins === 1 ? "win" : "wins"}
                  {entry.avgMs != null ? ` · ${entry.avgMs.toFixed(0)} ms` : ""}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="signal-empty">Crown a pick in Model Runway Duel to populate rankings.</p>
        )}
      </div>
    </article>
  );
}

export default function TelemetryStrip({ telemetry, attributes, activeCaption }) {
  return (
    <section className="telemetry-section" aria-labelledby="telemetry-heading">
      <div className="section-head">
        <h2 id="telemetry-heading">Telemetry and editorial scoreboard</h2>
        <p>Live session latency, catalog signal coverage, and model duel standings.</p>
      </div>

      <div className="telemetry-grid">
        <LatencyPulseCard runs={telemetry.runs} />
        <CatalogSignalCard attributes={attributes} activeCaption={activeCaption} />
        <EditorialScoreboardCard
          xp={telemetry.xp}
          streak={telemetry.streak}
          leaderboard={telemetry.leaderboard}
        />
      </div>
    </section>
  );
}
