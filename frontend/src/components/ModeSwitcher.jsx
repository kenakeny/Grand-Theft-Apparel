const MODES = [
  {
    id: "lookbook",
    label: "Lookbook Desk",
    detail: "Single product editorial caption",
  },
  {
    id: "duel",
    label: "Model Runway Duel",
    detail: "Head-to-head model comparison",
  },
  {
    id: "batch",
    label: "Batch Shoot Queue",
    detail: "Up to 8 photos with export",
  },
];

export default function ModeSwitcher({ mode, onChange, batchCount, modelCount }) {
  return (
    <nav className="mode-switcher" aria-label="Studio desk modes">
      <div className="mode-tabs" role="tablist" aria-label="Captioning workflow">
        {MODES.map((entry) => {
          const active = mode === entry.id;
          return (
            <button
              key={entry.id}
              type="button"
              role="tab"
              id={`tab-${entry.id}`}
              aria-selected={active}
              aria-controls={`panel-${entry.id}`}
              className={`mode-tab${active ? " is-active" : ""}`}
              onClick={() => onChange(entry.id)}
            >
              <span className="mode-tab-title">
                {entry.label}
                {entry.id === "batch" && batchCount > 1 && (
                  <span className="mode-badge tabular">{batchCount}</span>
                )}
                {entry.id === "duel" && modelCount >= 2 && (
                  <span className="mode-badge mode-badge-mint tabular">{modelCount}</span>
                )}
              </span>
              <span className="mode-tab-detail">{entry.detail}</span>
            </button>
          );
        })}
      </div>
    </nav>
  );
}
