import { WORDMARK_URL } from "../lib/constants";
import { getEditorRank } from "../lib/telemetry";

export default function Masthead({ statusState, xp, lastXpToast }) {
  const { current } = getEditorRank(xp);

  const statusTone =
    statusState.kind === "ready"
      ? "ready"
      : statusState.kind === "checking"
        ? "checking"
        : "offline";

  return (
    <header className="masthead">
      <div className="wrap masthead-inner">
        <a className="brand" href="/" aria-label="Vice Vogue Caption Studio home">
          <img src={WORDMARK_URL} alt="Vice Vogue" />
        </a>

        <div className="masthead-tools">
          <span
            className="status-pill"
            id="model-status"
            role="status"
            data-tone={statusTone}
            data-ready={statusState.kind === "ready"}
          >
            <span className="status-dot" aria-hidden="true" />
            {statusState.label}
          </span>

          <div className="rank-pill" aria-label={`Editor rank ${current.name}, ${xp} session XP`}>
            <span className="rank-name">{current.name}</span>
            <span className="rank-xp tabular">{xp} XP</span>
            {lastXpToast && (
              <span className="xp-toast tabular" role="status">
                {lastXpToast}
              </span>
            )}
          </div>

          <a className="docs-link" href="#xai-atelier">
            XAI Atelier
          </a>

          <a className="docs-link" href="/docs">
            API docs
          </a>
        </div>
      </div>
      <div className="horizon-rule" aria-hidden="true" />
    </header>
  );
}
