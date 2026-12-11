import PhotoPlate from "./PhotoPlate";
import CatalogDossier from "./CatalogDossier";

function LatencyDeltaChart({ first, second }) {
  const firstMs = Number(first?.inference_ms ?? 0);
  const secondMs = Number(second?.inference_ms ?? 0);
  const maxMs = Math.max(firstMs, secondMs, 1);
  const delta = Math.abs(firstMs - secondMs).toFixed(1);
  const faster =
    firstMs === secondMs
      ? "Tie"
      : firstMs < secondMs
        ? `${first.model} faster by ${delta} ms`
        : `${second.model} faster by ${delta} ms`;

  const firstPct = Math.max(8, Math.round((firstMs / maxMs) * 100));
  const secondPct = Math.max(8, Math.round((secondMs / maxMs) * 100));

  return (
    <div className="delta-viz" aria-label="Latency comparison between models">
      <div className="panel-head">
        <h3>Latency delta</h3>
        <span className="delta-badge tabular">{faster}</span>
      </div>

      <svg
        className="delta-svg"
        viewBox="0 0 420 96"
        role="img"
        aria-label={`${first.model} ${firstMs} ms versus ${second.model} ${secondMs} ms`}
      >
        <text x="0" y="16" className="svg-label">
          {first.model}
        </text>
        <text x="420" y="16" textAnchor="end" className="svg-value">
          {firstMs.toFixed(1)} ms
        </text>
        <rect x="0" y="24" width="420" height="12" rx="6" fill="#EFE7F2" />
        <rect
          x="0"
          y="24"
          width={Math.round((420 * firstPct) / 100)}
          height="12"
          rx="6"
          fill="#F48FB1"
        />

        <text x="0" y="64" className="svg-label">
          {second.model}
        </text>
        <text x="420" y="64" textAnchor="end" className="svg-value">
          {secondMs.toFixed(1)} ms
        </text>
        <rect x="0" y="72" width="420" height="12" rx="6" fill="#EFE7F2" />
        <rect
          x="0"
          y="72"
          width={Math.round((420 * secondPct) / 100)}
          height="12"
          rx="6"
          fill="#C5B4F0"
        />
      </svg>
    </div>
  );
}

export default function ModelRunwayDuel({
  item,
  attributes,
  models,
  firstModel,
  secondModel,
  duelResults,
  duelOverlayIndex,
  crownedModel,
  busy,
  feedback,
  onFirstModelChange,
  onSecondModelChange,
  onAttributeChange,
  onClearAttributes,
  onPickFiles,
  onClearPhoto,
  onOpenCamera,
  onToggleDuelOverlay,
  onCrownPick,
  onSubmit,
}) {
  const canLiveDuel = models.length >= 2;
  const hasResults = duelResults.length === 2;
  const activeExplanation =
    hasResults && duelOverlayIndex != null ? duelResults[duelOverlayIndex]?.explanation : null;

  return (
    <form
      id="panel-duel"
      role="tabpanel"
      aria-labelledby="tab-duel"
      className="duel-layout"
      onSubmit={onSubmit}
      aria-busy={busy}
    >
      <div className="desk-spread">
        <PhotoPlate
          item={item}
          busy={busy}
          multiple={false}
          explanationSrc={activeExplanation}
          overlayActive={Boolean(activeExplanation)}
          hasExplanation={
            hasResults &&
            Boolean(duelResults[0]?.explanation || duelResults[1]?.explanation)
          }
          onToggleOverlay={() =>
            onToggleDuelOverlay(duelOverlayIndex === null ? 0 : null)
          }
          onPickFiles={onPickFiles}
          onClearPhoto={onClearPhoto}
          onOpenCamera={onOpenCamera}
        />

        <div className="desk-column">
          <CatalogDossier
            attributes={attributes}
            onAttributeChange={onAttributeChange}
            onClearAttributes={onClearAttributes}
            busy={busy}
            scopeLabel="Shared by both models"
          >
            {canLiveDuel ? (
              <div className="field-grid dossier-extra">
                <label className="field-label">
                  <span>Contender A</span>
                  <select
                    id="duel-first"
                    value={firstModel}
                    disabled={busy}
                    onChange={(event) => onFirstModelChange(event.target.value)}
                  >
                    {models.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field-label">
                  <span>Contender B</span>
                  <select
                    id="duel-second"
                    value={secondModel}
                    disabled={busy}
                    onChange={(event) => onSecondModelChange(event.target.value)}
                  >
                    {models
                      .filter((name) => name !== firstModel)
                      .map((name) => (
                        <option key={name} value={name}>
                          {name}
                        </option>
                      ))}
                  </select>
                </label>
              </div>
            ) : (
              <p className="inline-note" role="status">
                At least two loaded models are required to run a head-to-head duel. Configure CAPTION_MODELS with two or more adapters to unlock comparison.
              </p>
            )}

            <div className="submit-row">
              <button
                className="primary-btn"
                type="submit"
                id="run-duel"
                disabled={
                  busy ||
                  !canLiveDuel ||
                  !item ||
                  !firstModel ||
                  !secondModel ||
                  firstModel === secondModel
                }
              >
                {busy ? "Running model duel…" : "Run runway duel"}
              </button>
              {feedback && (
                <p className="feedback-msg" role="alert">
                  {feedback}
                </p>
              )}
            </div>
          </CatalogDossier>
        </div>
      </div>

      <section className="duel-arena" aria-labelledby="duel-arena-title">
        <div className="panel-head">
          <div>
            <h2 id="duel-arena-title">Side-by-side editorial proofs</h2>
            <p className="panel-sub">
              {hasResults
                ? "Compare phrasing, latency, and Grad-CAM focus, then crown the editorial winner."
                : "Side-by-side captions and latency comparison will appear here after running a duel."}
            </p>
          </div>
        </div>

        {hasResults ? (
          <>
            <div className="duel-cards">
              {duelResults.map((result, idx) => {
                const isCrowned = crownedModel === result.model;
                const isOverlay = duelOverlayIndex === idx && Boolean(result.explanation);
                return (
                  <article
                    key={`${result.model}-${idx}`}
                    className={`duel-card duel-card-${idx === 0 ? "a" : "b"}${isCrowned ? " is-crowned" : ""}`}
                  >
                    <div className="panel-head">
                      <span className="duel-model-name">{result.model}</span>
                      <span className="proof-latency tabular">
                        {result.inference_ms != null ? `${result.inference_ms} ms` : "—"}
                      </span>
                    </div>

                    <p className="caption-display duel-caption">{result.caption}</p>

                    <div className="duel-card-actions">
                      <button
                        type="button"
                        className={`crown-btn${isCrowned ? " is-crowned" : ""}`}
                        aria-pressed={isCrowned}
                        onClick={() => onCrownPick(result.model)}
                      >
                        {isCrowned ? "Editorial pick crowned" : "Crown editorial pick"}
                      </button>

                      {result.explanation && (
                        <button
                          type="button"
                          className={`ghost-btn${isOverlay ? " is-active" : ""}`}
                          aria-pressed={isOverlay}
                          onClick={() => onToggleDuelOverlay(isOverlay ? null : idx)}
                        >
                          {isOverlay ? "Hide attribution" : "Inspect attribution"}
                        </button>
                      )}
                    </div>
                  </article>
                );
              })}
            </div>

            <LatencyDeltaChart first={duelResults[0]} second={duelResults[1]} />
          </>
        ) : (
          <div className="empty-state-box">
            <p className="empty-state-title">
              {canLiveDuel
                ? "Ready for a head-to-head runway duel"
                : "Two loaded models required"}
            </p>
            <p className="empty-state-sub">
              {canLiveDuel
                ? "Upload a garment photo, pick two distinct models above, and run the duel to compare captions and latency."
                : "Currently fewer than two models are loaded on the server. Load two models via CAPTION_MODELS to compare outputs side by side."}
            </p>
          </div>
        )}
      </section>
    </form>
  );
}
