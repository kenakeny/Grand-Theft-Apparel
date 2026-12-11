import { downloadResults } from "../lib/api";
import PhotoPlate from "./PhotoPlate";
import CatalogDossier from "./CatalogDossier";

export default function BatchShootQueue({
  items,
  selectedIndex,
  attributes,
  models,
  selectedModel,
  ready,
  busy,
  feedback,
  onSelectIndex,
  onSelectModel,
  onAttributeChange,
  onClearAttributes,
  onPickFiles,
  onClearPhoto,
  onOpenCamera,
  onToggleOverlay,
  onSubmit,
}) {
  const activeItem = items[selectedIndex] || items[0] || null;
  const activeResult = activeItem?.results?.[0] || null;
  const overlayActive =
    activeItem?.overlayIndex === 0 && Boolean(activeResult?.explanation);

  const completed = items.filter((row) => row.results?.length > 0).length;
  const failed = items.filter((row) => Boolean(row.error)).length;
  const latencies = items
    .map((row) => row.results?.[0]?.inference_ms)
    .filter((ms) => typeof ms === "number");
  const totalMs = latencies.reduce((sum, val) => sum + val, 0);
  const avgMs = latencies.length ? totalMs / latencies.length : null;
  const throughput = totalMs > 0 ? (latencies.length / (totalMs / 1000)).toFixed(1) : null;
  const exportable = items.some((row) => row.results?.length > 0);

  return (
    <form
      id="panel-batch"
      role="tabpanel"
      aria-labelledby="tab-batch"
      className="batch-layout"
      onSubmit={onSubmit}
      aria-busy={busy}
    >
      <div className="desk-spread">
        <div className="desk-column">
          <PhotoPlate
            item={activeItem}
            busy={busy}
            multiple={true}
            explanationSrc={activeResult?.explanation}
            overlayActive={overlayActive}
            hasExplanation={Boolean(activeResult?.explanation)}
            onToggleOverlay={() => onToggleOverlay(0)}
            onPickFiles={onPickFiles}
            onClearPhoto={onClearPhoto}
            onOpenCamera={onOpenCamera}
          />

          <section className="queue-card" aria-labelledby="queue-title">
            <div className="panel-head">
              <div>
                <h2 id="queue-title">Shoot queue</h2>
                <p className="panel-sub tabular" id="batch-summary" role="status">
                  {items.length === 0
                    ? "No photos queued yet"
                    : `${completed} of ${items.length} captioned${failed ? ` · ${failed} failed` : ""}${avgMs != null ? ` · avg ${avgMs.toFixed(1)} ms` : ""}${throughput ? ` · ${throughput} img/s` : ""}`}
                </p>
              </div>
              {exportable && (
                <div className="panel-actions" id="exports">
                  <button
                    type="button"
                    className="ghost-btn"
                    id="export-json"
                    onClick={() => downloadResults(items, "json")}
                  >
                    Export JSON
                  </button>
                  <button
                    type="button"
                    className="ghost-btn"
                    id="export-csv"
                    onClick={() => downloadResults(items, "csv")}
                  >
                    Export CSV
                  </button>
                </div>
              )}
            </div>

            {items.length > 0 ? (
              <ol className="queue-list" id="batch-items" aria-label="Photos in batch queue">
                {items.map((row, idx) => {
                  const statusLabel = row.running
                    ? "Shooting"
                    : row.error
                      ? "Failed"
                      : row.results?.length
                        ? "Ready"
                        : "Queued";
                  const statusTone = row.running
                    ? "shooting"
                    : row.error
                      ? "failed"
                      : row.results?.length
                        ? "ready"
                        : "queued";
                  return (
                    <li key={row.id || row.url}>
                      <button
                        type="button"
                        className={`queue-row${selectedIndex === idx ? " is-selected" : ""}`}
                        aria-current={selectedIndex === idx || undefined}
                        onClick={() => onSelectIndex(idx)}
                      >
                        <img src={row.url} alt="" className="queue-thumb" />
                        <span className="queue-meta">
                          <span className="queue-name">{row.name}</span>
                          <span className="queue-preview">
                            {row.error
                              ? row.error
                              : row.results?.[0]?.caption || "Waiting for batch run"}
                          </span>
                        </span>
                        <span className={`queue-status status-${statusTone}`}>{statusLabel}</span>
                      </button>
                    </li>
                  );
                })}
              </ol>
            ) : (
              <div className="empty-state-box">
                <p className="empty-state-title">Queue is empty</p>
                <p className="empty-state-sub">
                  Drop or choose up to 8 garment photos in the editorial plate to queue a batch shoot.
                </p>
              </div>
            )}
          </section>
        </div>

        <div className="desk-column">
          <section className="proof-card" aria-labelledby="batch-proof-title">
            <div className="panel-head">
              <h2 id="batch-proof-title">Selected frame proof</h2>
              {items.length > 0 && (
                <span className="proof-latency tabular">
                  Frame {selectedIndex + 1} of {items.length}
                </span>
              )}
            </div>

            {activeItem?.running ? (
              <p className="caption-display" aria-live="polite">
                Shooting batch frame…
              </p>
            ) : activeResult?.caption ? (
              <p className="caption-display" aria-live="polite">
                {activeResult.caption}
              </p>
            ) : (
              <p className="caption-empty" aria-live="polite">
                {items.length > 0
                  ? "Run the batch shoot to generate captions for each queued frame."
                  : "Queue up to 8 garment photos to inspect frame-by-frame captions and export JSON or CSV."}
              </p>
            )}

            {activeResult && (
              <div className="proof-meta">
                <span className="proof-model">{activeResult.model}</span>
                {activeResult.inference_ms != null && (
                  <span className="proof-latency tabular">{activeResult.inference_ms} ms</span>
                )}
              </div>
            )}
          </section>

          <CatalogDossier
            attributes={attributes}
            onAttributeChange={onAttributeChange}
            onClearAttributes={onClearAttributes}
            busy={busy}
            scopeLabel="Shared across batch frames"
          >
            {ready && models.length > 0 && (
              <div className="model-row">
                <label className="field-label">
                  <span>Batch model</span>
                  <select
                    id="batch-model"
                    value={selectedModel}
                    disabled={busy}
                    onChange={(event) => onSelectModel(event.target.value)}
                  >
                    {models.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
            )}

            <div className="submit-row">
              <button
                className="primary-btn"
                type="submit"
                id="generate-batch"
                disabled={busy || !ready || items.length === 0}
              >
                {busy
                  ? "Running batch shoot…"
                  : items.length > 0
                    ? `Generate batch (${items.length} ${items.length === 1 ? "photo" : "photos"})`
                    : "Generate batch"}
              </button>
              {!ready && (
                <p className="inline-note" role="status">
                  No model loaded. Configure a caption model on the server to run batch inference.
                </p>
              )}
              {feedback && (
                <p className="feedback-msg" role="alert">
                  {feedback}
                </p>
              )}
            </div>
          </CatalogDossier>
        </div>
      </div>
    </form>
  );
}
