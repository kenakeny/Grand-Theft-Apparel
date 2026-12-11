import { useState } from "react";
import { analyzeCatalogTokens } from "../lib/telemetry";
import PhotoPlate from "./PhotoPlate";
import CatalogDossier from "./CatalogDossier";

export default function LookbookDesk({
  item,
  attributes,
  models,
  selectedModel,
  ready,
  busy,
  feedback,
  onSelectModel,
  onAttributeChange,
  onClearAttributes,
  onPickFiles,
  onClearPhoto,
  onOpenCamera,
  onToggleOverlay,
  onSubmit,
}) {
  const [copied, setCopied] = useState(false);
  const primary = item?.results?.[0] || null;
  const overlayActive = item?.overlayIndex === 0 && Boolean(primary?.explanation);
  const tokenInfo = analyzeCatalogTokens(attributes, primary?.caption || "");

  async function handleCopy() {
    if (!primary?.caption) return;
    try {
      await navigator.clipboard.writeText(primary.caption);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <form
      id="panel-lookbook"
      role="tabpanel"
      aria-labelledby="tab-lookbook"
      className="desk-spread"
      onSubmit={onSubmit}
      aria-busy={busy}
    >
      <PhotoPlate
        item={item}
        busy={busy}
        multiple={false}
        explanationSrc={primary?.explanation}
        overlayActive={overlayActive}
        hasExplanation={Boolean(primary?.explanation)}
        onToggleOverlay={() => onToggleOverlay(0)}
        onPickFiles={onPickFiles}
        onClearPhoto={onClearPhoto}
        onOpenCamera={onOpenCamera}
      />

      <div className="desk-column">
        <section className="proof-card" aria-labelledby="proof-title">
          <div className="panel-head">
            <h2 id="proof-title">Caption proof</h2>
            <div className="panel-actions">
              {primary?.explanation && (
                <button
                  type="button"
                  className={`proof-btn${overlayActive ? " is-active" : ""}`}
                  id="overlay"
                  aria-pressed={overlayActive}
                  onClick={() => onToggleOverlay(0)}
                >
                  {overlayActive ? "Show original" : "Show explanation"}
                </button>
              )}
              <button
                type="button"
                className="proof-btn"
                id="copy"
                disabled={!primary?.caption}
                onClick={handleCopy}
              >
                {copied ? "Copied" : "Copy caption"}
              </button>
            </div>
          </div>

          {busy ? (
            <p className="caption-display" id="caption" aria-live="polite">
              Composing editorial caption…
            </p>
          ) : primary?.caption ? (
            <p className="caption-display" id="caption" aria-live="polite">
              {primary.caption}
            </p>
          ) : (
            <p className="caption-empty" id="caption" aria-live="polite">
              {item
                ? "Photo loaded. Run caption generation to see the editorial proof here."
                : "No caption generated yet. Upload a garment photo to begin."}
            </p>
          )}

          {primary && (
            <div className="proof-meta" id="result-source">
              <span className="proof-model">{primary.model}</span>
              {primary.inference_ms != null && (
                <span className="proof-latency tabular">{primary.inference_ms} ms</span>
              )}
            </div>
          )}

          {primary && tokenInfo.tokens.length > 0 && (
            <div className="token-row" aria-label="Catalog attributes matched in caption">
              {tokenInfo.tokens.map((token) => (
                <span
                  key={token.name}
                  className={`token-chip${token.matched ? " is-matched" : ""}`}
                  title={
                    token.matched
                      ? `${token.label} reflected in caption`
                      : `${token.label} supplied in dossier`
                  }
                >
                  {token.value}
                </span>
              ))}
            </div>
          )}
        </section>

        <CatalogDossier
          attributes={attributes}
          onAttributeChange={onAttributeChange}
          onClearAttributes={onClearAttributes}
          busy={busy}
          scopeLabel="Optional styles.csv attributes"
        >
          {ready && models.length > 0 && (
            <div className="model-row">
              <label className="field-label">
                <span>Caption model</span>
                <select
                  id="model"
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
              id="generate"
              disabled={busy || !ready || !item}
            >
              {busy ? "Generating caption…" : "Generate caption"}
            </button>
            {!ready && (
              <p className="inline-note" role="status">
                No model loaded. Configure CAPTION_MODEL_MODULE or CAPTION_MODELS on the server to run live inference.
              </p>
            )}
            {(feedback || item?.error) && (
              <p className="feedback-msg" id="feedback" role="alert">
                {feedback || item.error}
              </p>
            )}
          </div>
        </CatalogDossier>
      </div>
    </form>
  );
}
