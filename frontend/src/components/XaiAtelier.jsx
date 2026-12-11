import { useEffect, useState } from "react";
import { requestDeepXai } from "../lib/api";
import { MODEL_SPECS } from "../lib/constants";
import { classifyCaptionTokens } from "../lib/telemetry";

function getModelSpec(modelName) {
  if (modelName && MODEL_SPECS[modelName]) {
    return MODEL_SPECS[modelName];
  }
  return {
    encoder: "Custom caption adapter",
    fusion: "Configured via CAPTION_MODELS",
    decoding: "Adapter default",
    precision: "Runtime default",
    usesMetadata: "Optional styles.csv",
    xaiMethod: "Visual attribution overlay (when returned)",
  };
}

function fmtSigned(val) {
  if (val == null || Number.isNaN(Number(val))) return "—";
  const num = Number(val);
  return `${num >= 0 ? "+" : ""}${num.toFixed(3)}`;
}

function AttributionViewport({ photoUrl, explanationUrl, modelName, mapLabel, viewMode, opacity }) {
  if (viewMode === "side-by-side") {
    return (
      <div className="xai-split">
        <figure className="xai-frame">
          <img src={photoUrl} alt="Original garment photo" />
          <figcaption>Original garment</figcaption>
        </figure>
        <figure className="xai-frame">
          {explanationUrl ? (
            <div className="xai-stack">
              <img src={photoUrl} alt="" aria-hidden="true" className="xai-base" />
              <img
                src={explanationUrl}
                alt={`${modelName} ${mapLabel || "visual attribution"} heatmap`}
                className="xai-heat"
                style={{ opacity: opacity / 100 }}
              />
            </div>
          ) : (
            <div className="xai-no-map">No visual map returned by this adapter.</div>
          )}
          <figcaption>{mapLabel || `${modelName} attribution`}</figcaption>
        </figure>
      </div>
    );
  }

  return (
    <figure className="xai-frame xai-frame-single">
      <div className="xai-stack">
        <img src={photoUrl} alt="Uploaded garment photo" className="xai-base" />
        {viewMode === "overlay" && explanationUrl && (
          <img
            src={explanationUrl}
            alt={`${modelName} ${mapLabel || "visual attribution"} heatmap`}
            className="xai-heat"
            style={{ opacity: opacity / 100 }}
          />
        )}
      </div>
      <figcaption>
        {viewMode === "original"
          ? "Original garment photo"
          : explanationUrl
            ? `${mapLabel || modelName} · ${opacity}% heatmap blend`
            : `${modelName} · no visual map returned`}
      </figcaption>
    </figure>
  );
}

function CausalMaskingCard({ causal }) {
  if (!causal) return null;
  const prod = Number(causal.product_drop ?? 0);
  const hasBg = Boolean(causal.background_eligible && causal.background_drop != null);
  const bg = hasBg ? Number(causal.background_drop) : 0;
  const delta = hasBg && causal.delta != null ? Number(causal.delta) : null;
  const maxVal = Math.max(Math.abs(prod), Math.abs(bg), 0.1);
  const prodWidth = Math.max(8, Math.round((Math.max(0, prod) / maxVal) * 380));
  const bgWidth = hasBg ? Math.max(8, Math.round((Math.max(0, bg) / maxVal) * 380)) : 0;
  const pct = Math.round((causal.mask_fraction ?? 0.25) * 100);

  return (
    <article className="xai-card" aria-labelledby="xai-causal-title">
      <div className="panel-head">
        <div>
          <h3 id="xai-causal-title">Causal masking control</h3>
          <p className="panel-sub">
            {pct}% foreground masked with {causal.mask_fill || "flat grey"} vs equal-area background control
          </p>
        </div>
        {delta != null ? (
          <span
            className={`delta-badge tabular${delta <= 0 ? " delta-badge-peach" : ""}`}
            title="Product log-probability drop minus background control drop"
          >
            Product − Background: {fmtSigned(delta)}
          </span>
        ) : (
          <span className="telemetry-pill">Tightly cropped (no background control)</span>
        )}
      </div>

      <svg
        className="delta-svg"
        viewBox="0 0 420 98"
        role="img"
        aria-label={`Product masked drop ${prod.toFixed(3)} versus background drop ${hasBg ? bg.toFixed(3) : "not eligible"}`}
      >
        <text x="0" y="16" className="svg-label">
          {pct}% Product masked (grey)
        </text>
        <text x="420" y="16" textAnchor="end" className="svg-value">
          {fmtSigned(prod)} log-prob drop
        </text>
        <rect x="0" y="24" width="420" height="14" rx="7" fill="#EFE7F2" />
        <rect x="0" y="24" width={prodWidth} height="14" rx="7" fill="#F48FB1" />

        <text x="0" y="66" className="svg-label">
          Equal background control
        </text>
        <text x="420" y="66" textAnchor="end" className="svg-value">
          {hasBg ? `${fmtSigned(bg)} log-prob drop` : "N/A (<25% background)"}
        </text>
        <rect x="0" y="74" width="420" height="14" rx="7" fill="#EFE7F2" />
        {hasBg && <rect x="0" y="74" width={bgWidth} height="14" rx="7" fill="#86D9C4" />}
      </svg>

      {(causal.product_masked_caption || causal.background_masked_caption) && (
        <dl className="xai-masked-captions">
          {causal.product_masked_caption && (
            <div>
              <dt>Caption with product masked</dt>
              <dd>{causal.product_masked_caption}</dd>
            </div>
          )}
          {hasBg && causal.background_masked_caption && (
            <div>
              <dt>Caption with background masked</dt>
              <dd>{causal.background_masked_caption}</dd>
            </div>
          )}
        </dl>
      )}
    </article>
  );
}

function VisualTokensCard({ tokens }) {
  if (!tokens?.length) return null;
  const maxAbs = Math.max(...tokens.map((t) => Math.abs(Number(t.drop ?? 0))), 0.05);
  const rowH = 30;
  const svgH = tokens.length * rowH + 8;

  return (
    <article className="xai-card" aria-labelledby="xai-vit-tokens-title">
      <div className="panel-head">
        <div>
          <h3 id="xai-vit-tokens-title">Visual token importance (6×768)</h3>
          <p className="panel-sub">Caption log-probability drop when each visual token is zeroed out</p>
        </div>
      </div>

      <svg
        className="delta-svg"
        viewBox={`0 0 420 ${svgH}`}
        role="img"
        aria-label="Horizontal bar chart of 6 ViT visual token ablation drops"
      >
        {tokens.map((tok, idx) => {
          const val = Number(tok.drop ?? 0);
          const y = idx * rowH + 4;
          const barW = Math.max(6, Math.round((Math.abs(val) / maxAbs) * 210));
          const fill = val >= 0 ? (idx === 0 || idx === 5 ? "#F48FB1" : "#C5B4F0") : "#FFB088";
          return (
            <g key={tok.id}>
              <text x="0" y={y + 15} className="svg-label">
                {tok.label}
              </text>
              <rect x="116" y={y + 4} width="224" height="14" rx="7" fill="#EFE7F2" />
              <rect x="116" y={y + 4} width={barW} height="14" rx="7" fill={fill} />
              <text x="420" y={y + 15} textAnchor="end" className="svg-value">
                {fmtSigned(val)}
              </text>
            </g>
          );
        })}
      </svg>
    </article>
  );
}

function ModalityAblationsCard({ ablations }) {
  if (!ablations?.length) return null;
  return (
    <article className="xai-card" aria-labelledby="xai-modality-title">
      <div className="panel-head">
        <div>
          <h3 id="xai-modality-title">Modality ablations</h3>
          <p className="panel-sub">Intact multimodal input vs hiding attributes or visual features</p>
        </div>
      </div>

      <div className="xai-table-wrap">
        <table className="xai-table">
          <thead>
            <tr>
              <th>Condition</th>
              <th>Generated caption</th>
              <th className="num-col">Log-prob drop</th>
            </tr>
          </thead>
          <tbody>
            {ablations.map((row) => (
              <tr key={row.id}>
                <td className="xai-cond">{row.label}</td>
                <td>{row.caption}</td>
                <td className="num-col tabular">{fmtSigned(row.drop)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </article>
  );
}

function WordConfidenceCard({ words }) {
  if (!words?.length) return null;
  return (
    <article className="xai-card" aria-labelledby="xai-word-conf-title">
      <div className="panel-head">
        <div>
          <h3 id="xai-word-conf-title">Per-word decoder confidence</h3>
          <p className="panel-sub">Next-token probability assigned to each generated word</p>
        </div>
      </div>

      <div className="xai-conf-list">
        {words.map((entry, idx) => {
          const pct = Math.max(0, Math.min(100, Math.round(Number(entry.prob ?? 0) * 100)));
          return (
            <div key={`${entry.word}-${idx}`} className="xai-conf-row">
              <span className="xai-conf-word">{entry.word}</span>
              <div className="xai-conf-track" aria-hidden="true">
                <div
                  className="xai-conf-fill"
                  style={{
                    width: `${pct}%`,
                    background: pct >= 70 ? "#86D9C4" : pct >= 40 ? "#C5B4F0" : "#FFB088",
                  }}
                />
              </div>
              <span className="xai-conf-pct tabular">{pct}%</span>
            </div>
          );
        })}
      </div>
    </article>
  );
}

export default function XaiAtelier({
  mode,
  item,
  duelResults,
  attributes,
  ready,
  onDeepXaiRun,
}) {
  const [viewMode, setViewMode] = useState("overlay");
  const [opacity, setOpacity] = useState(85);
  const [duelInspectIdx, setDuelInspectIdx] = useState(0);

  const [deepData, setDeepData] = useState(null);
  const [deepBusy, setDeepBusy] = useState(false);
  const [deepError, setDeepError] = useState("");
  const [activeMapId, setActiveMapId] = useState("");

  const isDuelWithResults = mode === "duel" && duelResults.length === 2;
  const activeResult = isDuelWithResults
    ? duelResults[duelInspectIdx] || duelResults[0]
    : item?.results?.[0] || null;

  const hasCaption = Boolean(activeResult?.caption);
  const photoUrl = item?.url || null;
  const activeModelName = activeResult?.model || "";

  // Clear deep XAI results whenever the active photo or model changes
  useEffect(() => {
    setDeepData(null);
    setDeepError("");
    setActiveMapId("");
  }, [item?.id, activeModelName]);

  async function handleRunDeepXai() {
    if (!item?.file || !ready || deepBusy) return;
    setDeepBusy(true);
    setDeepError("");
    try {
      const data = await requestDeepXai(item, attributes, activeModelName);
      setDeepData(data);
      setActiveMapId(data.spatial_maps?.[0]?.id || "");
      onDeepXaiRun?.();
    } catch (error) {
      setDeepError(error.message || "Could not run Deep XAI analysis.");
    } finally {
      setDeepBusy(false);
    }
  }

  const spec = getModelSpec(activeModelName);
  const classifiedTokens = hasCaption
    ? classifyCaptionTokens(activeResult.caption, attributes)
    : [];

  const catalogCount = classifiedTokens.filter((t) => t.kind === "catalog").length;
  const pixelCount = classifiedTokens.filter((t) => t.kind === "pixel").length;
  const structuralCount = classifiedTokens.filter((t) => t.kind === "structural").length;

  const spatialMaps = deepData?.spatial_maps || [];
  const selectedDeepMap =
    spatialMaps.find((m) => m.id === activeMapId) || spatialMaps[0] || null;
  const displayedExplanation = selectedDeepMap?.image || activeResult?.explanation || null;
  const displayedMapLabel = selectedDeepMap?.label || activeModelName;

  return (
    <section
      id="xai-atelier"
      className="xai-section"
      aria-labelledby="xai-heading"
    >
      <div className="xai-header-bar">
        <div className="section-head">
          <h2 id="xai-heading">XAI Atelier · Explainability</h2>
          <p>
            Inspect spatial visual attention maps, visual token importance, word confidence, and catalog grounding.
          </p>
        </div>

        {hasCaption && photoUrl && (
          <div className="xai-header-actions">
            {deepData?.elapsed_ms != null && (
              <span className="telemetry-pill tabular">
                Deep XAI · {deepData.elapsed_ms.toFixed(0)} ms
              </span>
            )}
            <button
              type="button"
              id="run-deep-xai"
              className="primary-btn xai-run-btn"
              disabled={deepBusy || !ready || !item?.file}
              onClick={handleRunDeepXai}
            >
              {deepBusy
                ? "Running visual & token XAI…"
                : deepData
                  ? "Refresh Deep XAI"
                  : "Run Deep XAI"}
            </button>
          </div>
        )}
      </div>

      {deepError && (
        <p className="feedback-msg" role="alert">
          {deepError}
        </p>
      )}

      {!hasCaption || !photoUrl ? (
        <div className="xai-empty-card">
          <p className="xai-empty-title">
            Run a caption to inspect visual and token attribution
          </p>
          <p className="xai-empty-sub">
            Once a model generates a caption, this atelier displays the spatial saliency heatmap,
            interactive opacity controls, Deep XAI causal masking &amp; ablation charts, and full model transparency details.
          </p>
        </div>
      ) : (
        <>
          <div className="xai-grid">
            {/* Left: Visual Attribution Inspector */}
            <article className="xai-card xai-visual-card" aria-labelledby="xai-visual-title">
              <div className="panel-head">
                <div>
                  <h3 id="xai-visual-title">Visual attribution inspector</h3>
                  <p className="panel-sub">
                    {activeModelName}
                    {activeResult.inference_ms != null ? ` · ${activeResult.inference_ms} ms` : ""}
                  </p>
                </div>

                <div className="xai-segmented" role="group" aria-label="Attribution view mode">
                  {[
                    { id: "overlay", label: "Overlay" },
                    { id: "original", label: "Original" },
                    { id: "side-by-side", label: "Side-by-Side" },
                  ].map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      className={`xai-seg-btn${viewMode === opt.id ? " is-active" : ""}`}
                      aria-pressed={viewMode === opt.id}
                      onClick={() => setViewMode(opt.id)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {spatialMaps.length > 1 && (
                <div className="xai-map-selector" role="group" aria-label="Select Deep XAI spatial map">
                  {spatialMaps.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      className={`ghost-btn${selectedDeepMap?.id === entry.id ? " is-active" : ""}`}
                      aria-pressed={selectedDeepMap?.id === entry.id}
                      onClick={() => setActiveMapId(entry.id)}
                    >
                      {entry.label}
                    </button>
                  ))}
                </div>
              )}

              {selectedDeepMap?.description && (
                <p className="xai-map-desc">{selectedDeepMap.description}</p>
              )}

              {isDuelWithResults && !deepData && (
                <div className="xai-duel-bar" role="group" aria-label="Select duel model to inspect">
                  {duelResults.map((res, idx) => (
                    <button
                      key={`${res.model}-${idx}`}
                      type="button"
                      className={`ghost-btn${duelInspectIdx === idx ? " is-active" : ""}`}
                      aria-pressed={duelInspectIdx === idx}
                      onClick={() => setDuelInspectIdx(idx)}
                    >
                      {idx === 0 ? "Contender A: " : "Contender B: "}
                      {res.model}
                    </button>
                  ))}
                </div>
              )}

              {isDuelWithResults && !deepData && viewMode === "side-by-side" ? (
                <div className="xai-split">
                  {duelResults.map((res, idx) => (
                    <figure key={`${res.model}-${idx}`} className="xai-frame">
                      <div className="xai-stack">
                        <img src={photoUrl} alt="" aria-hidden="true" className="xai-base" />
                        {res.explanation && (
                          <img
                            src={res.explanation}
                            alt={`${res.model} visual attribution heatmap`}
                            className="xai-heat"
                            style={{ opacity: opacity / 100 }}
                          />
                        )}
                      </div>
                      <figcaption>{res.model}</figcaption>
                    </figure>
                  ))}
                </div>
              ) : (
                <AttributionViewport
                  photoUrl={photoUrl}
                  explanationUrl={displayedExplanation}
                  modelName={activeModelName}
                  mapLabel={displayedMapLabel}
                  viewMode={viewMode}
                  opacity={opacity}
                />
              )}

              <div className="xai-controls">
                <label className="xai-slider-label" htmlFor="xai-opacity">
                  <span>Heatmap opacity</span>
                  <span className="tabular">{opacity}%</span>
                </label>
                <input
                  id="xai-opacity"
                  className="xai-slider"
                  type="range"
                  min="0"
                  max="100"
                  step="5"
                  value={opacity}
                  disabled={viewMode === "original" || !displayedExplanation}
                  onChange={(event) => setOpacity(Number(event.target.value))}
                />

                <div className="xai-scale" aria-label="Attribution focus scale from low to high">
                  <span>Low focus</span>
                  <div className="xai-scale-bar" aria-hidden="true" />
                  <span>High visual focus</span>
                </div>
              </div>
            </article>

            {/* Right: Token Provenance + Model Transparency */}
            <div className="xai-right-col">
              <article className="xai-card" aria-labelledby="xai-tokens-title">
                <div className="panel-head">
                  <div>
                    <h3 id="xai-tokens-title">Token and catalog attribution</h3>
                    <p className="panel-sub tabular">
                      {catalogCount} catalog-grounded · {pixelCount} pixel-inferred · {structuralCount} structural
                    </p>
                  </div>
                </div>

                <div className="xai-token-cloud" aria-label="Caption words classified by provenance">
                  {classifiedTokens.map((tok) => (
                    <span
                      key={tok.key}
                      className={`xai-word xai-word-${tok.kind}`}
                      title={
                        tok.kind === "catalog"
                          ? `Matched styles.csv field: ${tok.sourceField} (${tok.sourceValue})`
                          : tok.kind === "pixel"
                            ? "Visual garment descriptor inferred from pixels"
                            : "Common structural word"
                      }
                    >
                      {tok.word}
                      {tok.kind === "catalog" && (
                        <span className="xai-word-field">{tok.sourceField}</span>
                      )}
                    </span>
                  ))}
                </div>

                <div className="xai-legend">
                  <span className="xai-legend-item">
                    <span className="xai-dot dot-catalog" aria-hidden="true" />
                    Catalog-grounded
                  </span>
                  <span className="xai-legend-item">
                    <span className="xai-dot dot-pixel" aria-hidden="true" />
                    Pixel-inferred
                  </span>
                  <span className="xai-legend-item">
                    <span className="xai-dot dot-structural" aria-hidden="true" />
                    Structural
                  </span>
                </div>
              </article>

              <article className="xai-card" aria-labelledby="xai-method-title">
                <div className="panel-head">
                  <h3 id="xai-method-title">Model transparency and method</h3>
                  <span className="telemetry-pill">{activeModelName}</span>
                </div>

                <dl className="xai-spec-list">
                  <div>
                    <dt>Visual encoder</dt>
                    <dd>{spec.encoder}</dd>
                  </div>
                  <div>
                    <dt>Fusion stage</dt>
                    <dd>{spec.fusion}</dd>
                  </div>
                  <div>
                    <dt>Decoding</dt>
                    <dd className="tabular">{spec.decoding}</dd>
                  </div>
                  <div>
                    <dt>Precision</dt>
                    <dd className="tabular">{spec.precision}</dd>
                  </div>
                  <div>
                    <dt>Uses styles.csv metadata</dt>
                    <dd>{spec.usesMetadata}</dd>
                  </div>
                  <div>
                    <dt>XAI method</dt>
                    <dd>{spec.xaiMethod}</dd>
                  </div>
                </dl>

                <p className="xai-limitation">
                  Saliency maps highlight spatial focus regions in the visual encoder; run Deep XAI for causal masking and ablation tests that directly measure log-probability impact.
                </p>
              </article>
            </div>
          </div>

          {deepData && (
            <>
              <div className="xai-deep-grid" aria-label="Deep XAI visual token and word confidence results">
                {deepData.visual_tokens?.length > 0 && (
                  <VisualTokensCard tokens={deepData.visual_tokens} />
                )}
                {deepData.word_attributions?.length > 0 && (
                  <WordConfidenceCard words={deepData.word_attributions} />
                )}
              </div>

              {(deepData.causal_masking || deepData.modality_ablations?.length > 0) && (
                <details className="xai-advanced-details">
                  <summary>Additional ablation diagnostics</summary>
                  <div className="xai-deep-grid xai-advanced-body">
                    <CausalMaskingCard causal={deepData.causal_masking} />
                    {deepData.modality_ablations?.length > 0 && (
                      <ModalityAblationsCard ablations={deepData.modality_ablations} />
                    )}
                  </div>
                </details>
              )}
            </>
          )}
        </>
      )}
    </section>
  );
}
