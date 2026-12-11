import { CATALOG_FIELDS } from "../lib/constants";

export default function CatalogDossier({
  attributes,
  onAttributeChange,
  onClearAttributes,
  busy,
  scopeLabel,
  children,
}) {
  const primaryFields = CATALOG_FIELDS.filter((field) => field.primary);
  const extraFields = CATALOG_FIELDS.filter((field) => !field.primary);
  const filledCount = CATALOG_FIELDS.filter(
    (field) => String(attributes[field.name] ?? "").trim() !== ""
  ).length;

  function renderField(field) {
    const value = attributes[field.name] ?? "";
    const invalidYear =
      field.isYear && value.trim() !== "" && !/^\d{4}$/.test(value.trim());

    return (
      <label key={field.name} className="field-label">
        <span>{field.label}</span>
        <input
          name={field.name}
          value={value}
          placeholder={field.placeholder}
          maxLength={field.isYear ? 4 : 100}
          inputMode={field.isYear ? "numeric" : undefined}
          pattern={field.isYear ? "[0-9]{4}" : undefined}
          aria-invalid={invalidYear || undefined}
          disabled={busy}
          onChange={(event) => onAttributeChange(field.name, event.target.value)}
        />
        {invalidYear && (
          <span className="field-hint">Enter a 4-digit year (e.g. 2012).</span>
        )}
      </label>
    );
  }

  return (
    <section className="dossier-card" aria-labelledby="dossier-title">
      <div className="panel-head">
        <div>
          <h2 id="dossier-title">Catalog dossier</h2>
          <p className="panel-sub">
            {scopeLabel} · <span className="tabular">{filledCount}/8</span> fields active
          </p>
        </div>
        {filledCount > 0 && (
          <div className="panel-actions">
            <button
              type="button"
              className="ghost-btn"
              disabled={busy}
              onClick={onClearAttributes}
            >
              Clear fields
            </button>
          </div>
        )}
      </div>

      <div className="field-grid">{primaryFields.map(renderField)}</div>

      <details className="dossier-more">
        <summary>More catalog fields (category, season, year)</summary>
        <div className="field-grid dossier-extra">{extraFields.map(renderField)}</div>
      </details>

      {children}
    </section>
  );
}
