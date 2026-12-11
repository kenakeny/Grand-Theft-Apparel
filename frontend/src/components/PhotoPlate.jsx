import { useState } from "react";
import { ACCEPT_ATTR } from "../lib/constants";

export default function PhotoPlate({
  item,
  busy,
  multiple = false,
  explanationSrc,
  overlayActive,
  onToggleOverlay,
  hasExplanation,
  onPickFiles,
  onClearPhoto,
  onOpenCamera,
}) {
  const [dragging, setDragging] = useState(false);

  const hasPhoto = Boolean(item?.url);
  const previewSrc = overlayActive && explanationSrc ? explanationSrc : item?.url;
  const previewAlt =
    overlayActive && explanationSrc
      ? "Model visual explanation overlay"
      : item
        ? `Uploaded garment photo: ${item.name}`
        : "";

  return (
    <section className="editorial-plate" aria-labelledby="photo-plate-title">
      <div className="panel-head">
        <h2 id="photo-plate-title">Editorial plate</h2>
        <div className="panel-actions">
          {hasExplanation && (
            <button
              type="button"
              className={`ghost-btn${overlayActive ? " is-active" : ""}`}
              id="overlay-toggle"
              aria-pressed={overlayActive}
              onClick={onToggleOverlay}
            >
              {overlayActive ? "Show original" : "Visual attribution"}
            </button>
          )}
          <button
            type="button"
            className="ghost-btn"
            id="camera"
            disabled={busy}
            onClick={onOpenCamera}
          >
            Camera
          </button>
          {hasPhoto && onClearPhoto && (
            <button
              type="button"
              className="ghost-btn"
              id="clear-photo"
              disabled={busy}
              onClick={onClearPhoto}
            >
              Clear
            </button>
          )}
        </div>
      </div>

      <label
        className={`drop-frame${dragging ? " is-dragging" : ""}${hasPhoto ? "" : " is-empty"}`}
        id="drop-zone"
        htmlFor="upload-input"
        onDragOver={(event) => {
          event.preventDefault();
          if (!busy) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          onPickFiles([...event.dataTransfer.files]);
        }}
      >
        {hasPhoto ? (
          <>
            <img id="preview" src={previewSrc} alt={previewAlt} />
            {overlayActive && explanationSrc && (
              <span className="plate-tag">Attribution active</span>
            )}
            <span className="upload-pill">
              {multiple ? "Replace or add up to 8 photos" : "Replace garment photo"}
            </span>
          </>
        ) : (
          <div className="plate-empty">
            <svg
              className="plate-empty-icon"
              viewBox="0 0 48 48"
              width="44"
              height="44"
              aria-hidden="true"
            >
              <rect
                x="6"
                y="10"
                width="36"
                height="28"
                rx="3"
                fill="none"
                stroke="#1E152A"
                strokeWidth="1.75"
              />
              <circle cx="17" cy="20" r="3" fill="#F48FB1" />
              <path
                d="M10 34l9-9 7 7 5-5 7 7"
                fill="none"
                stroke="#1E152A"
                strokeWidth="1.75"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            <p className="plate-empty-title">
              {multiple
                ? "Upload up to 8 garment photos to build a shoot queue"
                : "Upload a garment photo to generate a caption"}
            </p>
            <p className="plate-empty-sub">
              Drag and drop a file here, click to browse, or use your camera.
            </p>
            <span className="plate-empty-cta">
              {multiple ? "Choose photos" : "Choose photo"}
            </span>
          </div>
        )}

        <input
          type="file"
          id="upload-input"
          multiple={multiple}
          accept={ACCEPT_ATTR}
          aria-describedby="plate-formats"
          disabled={busy}
          onChange={(event) => {
            const files = [...event.currentTarget.files];
            event.currentTarget.value = "";
            onPickFiles(files);
          }}
        />
      </label>

      <div className="plate-foot">
        <span id="filename" className="plate-filename" title={item?.name || ""}>
          {item?.name || "No photo selected"}
        </span>
        <span id="plate-formats" className="plate-formats">
          {multiple
            ? "Up to 8 images · JPEG, PNG, WebP, or AVIF · 8 MiB max"
            : "JPEG, PNG, WebP, or AVIF · 8 MiB max"}
        </span>
      </div>
    </section>
  );
}
