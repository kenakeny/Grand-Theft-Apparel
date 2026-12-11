import {useEffect, useRef, useState} from "react";
import {createRoot} from "react-dom/client";
import {downloadResults, requestCaption} from "./requests";

const sampleUrl = "/static/sample.jpg";
const sampleAlt = "Sample rust-brown crossbody bag with a brass-tone buckle";
const sample = {
  url: sampleUrl, name: "sample-crossbody.jpg",
  results: [{caption: "Rust-brown crossbody bag with a pebbled finish and brass-tone buckle.", model: "Sample caption"}],
};
const sampleAttributes = {articleType: "Handbags", baseColour: "Brown", usage: "Casual"};
const catalogFields = [
  ["articleType", "Article type", "Handbags"], ["baseColour", "Base colour", "Brown"],
  ["gender", "Gender", "Unisex"], ["usage", "Usage", "Casual"],
  ["masterCategory", "Master category", "Accessories"], ["subCategory", "Subcategory", "Bags"],
  ["season", "Season", "Fall"], ["year", "Year", "2012"],
];
const accepted = ["image/jpeg", "image/png", "image/webp"];

function CaptionResult({result, index, overlay, toggleOverlay}) {
  const secondary = index === 1;
  return <>
    <p className="caption" id={secondary ? "comparison-caption" : "caption"} aria-live="polite">
      {result?.caption ?? "Your caption will appear here."}
    </p>
    {result && <span className="result-meta" id={secondary ? "comparison-source" : "result-source"}>
      {result.model}{result.inference_ms != null && " · " + result.inference_ms + " ms"}
    </span>}
    {result?.explanation && <button className="text-button" type="button"
      id={secondary ? "comparison-overlay" : "overlay"} aria-pressed={overlay === index}
      onClick={() => toggleOverlay(index)}>
      {overlay === index ? "Show original" : "Show explanation"}
    </button>}
  </>;
}

function Camera({dialogRef, onPhoto, onError}) {
  const video = useRef(null);
  const [ready, setReady] = useState(false);
  const [active, setActive] = useState(false);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    let stream;
    const player = video.current;
    async function connect() {
      try {
        stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: "environment"}}, audio: false});
        if (cancelled) stream.getTracks().forEach(track => track.stop());
        else player.srcObject = stream;
      } catch {
        if (!cancelled) {
          onError("Camera unavailable. Check permissions or choose a photo.");
          dialogRef.current.close();
        }
      }
    }
    connect();
    return () => {
      cancelled = true;
      stream?.getTracks().forEach(track => track.stop());
      player.srcObject = null;
    };
  }, [active]);

  function capture() {
    const player = video.current;
    setReady(false);
    const canvas = document.createElement("canvas");
    canvas.width = player.videoWidth;
    canvas.height = player.videoHeight;
    canvas.getContext("2d").drawImage(player, 0, 0);
    canvas.toBlob(blob => {
      if (!dialogRef.current.open) return;
      if (blob) onPhoto([new File([blob], "camera-product.jpg", {type: "image/jpeg"})]);
      dialogRef.current.close();
    }, "image/jpeg", .9);
  }

  return <dialog id="camera-dialog" ref={dialogRef} aria-labelledby="camera-title"
    onToggle={event => {
      setActive(event.newState === "open");
      setReady(false);
    }}>
    <div className="panel-head"><h2 id="camera-title">Capture a product photo</h2></div>
    <video ref={video} autoPlay muted playsInline onLoadedData={() => setReady(true)} />
    <div className="actions">
      <button type="button" className="text-button" id="camera-close" onClick={() => dialogRef.current.close()}>Close</button>
      <button type="button" className="text-button" id="camera-capture" disabled={!ready} onClick={capture}>Take photo</button>
    </div>
  </dialog>;
}

function Studio() {
  const [items, setItems] = useState([sample]);
  const [selected, setSelected] = useState(0);
  const [attributes, setAttributes] = useState(sampleAttributes);
  const [registry, setRegistry] = useState(null);
  const [model, setModel] = useState("");
  const [compare, setCompare] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [copied, setCopied] = useState(false);
  const camera = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    async function loadModels() {
      try {
        const response = await fetch("/api/models", {signal: controller.signal});
        if (!response.ok) throw new Error();
        const data = await response.json();
        setRegistry(data.models);
        setModel(data.default ?? "");
      } catch {
        if (!controller.signal.aborted) setRegistry(false);
      }
    }
    loadModels();
    return () => controller.abort();
  }, []);

  const ready = !!registry?.length;
  const item = items[selected];
  const [primary, secondary] = item.results;
  const explanation = item.results[item.overlay]?.explanation;
  const completed = items.filter(row => row.results.length).length;
  const failed = items.filter(row => row.error).length;
  const exportable = items.some(row => row.results.some(result => result.inference_ms != null));

  function replaceItems(next, details) {
    for (const previous of items) if (previous.file) URL.revokeObjectURL(previous.url);
    setItems(next);
    setSelected(0);
    setAttributes(details);
    setCopied(false);
  }

  function pickFiles(files) {
    if (!files.length || busy) return;
    if (files.length > 8) return setFeedback("Choose up to eight product photos.");
    if (files.some(file => (file.type && !accepted.includes(file.type)) || !file.size || file.size > 8 * 1024 * 1024)) {
      return setFeedback("Choose non-empty JPG, PNG or WebP photos up to 8 MiB each.");
    }
    replaceItems(files.map(file => ({file, url: URL.createObjectURL(file), name: file.name, results: []})), {});
    setFeedback("");
  }

  function clearResults() {
    setItems(current => current.map(row => ({...row, results: [], error: "", overlay: null})));
    setCopied(false);
    setFeedback("");
  }

  function updateItem(index, patch) {
    setItems(current => current.map((row, position) => position === index ? {...row, ...patch} : row));
  }

  async function generate(event) {
    event.preventDefault();
    if (!ready || busy) return;
    const details = Object.fromEntries(Object.entries(attributes).filter(([, value]) => value.trim()));
    setBusy(true);
    clearResults();
    try {
      for (const [index, row] of items.entries()) {
        updateItem(index, {running: true});
        try {
          const results = await requestCaption(row, details, model, compare);
          updateItem(index, {results, running: false});
        } catch (error) {
          updateItem(index, {error: error.message || "Caption generation failed.", running: false});
        }
      }
    } finally {
      setBusy(false);
    }
  }

  function fields(start, end) {
    return catalogFields.slice(start, end).map(([name, label, example]) =>
      <label key={name}>{label}
        <input name={name} value={attributes[name] ?? ""} placeholder={"e.g. " + example}
          maxLength={name === "year" ? 4 : 100} inputMode={name === "year" ? "numeric" : undefined}
          pattern={name === "year" ? "[0-9]{4}" : undefined} disabled={busy}
          onChange={event => {
            setAttributes({...attributes, [name]: event.target.value});
            clearResults();
          }} />
      </label>
    );
  }

  function openCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setFeedback("Camera capture needs HTTPS or localhost and a supported browser.");
      return;
    }
    camera.current.showModal();
  }

  const toggleOverlay = index => updateItem(selected, {overlay: item.overlay === index ? null : index});
  const status = registry === null ? "Checking model" : registry === false ? "API unavailable" : ready ?
    registry.length + (registry.length === 1 ? " model ready" : " models ready") : "Sample mode · model offline";

  return <>
    <header className="topbar"><div className="wrap topbar-inner">
      <a className="brand" href="/" aria-label="Vice Vogue home"><img src="/static/vice-vogue.png" alt="Vice Vogue" /></a>
      <div className="nav-tools">
        <span className="model-status" id="model-status" role="status" data-ready={ready}>{status}</span>
        <a className="api-link" href="/docs">API docs <span aria-hidden="true">↗</span></a>
      </div>
    </div></header>
    <main className="wrap" data-enter>
      <div className="intro"><h1>Caption studio</h1><p>Turn product photos and optional catalog details into captions.</p></div>
      <form id="studio" onSubmit={generate} aria-busy={busy}>
        <div className="workspace">
          <section className="photo-panel" aria-labelledby="photo-title">
            <div className="panel-head">
              <h2 id="photo-title">Product photo</h2>
              <div className="actions">
                <button className="text-button" type="button" id="camera" disabled={busy} onClick={openCamera}>Camera</button>
                <button className="text-button" type="button" id="sample" disabled={busy} onClick={() => {
                  replaceItems([sample], sampleAttributes);
                  setFeedback("");
                }}>Use sample <span aria-hidden="true">↗</span></button>
              </div>
            </div>
            <label className={"photo" + (dragging ? " dragging" : "")} id="drop-zone" htmlFor="upload"
              onDragOver={event => {event.preventDefault(); if (!busy) setDragging(true);}}
              onDragLeave={() => setDragging(false)}
              onDrop={event => {
                event.preventDefault();
                setDragging(false);
                pickFiles([...event.dataTransfer.files]);
              }}>
              <img id="preview" src={explanation || item.url}
                alt={explanation ? "Model explanation overlay" : item.file ? "Uploaded product photo" : sampleAlt} />
              <span className="photo-action"><span aria-hidden="true">↑</span> Choose photos</span>
              <input type="file" id="upload" multiple accept={accepted.join(",")} aria-describedby="formats" disabled={busy}
                onChange={event => {
                  const files = [...event.currentTarget.files];
                  event.currentTarget.value = "";
                  pickFiles(files);
                }} />
            </label>
            <div className="photo-foot"><span id="filename">{item.name}</span><span id="formats">Up to 8 · JPG, PNG, WebP</span></div>
            {items.length > 1 && <div className="batch-queue" id="batch-queue">
              <p role="status" id="batch-summary">{completed} of {items.length} captioned{failed ? " · " + failed + " failed" : ""}</p>
              <ol id="batch-items" aria-label="Photos in batch">
                {items.map((row, index) => <li key={row.url}>
                  <button type="button" aria-current={selected === index} onClick={() => {
                    setSelected(index);
                    setCopied(false);
                    setFeedback("");
                  }}>
                    <span>{row.name}</span><span>{row.running ? "Running" : row.error ? "Failed" : row.results.length ? "Ready" : "Queued"}</span>
                  </button>
                </li>)}
              </ol>
            </div>}
          </section>
          <div className="work-panel">
            <section className="result" aria-labelledby="result-title">
              <div className="panel-head">
                <h2 id="result-title">Caption</h2>
                <button className="text-button" type="button" id="copy" disabled={!primary} onClick={async () => {
                  try { await navigator.clipboard.writeText(primary.caption); setCopied(true); }
                  catch { setFeedback("Clipboard unavailable. Select the caption to copy it."); }
                }}>{copied ? "Copied" : "Copy"} <span aria-hidden="true">↗</span></button>
              </div>
              <CaptionResult result={primary} index={0} overlay={item.overlay} toggleOverlay={toggleOverlay} />
              {secondary && <article id="comparison" className="comparison">
                <CaptionResult result={secondary} index={1} overlay={item.overlay} toggleOverlay={toggleOverlay} />
              </article>}
              {exportable && <div className="actions exports" id="exports">
                <button className="text-button" type="button" id="export-json" onClick={() => downloadResults(items, "json")}>Export JSON ↓</button>
                <button className="text-button" type="button" id="export-csv" onClick={() => downloadResults(items, "csv")}>Export CSV ↓</button>
              </div>}
            </section>
            <section className="details" aria-labelledby="details-title">
              <div className="panel-head"><h2 id="details-title">Catalog details</h2>
                <span className="muted" id="details-scope">{items.length > 1 ? "Optional · shared by batch" : "Optional"}</span>
              </div>
              <div className="fields">{fields(0, 4)}</div>
              <details><summary>More catalog fields</summary><div className="fields extra">{fields(4, 8)}</div></details>
              {ready && <div id="model-controls" className="fields extra">
                <label>Caption model <select id="model" value={model} disabled={busy} onChange={event => {
                  const next = event.target.value;
                  setModel(next);
                  if (compare === next) setCompare("");
                  clearResults();
                }}>{registry.map(name => <option key={name}>{name}</option>)}</select></label>
                {registry.length > 1 && <label id="compare-control">Compare with <select id="compare" value={compare} disabled={busy}
                  onChange={event => {setCompare(event.target.value); clearResults();}}>
                  <option value="">Off</option>
                  {registry.filter(name => name !== model).map(name => <option key={name}>{name}</option>)}
                </select></label>}
              </div>}
              <button className="primary" type="submit" id="generate" disabled={busy || !ready}>
                {busy ? "Generating…" : items.length > 1 ? "Generate batch" : "Generate caption"} <span aria-hidden="true">→</span>
              </button>
              <p className="feedback" id="feedback" role="status" hidden={!feedback && !item.error && !(item.file && !ready)}>
                {feedback || item.error || (item.file && !ready ? "A local model is required to caption uploads." : "")}
              </p>
            </section>
          </div>
        </div>
      </form>
      <footer><span>Grand Theft Apparel</span><a href="https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset">Fashion Product Images dataset ↗</a></footer>
    </main>
    <Camera dialogRef={camera} onPhoto={pickFiles} onError={setFeedback} />
  </>;
}

createRoot(document.getElementById("root")).render(<Studio />);
