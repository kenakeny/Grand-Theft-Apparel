const $ = selector => document.querySelector(selector);
const form = $("#studio");
const upload = $("#upload");
const zone = $("#drop-zone");
const preview = $("#preview");
const generate = $("#generate");
const copy = $("#copy");
const sample = $("#sample");
const caption = $("#caption");
const source = $("#result-source");
const feedback = $("#feedback");
const modelStatus = $("#model-status");
const model = $("#model");
const compare = $("#compare");
const overlay = $("#overlay");
const comparisonOverlay = $("#comparison-overlay");
const camera = $("#camera");
const dialog = $("#camera-dialog");
const video = dialog.querySelector("video");
const capture = $("#camera-capture");
const sampleUrl = preview.getAttribute("src");
const sampleAlt = preview.alt;
const sampleCaption = caption.textContent;
const sampleAttributes = {articleType: "Handbags", baseColour: "Brown", usage: "Casual"};
const accepted = ["image/jpeg", "image/png", "image/webp"];
let items = [];
let selected = 0;
let ready = false;
let busy = false;
let modelNames = [];

function message(text = "") {
  feedback.textContent = text;
  feedback.hidden = !text;
}

function render() {
  const item = items[selected];
  const [primary, secondary] = item.results;
  const explanation = item.results[item.overlay]?.explanation;
  const url = explanation || item.url;
  if (preview.getAttribute("src") !== url) preview.src = url;
  preview.alt = explanation ? "Model explanation overlay" : item.file ? "Uploaded product photo" : sampleAlt;
  $("#filename").textContent = item.name;
  caption.textContent = primary?.caption ?? "Your caption will appear here.";
  source.textContent = primary ? predictionLabel(primary) : "";
  copy.disabled = !primary;
  copy.firstChild.textContent = "Copy ";
  [overlay, comparisonOverlay].forEach((button, index) => {
    const showing = item.overlay === index;
    button.hidden = !item.results[index]?.explanation;
    button.textContent = showing ? "Show original" : "Show explanation";
    button.setAttribute("aria-pressed", String(showing));
  });
  $("#comparison").hidden = !secondary;
  $("#comparison-caption").textContent = secondary?.caption ?? "";
  $("#comparison-source").textContent = secondary ? predictionLabel(secondary) : "";
  $("#exports").hidden = !items.some(row => row.results.some(result => result.inference_ms != null));
  $("#batch-queue").hidden = items.length < 2;
  $("#details-scope").textContent = items.length > 1 ? "Optional · shared by batch" : "Optional";
  const completed = items.filter(row => row.results.length).length;
  const failed = items.filter(row => row.error).length;
  $("#batch-summary").textContent = completed + " of " + items.length + " captioned" + (failed ? " · " + failed + " failed" : "");
  const queue = $("#batch-items");
  if (queue.children.length !== items.length) {
    queue.replaceChildren(...items.map((row, index) => {
      const li = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      const name = document.createElement("span");
      const state = document.createElement("span");
      button.append(name, state);
      button.addEventListener("click", () => {
        selected = index;
        message(items[selected].error || "");
        render();
      });
      li.append(button);
      return li;
    }));
  }
  items.forEach((row, index) => {
    const button = queue.children[index].firstElementChild;
    button.children[0].textContent = row.name;
    button.children[1].textContent = row.error ? "Failed" : row.results.length ? "Ready" : row.running ? "Running" : "Queued";
    button.setAttribute("aria-current", String(index === selected));
  });
}

function predictionLabel(result) {
  return result.model + (result.inference_ms == null ? "" : " · " + result.inference_ms + " ms");
}

function replaceItems(next) {
  for (const item of items) if (item.file) URL.revokeObjectURL(item.url);
  items = next;
  selected = 0;
  $("#batch-items").replaceChildren();
  render();
  syncing(false);
}

function loadSample() {
  if (busy) return;
  for (const input of form.querySelectorAll("input[name]")) input.value = sampleAttributes[input.name] ?? "";
  replaceItems([{url: sampleUrl, name: "sample-crossbody.jpg", results: [{caption: sampleCaption, model: "Sample caption"}]}]);
  message();
}

function selectFiles(files) {
  if (!files.length || busy) return;
  if (files.length > 8) {
    message("Choose up to eight product photos.");
    return;
  }
  if (files.some(file => (file.type && !accepted.includes(file.type)) || file.size > 8 * 1024 * 1024 || !file.size)) {
    message("Choose non-empty JPG, PNG or WebP photos up to 8 MiB each.");
    return;
  }
  for (const input of form.querySelectorAll("input[name]")) input.value = "";
  replaceItems(files.map(file => ({file, url: URL.createObjectURL(file), name: file.name, results: []})));
  message(ready ? "" : "A local model is required to caption uploads.");
}

upload.addEventListener("change", () => {
  const files = [...upload.files];
  upload.value = "";
  selectFiles(files);
});
sample.addEventListener("click", loadSample);
zone.addEventListener("dragover", event => {
  event.preventDefault();
  if (!busy) zone.classList.add("dragging");
});
zone.addEventListener("dragleave", () => zone.classList.remove("dragging"));
zone.addEventListener("drop", event => {
  event.preventDefault();
  zone.classList.remove("dragging");
  selectFiles([...event.dataTransfer.files]);
});

function resetResults() {
  for (const item of items) Object.assign(item, {results: [], error: "", overlay: null});
  render();
}

form.addEventListener("input", event => {
  if (event.target.matches("input[name]")) resetResults();
});
model.addEventListener("change", () => {
  const previous = compare.value;
  compare.replaceChildren(new Option("Off", ""), ...modelNames.filter(name => name !== model.value).map(name => new Option(name)));
  if (previous !== model.value && modelNames.includes(previous)) compare.value = previous;
  resetResults();
});
compare.addEventListener("change", resetResults);
[overlay, comparisonOverlay].forEach((button, index) => {
  button.addEventListener("click", () => {
    const item = items[selected];
    item.overlay = item.overlay === index ? null : index;
    render();
  });
});

function syncing(active) {
  busy = active;
  generate.disabled = active || !ready;
  generate.firstChild.textContent = active ? "Generating… " : items.length > 1 ? "Generate batch " : "Generate caption ";
  for (const control of form.querySelectorAll("input, select, #sample, #camera")) control.disabled = active;
  form.setAttribute("aria-busy", String(active));
}

async function runCaption(item, attributes) {
  const body = new FormData();
  if (item.file) body.append("image", item.file);
  else {
    const photo = await fetch(sampleUrl);
    if (!photo.ok) throw new Error("The sample photo is unavailable.");
    body.append("image", await photo.blob(), item.name);
  }
  body.append("metadata", JSON.stringify(attributes));
  if (compare.value) {
    body.append("first", model.value);
    body.append("second", compare.value);
  } else body.append("model", model.value);
  const response = await fetch(compare.value ? "/api/compare" : "/api/caption", {method: "POST", body});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the photo and catalog details.");
  return Array.isArray(data) ? data : [data];
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || !ready) return;
  const attributes = Object.fromEntries([...new FormData(form)].filter(([, value]) => value.trim()));
  syncing(true);
  resetResults();
  message();
  try {
    for (const item of items) {
      item.running = true;
      render();
      try {
        item.results = await runCaption(item, attributes);
      } catch (error) {
        item.error = error.message || "Caption generation failed.";
      } finally {
        item.running = false;
        render();
      }
    }
    message(items[selected].error || "");
  } finally {
    syncing(false);
  }
});

copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(caption.textContent);
    copy.firstChild.textContent = "Copied ";
  } catch {
    message("Clipboard unavailable. Select the caption to copy it.");
  }
});

function exportResults(format) {
  const rows = items.flatMap((row, index) => row.results.map(({explanation, ...result}) => ({
    position: index + 1, filename: row.name, ...result,
  })));
  const fields = ["position", "filename", "model", "caption", "inference_ms"];
  const quote = value => {
    let field = String(value ?? "");
    if (/^[\s]*[=+\-@]/.test(field) || /^[\t\r\n]/.test(field)) field = "'" + field;
    return '"' + field.replaceAll('"', '""') + '"';
  };
  const content = format === "json" ? JSON.stringify(rows, null, 2)
    : [fields.join(","), ...rows.map(row => fields.map(field => quote(row[field])).join(","))].join("\r\n");
  const url = URL.createObjectURL(new Blob([content], {type: format === "json" ? "application/json" : "text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "hemline-captions." + format;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("#export-json").addEventListener("click", () => exportResults("json"));
$("#export-csv").addEventListener("click", () => exportResults("csv"));

camera.addEventListener("click", async () => {
  if (!navigator.mediaDevices?.getUserMedia) {
    message("Camera capture needs HTTPS or localhost and a supported browser.");
    return;
  }
  capture.disabled = true;
  dialog.showModal();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video: {facingMode: {ideal: "environment"}}, audio: false});
    if (dialog.open) video.srcObject = stream;
    else stream.getTracks().forEach(track => track.stop());
  } catch {
    if (dialog.open) dialog.close();
    message("Camera unavailable. Check camera permissions or choose a photo.");
  }
});
video.addEventListener("loadeddata", () => { capture.disabled = false; });
$("#camera-close").addEventListener("click", () => dialog.close());
dialog.addEventListener("close", () => {
  video.srcObject?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
});
capture.addEventListener("click", () => {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob(blob => {
    if (blob) selectFiles([new File([blob], "camera-product.jpg", {type: "image/jpeg"})]);
    dialog.close();
  }, "image/jpeg", .9);
});

loadSample();
try {
  const response = await fetch("/api/models");
  if (!response.ok) throw new Error();
  const registry = await response.json();
  modelNames = registry.models;
  ready = !!modelNames.length;
  model.replaceChildren(...modelNames.map(name => new Option(name)));
  model.value = registry.default ?? "";
  compare.replaceChildren(new Option("Off", ""), ...modelNames.slice(1).map(name => new Option(name)));
  $("#model-controls").hidden = !ready;
  $("#compare-control").hidden = modelNames.length < 2;
  modelStatus.dataset.ready = String(ready);
  modelStatus.textContent = ready ? modelNames.length + (modelNames.length === 1 ? " model ready" : " models ready") : "Sample mode · model offline";
  if (items[selected].file && ready) message();
  syncing(false);
} catch {
  modelStatus.textContent = "API unavailable";
}
