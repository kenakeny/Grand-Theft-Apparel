const form = document.querySelector("#studio");
const upload = document.querySelector("#upload");
const zone = document.querySelector("#drop-zone");
const preview = document.querySelector("#preview");
const generate = document.querySelector("#generate");
const copy = document.querySelector("#copy");
const sample = document.querySelector("#sample");
const caption = document.querySelector("#caption");
const source = document.querySelector("#result-source");
const feedback = document.querySelector("#feedback");
const modelStatus = document.querySelector("#model-status");
const sampleUrl = preview.getAttribute("src");
const sampleCaption = caption.textContent;
const sampleAttributes = {articleType: "Handbags", baseColour: "Brown", usage: "Casual"};
const accepted = ["image/jpeg", "image/png", "image/webp"];
let file;
let objectUrl;
let ready = false;
let busy = false;

function message(text = "") {
  feedback.textContent = text;
  feedback.hidden = !text;
}

function result(text, label = "") {
  caption.textContent = text || "Your caption will appear here.";
  source.textContent = label;
  copy.disabled = !text;
  copy.firstChild.textContent = "Copy ";
}

function showPhoto(url, name, alt) {
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = file ? url : null;
  preview.src = url;
  preview.alt = alt;
  document.querySelector("#filename").textContent = name;
}

function loadSample() {
  if (busy) return;
  file = undefined;
  form.reset();
  for (const [key, value] of Object.entries(sampleAttributes)) form.elements[key].value = value;
  showPhoto(sampleUrl, "sample-crossbody.jpg", "Sample rust-brown crossbody bag with a brass-tone buckle");
  result(sampleCaption, "Sample caption");
  message();
}

function selectFile(candidate) {
  if (!candidate || busy) return;
  if ((candidate.type && !accepted.includes(candidate.type)) || candidate.size > 8 * 1024 * 1024 || !candidate.size) {
    message("Choose a non-empty JPG, PNG or WebP up to 8 MiB.");
    return;
  }
  form.reset();
  file = candidate;
  showPhoto(URL.createObjectURL(file), file.name, "Uploaded product photo");
  result("");
  message(ready ? "" : "A local model is required to caption uploads.");
}

upload.addEventListener("change", () => {
  const candidate = upload.files[0];
  upload.value = "";
  selectFile(candidate);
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
  selectFile(event.dataTransfer.files[0]);
});
form.addEventListener("input", event => {
  if (event.target !== upload) result("");
});

function syncing(active) {
  busy = active;
  generate.disabled = active || !ready;
  generate.firstChild.textContent = active ? "Generating… " : "Generate caption ";
  sample.disabled = active;
  for (const input of form.querySelectorAll("input")) input.disabled = active;
  form.setAttribute("aria-busy", String(active));
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || !ready) return;
  const attributes = Object.fromEntries([...new FormData(form)].filter(([, value]) => value.trim()));
  syncing(true);
  message();
  try {
    const body = new FormData();
    if (file) body.append("image", file);
    else {
      const photo = await fetch(sampleUrl);
      if (!photo.ok) throw new Error("The sample photo is unavailable.");
      body.append("image", await photo.blob(), "sample-crossbody.jpg");
    }
    body.append("metadata", JSON.stringify(attributes));
    const response = await fetch("/api/caption", {method: "POST", body});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the image and catalog details.");
    result(data.caption, data.model);
  } catch (error) {
    message(error.message || "Caption generation failed. Try again.");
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

loadSample();
try {
  const response = await fetch("/api/status");
  if (!response.ok) throw new Error();
  const status = await response.json();
  ready = status.ready;
  modelStatus.dataset.ready = String(ready);
  modelStatus.textContent = ready ? status.model + " ready" : "Sample mode · model offline";
  if (file && ready) message();
  syncing(false);
} catch {
  modelStatus.textContent = "API unavailable";
}
