export async function fetchStudioStatus(signal) {
  const [statusRes, modelsRes] = await Promise.all([
    fetch("/api/status", { signal }),
    fetch("/api/models", { signal }),
  ]);
  if (!statusRes.ok || !modelsRes.ok) {
    throw new Error("Could not reach the studio API.");
  }
  const status = await statusRes.json();
  const modelsData = await modelsRes.json();
  return {
    ready: Boolean(status.ready && modelsData.models?.length),
    defaultModel: modelsData.default ?? status.model ?? "",
    models: Array.isArray(modelsData.models) ? modelsData.models : [],
  };
}

function resolveFileBlob(item) {
  if (!item?.file) {
    throw new Error("Upload a garment photo before generating a caption.");
  }
  return { blob: item.file, filename: item.name || item.file.name || "product.jpg" };
}

function cleanAttributes(attributes) {
  return Object.fromEntries(
    Object.entries(attributes || {}).filter(([, value]) => String(value ?? "").trim() !== "")
  );
}

async function parseError(response, fallback) {
  try {
    const data = await response.json();
    if (typeof data.detail === "string") return data.detail;
  } catch {
    // Ignore non-JSON bodies
  }
  return fallback;
}

export async function requestSingleCaption(item, attributes, model) {
  const body = new FormData();
  const { blob, filename } = resolveFileBlob(item);
  body.append("image", blob, filename);
  body.append("metadata", JSON.stringify(cleanAttributes(attributes)));
  if (model) body.append("model", model);

  const response = await fetch("/api/caption", { method: "POST", body });
  if (!response.ok) {
    throw new Error(await parseError(response, "Check the photo and catalog details."));
  }
  return response.json();
}

export async function requestCompareCaptions(item, attributes, first, second) {
  const body = new FormData();
  const { blob, filename } = resolveFileBlob(item);
  body.append("image", blob, filename);
  body.append("metadata", JSON.stringify(cleanAttributes(attributes)));
  body.append("first", first);
  body.append("second", second);

  const response = await fetch("/api/compare", { method: "POST", body });
  if (!response.ok) {
    throw new Error(await parseError(response, "Choose two different caption models."));
  }
  return response.json();
}

export async function requestBatchCaptions(items, attributes, model) {
  const body = new FormData();
  for (const item of items) {
    const { blob, filename } = resolveFileBlob(item);
    body.append("images", blob, filename);
  }
  body.append("metadata", JSON.stringify(cleanAttributes(attributes)));
  if (model) body.append("model", model);

  const response = await fetch("/api/batch", { method: "POST", body });
  if (!response.ok) {
    throw new Error(await parseError(response, "Batch captioning failed. Check the selected photos."));
  }
  return response.json();
}

export async function requestDeepXai(item, attributes, model) {
  const body = new FormData();
  const { blob, filename } = resolveFileBlob(item);
  body.append("image", blob, filename);
  body.append("metadata", JSON.stringify(cleanAttributes(attributes)));
  if (model) body.append("model", model);

  const response = await fetch("/api/xai", { method: "POST", body });
  if (!response.ok) {
    throw new Error(await parseError(response, "Deep XAI analysis failed."));
  }
  return response.json();
}

export function downloadResults(items, format) {
  const rows = items.flatMap((row, index) =>
    (row.results || []).map(({ explanation, ...result }) => ({
      position: index + 1,
      filename: row.name,
      ...result,
    }))
  );
  const fields = ["position", "filename", "model", "caption", "inference_ms"];
  const quote = (value) => {
    let field = String(value ?? "");
    if (/^[\s]*[=+\-@]/.test(field) || /^[\t\r\n]/.test(field)) {
      field = "'" + field;
    }
    return '"' + field.replaceAll('"', '""') + '"';
  };
  const content =
    format === "json"
      ? JSON.stringify(rows, null, 2)
      : [
          fields.join(","),
          ...rows.map((row) => fields.map((field) => quote(row[field])).join(",")),
        ].join("\r\n");

  const mime = format === "json" ? "application/json" : "text/csv;charset=utf-8";
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `vice-vogue-captions.${format}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
