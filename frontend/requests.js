export async function requestCaption(item, attributes, model, compare) {
  const body = new FormData();
  if (item.file) body.append("image", item.file);
  else {
    const photo = await fetch(item.url);
    if (!photo.ok) throw new Error("The sample photo is unavailable.");
    body.append("image", await photo.blob(), item.name);
  }
  body.append("metadata", JSON.stringify(attributes));
  if (compare) {
    body.append("first", model);
    body.append("second", compare);
  } else body.append("model", model);
  const response = await fetch(compare ? "/api/compare" : "/api/caption", {method: "POST", body});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Check the photo and catalog details.");
  return Array.isArray(data) ? data : [data];
}

export function downloadResults(items, format) {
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
