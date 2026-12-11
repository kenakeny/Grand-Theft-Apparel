import { CATALOG_FIELDS, EDITOR_RANKS, STOP_WORDS } from "./constants";

const STORAGE_KEY = "vice-vogue-studio-telemetry-v2";

export const DEFAULT_TELEMETRY = {
  xp: 0,
  streak: 0,
  runs: [],
  leaderboard: {},
  lastXpToast: "",
};

export function loadTelemetry() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return DEFAULT_TELEMETRY;
    const parsed = JSON.parse(raw);
    return {
      xp: typeof parsed.xp === "number" ? parsed.xp : 0,
      streak: typeof parsed.streak === "number" ? parsed.streak : 0,
      runs: Array.isArray(parsed.runs) ? parsed.runs.slice(-16) : [],
      leaderboard: parsed.leaderboard && typeof parsed.leaderboard === "object" ? parsed.leaderboard : {},
      lastXpToast: "",
    };
  } catch {
    return DEFAULT_TELEMETRY;
  }
}

export function saveTelemetry(state) {
  try {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        xp: state.xp,
        streak: state.streak,
        runs: state.runs.slice(-16),
        leaderboard: state.leaderboard,
      })
    );
  } catch {
    // Ignore storage quota / private mode failures
  }
}

export function getEditorRank(xp) {
  let current = EDITOR_RANKS[0];
  let next = EDITOR_RANKS[1] || null;
  for (let i = 0; i < EDITOR_RANKS.length; i += 1) {
    if (xp >= EDITOR_RANKS[i].minXp) {
      current = EDITOR_RANKS[i];
      next = EDITOR_RANKS[i + 1] || null;
    }
  }
  const span = next ? next.minXp - current.minXp : 1;
  const progress = next ? Math.min(100, Math.round(((xp - current.minXp) / span) * 100)) : 100;
  return { current, next, progress };
}

export function analyzeCatalogTokens(attributes, captionText) {
  const normalizedCaption = String(captionText || "").toLowerCase();
  const filled = [];
  for (const field of CATALOG_FIELDS) {
    const raw = String(attributes?.[field.name] ?? "").trim();
    if (!raw) continue;
    const lower = raw.toLowerCase();
    const stems = [lower];
    if (lower.endsWith("s") && lower.length > 3) stems.push(lower.slice(0, -1));
    if (lower === "handbags") stems.push("bag", "crossbody");
    const matched = Boolean(normalizedCaption) && stems.some((stem) => stem && normalizedCaption.includes(stem));
    filled.push({
      name: field.name,
      label: field.label,
      value: raw,
      matched,
    });
  }
  return {
    totalFields: CATALOG_FIELDS.length,
    filledCount: filled.length,
    matchedCount: filled.filter((item) => item.matched).length,
    coveragePct: Math.round((filled.length / CATALOG_FIELDS.length) * 100),
    tokens: filled,
  };
}

export function recordModelLatency(leaderboard, modelName, ms) {
  if (!modelName || typeof ms !== "number") return leaderboard;
  const prev = leaderboard[modelName] || { wins: 0, totalMs: 0, count: 0 };
  return {
    ...leaderboard,
    [modelName]: {
      wins: prev.wins,
      totalMs: prev.totalMs + ms,
      count: prev.count + 1,
    },
  };
}

export function recordModelWin(leaderboard, modelName) {
  if (!modelName) return leaderboard;
  const prev = leaderboard[modelName] || { wins: 0, totalMs: 0, count: 0 };
  return {
    ...leaderboard,
    [modelName]: {
      ...prev,
      wins: prev.wins + 1,
    },
  };
}

export function classifyCaptionTokens(captionText, attributes) {
  const text = String(captionText || "").trim();
  if (!text) return [];

  const activeAttrs = CATALOG_FIELDS.map((field) => {
    const raw = String(attributes?.[field.name] ?? "").trim();
    if (!raw) return null;
    const lower = raw.toLowerCase();
    const parts = lower.split(/[\s/-]+/).filter(Boolean);
    const stems = new Set([lower, ...parts]);
    for (const part of parts) {
      if (part.endsWith("s") && part.length > 3) stems.add(part.slice(0, -1));
    }
    if (lower === "handbags") {
      stems.add("bag");
      stems.add("crossbody");
    }
    return { field: field.name, label: field.label, value: raw, stems };
  }).filter(Boolean);

  return text.split(/\s+/).map((word, index) => {
    const clean = word.toLowerCase().replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, "");
    const cleanStem = clean.endsWith("s") && clean.length > 3 ? clean.slice(0, -1) : clean;

    let matchedAttr = null;
    if (clean) {
      for (const attr of activeAttrs) {
        if (attr.stems.has(clean) || (cleanStem && attr.stems.has(cleanStem))) {
          matchedAttr = attr;
          break;
        }
      }
    }

    if (matchedAttr) {
      return {
        key: `${word}-${index}`,
        word,
        kind: "catalog",
        sourceField: matchedAttr.label,
        sourceValue: matchedAttr.value,
      };
    }

    if (!clean || STOP_WORDS.has(clean)) {
      return {
        key: `${word}-${index}`,
        word,
        kind: "structural",
      };
    }

    return {
      key: `${word}-${index}`,
      word,
      kind: "pixel",
    };
  });
}
