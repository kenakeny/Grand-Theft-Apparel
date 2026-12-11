export const WORDMARK_URL = "/static/vice-vogue.png";

export const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp", "image/avif"];
export const ACCEPT_ATTR = [...ACCEPTED_TYPES, ".avif"].join(",");
export const MAX_FILE_BYTES = 8 * 1024 * 1024;
export const MAX_BATCH_FILES = 8;

export const EMPTY_ATTRIBUTES = {
  articleType: "",
  baseColour: "",
  gender: "",
  usage: "",
  masterCategory: "",
  subCategory: "",
  season: "",
  year: "",
};

export const CATALOG_FIELDS = [
  { name: "articleType", label: "Article type", placeholder: "e.g. Handbags", primary: true },
  { name: "baseColour", label: "Base colour", placeholder: "e.g. Brown", primary: true },
  { name: "gender", label: "Gender", placeholder: "e.g. Unisex", primary: true },
  { name: "usage", label: "Usage", placeholder: "e.g. Casual", primary: true },
  { name: "masterCategory", label: "Master category", placeholder: "e.g. Accessories", primary: false },
  { name: "subCategory", label: "Subcategory", placeholder: "e.g. Bags", primary: false },
  { name: "season", label: "Season", placeholder: "e.g. Fall", primary: false },
  { name: "year", label: "Year", placeholder: "e.g. 2012", primary: false, isYear: true },
];

export const XP_REWARDS = {
  CAPTION: 25,
  DUEL: 40,
  BATCH: 60,
  EXPLANATION: 15,
  RICH_METADATA: 10,
  CROWN_VOTE: 15,
};

export const EDITOR_RANKS = [
  { name: "Intern Stylist", minXp: 0 },
  { name: "Lookbook Assistant", minXp: 75 },
  { name: "Runway Copywriter", minXp: 175 },
  { name: "Senior Fashion Editor", minXp: 325 },
  { name: "Vice Vogue Director", minXp: 550 },
];

export const MODEL_SPECS = {
  "Intermediate ViT Fusion": {
    encoder: "FashionSigLIP (6×768 tokens)",
    fusion: "Intermediate (3-seed KV-cached ensemble)",
    decoding: "Beam 3 · lp 1.0",
    precision: "INT8 (402.8 MB)",
    usesMetadata: "Yes (8 styles.csv fields)",
    xaiMethod: "FashionSigLIP 14×14 Patch Cosine Saliency",
  },
  "Late ViT Fusion": {
    encoder: "FashionSigLIP (6×768 tokens)",
    fusion: "Late (2-layer Transformer decoder)",
    decoding: "Greedy · beam 1 · lp 0.0",
    precision: "INT8 (34.5 MB)",
    usesMetadata: "Yes (8 styles.csv fields)",
    xaiMethod: "FashionSigLIP 14×14 Patch Cosine Saliency",
  },
  "Early CNN Fusion": {
    encoder: "ResNet-50 (2048-d pooled)",
    fusion: "Early (image-conditioned LSTM)",
    decoding: "Greedy · beam 1 · lp 0.7",
    precision: "FP32 (9.9 MB)",
    usesMetadata: "No (vision-only)",
    xaiMethod: "ResNet-50 Occlusion Sensitivity",
  },
  "Intermediate CNN Fusion": {
    encoder: "ResNet-50 (2048-d pooled)",
    fusion: "Intermediate (LSTM hidden + projected image concat)",
    decoding: "Greedy · beam 1 · lp 0.7",
    precision: "FP32 (10.1 MB)",
    usesMetadata: "No (vision-only)",
    xaiMethod: "ResNet-50 Occlusion Sensitivity",
  },
  "Late CNN Fusion": {
    encoder: "ResNet-50 (2048-d pooled)",
    fusion: "Late (0.65 Image + 0.35 Language)",
    decoding: "Beam 5 · lp 1.0",
    precision: "FP32 (16.5 MB)",
    usesMetadata: "No (vision-only)",
    xaiMethod: "ResNet-50 Occlusion Sensitivity",
  },
};

export const STOP_WORDS = new Set([
  "a", "an", "and", "at", "by", "for", "from", "in", "is", "of", "on", "or",
  "the", "to", "with", "into", "over", "its", "this", "that", "has", "have",
]);
