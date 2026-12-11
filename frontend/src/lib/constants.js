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
