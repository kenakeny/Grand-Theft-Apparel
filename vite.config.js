import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  root: "frontend",
  base: "/static/",
  build: {
    outDir: "../static",
    emptyOutDir: false,
    assetsDir: "assets",
  },
});
