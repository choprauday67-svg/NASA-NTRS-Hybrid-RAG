import path from "node:path"
import react from "@vitejs/plugin-react"
import tailwindcss from "@tailwindcss/vite"
import { defineConfig } from "vite"

// Built files go to ../static, which FastAPI serves at "/". In dev, `npm run dev` proxies the API.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "src") } },
  build: { outDir: path.resolve(import.meta.dirname, "../static"), emptyOutDir: true },
  server: {
    port: 5173,
    proxy: { "/ask": "http://localhost:8000", "/health": "http://localhost:8000" },
  },
})
