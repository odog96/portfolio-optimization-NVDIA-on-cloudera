import { defineConfig } from "vite";

// The built page goes to demo/static, which the Python server serves and which
// is committed, so the Cloudera AI runtime needs no Node.js.
// `npm run dev` proxies the API to a server started with
//   uvicorn server.app:app --app-dir demo --port 8090
export default defineConfig({
  base: "./",
  build: { outDir: "../static", emptyOutDir: true, chunkSizeWarningLimit: 1200 },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8090",
      "/diagrams": "http://127.0.0.1:8090",
    },
  },
});
