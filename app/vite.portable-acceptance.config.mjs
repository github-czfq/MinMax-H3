import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 1421,
    strictPort: true,
    proxy: {
      "/v1": {
        target: "http://127.0.0.1:58484",
        ws: true,
        changeOrigin: false,
      },
    },
  },
});