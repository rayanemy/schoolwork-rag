import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// during development, api calls go to the fastapi server
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:8000" } },
});
