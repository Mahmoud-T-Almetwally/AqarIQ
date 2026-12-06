import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 3000,
    // The FastAPI backend runs on :8000 — proxy API calls in dev so the
    // browser talks to one origin (SSE included). In production the
    // VITE_API_BASE_URL env var points at the deployed Render service.
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
