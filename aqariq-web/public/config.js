// AqarIQ runtime configuration — loaded by index.html before the bundle.
//
// Edit this file AFTER `npm run build` on any static host to point the
// app at a backend served from another domain — no rebuild needed.
//
//   window.__AQARIQ_API_BASE_URL__ = "https://aqariq-api.onrender.com";
//
// Leave "" (or comment the line out) to fall back to the VITE_API_BASE_URL
// the bundle was built with, or to same-origin relative paths in dev
// (vite.config.ts proxies /api → localhost:8000).
//
// When the backend is on another origin, add the frontend's origin to
// the backend's CORS_ORIGINS (see the repo root .env.example).
window.__AQARIQ_API_BASE_URL__ = "";
