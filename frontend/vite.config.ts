import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const apiProxyTarget = process.env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8000';
const devHost = process.env.VITE_DEV_HOST || '127.0.0.1';
const previewHost = process.env.VITE_PREVIEW_HOST || '127.0.0.1';

/**
 * Parse comma-separated explicit allowed hosts (e.g., ".e2b.app" in Arena preview).
 * When unset/empty, Vite keeps its safe default (localhost / 127.0.0.1 only).
 */
function parseAllowedHosts(raw: string | undefined): string[] | undefined {
  if (!raw || !raw.trim()) return undefined;
  const hosts = raw
    .split(',')
    .map((h) => h.trim())
    .filter(Boolean);
  return hosts.length > 0 ? hosts : undefined;
}

const allowedHosts = parseAllowedHosts(process.env.VITE_ALLOWED_HOSTS);

export default defineConfig({
  plugins: [react()],
  server: {
    host: devHost,
    port: 5173,
    strictPort: true,
    ...(allowedHosts ? { allowedHosts } : {}),
    proxy: {
      '/api': {
        target: apiProxyTarget,
        changeOrigin: false,
      },
    },
  },
  preview: {
    host: previewHost,
    port: 4173,
    ...(allowedHosts ? { allowedHosts } : {}),
    proxy: {
      '/api': {
        target: apiProxyTarget,
        changeOrigin: false,
      },
    },
  },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          'react-vendor': ['react', 'react-dom', 'react-router-dom'],
          'charts-vendor': ['recharts'],
          'motion-vendor': ['framer-motion'],
        },
      },
    },
  },
});
