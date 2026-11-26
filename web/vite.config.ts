import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// 开发时把 /api 代理到本地 FastAPI（默认 8760 端口）
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5273,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8760', changeOrigin: true },
    },
  },
  build: { outDir: 'dist', emptyOutDir: true },
})
