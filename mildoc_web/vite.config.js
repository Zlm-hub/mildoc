import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 客户前端构建配置
// base 设为 /chat/ —— 客户聊天由 admin (8800/chat) 托管，资源路径需带前缀
export default defineConfig({
  base: '/chat/',
  plugins: [vue()],
  server: {
    port: 5173,
    // 开发态：把 /api 代理到 admin 端口（避免跨域）
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8800',
        changeOrigin: true
      }
    }
  },
  build: {
    outDir: 'dist',
    // 关闭自动清空：本机环境的 safe-delete 拦截会阻断 emptyDir，
    // 改用手动清理（见 build 前删除 dist 资产）
    emptyOutDir: false
  }
})
