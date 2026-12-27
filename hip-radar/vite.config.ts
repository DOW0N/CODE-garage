import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { VitePWA } from 'vite-plugin-pwa'

export default defineConfig({
  base: './',
  plugins: [react(), VitePWA({
    registerType: 'prompt', // 자동 새로고침은 하던 판을 끊는다
    manifest: {
      name: '엉덩이 레이더', short_name: '엉덩이 레이더', description: '일어날 사람을 찾아라! 지하철 자리 찾기 게임',
      lang: 'ko', start_url: './', scope: './', display: 'standalone', orientation: 'portrait',
      theme_color: '#fff6df', background_color: '#86cdea',
      icons: [
        { src: 'icon-192.png', sizes: '192x192', type: 'image/png' },
        { src: 'icon-512.png', sizes: '512x512', type: 'image/png' },
        { src: 'icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'maskable' },
      ],
    },
    workbox: { globPatterns: ['**/*.{js,css,html,png,woff2}'] },
  })],
})
