import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import '@fontsource/jua'
import './app.css'
import { App } from './App.tsx'

createRoot(document.getElementById('root')!).render(<StrictMode><App /><p className="turn">휴대폰을 세로로 돌려 주세요</p></StrictMode>)
