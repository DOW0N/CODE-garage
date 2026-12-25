import { type ReactNode, useEffect, useRef, useState } from 'react'
import type { Game } from './api.ts'

/** 브라우저의 dialog를 써서 초점 가두기와 Esc 닫기를 맡긴다. onClose가 없으면 닫을 수 없다. */
export function Modal({ title, onClose, className = '', children }: {
  title: string
  onClose?: () => void
  className?: string
  children: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])
  return (
    <dialog
      ref={ref}
      className={className}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault()
        onClose?.()
      }}
      // 크롬은 Esc를 두 번 누르면 cancel을 막아도 닫으므로 화면 상태를 맞춘다
      onClose={() => (onClose ? onClose() : ref.current?.showModal())}
    >
      {children}
    </dialog>
  )
}

/** 중절모와 깃을 세운 외투의 검은 윤곽 */
export function Broker() {
  return (
    <svg viewBox="0 0 120 120" aria-hidden="true">
      <circle cx="60" cy="52" r="46" fill="#c9a04e" opacity=".35" />
      <path d="M8 120q4-34 36-40l16 10 16-10q32 6 36 40Z" fill="#141012" />
      <path d="M42 48h36v22q-6 16-18 16T42 70Z" fill="#141012" />
      <path d="m36 92 6-24 18 24-10 14ZM84 92l-6-24-18 24 10 14Z" fill="#251d20" stroke="#c9a04e" strokeWidth="1.5" />
      <path d="M38 40q2-26 12-26 6 0 10 4 4-4 10-4 10 0 12 26Z" fill="#141012" />
      <path d="M38 32h44v8H38z" fill="#8a2232" />
      <ellipse cx="60" cy="43" rx="38" ry="7" fill="#141012" />
    </svg>
  )
}

/** 사건의 장면 그림. 그림이 아직 없거나 받지 못하면 탁자를 보여준다. */
export function Scene({ game }: { game: Game }) {
  const [failed, setFailed] = useState(false)
  if (!game.case.scene || failed) return <TableScene />
  return <img className="table-scene" src={`/api/games/${game.id}/scene`} alt={`${game.case.title} 장면`} onError={() => setFailed(true)} />
}

/** 갓등이 비추는 탁자 */
export function TableScene() {
  return (
    <svg className="table-scene" viewBox="0 0 1600 900" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <linearGradient id="beam" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#e2c27a" stopOpacity=".55" />
          <stop offset="1" stopColor="#c9a04e" stopOpacity=".06" />
        </linearGradient>
        <linearGradient id="wall" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#141012" />
          <stop offset="1" stopColor="#3a1a22" />
        </linearGradient>
        <linearGradient id="cloth" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#4a121c" />
          <stop offset=".45" stopColor="#8a2232" />
          <stop offset="1" stopColor="#3f0f18" />
        </linearGradient>
      </defs>
      <rect width="1600" height="900" fill="url(#wall)" />
      <path d="M90 130h250v390H90zM1260 130h250v390h-250z" fill="#1f1518" stroke="#4d2a30" strokeWidth="6" />
      <path d="M215 130v390M90 325h250M1385 130v390M1260 325h250" stroke="#4d2a30" strokeWidth="6" />
      <path d="M690 250h220l520 650H170Z" fill="url(#beam)" />
      <path d="M797 0h6v130h-6z" fill="#c9a04e" />
      <path d="M740 130h120q46 40 62 120H678q16-80 62-120Z" fill="#c9a04e" />
      <path d="M740 130h50q-40 40-52 120h-60q16-80 62-120Z" fill="#e2c27a" />
      <ellipse cx="800" cy="250" rx="122" ry="15" fill="#fff1cf" />
      <path d="M330 650v250h940V650Z" fill="url(#cloth)" />
      <path d="M430 700q-14 100-20 200M600 730q-6 90-6 170M800 738v162M1000 730q6 90 6 170M1170 700q14 100 20 200" stroke="#2c0a11" strokeWidth="9" fill="none" opacity=".6" />
      <ellipse cx="800" cy="650" rx="470" ry="92" fill="#a83345" />
      <ellipse cx="800" cy="643" rx="470" ry="92" fill="#8a2232" stroke="#c9a04e" strokeWidth="4" />
      <ellipse cx="800" cy="640" rx="300" ry="54" fill="#b8495a" opacity=".5" />
      <path d="m650 618 170-26 34 62-178 30Z" fill="#141012" opacity=".45" />
      <path d="m644 608 170-26 34 62-178 30Z" fill="#f3e6cc" />
      <path d="m682 622 104-16M690 638l116-18M698 654l78-12" stroke="#8b7a68" strokeWidth="5" />
      <circle cx="960" cy="640" r="34" fill="none" stroke="#d9ddd6" strokeWidth="10" />
      <path d="m985 664 58 40" stroke="#5a3a22" strokeWidth="15" strokeLinecap="round" />
    </svg>
  )
}
