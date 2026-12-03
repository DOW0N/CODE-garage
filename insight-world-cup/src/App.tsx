import { useEffect, useState } from 'react'
import CardShop from './components/CardShop'
import Chat from './components/Chat'
import MatchBoard from './components/MatchBoard'
import PredictionPanel from './components/PredictionPanel'
import ThemeToggle from './components/ThemeToggle'
import Home from './pages/Home'
import Lobby from './pages/Lobby'
import { useRoomStore } from './store/roomStore'

export default function App() {
  const { userId, room, init } = useRoomStore()
  const [error, setError] = useState<string | null>(null)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    init()
      .then(() => setReady(true))
      .catch((e) => setError(`서버 접속 실패: ${e.message}`))
  }, [init])

  return (
    <>
      <ThemeToggle />
      {error ? (
        <p className="panel m-4 text-[var(--danger)]">{error}</p>
      ) : !ready ? (
        <p className="p-4 pt-16 text-center muted">경기장에 입장하는 중...</p>
      ) : !room ? (
        <Home />
      ) : room.phase === 'lobby' ? (
        <Lobby />
      ) : (
        <div className="p-3 pt-14 max-w-md mx-auto space-y-3">
          <MatchBoard />
          {room.gm_id !== userId && room.stage !== 'done' && <PredictionPanel key={room.round} />}
          {room.gm_id !== userId && room.stage !== 'done' && <CardShop />}
          <Chat />
        </div>
      )}
    </>
  )
}
