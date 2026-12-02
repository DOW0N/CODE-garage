import { useEffect, useState } from 'react'
import CardShop from './components/CardShop'
import Chat from './components/Chat'
import MatchBoard from './components/MatchBoard'
import PredictionPanel from './components/PredictionPanel'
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

  if (error) return <p className="p-4 text-red-600">{error}</p>
  if (!ready) return <p className="p-4">접속 중...</p>
  if (!room) return <Home />
  if (room.phase === 'lobby') return <Lobby />
  return (
    <div className="p-4 max-w-md mx-auto space-y-4">
      <MatchBoard />
      {room.gm_id !== userId && room.stage !== 'done' && <PredictionPanel key={room.round} />}
      {room.gm_id !== userId && room.stage !== 'done' && <CardShop />}
      <Chat />
    </div>
  )
}
