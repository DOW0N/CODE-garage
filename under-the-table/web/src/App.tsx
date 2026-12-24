import { useEffect, useState } from 'react'
import Admin from './Admin.tsx'
import CaseList from './CaseList.tsx'
import Play from './Play.tsx'

const read = () => window.location.hash.slice(1)

export default function App() {
  const [route, setRoute] = useState(read)
  useEffect(() => {
    const update = () => {
      setRoute(read())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  const game = route.match(/^\/game\/([0-9a-f]+)$/)
  if (game) return <Play key={game[1]} id={game[1]} />
  return route === '/admin' ? <Admin /> : <CaseList />
}
