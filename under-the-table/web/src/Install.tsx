import { useEffect, useState } from 'react'
import { Modal } from './ui.tsx'

/** 크롬 계열만 보내는 설치 신호. 화면이 뜨기 전에 올 수 있어 파일을 읽을 때부터 받아 둔다. */
type InstallEvent = Event & { prompt: () => Promise<unknown> }
let waiting: InstallEvent | undefined
window.addEventListener('beforeinstallprompt', (e) => {
  e.preventDefault()
  waiting = e as InstallEvent
  window.dispatchEvent(new Event('installable'))
})

const isIOS = 'standalone' in navigator // 아이폰과 아이패드에만 있는 값

/** 홈 화면에 앱으로 넣는 단추. 이미 앱으로 열었거나 설치할 수 없는 브라우저에서는 나오지 않는다. */
export default function Install() {
  const [offer, setOffer] = useState(waiting)
  const [guide, setGuide] = useState(false)
  useEffect(() => {
    const update = () => setOffer(waiting)
    window.addEventListener('installable', update)
    return () => window.removeEventListener('installable', update)
  }, [])

  if (window.matchMedia('(display-mode: standalone)').matches || (!offer && !isIOS)) return null

  async function install() {
    if (!offer) return setGuide(true)
    waiting = undefined // 설치 창은 한 번만 띄울 수 있다
    setOffer(undefined)
    await offer.prompt()
  }

  return (
    <>
      <button className="install" onClick={install}>앱으로 설치</button>
      {guide && (
        <Modal title="앱으로 설치" onClose={() => setGuide(false)}>
          <h2>앱으로 설치</h2>
          <ol className="steps">
            <li>사파리에서 이 화면을 엽니다.</li>
            <li>공유 단추를 누릅니다.</li>
            <li>‘홈 화면에 추가’를 누릅니다.</li>
          </ol>
          <p>앱에서는 기록이 새로 시작됩니다. 수사를 시작하기 전에 설치하세요.</p>
          <div className="actions"><button className="primary" onClick={() => setGuide(false)}>확인</button></div>
        </Modal>
      )}
    </>
  )
}
