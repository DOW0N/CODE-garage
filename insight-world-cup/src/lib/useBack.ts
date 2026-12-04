import { useEffect, useRef } from 'react'

// 뒤로가기(아이폰 왼쪽 가장자리 밀기, 안드로이드 뒤로 버튼)를 앱 안에서 처리한다.
// active 인 동안 기록을 하나 쌓아 두고, 뒤로가기가 오면 onBack 을 부른다. onBack 이 true 면 이 화면에 머문다.
// 이미 쌓아 둔 기록이 있으면 다시 쌓지 않는다 (화면이 바뀌어도 기록이 끝없이 늘지 않게)
export function useBack(active: boolean, onBack: () => boolean) {
  const cb = useRef(onBack)
  useEffect(() => {
    cb.current = onBack
  })
  useEffect(() => {
    if (!active) return
    const arm = () => history.state?.iwc || history.pushState({ iwc: 1 }, '')
    arm()
    const onPop = () => {
      if (cb.current()) arm()
    }
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [active])
}
