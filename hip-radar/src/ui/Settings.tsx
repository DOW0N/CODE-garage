import { useState } from 'react'
import { dayScore, dayText } from './Home.tsx'
import { lineOf } from './lines.ts'
import { Stamps } from './Ready.tsx'
import { STAGES } from './stages.ts'
import { TEXT_SCALES, type Data } from './storage.ts'

export function Records({ data, onBack }: { data: Data; onBack: () => void }) {
  const days = Object.entries(data.daily).sort(([a], [b]) => a < b ? 1 : -1).slice(0, 7)
  return (
    <main className="page">
      <h1>내 기록</h1>
      <section className="card best">
        <h2>노선별 최고 점수</h2>
        <dl>{STAGES.map(s => [<dt key={s.id}><b style={{ background: lineOf(s.line).color }}>{lineOf(s.line).label}</b>{s.line}</dt>, <dd key={`${s.id}s`}><Stamps count={data.stamps[s.id] ?? 0} />{s.id in data.best ? `${data.best[s.id]}점` : '-'}</dd>])}</dl>
      </section>
      <section className="card">
        <h2>최근 출근길</h2>
        {days.length ? <dl>{days.map(([date, day]) => [<dt key={date}>{dayText(date)} {day.line}</dt>, <dd key={`${date}s`}>{dayScore(day)}</dd>])}</dl> : <p>아직 기록이 없어요</p>}
      </section>
      <div className="menu"><button className="wide" onClick={onBack}>뒤로</button></div>
    </main>
  )
}

type Props = { settings: Data['settings']; onChange: (s: Data['settings']) => void; onClear: () => void; onBack: () => void }

export function Settings({ settings, onChange, onClear, onBack }: Props) {
  const [clearing, setClearing] = useState<'no' | 'ask' | 'done'>('no')
  return (
    <main className="page">
      <h1>설정</h1>
      <label className="card check">
        <span>배경음악</span>
        <input type="checkbox" role="switch" checked={settings.music} onChange={e => onChange({ ...settings, music: e.target.checked })} />
      </label>
      <label className="card check">
        <span>효과음</span>
        <input type="checkbox" role="switch" checked={settings.effects} onChange={e => onChange({ ...settings, effects: e.target.checked })} />
      </label>
      <label className="card check">
        <span>안내방송<small>한국어 음성이 없는 기기에서는 알림음만 나요</small></span>
        <input type="checkbox" role="switch" checked={settings.voice} onChange={e => onChange({ ...settings, voice: e.target.checked })} />
      </label>
      <label className="card check">
        <span>진동<small>지원하지 않는 기기에서는 울리지 않아요</small></span>
        <input type="checkbox" role="switch" checked={settings.haptic} onChange={e => onChange({ ...settings, haptic: e.target.checked })} />
      </label>
      <fieldset className="card sizes">
        <legend>글자 크기</legend>
        {TEXT_SCALES.map((n, i) => (
          <label key={n}><input type="radio" name="size" checked={settings.textScale === n} onChange={() => onChange({ ...settings, textScale: n })} />{['보통', '크게', '더 크게'][i]}</label>
        ))}
      </fieldset>
      <section className="card about">
        <h2>자료 출처</h2>
        {[...new Set(STAGES.map(s => s.source))].map(source => {
          const used = STAGES.filter(s => s.source === source)
          return <p key={source}>승하차 비율({used.map(s => lineOf(s.line).label).join(', ')}호선): {source} ({used[0].period})</p>
        })}
        <p>노선 색: 서울시 도시철도 노선 색 자료 (2025년 5월)</p>
        <p>실제 자료를 바탕으로 한 게임이며, 승객과 상황은 모두 지어낸 것입니다.</p>
      </section>
      <div className="menu">
        {clearing === 'ask'
          ? <><button className="danger" onClick={() => { onClear(); setClearing('done') }}>정말 지우기</button><button onClick={() => setClearing('no')}>그만두기</button></>
          : <button className="wide" disabled={clearing === 'done'} onClick={() => setClearing('ask')}>{clearing === 'done' ? '모두 지웠어요' : '기록과 진행 중인 판 지우기'}</button>}
        <button className="wide" onClick={onBack}>뒤로</button>
      </div>
    </main>
  )
}
