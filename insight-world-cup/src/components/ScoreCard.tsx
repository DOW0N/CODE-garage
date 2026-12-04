import { useRoomStore } from '../store/roomStore'
import { PICK_POINTS, PREDICTION_POINTS } from '../types/prediction'

// 내 점수란: 지금까지의 점수와 순위 (다른 사람의 칩은 비밀이라 순위 숫자만 보여 준다)
export default function ScoreCard() {
  const s = useRoomStore((x) => x.myScore)
  if (!s) return null
  const rows: [string, number][] = [
    [`🎯 승패 예측 적중 ${s.pick_hits}개 × ${PICK_POINTS}`, s.pick_hits * PICK_POINTS],
    ['🪙 남은 칩', s.chips],
    ['🕵️ 정보 카드에 쓴 칩', s.invested],
  ]
  return (
    <section className="panel space-y-2">
      <div className="flex justify-between items-end">
        <h2 className="font-title text-2xl">📊 내 점수</h2>
        <p className="text-sm">
          지금 <span className="font-title text-2xl gold">{s.my_rank}위</span>
          <span className="muted"> / {s.players}명</span>
        </p>
      </div>
      <table className="w-full text-sm">
        <tbody>
          {rows.map(([label, v]) => (
            <tr key={label}>
              <td className="muted">{label}</td>
              <td className="text-right tabular-nums">{v}</td>
            </tr>
          ))}
          <tr className="font-bold border-t border-[var(--line)]">
            <td className="pt-1">합계</td>
            <td className="text-right pt-1 font-title text-xl gold">{s.score}점</td>
          </tr>
        </tbody>
      </table>
      <p className="text-xs muted">
        대회가 끝나면 우승국 적중 +{PREDICTION_POINTS.champion}점, 3위 적중 +{PREDICTION_POINTS.third}점이 더해집니다 (4강 전에 바꿔서 맞히면
        절반).
      </p>
    </section>
  )
}
