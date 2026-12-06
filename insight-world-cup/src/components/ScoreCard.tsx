import { useRoomStore } from '../store/roomStore'
import { chip } from '../types/bet'
import { PREDICTION_POINTS } from '../types/prediction'

// 내 점수란: 지금까지의 점수와 아직 받을 수 있는 예측 점수 (순위는 대회가 끝난 뒤 최종 발표에서만)
export default function ScoreCard() {
  const s = useRoomStore((x) => x.myScore)
  const predicted = useRoomStore((x) => !!x.myPrediction)
  if (!s) return null
  const rows: [string, number][] = [
    ['🪙 남은 칩', s.chips],
    ['🕵️ 정보 카드에 쓴 칩', s.invested],
    ['🥉 3위 예측 (4강 진출 부분 점수 포함)', chip(s.score - s.chips - s.invested)] // 소수 빼기 오차(-3.5e-15 같은 값) 정리,
  ]
  return (
    <section className="panel space-y-2">
      <h2 className="font-title text-2xl">📊 내 점수</h2>
      <table className="w-full text-sm">
        <tbody>
          {rows.map(([label, v]) => (
            <tr key={label}>
              <td className="muted">{label}</td>
              <td className="text-right tabular-nums">{v}</td>
            </tr>
          ))}
          <tr className="font-bold border-t border-[var(--line)]">
            <td className="pt-1">지금 점수</td>
            <td className="text-right pt-1 font-title text-xl gold">{s.score}점</td>
          </tr>
          <tr>
            <td className="muted">⏳ 예측이 맞으면 더해질 점수</td>
            <td className="text-right tabular-nums">
              {s.champ_left + s.third_left > 0 ? `🏆 ${s.champ_left} · 🥉 ${s.third_left}` : predicted ? '없음 (예측 팀 탈락)' : '아직 예측 전'}
            </td>
          </tr>
        </tbody>
      </table>
      <p className="text-xs muted">
        우승국 적중 +{PREDICTION_POINTS.champion}점, 3위 적중 +{PREDICTION_POINTS.third}점 (3위로 찍은 팀이 4강에 오르면 먼저 +
        {PREDICTION_POINTS.thirdSemi}점). 4강 전에 바꿔서 맞히면 절반이고 부분 점수는 없습니다. 순위는 대회가 끝나면 공개됩니다.
      </p>
    </section>
  )
}
