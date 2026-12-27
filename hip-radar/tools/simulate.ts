// 사용법: node tools/simulate.ts [시드 수=1000] [시드 앞글자=a] [무대=line2_morning]
import { readFileSync } from 'node:fs'
import type { Stage } from '../src/game/types.ts'
import { simulate } from './bots.ts'

const seeds = Number(process.argv[2] ?? 1000)
if (!Number.isInteger(seeds) || seeds < 1) throw new Error('시드 수는 1 이상의 정수여야 합니다')
const stage: Stage = JSON.parse(readFileSync(new URL(`../stages/${process.argv[4] ?? 'line2_morning'}.json`, import.meta.url), 'utf8'))
const reports = simulate(stage, seeds, undefined, process.argv[3])
const percent = (x: number) => `${(x * 100).toFixed(1)}%`

console.table(reports.map(r => ({
  봇: r.bot, '평균 점수': r.avgScore.toFixed(1), 완주율: percent(r.finishRate),
  '평균 착석 역': r.avgFirstSeat?.toFixed(2) ?? '-', '못 앉음': percent(r.noSeatRate), '별 0/1/2/3': r.stars.join(' / '),
})))

const [random, clue, perfect] = reports
const checks: [string, boolean, string][] = [
  ['단서 봇 점수 ≥ 무작위 봇 × 1.5', clue.avgScore >= random.avgScore * 1.5, `×${(clue.avgScore / random.avgScore).toFixed(2)}`],
  ['단서 봇 완주율 ≥ 90%', clue.finishRate >= 0.9, percent(clue.finishRate)],
  ['무작위 봇 완주율 50~70%', random.finishRate >= 0.5 && random.finishRate <= 0.7, percent(random.finishRate)],
  ['완벽 봇 점수 ≥ 단서 봇 × 1.1', perfect.avgScore >= clue.avgScore * 1.1, `×${(perfect.avgScore / clue.avgScore).toFixed(2)}`],
]
for (const [name, ok, value] of checks) console.log(ok ? '통과' : '실패', name, value)
if (checks.some(([, ok]) => !ok)) process.exitCode = 1
