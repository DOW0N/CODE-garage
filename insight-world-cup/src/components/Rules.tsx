import { useState } from 'react'
import Chip from './Chip'

const SLIDES = [
  {
    icon: '🏆',
    title: '목표: 최종 점수 1등',
    lines: [
      '월드컵(32강 또는 16강)의 우승국과 3위를 예측하고, 배팅으로 칩을 불리는 게임입니다.',
      '최종 점수 = 우승국 적중 50점 + 3위 적중 25점 + 남은 칩 + 정보 카드에 쓴 칩. 점수가 가장 높은 사람이 우승. 카드를 사도 점수에서 손해가 아닙니다.',
      '경기 중에는 내 점수만 보이고, 순위는 대회가 끝나면 공개됩니다.',
      '게임마스터는 🤖 가상 플레이어로 최대 10명까지 채울 수 있고, 인원과 상관없이 선수로 함께 뛸 수도 있습니다 (선수로 뛰면 상황실은 볼 수 없음). 🤖도 카드를 사고 배팅·예측합니다. 난이도(쉬움·보통·어려움)는 게임마스터가 고릅니다.',
      '승패는 숨겨진 전력과 컨디션으로 정해집니다. 정보를 잘 읽는 사람이 이깁니다.',
    ],
  },
  {
    icon: '⏱',
    title: '진행: 32강 10라운드 / 16강 6라운드',
    lines: [
      '라운드마다: 전반 전 배팅 5분 → 전반전 → 하프타임 배팅 5분 → 후반전 → 결과 확인 1분',
      'R1~R4 32강, R5~R6 16강, R7 8강, R8 4강, R9 3위전, R10 결승 (결승은 하프타임 배팅 없음)',
      '32강 대진은 판마다 새로 짭니다: 인기가 비슷한 팀끼리 만나서(1·2포트, 3·4포트) 첫 라운드부터 접전이 많습니다.',
      '16강 버전(게임마스터가 선택, 약 1시간): 32개국 중 무작위 16팀. R1~R2 16강, R3 8강, R4 4강, R5 3위전, R6 결승',
      '전반·후반이 끝나면 10초 골 연출 뒤에 스코어가 공개됩니다. 이변이 나면 UPSET!',
    ],
  },
  {
    icon: '👟',
    title: '배팅과 배당',
    lines: [
      '배팅 기회마다 최대 5칩. 이길 것 같은 팀에 겁니다.',
      '하프타임에 가끔 사건(🟥 퇴장, 🚑 부상 교체)이 일어나고 모두에게 공개됩니다. 그 팀은 후반 전력이 떨어집니다.',
      '배당은 팀 인기로 정해집니다: 인기 팀은 1.1~1.5배, 비인기 팀은 3~10배 (떼는 몫 없음: 아무렇게나 걸면 대략 본전). 경기는 숨겨진 실력으로 정해지니, 정보 카드로 "인기는 없지만 실제로 강한 팀"을 찾으면 크게 법니다.',
      '전반 전 배당은 비공개(경기 끝나고 공개)이고 전반 전 배팅은 이 배당으로 정산됩니다. 하프타임에는 전반 스코어·사건을 반영한 하프타임 배당이 공개되고, 하프타임 배팅은 그 배당 그대로 정산됩니다.',
      '전반 전에 사람들이 많이 건 팀은 배당이 낮아지고 반대 팀은 높아집니다. 남들과 반대로 거는 역배팅도 전략입니다.',
      '🟨 배팅 시간에 한 칩도 안 걸면 −1칩',
    ],
  },
  {
    icon: '🔍',
    title: '정보 카드',
    lines: [
      'S 15칩 (1인 1장) · A 5칩 · B 3칩. 사는 순간 이번 게임의 숨겨진 값으로 내용이 채워집니다.',
      '카드는 산 사람만 볼 수 있습니다. 🔏 인증 공유로 귓속말에 진짜 정보를 보낼 수 있고, 대가는 대화로 협상합니다.',
      '카드는 배팅 시간에만 살 수 있습니다. B는 이번 라운드 팀 힌트(실력 차이·컨디션·소식), A는 여러 경기의 승부 예측(승률 %·FIFA 랭킹), 4강·결승 팀의 대륙·감독, 진출 예상 팀의 FIFA 랭킹 퀴즈(합·조건·차이·이변 개수·대륙 조합·왼쪽 vs 오른쪽), 이번 라운드 승리 팀 계산 퀴즈(A: 세 경기 승리 팀 랭킹 합 / B: 두 경기 랭킹 차이·홀짝·대륙별 랭킹 합 → 경우의 수를 따져 어느 팀이 이길지 직접 풀기), S는 대회 전체 우승 후보를 알려 줍니다. FIFA 랭킹은 실제 랭킹(2026년 11월)이고, 경기는 숨겨진 실력으로 정해집니다.',
      '카드는 나눠서 입고됩니다: 32강 시작 때 절반, 16강 시작 때 추가, 8강 시작 때 나머지. 수량은 인원에 맞춰 정해집니다 (A 1인당 2장, B 1인당 3장, S 5장).',
    ],
  },
  {
    icon: '🥉',
    title: '우승국·3위 예측',
    lines: [
      '16강 시작 전(1~4라운드)까지 무료로 예측합니다. 🟥 안 하면 16강 시작 때 −20칩.',
      '16강 버전은 8강(3라운드) 하프타임 배팅까지 무료로 예측합니다. 🟥 안 하면 4강 시작 때 −20칩.',
      '4강 전반 전에 한 번 더 바꿀 수 있습니다. 바꾸는 항목당 3칩.',
      '맞히면 고른 팀의 인기 순위만큼 점수: 우승국 인기 1위 20 · 2위 30 · 3~4위 40 · 5~8위 60 · 9위 아래 80점, 3위 인기 1~2위 15 · 3~4위 20 · 5~8위 25 · 9위 아래 35점. 예측 화면에서 팀 이름 옆에 보입니다.',
      '3위로 찍은 팀이 4강에만 올라도 그 점수의 40% (3위까지 하면 합계가 그 점수).',
      '4강 전에 바꿔서 맞히면 절반, 부분 점수는 없습니다.',
    ],
  },
]

// 규칙 안내: 다섯 장을 넘겨 보는 창
export default function Rules({ onClose }: { onClose: () => void }) {
  const [i, setI] = useState(0)
  const s = SLIDES[i]
  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-end sm:items-center justify-center p-3" onClick={onClose}>
      <div className="panel w-full max-w-md space-y-3" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="게임 규칙">
        <div className="flex justify-between items-center">
          <span className="muted text-sm">
            규칙 {i + 1} / {SLIDES.length}
          </span>
          <button onClick={onClose} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="닫기">
            ✕
          </button>
        </div>
        <p className="text-5xl text-center">{s.icon}</p>
        <h2 className="font-title text-2xl text-center gold">{s.title}</h2>
        <ul className="space-y-2 text-sm leading-relaxed">
          {s.lines.map((l) => (
            <li key={l} className="flex gap-2">
              <Chip size={14} />
              <span>{l}</span>
            </li>
          ))}
        </ul>
        <div className="flex gap-2">
          <button disabled={i === 0} onClick={() => setI(i - 1)} className="btn btn-ghost flex-1">
            이전
          </button>
          {i < SLIDES.length - 1 ? (
            <button onClick={() => setI(i + 1)} className="btn btn-gold flex-1">
              다음
            </button>
          ) : (
            <button onClick={onClose} className="btn btn-gold flex-1">
              시작하기
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
