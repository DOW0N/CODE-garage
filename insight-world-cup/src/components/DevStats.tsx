import { useEffect, useState } from 'react'
import { supabase } from '../lib/supabase'

interface Stats {
  members_total: number
  members_today: number
  guests_today: number
  rooms_today: number
  lobby_now: number
  public_now: number
  playing_now: number
  players_now: number
  finished_today: number
  ranked_today: number
  ranked_total: number
  push_devices: number
  week: { day: string; members: number; rooms: number }[]
}

// 운영자 통계 (서버 050, 마스터 코드로 개발자 모드일 때만). 오늘 = 한국 시간
export default function DevStats({ onClose }: { onClose: () => void }) {
  const [s, setS] = useState<Stats | null>(null)
  const [error, setError] = useState<string | null>(null)
  const load = () =>
    void supabase.rpc('dev_stats').then(({ data, error }) => {
      setError(error?.message ?? null)
      setS(data as Stats | null)
    })
  useEffect(load, [])

  const tile = (label: string, v: number | undefined, sub?: string) => (
    <div className="rounded-xl bg-[var(--field)] p-2 text-center">
      <p className="text-2xl font-bold tabular-nums">{v ?? '-'}</p>
      <p className="text-xs muted">{label}</p>
      {sub && <p className="text-[10px] muted">{sub}</p>}
    </div>
  )

  return (
    <div className="fixed inset-0 z-40 bg-black/70 flex items-end sm:items-center justify-center p-3" onClick={onClose}>
      <div className="panel w-full max-w-md space-y-3 max-h-[85vh] overflow-y-auto" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="운영 통계">
        <div className="flex justify-between items-center">
          <h2 className="font-title text-2xl">📊 운영 통계</h2>
          <div className="flex gap-1">
            <button onClick={load} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="새로고침">
              ↻
            </button>
            <button onClick={onClose} className="btn btn-ghost !px-3 !py-1 text-sm" aria-label="닫기">
              ✕
            </button>
          </div>
        </div>
        {error && <p className="text-sm text-[var(--danger)]">{error}</p>}
        {!s && !error && <p className="muted text-sm">불러오는 중...</p>}
        {s && (
          <>
            <p className="text-sm font-bold">지금</p>
            <div className="grid grid-cols-3 gap-2">
              {tile('진행 중인 게임', s.playing_now, `사람 ${s.players_now}명`)}
              {tile('대기실', s.lobby_now, `공개 ${s.public_now}`)}
              {tile('알림 켠 기기', s.push_devices)}
            </div>
            <p className="text-sm font-bold">오늘 (한국 시간)</p>
            <div className="grid grid-cols-3 gap-2">
              {tile('새 회원', s.members_today, `손님 ${s.guests_today}명`)}
              {tile('만든 방', s.rooms_today, `끝까지 ${s.finished_today}`)}
              {tile('랭킹 게임', s.ranked_today)}
            </div>
            <p className="text-sm font-bold">전체</p>
            <div className="grid grid-cols-2 gap-2">
              {tile('회원', s.members_total)}
              {tile('랭킹 게임', s.ranked_total)}
            </div>
            <table className="w-full text-sm">
              <caption className="text-left text-sm font-bold pb-1">최근 7일</caption>
              <thead>
                <tr className="muted text-xs text-left">
                  <th className="py-1">날짜</th>
                  <th className="text-right">새 회원</th>
                  <th className="text-right">랭킹 게임</th>
                </tr>
              </thead>
              <tbody>
                {[...(s.week ?? [])].reverse().map((w) => (
                  <tr key={w.day} className="border-t border-[var(--line)]">
                    <td className="py-1">{w.day.slice(5).replace('-', '/')}</td>
                    <td className="text-right tabular-nums">{w.members}</td>
                    <td className="text-right tabular-nums">{w.rooms}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-xs muted">만든 방·대기실 숫자는 하루가 지난 방이 매일 새벽 정리되므로 오늘 기준만 정확해요. 랭킹 게임은 사람 4명 이상 끝까지 한 게임이에요.</p>
          </>
        )}
      </div>
    </div>
  )
}
