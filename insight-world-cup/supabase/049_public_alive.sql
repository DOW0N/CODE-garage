-- 공개 방 목록에서 방장이 떠난 방 빼기
--   공개 방의 게임마스터 화면이 30초마다 "아직 있어요" 신호(gm_ping)를 보낸다.
--   2분 넘게 신호가 없으면(앱을 닫음·다른 방으로 감) "모집 중인 방" 목록에서 빠지고, 돌아오면 다시 보인다.
--   신호는 rooms 와 따로 저장한다 (rooms 를 고치면 그 방 모든 사람의 화면이 다시 읽기를 해서).
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

create table if not exists room_gm_seen (
  room_id uuid primary key references rooms (id) on delete cascade,
  seen_at timestamptz not null default now()
);
alter table room_gm_seen enable row level security; -- 직접 읽기·쓰기는 막고 아래 함수로만

create or replace function gm_ping(p_room uuid) returns void
language sql security definer set search_path = public as $$
  insert into room_gm_seen (room_id, seen_at)
  select id, now() from rooms where id = p_room and gm_id = auth.uid()
  on conflict (room_id) do update set seen_at = now();
$$;
revoke execute on function gm_ping(uuid) from public, anon;
grant execute on function gm_ping(uuid) to authenticated;

-- 047 의 목록 + 방장 신호가 2분 안에 있었던 방만
create or replace function public_rooms()
returns table (code text, players int, humans int, created_at timestamptz)
language sql stable security definer set search_path = public as $$
  select r.code, c.players, c.humans, r.created_at
  from rooms r
  join room_gm_seen g on g.room_id = r.id and g.seen_at > now() - interval '2 minutes'
  cross join lateral (
    select count(*)::int as players,
           count(*) filter (where not exists (select 1 from room_bots b where b.room_id = r.id and b.user_id = p.user_id))::int as humans
    from room_players p where p.room_id = r.id
  ) c
  where r.is_public and r.phase = 'lobby' and r.created_at > now() - interval '3 hours' and c.players < 10
  order by c.humans desc, r.created_at desc
  limit 20;
$$;
