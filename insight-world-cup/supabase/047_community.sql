-- 사람 모으기 + 운영 자동화
--   1) 공개 방: 게임마스터가 대기실에서 "공개"로 올리면, 처음 화면의 "모집 중인 방" 목록에 보이고 누르면 바로 참가.
--   2) 시즌 랭킹: 매달(한국 시간) 새 시즌. 시즌 레이팅 = 1000 + 그 달 레이팅 변화 합. 'all' 은 지금까지 누적.
--      지난 시즌 1~3위는 명예의 전당으로 남는다 (게임 기록 game_results 에서 계산하므로 따로 지울 것이 없다).
--   3) 내 전적: 랭킹에 반영된 내 게임 기록과 그때마다의 레이팅.
--   4) 오래된 방 자동 정리: 매일 새벽 4시(한국 시간)에 만든 지 하루가 지난 방을 지운다 (030 을 매일 자동으로).
--      랭킹 기록(game_results·player_stats·profiles)은 방과 따로 있어서 지워지지 않는다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

-- 1) 공개 방 ------------------------------------------------------------
alter table rooms add column if not exists is_public boolean not null default false;

create or replace function gm_set_public(p_room uuid, p_public boolean) returns void
language plpgsql security definer set search_path = public as $$
declare r rooms;
begin
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '대기실에서만 바꿀 수 있습니다.'; end if;
  update rooms set is_public = coalesce(p_public, false) where id = p_room;
end $$;

-- 모집 중인 방: 공개 + 대기실 + 만든 지 3시간 안 + 자리 있음. 사람이 많은 방부터
create or replace function public_rooms()
returns table (code text, players int, humans int, created_at timestamptz)
language sql stable security definer set search_path = public as $$
  select r.code, c.players, c.humans, r.created_at
  from rooms r
  cross join lateral (
    select count(*)::int as players,
           count(*) filter (where not exists (select 1 from room_bots b where b.room_id = r.id and b.user_id = p.user_id))::int as humans
    from room_players p where p.room_id = r.id
  ) c
  where r.is_public and r.phase = 'lobby' and r.created_at > now() - interval '3 hours' and c.players < 10
  order by c.humans desc, r.created_at desc
  limit 20;
$$;

-- 2) 시즌 랭킹 ----------------------------------------------------------
create or replace function season_of(t timestamptz) returns text
language sql immutable as $$ select to_char(t at time zone 'Asia/Seoul', 'YYYY-MM') $$;

-- 예전 leaderboard(int) 는 지우고 시즌 인자를 더한다 (예전 앱의 p_limit 만 주는 호출도 그대로 동작 = 이번 시즌)
drop function if exists leaderboard(int);
create or replace function leaderboard(p_limit int default 100, p_season text default null)
returns table (place bigint, display_name text, rating numeric, avg_rank numeric, total_score numeric,
               games int, wins int, is_me boolean)
language sql stable security definer set search_path = public as $$
  with g as (
    select gr.user_id, 1000 + sum(gr.rating_delta) as rating, sum(gr.rank)::numeric / count(*) as avg_rank,
           sum(gr.score) as total_score, count(*)::int as games, count(*) filter (where gr.rank = 1)::int as wins
    from game_results gr
    where coalesce(p_season, season_of(now())) = 'all' or season_of(gr.finished_at) = coalesce(p_season, season_of(now()))
    group by gr.user_id
  ), b as ( -- 회원만. 1위 고정 계정(044)은 기록이 없어도 보인다
    select p.user_id, p.display_name, p.pinned, coalesce(g.rating, 1000) as rating, g.avg_rank,
           coalesce(g.total_score, 0) as total_score, coalesce(g.games, 0) as games, coalesce(g.wins, 0) as wins
    from profiles p
    left join g on g.user_id = p.user_id
    join auth.users u on u.id = p.user_id and not coalesce(u.is_anonymous, false)
    where g.games > 0 or p.pinned
  ), top as (
    select coalesce(max(rating), 1000) as mr, coalesce(max(total_score), 0) as mt,
           coalesce(max(games), 0) as mg, coalesce(max(wins), 0) as mw
    from b where not pinned
  ), shown as ( -- 고정 계정은 늘 다른 사람보다 앞선 점수로 보인다 (표시만, 044 와 같음)
    select b.user_id, b.display_name, b.pinned,
           case when pinned then greatest(rating, mr + 150) else rating end as rating,
           case when pinned then 1 else avg_rank end as avg_rank,
           case when pinned then greatest(total_score, round(mt * 1.2 + 100)) else total_score end as total_score,
           case when pinned then greatest(games, mg + 10) else games end as games,
           case when pinned then greatest(wins, mw + 10) else wins end as wins
    from b cross join top
  ), r as (
    select *, rank() over (order by total_score desc) + rank() over (order by avg_rank) + rank() over (order by rating desc) as pts
    from shown
  )
  select rank() over (order by not pinned, pts, rating desc),
         case when pinned then '👑 ' || display_name else display_name end, round(rating, 1), round(avg_rank, 2),
         round(total_score, 1), games, wins, user_id = auth.uid()
  from r order by 1, 2 limit least(greatest(p_limit, 1), 200);
$$;

-- 시즌 목록(기록이 있는 달, 최근 순)과 지난 시즌 1~3위 (명예의 전당)
create or replace function season_podium()
returns table (season text, place bigint, display_name text)
language sql stable security definer set search_path = public as $$
  select s.season, l.place, l.display_name
  from (select distinct season_of(finished_at) as season from game_results) s
  cross join lateral leaderboard(3, s.season) l
  where s.season < season_of(now())
  order by s.season desc, l.place, l.display_name;
$$;

-- 3) 내 전적 (랭킹에 반영된 게임, 최근 순) -----------------------------
create or replace function my_history(p_limit int default 30)
returns table (finished_at timestamptz, rank int, humans int, score numeric, rating_delta numeric, rating_after numeric)
language sql stable security definer set search_path = public as $$
  select h.finished_at, h.rank, h.humans, round(h.score, 1), h.rating_delta, round(h.rating_after, 1)
  from (
    select gr.*, 1000 + sum(gr.rating_delta) over (order by gr.finished_at, gr.room_id) as rating_after
    from game_results gr where gr.user_id = auth.uid()
  ) h
  order by h.finished_at desc
  limit least(greatest(p_limit, 1), 100);
$$;

revoke execute on function gm_set_public(uuid, boolean), public_rooms(), leaderboard(int, text), season_podium(), my_history(int) from public, anon;
grant execute on function gm_set_public(uuid, boolean), public_rooms(), leaderboard(int, text), season_podium(), my_history(int) to authenticated;

-- 4) 오래된 방 자동 정리 -----------------------------------------------
create or replace function cleanup_old_rooms() returns int
language plpgsql security definer set search_path = public as $$
declare n int;
begin
  delete from rooms where created_at < now() - interval '1 day';
  get diagnostics n = row_count;
  return n;
end $$;
revoke execute on function cleanup_old_rooms() from public, anon, authenticated;

create extension if not exists pg_cron with schema pg_catalog; -- Supabase 권장 방식
-- 매일 19:00 UTC = 한국 시간 새벽 4시. 같은 이름으로 다시 실행하면 일정만 바뀐다
select cron.schedule('cleanup-old-rooms', '0 19 * * *', 'select public.cleanup_old_rooms()');
