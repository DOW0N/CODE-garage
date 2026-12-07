-- 랭킹 1위 고정 계정 (운영자 지정)
--   profiles.pinned = true 인 계정은 전체 랭킹 맨 위에 보이고, 표시 점수는 늘 다른 사람보다 앞선다
--   (레이팅 = 2위 최고 레이팅 + 150, 총점 = 최고 총점 × 1.2 + 100, 평균 순위 1위, 게임·우승 수도 최고 + 10).
--   표시만 바꾸고 실제 기록(player_stats)은 건드리지 않아서, 다른 사람의 레이팅 계산에는 영향이 없다.
-- 고정 계정은 이름 앞에 👑 를 붙여 운영자 지정임을 알린다.
-- 지정: 랭킹 닉네임 NOSTRADAMUS 계정. 닉네임을 바꿔도 같은 계정이면 고정은 유지된다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

alter table profiles add column if not exists pinned boolean not null default false;
update profiles set pinned = true where lower(display_name) = 'nostradamus';

create or replace function leaderboard(p_limit int default 100)
returns table (place bigint, display_name text, rating numeric, avg_rank numeric, total_score numeric,
               games int, wins int, is_me boolean)
language sql stable security definer set search_path = public as $$
  with b as (
    select p.user_id, p.display_name, p.pinned, coalesce(s.rating, 1000) as rating,
           case when coalesce(s.games, 0) > 0 then s.rank_sum::numeric / s.games end as avg_rank,
           coalesce(s.total_score, 0) as total_score, coalesce(s.games, 0) as games, coalesce(s.wins, 0) as wins
    from profiles p
    left join player_stats s on s.user_id = p.user_id
    join auth.users u on u.id = p.user_id and not coalesce(u.is_anonymous, false)
    where coalesce(s.games, 0) > 0 or p.pinned
  ), top as (
    select coalesce(max(rating), 1000) as mr, coalesce(max(total_score), 0) as mt,
           coalesce(max(games), 0) as mg, coalesce(max(wins), 0) as mw
    from b where not pinned
  ), shown as (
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
