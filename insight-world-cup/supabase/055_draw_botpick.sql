-- 32강 대진 섞기 + 봇 예측 개선
--   1) 32강 대진: 예전에는 늘 같은 대진(강팀 vs 약팀)이라 1~4라운드 배당이 대부분 1.1배 / 10배였다.
--      게임을 시작할 때 이번 대회 32팀을 인기(네임밸류) 순으로 8팀씩 4개 포트로 나누고,
--      1포트 vs 2포트, 3포트 vs 4포트로 무작위 대진을 만든다 (비슷한 팀끼리). 경기 순서도 무작위.
--      시뮬레이션 3천 대회: 10배(최대) 경기 44% → 12%, 약팀 배당 중앙값 8.5배 → 5.2배.
--   2) 봇 예측: 예전에는 가장 강해 보이는 팀만 골랐다. 이제 "우승할 것 같은 정도 × 맞히면 받는 점수(053)"가
--      가장 큰 팀을 고른다 → 점수가 큰 비인기 강팀도 노린다. (봇이 예측을 처음 저장하는 순간에 바꾼다)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.
begin;

-- 1) 32강 대진 ------------------------------------------------------------
create or replace function rooms_draw_32() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if old.phase = 'lobby' and new.phase = 'playing' and array_length(new.teams, 1) = 32 then
    with s as (
      select cp.code, (row_number() over (order by cp.name_value desc, random()) - 1) / 8 as pot
      from country_power cp where cp.code = any (new.teams)
    ), r as (
      select code, pot, row_number() over (partition by pot order by random()) as k from s
    ), p as (
      select a.code as x, b.code as y, random() as o, random() < 0.5 as flip
      from r a join r b on b.k = a.k and ((a.pot = 0 and b.pot = 1) or (a.pot = 2 and b.pot = 3))
    )
    select array_agg(t order by p.o, u.n) into new.teams
    from p cross join lateral unnest(case when p.flip then array[p.y, p.x] else array[p.x, p.y] end) with ordinality u(t, n);
  end if;
  return new;
end $$;
revoke execute on function rooms_draw_32() from public, anon, authenticated;
drop trigger if exists rooms_draw_32 on rooms;
create trigger rooms_draw_32 before update of phase on rooms
  for each row execute function rooms_draw_32();

-- 2) 봇 예측 --------------------------------------------------------------
-- bots_act(033)가 봇마다 채우는 bot_est(봇이 생각하는 팀 실력)로, 실력 순위별 대략의 확률 × 예측 점수가 큰 팀을 고른다
create or replace function predictions_bot_pick() returns trigger
language plpgsql security definer set search_path = public as $$
declare
  nc text;
  nt text;
begin
  if to_regclass('pg_temp.bot_est') is null
     or not exists (select 1 from room_bots where room_id = new.room_id and user_id = new.user_id) then
    return new;
  end if;
  with e as (
    select b.code, rank() over (order by b.est desc) as rk, pp.champ, pp.third
    from pg_temp.bot_est b join pred_points(new.room_id) pp on pp.code = b.code
    where b.alive
  )
  select code into nc from e
  order by (case when rk = 1 then 0.35 when rk = 2 then 0.18 when rk = 3 then 0.12 when rk = 4 then 0.09
                 when rk <= 8 then 0.05 else 0.015 end) * champ * (0.8 + random() * 0.4) desc
  limit 1;
  with e as (
    select b.code, rank() over (order by b.est desc) as rk, pp.third
    from pg_temp.bot_est b join pred_points(new.room_id) pp on pp.code = b.code
    where b.alive
  )
  select code into nt from e where code is distinct from nc
  order by (case when rk <= 2 then 0.13 when rk <= 4 then 0.12 when rk <= 8 then 0.09 else 0.04 end) * third * (0.8 + random() * 0.4) desc
  limit 1;
  if nc is not null and nt is not null then
    new.champion := nc;
    new.third := nt;
  end if;
  return new;
end $$;
revoke execute on function predictions_bot_pick() from public, anon, authenticated;
drop trigger if exists predictions_bot_pick on predictions;
create trigger predictions_bot_pick before insert on predictions
  for each row execute function predictions_bot_pick();

commit;
