-- 예측 점수를 인기에 따라 + 배당 5% 떼기 없애기
--   1) 우승국·3위 예측 점수가 고른 팀의 인기 순위(이번 대회 팀 중 네임밸류 순위)에 따라 달라진다.
--      누구나 고르는 인기 1위 팀은 적게, 인기 없는 팀은 많이. (예전: 누구를 골라도 우승국 50 · 3위 25)
--        우승국: 인기 1위 20 · 2위 30 · 3~4위 40 · 5~8위 60 · 9위 아래 80
--        3위   : 인기 1~2위 15 · 3~4위 20 · 5~8위 25 · 9위 아래 35 (3위로 찍은 팀이 4강에만 올라도 그 점수의 40%)
--      시뮬레이션 2만 대회: 인기 1위 팀 우승 확률 32강 23% · 16강 31%. 4강 전에 바꿔서 맞히면 지금처럼 절반.
--   2) 배당에서 떼던 5%를 없앤다 (052). 정보 없이 걸면 대략 본전, 실제 실력을 알면 확실히 이득.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

-- 이 방 팀별 인기 순위와 예측 점수 (같은 인기면 같은 순위)
create or replace function pred_points(p_room uuid)
returns table (code text, pop_rank int, champ numeric, third numeric)
language sql stable security definer set search_path = public as $$
  select x.code, x.rk::int,
         case when x.rk = 1 then 20 when x.rk = 2 then 30 when x.rk <= 4 then 40 when x.rk <= 8 then 60 else 80 end::numeric,
         case when x.rk <= 2 then 15 when x.rk <= 4 then 20 when x.rk <= 8 then 25 else 35 end::numeric
  from (select cp.code, rank() over (order by cp.name_value desc) as rk
        from country_power cp join rooms r on r.id = p_room and cp.code = any (r.teams)) x;
$$;
revoke execute on function pred_points(uuid) from public, anon, authenticated;

-- 예측 화면에서 팀마다 "맞히면 +N" 을 보여 준다 (방 사람만)
create or replace function prediction_points(p_room uuid)
returns table (code text, champ numeric, third numeric)
language sql stable security definer set search_path = public as $$
  select code, champ, third from pred_points(p_room) where is_room_member(p_room);
$$;
revoke execute on function prediction_points(uuid) from public, anon;
grant execute on function prediction_points(uuid) to authenticated;

-- 방 전체 점수표 (028 과 같고 점수만 pred_points 로)
create or replace function room_scores(p_room uuid)
returns table (user_id uuid, nickname text, champion text, third text,
               champ_pts numeric, third_pts numeric, chips numeric, invested numeric, score numeric,
               champ_left numeric, third_left numeric)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), pp as (select * from pred_points(p_room)
  ), t as (
    select rp.user_id, rp.nickname, p.champion, p.third, pc.chips, pc.card_spent, res.champ, res.thr,
           coalesce(p.champion_early, false) as c_early,
           coalesce(p.third_early, false) as t_early,
           coalesce((select pp.champ from pp where pp.code = p.champion), 0) as c_full,
           coalesce((select pp.third from pp where pp.code = p.third), 0) as t_full,
           exists (select 1 from matches m where m.room_id = p_room and m.stage = 'SF' and p.third in (m.home, m.away)) as t_sf,
           exists (select 1 from matches m where m.room_id = p_room and m.stage = 'F' and p.third in (m.home, m.away)) as t_final,
           exists (select 1 from matches m where m.room_id = p_room and m.stage = 'SF' and m.winner is not null
                   and m.winner <> p.third and p.third in (m.home, m.away)) as t_sf_lost
    from room_players rp
    join player_chips pc on pc.room_id = rp.room_id and pc.user_id = rp.user_id
    left join predictions p on p.room_id = rp.room_id and p.user_id = rp.user_id
    cross join res
    where rp.room_id = p_room
  ), s as (
    select *,
           case when champion = champ then (case when c_early then c_full else c_full / 2 end) else 0 end::numeric as champ_pts,
           case when third = thr then (case when t_early then t_full else t_full / 2 end)
                when t_early and t_sf then round(t_full * 0.4) else 0 end::numeric as third_pts,
           case when champ is null and champion is not null and is_alive(p_room, champion)
                then (case when c_early then c_full else c_full / 2 end) else 0 end::numeric as champ_left,
           -- 3위가 될 수 있는 팀: 아직 살아 있고 결승에 안 갔거나, 4강에서 져서 3위전을 기다리는 팀
           case when thr is null and third is not null
                     and ((is_alive(p_room, third) and not t_final) or t_sf_lost)
                then (case when t_early then t_full - (case when t_sf then round(t_full * 0.4) else 0 end) else t_full / 2 end)
                else 0 end::numeric as third_left
    from t
  )
  select user_id, nickname, champion, third, champ_pts, third_pts, chips, card_spent,
         champ_pts + third_pts + chips + card_spent, champ_left, third_left
  from s;
$$;
revoke execute on function room_scores(uuid) from public, anon, authenticated;

-- 배당: 052 와 같고 5% 떼기만 없앤다
create or replace function odds_core(dn numeric, lead int, adj numeric, half boolean, ch numeric, ca numeric,
                                     out home numeric, out away numeric)
language plpgsql immutable as $$
declare p float8;
begin
  p := case when half then 1 / (1 + power(10, -(dn + 10 * lead + 1.5 * adj) / 11.0))
            else 1 / (1 + power(10, -dn / 8.0)) end;
  p := (p * 15 + ch) / (15 + ch + ca); -- 칩이 몰린 팀일수록 승률을 높게 봐서 배당이 내려간다
  p := least(0.99, greatest(0.01, p));
  home := least(10.0, greatest(1.1, round((1 / p)::numeric, 1)));
  away := least(10.0, greatest(1.1, round((1 / (1 - p))::numeric, 1)));
end $$;
