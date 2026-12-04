-- 3위 부분 점수 + 내 점수에서 순위 빼기 + 게임마스터 상황실(이번 라운드 배팅)
--   3위: 16강 전 예측을 유지해서 그 팀이 4강에 오르면 +10, 3위까지 하면 총 25 (4강 전에 바꿔서 맞히면 12.5, 부분 점수 없음)
--   내 점수: 순위 대신 "아직 받을 수 있는 예측 점수"를 알려 준다 (순위는 대회가 끝난 뒤 최종 발표에서만)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (027 다음, 한 번만 실행)

drop function if exists final_ranking(uuid);
drop function if exists my_score(uuid);
drop function if exists gm_players(uuid);
drop function if exists room_scores(uuid);

-- 방 전체 점수표 (내부용). champ_left / third_left: 아직 받을 수 있는 예측 점수 (탈락하면 0)
create function room_scores(p_room uuid)
returns table (user_id uuid, nickname text, champion text, third text,
               champ_pts numeric, third_pts numeric, chips numeric, invested numeric, score numeric,
               champ_left numeric, third_left numeric)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), t as (
    select rp.user_id, rp.nickname, p.champion, p.third, pc.chips, pc.card_spent, res.champ, res.thr,
           coalesce(p.champion_early, false) as c_early,
           coalesce(p.third_early, false) as t_early,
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
           case when champion = champ then (case when c_early then 50 else 25 end) else 0 end::numeric as champ_pts,
           case when third = thr then (case when t_early then 25 else 12.5 end)
                when t_early and t_sf then 10 else 0 end::numeric as third_pts,
           case when champ is null and champion is not null and is_alive(p_room, champion)
                then (case when c_early then 50 else 25 end) else 0 end::numeric as champ_left,
           -- 3위가 될 수 있는 팀: 아직 살아 있고 결승에 안 갔거나, 4강에서 져서 3위전을 기다리는 팀
           case when thr is null and third is not null
                     and ((is_alive(p_room, third) and not t_final) or t_sf_lost)
                then (case when t_early then 25 - (case when t_sf then 10 else 0 end) else 12.5 end) else 0 end::numeric as third_left
    from t
  )
  select user_id, nickname, champion, third, champ_pts, third_pts, chips, card_spent,
         champ_pts + third_pts + chips + card_spent, champ_left, third_left
  from s;
$$;
revoke execute on function room_scores(uuid) from public, anon, authenticated;

-- 최종 순위: 점수 하나로 정한다 (대회가 끝난 뒤, 같은 방 사람에게 공개)
create function final_ranking(p_room uuid)
returns table (nickname text, champion text, third text, champ_pts numeric, third_pts numeric,
               chips numeric, invested numeric, score numeric, rank bigint)
language sql stable security definer set search_path = public as $$
  select nickname, champion, third, champ_pts, third_pts, chips, invested, score,
         rank() over (order by score desc)
  from room_scores(p_room)
  where is_room_member(p_room) and (select stage from rooms where id = p_room) = 'done'
  order by 9, 1;
$$;
grant execute on function final_ranking(uuid) to authenticated;

-- 내 점수 (경기 중에도 볼 수 있다). 순위는 알려 주지 않는다
create function my_score(p_room uuid)
returns table (chips numeric, invested numeric, score numeric, champ_left numeric, third_left numeric)
language sql stable security definer set search_path = public as $$
  select chips, invested, score, champ_left, third_left from room_scores(p_room) where user_id = auth.uid();
$$;
revoke execute on function my_score(uuid) from public, anon;
grant execute on function my_score(uuid) to authenticated;

-- 게임마스터 전용 상황실: 플레이어별 칩·정보 카드·예측·점수·이번 라운드 배팅
create function gm_players(p_room uuid)
returns table (nickname text, chips numeric, invested numeric, champion text, third text,
               score numeric, champ_left numeric, third_left numeric,
               s_cards int, a_cards int, b_cards int, cards text[], round_bets text)
language plpgsql security definer set search_path = public as $$
declare
  r_round int;
begin
  select round into r_round from rooms where id = p_room and gm_id = auth.uid();
  if not found then raise exception '게임마스터만 볼 수 있습니다.'; end if;
  return query
  select s.nickname, s.chips, s.invested, s.champion, s.third, s.score, s.champ_left, s.third_left,
         (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id and rc.card_id like 'S%')::int,
         (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id and rc.card_id like 'A%')::int,
         (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id and rc.card_id like 'B%')::int,
         coalesce((select array_agg(left(rc.card_id, 1) || ' · ' || rc.body order by rc.card_id)
                   from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id), '{}'),
         (select string_agg(b.pick || ' ' || b.chips || '칩(' || case b.bet_window when 'pre' then '전반 전' else '하프' end || ')', ' · ' order by b.id)
          from bets b where b.room_id = p_room and b.user_id = s.user_id and b.game_round = r_round)
  from room_scores(p_room) s
  order by s.score desc, s.nickname;
end $$;
revoke execute on function gm_players(uuid) from public, anon;
grant execute on function gm_players(uuid) to authenticated;
