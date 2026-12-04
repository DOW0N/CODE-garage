-- 경기별 승패 예측을 없앤다. 최종 점수 = 우승국 50점 + 3위 25점 + 남은 칩 + 정보 카드에 쓴 칩
--   (4강 전에 바꿔서 맞힌 우승국·3위는 절반: 25점 / 12.5점)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (026 다음, 한 번만 실행)

drop function if exists final_ranking(uuid);
drop function if exists my_score(uuid);
drop function if exists gm_players(uuid);
drop function if exists room_scores(uuid);
drop function if exists set_pick(uuid, text, int, text);
drop table if exists match_picks;

-- 방 전체 점수표 (내부용: 직접 부를 수 없고 아래 함수들이 쓴다)
--   예측 점수(우승·3위)는 대회가 끝나야 정해지므로 끝나기 전에는 0
create function room_scores(p_room uuid)
returns table (user_id uuid, nickname text, champion text, third text,
               champ_pts numeric, third_pts numeric, chips numeric, invested numeric, score numeric)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), t as (
    select rp.user_id, rp.nickname, p.champion, p.third,
           case when p.champion = res.champ then (case when coalesce(p.champion_early, false) then 50 else 25 end) else 0 end::numeric as champ_pts,
           case when p.third = res.thr then (case when coalesce(p.third_early, false) then 25 else 12.5 end) else 0 end::numeric as third_pts,
           pc.chips, pc.card_spent
    from room_players rp
    join player_chips pc on pc.room_id = rp.room_id and pc.user_id = rp.user_id
    left join predictions p on p.room_id = rp.room_id and p.user_id = rp.user_id
    cross join res
    where rp.room_id = p_room
  )
  select user_id, nickname, champion, third, champ_pts, third_pts, chips, card_spent,
         champ_pts + third_pts + chips + card_spent
  from t;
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

-- 내 점수 (경기 중에도 볼 수 있다). 다른 사람의 칩은 비밀이므로 순위 숫자만 알려 준다
create function my_score(p_room uuid)
returns table (chips numeric, invested numeric, score numeric, my_rank bigint, players bigint)
language sql stable security definer set search_path = public as $$
  select s.chips, s.invested, s.score,
         (select count(*) + 1 from room_scores(p_room) o where o.score > s.score),
         (select count(*) from room_players where room_id = p_room)
  from room_scores(p_room) s
  where s.user_id = auth.uid();
$$;
revoke execute on function my_score(uuid) from public, anon;
grant execute on function my_score(uuid) to authenticated;

-- 게임마스터 전용: 플레이어별 칩·정보 카드·예측 현황
create function gm_players(p_room uuid)
returns table (nickname text, chips numeric, invested numeric, champion text, third text,
               score numeric, s_cards int, a_cards int, b_cards int, cards text[])
language plpgsql security definer set search_path = public as $$
begin
  if not exists (select 1 from rooms where id = p_room and gm_id = auth.uid()) then
    raise exception '게임마스터만 볼 수 있습니다.';
  end if;
  return query
  select s.nickname, s.chips, s.invested, s.champion, s.third, s.score,
         count(rc.card_id) filter (where rc.card_id like 'S%')::int,
         count(rc.card_id) filter (where rc.card_id like 'A%')::int,
         count(rc.card_id) filter (where rc.card_id like 'B%')::int,
         coalesce(array_agg(left(rc.card_id, 1) || ' · ' || rc.body order by rc.card_id) filter (where rc.card_id is not null), '{}')
  from room_scores(p_room) s
  left join room_cards rc on rc.room_id = p_room and rc.owner_id = s.user_id
  group by s.nickname, s.chips, s.invested, s.champion, s.third, s.score
  order by s.score desc, s.nickname;
end $$;
revoke execute on function gm_players(uuid) from public, anon;
grant execute on function gm_players(uuid) to authenticated;
