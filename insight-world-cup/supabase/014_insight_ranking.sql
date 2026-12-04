-- 7단계 보완: "통찰 우선" 규칙
--   순위: 적중 등급 → 같은 등급이면 일찍 맞힌 사람(16강 전 예측을 끝까지 유지) 우선 → 그래도 같으면 칩(보너스 포함)
--   적중 보너스(대회가 끝날 때 최종 결과에 반영): 우승국 +20 / 3위 +10, 4강 전에 바꿔서 맞히면 절반(+10 / +5)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (013 다음, 한 번만 실행)

-- 항목별로 "16강 전에 고른 뒤 바꾸지 않았는지" 기록
alter table predictions
  add column champion_early boolean not null default true,
  add column third_early boolean not null default true;

-- 예측하기: 013 규칙 그대로 + 일찍 맞힘 표시
create or replace function set_prediction(p_room uuid, p_champion text, p_third text) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  old predictions;
  cost int := 0;
  my_chips numeric;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  -- for update: 단계가 바뀌는 순간과 겹치지 않도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found then raise exception '방을 찾을 수 없습니다.'; end if;
  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 예측할 수 있습니다.'; end if;
  if p_champion is null or p_third is null or p_champion = p_third then
    raise exception '우승국과 3위 국가를 서로 다르게 골라 주세요.';
  end if;
  if not is_alive(p_room, p_champion) or not is_alive(p_room, p_third) then
    raise exception '이미 탈락한 나라는 고를 수 없습니다.';
  end if;

  select * into old from predictions where room_id = p_room and user_id = auth.uid();

  if r.phase = 'playing' and r.round between 1 and 4 and r.stage in ('pre', 'half', 'result') then
    cost := 0;
  elsif r.round = 8 and r.stage = 'pre' then
    cost := (case when old.champion is distinct from p_champion then 5 else 0 end)
          + (case when old.third is distinct from p_third then 5 else 0 end);
    if my_chips < cost then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', cost, my_chips; end if;
    update player_chips set chips = chips - cost where room_id = p_room and user_id = auth.uid();
  else
    raise exception '지금은 예측할 수 없습니다. (16강 시작 전, 또는 4강 전반 전 배팅 시간에만)';
  end if;

  -- 일찍 맞힘 표시: 16강 전에 고른 항목은 true. 4강 전에 바꾸거나 처음 고른 항목은 false
  insert into predictions (room_id, user_id, champion, third, champion_early, third_early)
  values (
    p_room, auth.uid(), p_champion, p_third,
    case when cost = 0 and r.round <= 4 then true else coalesce(old.champion = p_champion and old.champion_early, false) end,
    case when cost = 0 and r.round <= 4 then true else coalesce(old.third = p_third and old.third_early, false) end
  )
  on conflict (room_id, user_id) do update
  set champion = excluded.champion, third = excluded.third,
      champion_early = excluded.champion_early, third_early = excluded.third_early, updated_at = now();
  if cost > 0 then
    insert into penalties (room_id, user_id, game_round, reason, amount)
    values (p_room, auth.uid(), r.round, '예측 변경 (항목당 5칩)', cost);
  end if;
end $$;


-- 최종 순위 (대회가 끝난 뒤에만, 같은 방 사람에게 모두 공개)
drop function final_ranking(uuid);
create function final_ranking(p_room uuid)
returns table (nickname text, champion text, third text, tier int, early_hits int, bonus int, chips numeric, rank bigint)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), t as (
    select rp.nickname, p.champion, p.third, pc.chips,
           coalesce(p.champion = res.champ, false) as c_hit,
           coalesce(p.third = res.thr, false) as t_hit,
           coalesce(p.champion_early, false) as c_early,
           coalesce(p.third_early, false) as t_early
    from room_players rp
    join player_chips pc on pc.room_id = rp.room_id and pc.user_id = rp.user_id
    left join predictions p on p.room_id = rp.room_id and p.user_id = rp.user_id
    cross join res
    where rp.room_id = p_room
  ), s as (
    select nickname, champion, third,
           case when c_hit and t_hit then 1 when c_hit then 2 when t_hit then 3 else 4 end as tier,
           (case when c_hit and c_early then 1 else 0 end) + (case when t_hit and t_early then 1 else 0 end) as early_hits,
           (case when c_hit then (case when c_early then 20 else 10 end) else 0 end)
             + (case when t_hit then (case when t_early then 10 else 5 end) else 0 end) as bonus,
           chips
    from t
  )
  select nickname, champion, third, tier, early_hits, bonus, chips + bonus,
         rank() over (order by tier, early_hits desc, chips + bonus desc)
  from s
  where is_room_member(p_room) and (select stage from rooms where id = p_room) = 'done'
  order by 8, 1;
$$;
