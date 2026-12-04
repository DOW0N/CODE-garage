-- 최종 점수 = 남은 칩 + 정보 카드에 쓴 칩(정보 투자) + 적중 보너스. 카드를 사도 점수에서 손해가 아니다.
-- 4강 전 예측 변경 비용: 항목당 5칩 → 3칩 (배팅으로 번 칩으로 후반 정보를 사서 예측을 고치는 흐름)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (024 다음, 한 번만 실행)

alter table player_chips add column if not exists card_spent numeric not null default 0;

-- 카드 구매: 024 그대로 + 정보 투자 기록
create or replace function buy_card(p_room uuid, p_grade text) returns void
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 12 when 'A' then 6 when 'B' then 3 end;
  my_chips numeric; -- 칩이 소수일 수 있으므로 (예: 2.7칩으로 3칩 카드를 사지 못하게)
  picked text;
  txt text;
  r_round int;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if price is null then raise exception '잘못된 카드 등급입니다.'; end if;
  -- for update: 여러 명이 동시에 사도 같은 카드가 두 번 팔리지 않도록 방을 잠근다
  select round into r_round from rooms where id = p_room and phase = 'playing' and stage in ('pre', 'half') for update;
  if not found then raise exception '배팅 시간에만 카드를 살 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid();
  if my_chips is null then raise exception '이 방의 플레이어만 카드를 살 수 있습니다.'; end if;
  if p_grade = 'S' and exists (select 1 from room_cards where room_id = p_room and owner_id = auth.uid() and card_id like 'S%') then
    raise exception 'S등급 카드는 한 사람당 1장까지 살 수 있습니다.';
  end if;
  if card_left(p_room, p_grade) <= 0 then
    raise exception '%등급 카드가 이번 입고분까지 모두 팔렸습니다.%', p_grade,
      case when r_round < 5 then ' (16강 시작 때 추가 입고)' when r_round < 7 and p_grade <> 'S' then ' (8강 시작 때 추가 입고)' else '' end;
  end if;
  if my_chips < price then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', price, my_chips; end if;

  -- 내가 아직 없는 종류의 카드를 먼저 고른다 (같은 종류 반복 방지)
  select id into picked from cards c
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
    and (r_round >= 5 or id not in ('S04', 'S05')) -- 후반에 가치가 큰 S카드 2장은 16강에 입고
  order by exists (select 1 from room_cards x where x.room_id = p_room and x.owner_id = auth.uid()
                   and card_kind(x.card_id) = card_kind(c.id)) , random()
  limit 1;
  if picked is null then raise exception '%등급 카드가 매진되었습니다.', p_grade; end if;

  -- 카드에 쓴 칩은 '정보 투자'로 따로 기록해서 최종 점수에 다시 더한다
  update player_chips set chips = chips - price, card_spent = card_spent + price where room_id = p_room and user_id = auth.uid();
  -- 이 방에서 누군가 이미 가진 내용과 똑같으면 최대 15번 다시 뽑는다
  -- (경우의 수가 적은 카드는 다 나오면 어쩔 수 없이 겹칠 수 있다)
  for i in 1..15 loop
    txt := card_text(p_room, picked);
    exit when not exists (select 1 from room_cards where room_id = p_room and body = txt);
  end loop;
  insert into room_cards (room_id, card_id, owner_id, body) values (p_room, picked, auth.uid(), txt);
  update rooms set rev = rev + 1 where id = p_room;
end $$;

-- 예측하기 / 바꾸기: 014 그대로 + 변경 비용 3칩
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
    cost := (case when old.champion is distinct from p_champion then 3 else 0 end)
          + (case when old.third is distinct from p_third then 3 else 0 end);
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
    values (p_room, auth.uid(), r.round, '예측 변경 (항목당 3칩)', cost);
  end if;
end $$;

-- 최종 순위: 예측 등급 → 일찍 맞힌 개수 → 점수(남은 칩 + 정보 투자 + 보너스)
drop function final_ranking(uuid);
create function final_ranking(p_room uuid)
returns table (nickname text, champion text, third text, tier int, early_hits int, bonus int, invested numeric, chips numeric, rank bigint)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), t as (
    select rp.nickname, p.champion, p.third, pc.chips, pc.card_spent,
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
           chips, card_spent
    from t
  )
  select nickname, champion, third, tier, early_hits, bonus, card_spent, chips + card_spent + bonus,
         rank() over (order by tier, early_hits desc, chips + card_spent + bonus desc)
  from s
  where is_room_member(p_room) and (select stage from rooms where id = p_room) = 'done'
  order by 9, 1;
$$;
