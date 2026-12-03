-- 카드 내용이 다른 플레이어와도 겹치지 않게 + 게임마스터 전용 '전력 순위표'
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (020 다음, 한 번만 실행)

-- 1) 카드 구매: 019 그대로 + 방 전체에서 같은 내용 피하기
create or replace function buy_card(p_room uuid, p_grade text) returns void
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 12 when 'A' then 6 when 'B' then 3 end;
  my_chips numeric; -- 칩이 소수일 수 있으므로 (예: 2.7칩으로 3칩 카드를 사지 못하게)
  picked text;
  txt text;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if price is null then raise exception '잘못된 카드 등급입니다.'; end if;
  -- for update: 여러 명이 동시에 사도 같은 카드가 두 번 팔리지 않도록 방을 잠근다
  perform 1 from rooms where id = p_room and phase = 'playing' and stage in ('pre', 'half') for update;
  if not found then raise exception '배팅 시간에만 카드를 살 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid();
  if my_chips is null then raise exception '이 방의 플레이어만 카드를 살 수 있습니다.'; end if;
  if p_grade = 'S' and exists (select 1 from room_cards where room_id = p_room and owner_id = auth.uid() and card_id like 'S%') then
    raise exception 'S등급 카드는 한 사람당 1장까지 살 수 있습니다.';
  end if;
  if my_chips < price then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', price, my_chips; end if;

  -- 내가 아직 없는 종류의 카드를 먼저 고른다 (같은 종류 반복 방지)
  select id into picked from cards c
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
  order by exists (select 1 from room_cards x where x.room_id = p_room and x.owner_id = auth.uid()
                   and card_kind(x.card_id) = card_kind(c.id)) , random()
  limit 1;
  if picked is null then raise exception '%등급 카드가 매진되었습니다.', p_grade; end if;

  update player_chips set chips = chips - price where room_id = p_room and user_id = auth.uid();
  -- 이 방에서 누군가 이미 가진 내용과 똑같으면 최대 15번 다시 뽑는다
  -- (경우의 수가 적은 카드는 다 나오면 어쩔 수 없이 겹칠 수 있다)
  for i in 1..15 loop
    txt := card_text(p_room, picked);
    exit when not exists (select 1 from room_cards where room_id = p_room and body = txt);
  end loop;
  insert into room_cards (room_id, card_id, owner_id, body) values (p_room, picked, auth.uid(), txt);
  update rooms set rev = rev + 1 where id = p_room;
end $$;

-- 2) 게임마스터만 볼 수 있는 숨겨진 전력 순위표 (플레이어가 부르면 거부)
create or replace function gm_strength(p_room uuid)
returns table (rnk int, code text, power int, cond int, news text, strength int, alive boolean)
language plpgsql security definer set search_path = public as $$
begin
  if not exists (select 1 from rooms where id = p_room and gm_id = auth.uid()) then
    raise exception '게임마스터만 볼 수 있습니다.';
  end if;
  return query
  select s.rnk, s.code, cp.power, s.cond, rc.news, s.strength, s.alive
  from room_strength(p_room) s
  join country_power cp on cp.code = s.code
  left join room_condition rc on rc.room_id = p_room and rc.code = s.code
  order by s.rnk;
end $$;
revoke execute on function gm_strength(uuid) from public, anon;
grant execute on function gm_strength(uuid) to authenticated;
