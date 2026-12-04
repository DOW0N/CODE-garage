-- 정보 카드 수량을 인원에 맞추고 단계별로 입고한다
--   판매 수량: S 5장(고정) / A 1인당 2장 / B 1인당 3장 (시작 지급 B 1장은 별도)
--   입고: 32강 시작 1/2 (S 3장) → 16강 시작 3/4 (S 5장) → 8강 시작 전부
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (023 다음, 한 번만 실행)

-- 10명일 때 B카드가 모자라지 않게 (시작 10장 + 판매 30장) 4장 추가
insert into cards (id, grade, title, body)
select 'B' || n, 'B', '팀 소식', '' from generate_series(37, 40) as n
on conflict (id) do nothing;

-- 지금 살 수 있는 남은 장수 = 지금까지 입고된 수량 - 팔린 수량
create or replace function card_left(p_room uuid, p_grade text) returns int
language sql stable security definer set search_path = public as $$
  with r as (select round from rooms where id = p_room),
  n as (select count(*)::int as players from room_players where room_id = p_room),
  total as (select case p_grade when 'S' then 5 when 'A' then 2 * players else 3 * players end as t from n),
  released as (
    select case
      when p_grade = 'S' then case when r.round >= 5 then 5 else 3 end
      when r.round >= 7 then t
      when r.round >= 5 then ceil(t * 0.75)::int
      else ceil(t * 0.5)::int end as k
    from r, total
  ),
  sold as ( -- 시작할 때 1인 1장씩 나눠 준 B카드는 판매 수량에서 뺀다
    select count(*)::int - case when p_grade = 'B' then (select players from n) else 0 end as s
    from room_cards where room_id = p_room and left(card_id, 1) = p_grade
  )
  select greatest(0, k - s) from released, sold;
$$;
revoke execute on function card_left(uuid, text) from public, anon, authenticated;

-- 상점에 보여 줄 남은 장수
create or replace function card_stock(p_room uuid) returns table (grade text, remaining int)
language sql stable security definer set search_path = public as $$
  select g, card_left(p_room, g) from unnest(array['S', 'A', 'B']) as g
  where is_room_member(p_room);
$$;

-- 카드 구매: 021 그대로 + 입고 수량 확인 + S카드 2장은 16강부터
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
