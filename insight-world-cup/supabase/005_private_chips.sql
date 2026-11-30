-- 3단계 보완: 칩 보유량을 본인만 볼 수 있게 한다
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (004 다음, 한 번만 실행)

-- 칩을 플레이어 목록(room_players, 같은 방 모두가 봄)에서 꺼내 본인만 읽는 표로 옮긴다
create table player_chips (
  room_id uuid not null,
  user_id uuid not null,
  chips int not null default 30,
  primary key (room_id, user_id),
  foreign key (room_id, user_id) references room_players (room_id, user_id) on delete cascade
);
insert into player_chips (room_id, user_id, chips) select room_id, user_id, chips from room_players;
alter table room_players drop column chips;

alter table player_chips enable row level security;
create policy "내 칩만 읽기" on player_chips for select using (user_id = auth.uid());
grant select on player_chips to authenticated;

-- 플레이어가 방에 들어오면 시작 칩 30개를 자동으로 만든다
create function give_start_chips() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  insert into player_chips (room_id, user_id) values (new.room_id, new.user_id);
  return new;
end $$;
create trigger room_players_start_chips after insert on room_players
for each row execute function give_start_chips();

-- 누군가 카드를 사면 모두에게 "남은 장수가 바뀌었다"고만 알린다 (누가 샀는지는 알리지 않는다)
alter table rooms add column rev int not null default 0;

create or replace function buy_card(p_room uuid, p_grade text) returns void
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 7 when 'A' then 5 when 'B' then 3 end;
  my_chips int;
  picked text;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if price is null then raise exception '잘못된 카드 등급입니다.'; end if;
  -- for update: 여러 명이 동시에 사도 같은 카드가 두 번 팔리지 않도록 방을 잠근다
  perform 1 from rooms where id = p_room and phase = 'playing' for update;
  if not found then raise exception '게임 중에만 카드를 살 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid();
  if my_chips is null then raise exception '이 방의 플레이어만 카드를 살 수 있습니다.'; end if;
  if my_chips < price then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', price, my_chips; end if;

  select id into picked from cards
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
  order by random() limit 1;
  if picked is null then raise exception '%등급 카드가 매진되었습니다.', p_grade; end if;

  update player_chips set chips = chips - price where room_id = p_room and user_id = auth.uid();
  insert into room_cards (room_id, card_id, owner_id) values (p_room, picked, auth.uid());
  update rooms set rev = rev + 1 where id = p_room;
end $$;
