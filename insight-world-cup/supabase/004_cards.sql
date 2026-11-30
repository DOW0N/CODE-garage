-- 3단계: 정보 카드 (공유 덱, 시작 B카드 1장, 구매, 매진)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (한 번만 실행)

-- 카드 목록 (S 5장, A 20장, B 30장). 내용은 서버에만 있고, 가진 사람만 읽을 수 있다.
create table cards (
  id text primary key, -- 예: 'S01'
  grade text not null check (grade in ('S', 'A', 'B')),
  title text not null,
  body text not null
);

-- 임시 내용. 8단계에서 실제 정보로 바꾼다.
insert into cards (id, grade, title, body)
select g || lpad(n::text, 2, '0'), g, g || '등급 정보 #' || n, '(임시 내용) 8단계에서 실제 정보로 바뀝니다.'
from (values ('S', 5), ('A', 20), ('B', 30)) as t (g, cnt), generate_series(1, cnt) as n;

-- 방마다 누가 어떤 카드를 가졌는지. (room_id, card_id) 가 겹칠 수 없으므로 한 카드는 한 사람만 가진다.
create table room_cards (
  room_id uuid not null references rooms (id) on delete cascade,
  card_id text not null references cards (id),
  owner_id uuid not null,
  acquired_at timestamptz not null default now(),
  primary key (room_id, card_id)
);

-- 보안: 내 카드만 읽기. 카드 내용도 내가 가진 카드만 읽기. 직접 쓰기는 막는다.
alter table cards enable row level security;
alter table room_cards enable row level security;
create policy "내 카드만 읽기" on room_cards for select using (owner_id = auth.uid());
create policy "가진 카드 내용만 읽기" on cards for select using (
  exists (select 1 from room_cards where card_id = cards.id and owner_id = auth.uid())
);
grant select on cards, room_cards to authenticated;

-- 등급별 남은 장수 (누가 샀는지는 알려주지 않는다)
create function card_stock(p_room uuid) returns table (grade text, remaining int)
language sql stable security definer set search_path = public as $$
  select c.grade, count(*) filter (where rc.card_id is null)::int
  from cards c left join room_cards rc on rc.card_id = c.id and rc.room_id = p_room
  where is_room_member(p_room)
  group by c.grade;
$$;

-- 카드 구매: S 7칩, A 5칩, B 3칩. 남은 카드 중 무작위 1장.
create function buy_card(p_room uuid, p_grade text) returns void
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

  select chips into my_chips from room_players where room_id = p_room and user_id = auth.uid();
  if my_chips is null then raise exception '이 방의 플레이어만 카드를 살 수 있습니다.'; end if;
  if my_chips < price then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', price, my_chips; end if;

  select id into picked from cards
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
  order by random() limit 1;
  if picked is null then raise exception '%등급 카드가 매진되었습니다.', p_grade; end if;

  update room_players set chips = chips - price where room_id = p_room and user_id = auth.uid();
  insert into room_cards (room_id, card_id, owner_id) values (p_room, picked, auth.uid());
end $$;

-- 게임 시작: 기존 규칙(게임마스터만, 6명 이상)에 더해 플레이어마다 B카드 1장을 무작위로 지급한다
create or replace function start_game(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  p record;
begin
  update rooms set phase = 'playing'
  where id = p_room and gm_id = auth.uid() and phase = 'lobby'
    and (select count(*) from room_players where room_id = p_room) >= 6;
  if not found then raise exception '게임을 시작할 수 없습니다. (게임마스터만, 플레이어 6명 이상)'; end if;

  for p in select user_id from room_players where room_id = p_room loop
    insert into room_cards (room_id, card_id, owner_id)
    select p_room, id, p.user_id from cards
    where grade = 'B' and id not in (select card_id from room_cards where room_id = p_room)
    order by random() limit 1;
  end loop;
end $$;
