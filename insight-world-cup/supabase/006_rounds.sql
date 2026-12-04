-- 4단계: 10라운드 · 전반/후반 · 스코어 · 타이머 자동 진행 (배팅 시간 5분)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (005 다음, 한 번만 실행)

-- 국가 전력 (비공개). 정책이 없으므로 앱에서는 아무도 읽을 수 없고, 아래 서버 함수만 사용한다.
create table country_power (code text primary key, power int not null);
insert into country_power (code, power) values
  ('BRA', 95), ('ARG', 94), ('FRA', 94), ('ENG', 92), ('ESP', 92), ('GER', 91), ('POR', 91), ('URU', 91),
  ('NED', 90), ('MAR', 90), ('BEL', 89), ('CRO', 89), ('ITA', 89), ('COL', 88), ('SEN', 87), ('JPN', 86),
  ('MEX', 86), ('USA', 85), ('SUI', 85), ('DEN', 85), ('SWE', 85), ('KOR', 84), ('POL', 83), ('SRB', 83),
  ('UKR', 82), ('AUS', 81), ('IRN', 81), ('CAN', 80), ('TUN', 79), ('KSA', 78), ('GHA', 78), ('QAT', 77);
alter table country_power enable row level security;

-- 방의 진행 상태: 몇 라운드인지, 지금 무슨 시간인지, 배팅 시간이 언제 끝나는지
alter table rooms
  add column round int not null default 0, -- 1~10
  add column stage text not null default 'lobby' check (stage in ('lobby', 'pre', 'half', 'done')),
  -- pre: 전반전 시작 전 배팅 시간 / half: 하프타임 배팅 시간 / done: 대회 종료
  add column deadline timestamptz; -- 배팅 시간이 끝나는 시각 (서버 시계 기준)

-- 경기. 스코어는 그 하프가 끝나는 순간에 계산해서, 미리 들여다볼 수 없다.
create table matches (
  room_id uuid not null references rooms (id) on delete cascade,
  stage text not null check (stage in ('R32', 'R16', 'QF', 'SF', '3P', 'F')),
  slot int not null, -- 그 단계 안에서의 경기 번호 (32강 1~16)
  game_round int not null, -- 1~10 라운드
  home text not null,
  away text not null,
  h1_home int, h1_away int, -- 전반전 스코어
  ft_home int, ft_away int, -- 최종 스코어
  late_goal boolean not null default false, -- 후반 추가시간 결승골로 끝났는지
  winner text,
  primary key (room_id, stage, slot)
);
alter table matches enable row level security;
create policy "같은 방 사람만 경기 읽기" on matches for select using (is_room_member(room_id));
grant select on matches to authenticated;

-- 한 하프에 한 팀이 넣는 골 수 (포아송 분포)
create function poisson(lam float8) returns int
language plpgsql volatile as $$
declare
  limit_ float8 := exp(-lam);
  p float8 := 1;
  k int := 0;
begin
  loop
    p := p * random();
    exit when p <= limit_;
    k := k + 1;
  end loop;
  return k;
end $$;

-- 라운드의 경기 만들기. 32강은 포스터 대진, 그 뒤는 이전 단계 승자(3위전은 4강 패자)끼리.
-- 라운드 구성: R1~R4 32강 4경기씩, R5~R6 16강 4경기씩, R7 8강, R8 4강, R9 3위전, R10 결승
create function create_round_matches(p_room uuid, p_round int) returns void
language plpgsql security definer set search_path = public as $$
declare
  st text; s1 int; s2 int; prev text; k int;
  a matches; b matches;
begin
  select x.st, x.s1, x.s2 into st, s1, s2
  from (values (1, 'R32', 1, 4), (2, 'R32', 5, 8), (3, 'R32', 9, 12), (4, 'R32', 13, 16), (5, 'R16', 1, 4),
               (6, 'R16', 5, 8), (7, 'QF', 1, 4), (8, 'SF', 1, 2), (9, '3P', 1, 1), (10, 'F', 1, 1)) as x (r, st, s1, s2)
  where x.r = p_round;

  if st = 'R32' then
    insert into matches (room_id, stage, slot, game_round, home, away)
    select p_room, 'R32', bk.slot, p_round, bk.home, bk.away
    from (values (1, 'BRA', 'KOR'), (2, 'JPN', 'NED'), (3, 'ARG', 'AUS'), (4, 'FRA', 'POL'),
                 (5, 'ENG', 'SEN'), (6, 'POR', 'URU'), (7, 'CRO', 'USA'), (8, 'MAR', 'BEL'),
                 (9, 'GER', 'DEN'), (10, 'ESP', 'SUI'), (11, 'MEX', 'IRN'), (12, 'ITA', 'SRB'),
                 (13, 'COL', 'KSA'), (14, 'SWE', 'UKR'), (15, 'CAN', 'GHA'), (16, 'TUN', 'QAT')) as bk (slot, home, away)
    where bk.slot between s1 and s2;
    return;
  end if;

  prev := case st when 'R16' then 'R32' when 'QF' then 'R16' when 'SF' then 'QF' else 'SF' end;
  for k in s1..s2 loop
    select * into a from matches where room_id = p_room and stage = prev and slot = 2 * k - 1;
    select * into b from matches where room_id = p_room and stage = prev and slot = 2 * k;
    insert into matches (room_id, stage, slot, game_round, home, away) values (
      p_room, st, k, p_round,
      case when st = '3P' then (case when a.winner = a.home then a.away else a.home end) else a.winner end,
      case when st = '3P' then (case when b.winner = b.home then b.away else b.home end) else b.winner end
    );
  end loop;
end $$;

-- 라운드의 모든 경기에서 한 하프를 진행한다. 후반이 끝났는데 동점이면 후반 추가시간 결승골.
create function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select power into ph from country_power where code = m.home;
    select power into pa from country_power where code = m.away;
    -- 한 하프 평균 0.6골, 전력 차이 17마다 기대 골이 약 2.7배 차이 (테스트용 수치)
    gh := poisson(0.6 * exp((ph - pa) / 17.0));
    ga := poisson(0.6 * exp((pa - ph) / 17.0));
    if p_half = 1 then
      update matches set h1_home = gh, h1_away = ga where room_id = p_room and stage = m.stage and slot = m.slot;
    else
      gh := gh + m.h1_home;
      ga := ga + m.h1_away;
      lg := gh = ga;
      if lg then
        -- 결승골을 넣을 팀: 전력 차이 10이면 강팀이 약 76%
        if random() < 1 / (1 + power(10, (pa - ph) / 20.0)) then gh := gh + 1; else ga := ga + 1; end if;
      end if;
      update matches
      set ft_home = gh, ft_away = ga, late_goal = lg, winner = case when gh > ga then m.home else m.away end
      where room_id = p_room and stage = m.stage and slot = m.slot;
    end if;
  end loop;
end $$;

-- 진행: 배팅 시간이 끝났으면 다음으로 넘어간다. 누구의 휴대폰이 불러도 되고, 서버 시계로 확인한다.
-- 게임마스터는 p_force = true 로 타이머를 건너뛸 수 있다.
create function advance_game(p_room uuid, p_force boolean default false) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
begin
  -- for update: 여러 휴대폰이 동시에 불러도 한 번만 진행되도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found or r.stage not in ('pre', 'half') then return; end if;
  if not is_room_member(p_room) then raise exception '이 방의 참가자가 아닙니다.'; end if;
  if p_force then
    if r.gm_id <> auth.uid() then raise exception '게임마스터만 바로 진행할 수 있습니다.'; end if;
  elsif now() < r.deadline then
    return;
  end if;

  if r.stage = 'pre' then
    perform play_half(p_room, r.round, 1);
    if r.round < 10 then
      update rooms set stage = 'half', deadline = now() + interval '5 minutes', rev = rev + 1 where id = p_room;
      return;
    end if;
    -- 10라운드(결승)는 하프타임 배팅이 없으므로 바로 후반까지 진행한다
  end if;

  perform play_half(p_room, r.round, 2);
  if r.round = 10 then
    update rooms set stage = 'done', deadline = null, rev = rev + 1 where id = p_room;
  else
    perform create_round_matches(p_room, r.round + 1);
    update rooms set round = r.round + 1, stage = 'pre', deadline = now() + interval '5 minutes', rev = rev + 1
    where id = p_room;
  end if;
end $$;

-- 내부용 함수는 앱에서 직접 부르지 못하게 막는다
revoke execute on function poisson(float8) from public, anon, authenticated;
revoke execute on function create_round_matches(uuid, int) from public, anon, authenticated;
revoke execute on function play_half(uuid, int, int) from public, anon, authenticated;

-- 게임 시작: 기존 규칙 + 1라운드 경기 생성 + 첫 배팅 시간 5분 시작
create or replace function start_game(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  p record;
begin
  update rooms set phase = 'playing', round = 1, stage = 'pre', deadline = now() + interval '5 minutes'
  where id = p_room and gm_id = auth.uid() and phase = 'lobby'
    and (select count(*) from room_players where room_id = p_room) >= 6;
  if not found then raise exception '게임을 시작할 수 없습니다. (게임마스터만, 플레이어 6명 이상)'; end if;

  perform create_round_matches(p_room, 1);

  for p in select user_id from room_players where room_id = p_room loop
    insert into room_cards (room_id, card_id, owner_id)
    select p_room, id, p.user_id from cards
    where grade = 'B' and id not in (select card_id from room_cards where room_id = p_room)
    order by random() limit 1;
  end loop;
end $$;

-- 카드 구매: 배팅 시간(전반 전, 하프타임)에만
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
  perform 1 from rooms where id = p_room and phase = 'playing' and stage in ('pre', 'half') for update;
  if not found then raise exception '배팅 시간에만 카드를 살 수 있습니다.'; end if;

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
