-- 6단계: 컨디션(매 게임 −5~+5, 비공개) + 배당률(네임밸류 기준, 많이 걸리면 하락, 하프타임은 전반 스코어 반영)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (009 다음, 한 번만 실행)

-- 네임밸류: 모두가 아는 인기 점수. 배당률의 기준이 된다. 대부분 기본 전력과 같고, 몇 팀은 일부러 차이를 둔다.
alter table country_power add column name_value int;
update country_power set name_value = power;
update country_power set name_value = power + 2 where code in ('ENG', 'GER'); -- 과대평가
update country_power set name_value = power + 3 where code = 'ITA'; -- 과대평가
update country_power set name_value = power - 4 where code = 'MAR'; -- 과소평가
update country_power set name_value = power - 3 where code in ('JPN', 'SEN'); -- 과소평가
alter table country_power alter column name_value set not null;

-- 컨디션: 방(게임)마다 국가별로 몰래 정한다. 정책이 없으므로 앱에서는 아무도 읽을 수 없다.
create table room_condition (
  room_id uuid not null references rooms (id) on delete cascade,
  code text not null,
  condition int not null check (condition between -5 and 5),
  primary key (room_id, code)
);
alter table room_condition enable row level security;

-- 배팅할 때의 배당 (건 순간에 고정). 이미 있는 배팅은 예전 규칙대로 2배.
alter table bets add column odds numeric(3, 1) not null default 2.0;

-- 배당 계산: 네임밸류 승률 → (하프타임이면 전반 리드 반영) → 이번 배팅 기회에 걸린 칩 반영 → 1.1~6배
create function calc_odds(p_room uuid, p_stage text, p_slot int, p_pick text) returns numeric
language plpgsql stable security definer set search_path = public as $$
declare
  r rooms;
  m matches;
  nh int; na int;
  lead int := 0;
  p float8;
  ch int; ca int;
begin
  select * into r from rooms where id = p_room;
  select * into m from matches where room_id = p_room and stage = p_stage and slot = p_slot;
  select name_value into nh from country_power where code = m.home;
  select name_value into na from country_power where code = m.away;
  if r.stage = 'half' and m.h1_home is not null then lead := m.h1_home - m.h1_away; end if;

  -- 홈팀 승률: 네임밸류 차이 10이면 약 76%. 전반에 1골 앞서면 네임밸류 8점만큼 유리
  p := 1 / (1 + power(10, (na - nh - 8 * lead) / 20.0));

  -- 많이 걸린 쪽은 승률을 높게 보아 배당이 떨어진다 (기본값을 칩 10개만큼으로 친다)
  select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
  into ch, ca from bets
  where room_id = p_room and stage = p_stage and slot = p_slot and bet_window = r.stage;
  p := (p * 10 + ch) / (10 + ch + ca);

  if p_pick = m.away then p := 1 - p; end if;
  return least(6.0, greatest(1.1, round((1 / p)::numeric, 1)));
end $$;
revoke execute on function calc_odds(uuid, text, int, text) from public, anon, authenticated;

-- 이번 라운드 경기들의 현재 배당 (배팅 시간에만, 같은 방 사람만)
create function match_odds(p_room uuid) returns table (stage text, slot int, home_odds numeric, away_odds numeric)
language sql stable security definer set search_path = public as $$
  select m.stage, m.slot, calc_odds(p_room, m.stage, m.slot, m.home), calc_odds(p_room, m.stage, m.slot, m.away)
  from matches m join rooms r on r.id = m.room_id
  where m.room_id = p_room and m.game_round = r.round and r.stage in ('pre', 'half') and is_room_member(p_room)
  order by m.slot;
$$;

-- 게임 시작: 기존 규칙 + 국가별 컨디션을 몰래 정한다
create or replace function start_game(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  p record;
begin
  update rooms set phase = 'playing', round = 1, stage = 'pre', deadline = now() + interval '5 minutes'
  where id = p_room and gm_id = auth.uid() and phase = 'lobby'
    and (select count(*) from room_players where room_id = p_room) >= 6;
  if not found then raise exception '게임을 시작할 수 없습니다. (게임마스터만, 플레이어 6명 이상)'; end if;

  insert into room_condition (room_id, code, condition)
  select p_room, code, floor(random() * 11)::int - 5 from country_power;

  perform create_round_matches(p_room, 1);

  for p in select user_id from room_players where room_id = p_room loop
    insert into room_cards (room_id, card_id, owner_id)
    select p_room, id, p.user_id from cards
    where grade = 'B' and id not in (select card_id from room_cards where room_id = p_room)
    order by random() limit 1;
  end loop;
end $$;

-- 배팅하기: 009 규칙 + 건 순간의 배당을 저장하고, 배당이 바뀌었다고 모두에게 알린다 (누가 걸었는지는 알리지 않음)
create or replace function place_bet(p_room uuid, p_stage text, p_slot int, p_pick text, p_chips int) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  m matches;
  my_chips int;
  used int;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  -- for update: 배팅 시간이 끝나는 순간과 겹쳐도 경기가 시작된 뒤에는 걸리지 않도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found or r.stage not in ('pre', 'half') then raise exception '배팅 시간에만 걸 수 있습니다.'; end if;

  select * into m from matches where room_id = p_room and stage = p_stage and slot = p_slot;
  if not found or m.game_round <> r.round then raise exception '이번 라운드 경기에만 걸 수 있습니다.'; end if;
  if p_pick is distinct from m.home and p_pick is distinct from m.away then raise exception '이 경기의 팀을 골라 주세요.'; end if;
  if p_chips is null or p_chips < 1 or p_chips > 3 then raise exception '한 번에 1~3칩까지 걸 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 배팅할 수 있습니다.'; end if;
  if my_chips < p_chips then raise exception '칩이 부족합니다. (보유 %칩)', my_chips; end if;

  select coalesce(sum(chips), 0) into used from bets
  where room_id = p_room and user_id = auth.uid() and game_round = r.round and bet_window = r.stage;
  if used + p_chips > 3 then raise exception '이번 배팅 기회에는 3칩까지 걸 수 있습니다. (남은 %칩)', 3 - used; end if;

  update player_chips set chips = chips - p_chips where room_id = p_room and user_id = auth.uid();
  insert into bets (room_id, user_id, stage, slot, game_round, bet_window, pick, chips, odds)
  values (p_room, auth.uid(), p_stage, p_slot, r.round, r.stage, p_pick, p_chips, calc_odds(p_room, p_stage, p_slot, p_pick));
  update rooms set rev = rev + 1 where id = p_room;
end $$;

-- 경기 진행 + 정산: 실제 전력 = 기본 전력 + 컨디션, 맞히면 건 칩 × 배당 (반올림)
create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select cp.power + coalesce(rc.condition, 0) into ph
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.home;
    select cp.power + coalesce(rc.condition, 0) into pa
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.away;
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
      w := case when gh > ga then m.home else m.away end;
      update matches set ft_home = gh, ft_away = ga, late_goal = lg, winner = w
      where room_id = p_room and stage = m.stage and slot = m.slot;

      -- 정산: 맞히면 건 칩 × 배당 (반올림), 틀리면 0
      update bets set payout = case when pick = w then round(chips * odds)::int else 0 end
      where room_id = p_room and stage = m.stage and slot = m.slot;
      update player_chips pc set chips = pc.chips + s.total
      from (select user_id, sum(payout) as total from bets
            where room_id = p_room and stage = m.stage and slot = m.slot group by user_id) s
      where pc.room_id = p_room and pc.user_id = s.user_id;
    end if;
  end loop;
end $$;
revoke execute on function play_half(uuid, int, int) from public, anon, authenticated;
