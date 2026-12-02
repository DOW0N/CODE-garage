-- 6단계 보완: 칩을 소수 첫째 자리까지 허용한다 (개선안 A)
-- 1칩×1.3배 = 1.3칩을 반올림하지 않고 그대로 받는다. 배팅과 카드 구매는 지금처럼 정수 칩으로 한다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (010 다음, 한 번만 실행)

alter table player_chips alter column chips type numeric(6, 1);
alter table bets alter column payout type numeric(5, 1);

-- 카드 구매: 006 규칙 그대로, 보유 칩을 소수로 읽는다
create or replace function buy_card(p_room uuid, p_grade text) returns void
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 7 when 'A' then 5 when 'B' then 3 end;
  my_chips numeric; -- 칩이 소수일 수 있으므로 (예: 2.7칩으로 3칩 카드를 사지 못하게)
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


-- 배팅하기: 010 규칙 그대로, 보유 칩을 소수로 읽는다
create or replace function place_bet(p_room uuid, p_stage text, p_slot int, p_pick text, p_chips int) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  m matches;
  my_chips numeric; -- 칩이 소수일 수 있으므로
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


-- 경기 진행 + 정산: 010 규칙 그대로, 받는 칩을 반올림하지 않는다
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

      -- 정산: 맞히면 건 칩 × 배당을 소수 첫째 자리까지 그대로 지급 (예: 1칩×1.3배 = 1.3칩), 틀리면 0
      update bets set payout = case when pick = w then chips * odds else 0 end
      where room_id = p_room and stage = m.stage and slot = m.slot;
      update player_chips pc set chips = pc.chips + s.total
      from (select user_id, sum(payout) as total from bets
            where room_id = p_room and stage = m.stage and slot = m.slot group by user_id) s
      where pc.room_id = p_room and pc.user_id = s.user_id;
    end if;
  end loop;
end $$;
revoke execute on function play_half(uuid, int, int) from public, anon, authenticated;
