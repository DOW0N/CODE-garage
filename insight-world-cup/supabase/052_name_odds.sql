-- 배당 개편: "인기(네임밸류) 기본 배당 + 배팅 쏠림 조정" · 배팅 기회마다 최대 5칩
--   1) 기본 배당은 두 팀의 공개 인기(네임밸류) 차이로 정한다. 인기 팀은 1.1~1.5배, 비인기 팀은 3~10배.
--      실제 승패는 지금처럼 숨겨진 실력(흔들기·컨디션·팀 소식 포함)으로 정해지므로, 정보 카드로
--      "인기는 없지만 실제로 강한 팀"을 찾으면 크게 번다. 아무 정보 없이 걸면 조금씩 손해 (배당에 5% 떼임).
--   2) 그 위에 전반 전에 걸린 칩만큼 배당이 움직인다 (많이 걸린 팀 ↓, 반대 팀 ↑). 기본 배당은 칩 15개만큼의 무게.
--   3) 정산은 건 시간의 배당으로: 전반 전 배팅 = 전반 전 배당(경기 끝나고 공개), 하프타임 배팅 = 하프타임에 보인 배당.
--      하프타임 배당은 전반 스코어와 하프타임 사건(퇴장·부상)까지 반영한다 (앞선 약팀에 10배로 거는 것을 막는다).
--      matches.final_*_odds 에는 전반 전 배당을 저장한다 (화면에서 "전반 전 배당"으로 보여 준다).
--   시뮬레이션 20만 경기: 정보 없이 인기 팀에 걸면 칩당 0.98, 비인기 팀 0.82, 실제 실력을 알고 걸면 1.5.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

-- 배당 계산 (dn = 홈 인기 − 원정 인기, lead = 전반 골 차, adj = 하프타임 사건으로 홈 전력 변화, ch·ca = 전반 전에 걸린 칩)
create or replace function odds_core(dn numeric, lead int, adj numeric, half boolean, ch numeric, ca numeric,
                                     out home numeric, out away numeric)
language plpgsql immutable as $$
declare p float8;
begin
  -- 홈 팀 승률 (시뮬레이션으로 맞춘 값): 전반 전은 인기 차이 8마다 10배, 하프타임은 골 1개 = 인기 10만큼
  p := case when half then 1 / (1 + power(10, -(dn + 10 * lead + 1.5 * adj) / 11.0))
            else 1 / (1 + power(10, -dn / 8.0)) end;
  p := (p * 15 + ch) / (15 + ch + ca); -- 칩이 몰린 팀일수록 승률을 높게 봐서 배당이 내려간다
  p := least(0.99, greatest(0.01, p));
  home := least(10.0, greatest(1.1, round((0.95 / p)::numeric, 1)));
  away := least(10.0, greatest(1.1, round((0.95 / (1 - p))::numeric, 1)));
end $$;

-- 전반 전 배당: play_half 가 하프타임 표시·최종 정산에 부른다 (이름은 예전 그대로)
create or replace function pool_odds(p_room uuid, p_stage text, p_slot int, out home numeric, out away numeric)
language plpgsql stable security definer set search_path = public as $$
declare
  m matches;
  ch numeric; ca numeric;
begin
  select * into m from matches where room_id = p_room and stage = p_stage and slot = p_slot;
  select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
  into ch, ca from bets where room_id = p_room and stage = p_stage and slot = p_slot and bet_window = 'pre';
  select o.home, o.away into home, away
  from odds_core((select name_value from country_power where code = m.home) - (select name_value from country_power where code = m.away),
                 0, 0, false, ch, ca) o;
end $$;
revoke execute on function pool_odds(uuid, text, int) from public, anon, authenticated;

-- 하프타임 배당: 전반 스코어가 저장되는 순간(play_half) 스코어·사건을 넣어 다시 계산한다
create or replace function matches_half_odds() returns trigger
language plpgsql security definer set search_path = public as $$
declare
  ch numeric; ca numeric;
  adj numeric := 0;
  o record;
begin
  if new.h1_home is not null and old.h1_home is null then
    select coalesce(sum(chips) filter (where pick = new.home), 0), coalesce(sum(chips) filter (where pick = new.away), 0)
    into ch, ca from bets where room_id = new.room_id and stage = new.stage and slot = new.slot and bet_window = 'pre';
    if new.half_event is not null then
      adj := case when new.half_event = 'red' then 4 else 2 end * case when new.half_event_team = new.home then -1 else 1 end;
    end if;
    select * into o from odds_core((select name_value from country_power where code = new.home)
                                   - (select name_value from country_power where code = new.away),
                                   new.h1_home - new.h1_away, adj, true, ch, ca);
    new.half_home_odds := o.home;
    new.half_away_odds := o.away;
  end if;
  return new;
end $$;
revoke execute on function matches_half_odds() from public, anon, authenticated;
drop trigger if exists matches_half_odds on matches;
create trigger matches_half_odds before update of h1_home on matches
  for each row execute function matches_half_odds();

-- 하프타임 배팅은 하프타임 배당으로 정산 (play_half 는 모든 배팅을 전반 전 배당으로 계산하므로 여기서 바꾼다.
-- 같은 함수의 다음 줄이 bets.payout 합계로 칩을 주므로, 바뀐 값이 그대로 들어간다)
create or replace function bets_half_payout() returns trigger
language plpgsql security definer set search_path = public as $$
declare m matches;
begin
  if new.bet_window = 'half' and old.payout is null and coalesce(new.payout, 0) > 0 then
    select * into m from matches where room_id = new.room_id and stage = new.stage and slot = new.slot;
    if m.half_home_odds is not null then
      new.payout := new.chips * case when new.pick = m.home then m.half_home_odds else m.half_away_odds end;
    end if;
  end if;
  return new;
end $$;
revoke execute on function bets_half_payout() from public, anon, authenticated;
drop trigger if exists bets_half_payout on bets;
create trigger bets_half_payout before update of payout on bets
  for each row execute function bets_half_payout();

-- 배팅 한 건도 최대 5칩까지 (009 는 1~3)
alter table bets drop constraint if exists bets_chips_check;
alter table bets add constraint bets_chips_check check (chips between 1 and 5);

-- 배팅하기: 배팅 기회마다 최대 5칩 (나머지는 012 그대로)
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
  if p_chips is null or p_chips < 1 or p_chips > 5 then raise exception '한 번에 1~5칩까지 걸 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 배팅할 수 있습니다.'; end if;
  if my_chips < p_chips then raise exception '칩이 부족합니다. (보유 %칩)', my_chips; end if;

  select coalesce(sum(chips), 0) into used from bets
  where room_id = p_room and user_id = auth.uid() and game_round = r.round and bet_window = r.stage;
  if used + p_chips > 5 then raise exception '이번 배팅 기회에는 5칩까지 걸 수 있습니다. (남은 %칩)', 5 - used; end if;

  update player_chips set chips = chips - p_chips where room_id = p_room and user_id = auth.uid();
  insert into bets (room_id, user_id, stage, slot, game_round, bet_window, pick, chips)
  values (p_room, auth.uid(), p_stage, p_slot, r.round, r.stage, p_pick, p_chips);
end $$;
