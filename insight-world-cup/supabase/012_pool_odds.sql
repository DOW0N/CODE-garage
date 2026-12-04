-- 6단계 수정: 배당은 "사람들이 어디에 걸었는지"로만 정한다 (승패와 무관, 승패는 숨겨진 전력 + 컨디션으로만 결정)
--   전반 전: 배당 비공개 / 하프타임: 전반 전 배팅 누적으로 배당 공개(고정) / 후반 종료: 전체 누적 최종 배당으로 모두 정산
--   배당 = (전체 칩 + 10) ÷ (그 팀 칩 + 5), 1.1 ~ 10배. 아무도 안 걸면 양쪽 2배.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (011 다음, 한 번만 실행)

-- 경기별로 공개되는 배당 (하프타임 배당, 최종 배당)
alter table matches
  add column half_home_odds numeric(3, 1), add column half_away_odds numeric(3, 1),
  add column final_home_odds numeric(3, 1), add column final_away_odds numeric(3, 1);

-- 건 순간 배당은 더 이상 쓰지 않는다 (모두 최종 배당으로 정산)
drop function match_odds(uuid);
drop function calc_odds(uuid, text, int, text);
alter table bets drop column odds;

-- 지금까지 이 경기에 걸린 칩으로 배당 계산 (양쪽에 기본 5칩씩 있는 것처럼)
create function pool_odds(p_room uuid, p_stage text, p_slot int, out home numeric, out away numeric)
language plpgsql stable security definer set search_path = public as $$
declare
  m matches;
  ch numeric; ca numeric;
begin
  select * into m from matches where room_id = p_room and stage = p_stage and slot = p_slot;
  select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
  into ch, ca from bets where room_id = p_room and stage = p_stage and slot = p_slot;
  home := least(10.0, greatest(1.1, round((ch + ca + 10) / (ch + 5), 1)));
  away := least(10.0, greatest(1.1, round((ch + ca + 10) / (ca + 5), 1)));
end $$;
revoke execute on function pool_odds(uuid, text, int) from public, anon, authenticated;

-- 배팅하기: 011 규칙 그대로 (배당 계산·알림만 뺌)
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
  insert into bets (room_id, user_id, stage, slot, game_round, bet_window, pick, chips)
  values (p_room, auth.uid(), p_stage, p_slot, r.round, r.stage, p_pick, p_chips);
  -- 배당이 실시간으로 바뀌지 않으므로 다른 사람에게 알리지 않는다 (누가 언제 걸었는지도 드러나지 않음)
end $$;


-- 경기 진행 + 배당 공개 + 정산
create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
  o record;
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
      -- 하프타임 배당 공개: 전반 전 배팅만 누적해서 계산하고, 하프타임 동안 고정한다
      select * into o from pool_odds(p_room, m.stage, m.slot);
      update matches set h1_home = gh, h1_away = ga, half_home_odds = o.home, half_away_odds = o.away
      where room_id = p_room and stage = m.stage and slot = m.slot;
    else
      gh := gh + m.h1_home;
      ga := ga + m.h1_away;
      lg := gh = ga;
      if lg then
        -- 결승골을 넣을 팀: 전력 차이 10이면 강팀이 약 76%
        if random() < 1 / (1 + power(10, (pa - ph) / 20.0)) then gh := gh + 1; else ga := ga + 1; end if;
      end if;
      w := case when gh > ga then m.home else m.away end;
      -- 최종 배당: 전반 전 + 하프타임 배팅을 모두 누적해서 계산한다 (승패와는 무관)
      select * into o from pool_odds(p_room, m.stage, m.slot);
      update matches
      set ft_home = gh, ft_away = ga, late_goal = lg, winner = w, final_home_odds = o.home, final_away_odds = o.away
      where room_id = p_room and stage = m.stage and slot = m.slot;

      -- 정산: 언제 걸었든 맞히면 건 칩 × 최종 배당 (소수 첫째 자리까지), 틀리면 0
      update bets set payout = case when pick = w then chips * (case when w = m.home then o.home else o.away end) else 0 end
      where room_id = p_room and stage = m.stage and slot = m.slot;
      update player_chips pc set chips = pc.chips + s.total
      from (select user_id, sum(payout) as total from bets
            where room_id = p_room and stage = m.stage and slot = m.slot group by user_id) s
      where pc.room_id = p_room and pc.user_id = s.user_id;
    end if;
  end loop;
end $$;
