-- 밸런스 조정: 시작 칩 50개 · 정보가 승패를 더 많이 결정 · 카드 중복 줄이기 · 카드 문구 쉽게
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (018 다음, 한 번만 실행)

-- 1) 시작 칩 30 → 50 (새로 들어오는 플레이어부터)
alter table player_chips alter column chips set default 50;

-- 2) 전력 차이 말로 표시 (숫자 대신)
create or replace function diff_label(d int) returns text language sql immutable as $$
  select case when abs(d) <= 1 then '거의 같음' when abs(d) <= 3 then '조금 우세' else '확실히 우세' end;
$$;

-- 카드 종류 (같은 종류끼리 묶음): B 6장씩 5종류, A 4장씩 5종류, S 1장씩
create or replace function card_kind(p_card text) returns text language sql immutable as $$
  select left(p_card, 1) || case left(p_card, 1)
    when 'B' then ((substr(p_card, 2)::int - 1) / 6)::text
    when 'A' then ((substr(p_card, 2)::int - 1) / 4)::text
    else substr(p_card, 2) end;
$$;

-- 3) 카드 내용: 015 그대로 + 전력 차이 문구를 말로
create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  r rooms;
  a record; b record; c record; m record;
  t text; t2 text;
begin
  select * into r from rooms where id = p_room;

  -- ===== B등급: 1~2팀의 작은 사실 하나 =====
  if g = 'B' and n <= 6 then -- 1:1 전력 비교
    select * into a from room_strength(p_room) order by (not alive), random() limit 1;
    select * into b from room_strength(p_room) where code <> a.code order by (not alive), random() limit 1;
    if a.strength = b.strength then return format('%s vs %s: 두 팀의 실제 전력이 같습니다.', a.code, b.code); end if;
    return format('%s vs %s: 실제 전력이 더 높은 팀은 %s입니다.', a.code, b.code,
                  case when a.strength > b.strength then a.code else b.code end);

  elsif g = 'B' and n <= 12 then -- 컨디션 상태
    select * into a from room_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 이번 대회 컨디션: %s', a.code,
                  case when a.cond >= 2 then '좋음' when a.cond <= -2 then '나쁨' else '보통' end);

  elsif g = 'B' and n <= 18 then -- 상위 16 여부
    select * into a from room_strength(p_room) order by (not alive), random() limit 1;
    return format('%s는 실제 전력 상위 16개국 안에 %s.', a.code,
                  case when a.rnk <= 16 then '듭니다' else '들지 못합니다' end);

  elsif g = 'B' and n <= 24 then -- 이번 라운드 한 경기의 전력 차이 (누가 센지는 알려주지 않음)
    select mt.home, mt.away, h.strength - w.strength as d into m
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round order by random() limit 1;
    return format('이번 라운드 %s vs %s: %s', m.home, m.away,
                  case when abs(m.d) <= 1 then '두 팀 실제 전력이 거의 같습니다' when abs(m.d) <= 3 then '한 팀이 조금 더 강합니다' else '한 팀이 확실히 더 강합니다' end);

  elsif g = 'B' then -- 컨디션 비교
    select * into a from room_strength(p_room) order by (not alive), random() limit 1;
    select * into b from room_strength(p_room) where code <> a.code order by (not alive), random() limit 1;
    if a.cond = b.cond then return format('%s와 %s의 컨디션은 같습니다.', a.code, b.code); end if;
    return format('%s와 %s 중 컨디션이 더 좋은 팀: %s', a.code, b.code,
                  case when a.cond > b.cond then a.code else b.code end);

  -- ===== A등급: 여러 팀 사이의 부분적인 비교 =====
  elsif g = 'A' and n <= 4 then -- 무작위 3팀 중 최강
    select string_agg(code, ', ' order by code), (array_agg(code order by rnk))[1] into t, t2
    from (select * from room_strength(p_room) order by (not alive), random() limit 3) x;
    return format('%s 중 실제 전력이 가장 높은 팀: %s', t, t2);

  elsif g = 'A' and n <= 8 then -- 순위 구간 (8칸)
    select * into a from room_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 실제 전력 순위: %s~%s위 (32개국 중)', a.code, (a.rnk - 1) / 8 * 8 + 1, (a.rnk - 1) / 8 * 8 + 8);

  elsif g = 'A' and n <= 12 then -- 컨디션 좋은 팀 1 · 나쁜 팀 1
    select code into t from room_strength(p_room) where cond >= 2 order by (not alive), random() limit 1;
    select code into t2 from room_strength(p_room) where cond <= -2 order by (not alive), random() limit 1;
    return format('컨디션 좋은 팀: %s / 컨디션 나쁜 팀: %s', coalesce(t, '없음'), coalesce(t2, '없음'));

  elsif g = 'A' and n <= 16 then -- 과소평가된 팀 1곳 (명성보다 실제 전력이 높음)
    select code into t from room_strength(p_room)
    order by (not alive), (strength - name_value >= 2) desc, random() limit 1;
    return format('명성보다 실제 전력이 높은 팀: %s', t);

  elsif g = 'A' then -- 이번 라운드 이변 후보 경기
    select mt.home, mt.away into m
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round order by abs(h.strength - w.strength), random() limit 1;
    return format('이번 라운드 실제 전력 차이가 가장 작은 경기: %s vs %s', m.home, m.away);

  -- ===== S등급: 대회 전체의 순위·우승 후보 =====
  elsif p_card = 'S01' then
    select * into a from room_strength(p_room) where rnk = 1;
    return format('이번 대회 실제 전력 1위: %s%s', a.code, case when a.alive then '' else ' (이미 탈락)' end);

  elsif p_card = 'S02' then
    select string_agg(format('%s위 %s%s', rnk, code, case when alive then '' else '(탈락)' end), ', ' order by rnk) into t
    from room_strength(p_room) where rnk <= 4;
    return format('실제 전력 상위 4개국: %s', t);

  elsif p_card = 'S03' then -- 블록별 최강팀 (왼쪽 = 32강 1~8경기, 오른쪽 = 9~16경기)
    select s.code into t from room_strength(p_room) s
    where s.code in ('BRA','KOR','JPN','NED','ARG','AUS','FRA','POL','ENG','SEN','POR','URU','CRO','USA','MAR','BEL')
    order by s.rnk limit 1;
    select s.code into t2 from room_strength(p_room) s
    where s.code in ('GER','DEN','ESP','SUI','MEX','IRN','ITA','SRB','COL','KSA','SWE','UKR','CAN','GHA','TUN','QAT')
    order by s.rnk limit 1;
    return format('왼쪽 블록 실제 전력 1위: %s / 오른쪽 블록 실제 전력 1위: %s', t, t2);

  elsif p_card = 'S04' then
    select string_agg(format('%s위 %s', k, code), ', ' order by k) into t
    from (select code, row_number() over (order by rnk) as k from room_strength(p_room) where alive) x where k <= 3;
    return format('지금 남은 팀 중 실제 전력 상위 3팀: %s', t);

  else -- S05: 이번 라운드 모든 경기의 전력 우위 팀과 차이
    select string_agg(case when abs(h.strength - w.strength) <= 1 then format('%s vs %s → 거의 같음', mt.home, mt.away)
                                  else format('%s vs %s → %s %s', mt.home, mt.away,
                                       case when h.strength > w.strength then mt.home else mt.away end, diff_label(h.strength - w.strength)) end,
                      ' / ' order by mt.slot) into t
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round;
    return format('이번 라운드 전력 우위: %s', t);
  end if;
end $$;
revoke execute on function card_text(uuid, text) from public, anon, authenticated;

-- 4) 카드 구매: 015 그대로 + 내가 없는 종류 우선, 같은 내용 다시 뽑기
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
  -- 내가 이미 가진 내용과 똑같으면 최대 10번 다시 뽑는다
  for i in 1..10 loop
    txt := card_text(p_room, picked);
    exit when not exists (select 1 from room_cards where room_id = p_room and owner_id = auth.uid() and body = txt);
  end loop;
  insert into room_cards (room_id, card_id, owner_id, body) values (p_room, picked, auth.uid(), txt);
  update rooms set rev = rev + 1 where id = p_room;
end $$;

-- 5) 경기 진행: 018 그대로 + 전력이 승패에 더 크게 작용
create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
  o record;
  hc numeric; ac numeric; -- 지금까지 이 경기 홈팀·원정팀에 걸린 칩
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select cp.power + coalesce(rc.condition, 0) into ph
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.home;
    select cp.power + coalesce(rc.condition, 0) into pa
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.away;
    -- 한 하프 평균 0.6골, 전력 차이 5.7마다 기대 골 약 2.7배, 한 하프 최대 평균 1.5골
    -- (정보 56%: 시뮬레이션 4만 번에서 전력 1위 팀 우승 확률 약 56%)
    gh := poisson(least(1.5, 0.6 * exp((ph - pa) / 5.7)));
    ga := poisson(least(1.5, 0.6 * exp((pa - ph) / 5.7)));
    if p_half = 1 then
      -- 하프타임 배당 공개: 전반 전 배팅만 누적해서 계산하고, 하프타임 동안 고정한다
      select * into o from pool_odds(p_room, m.stage, m.slot);
      select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
      into hc, ac from bets where room_id = p_room and stage = m.stage and slot = m.slot;
      update matches set h1_home = gh, h1_away = ga, half_home_odds = o.home, half_away_odds = o.away,
                         half_home_chips = hc, half_away_chips = ac
      where room_id = p_room and stage = m.stage and slot = m.slot;
    else
      gh := gh + m.h1_home;
      ga := ga + m.h1_away;
      lg := gh = ga;
      if lg then
        -- 결승골을 넣을 팀: 전력 차이 4면 강팀이 약 76%
        if random() < 1 / (1 + power(10, (pa - ph) / 8.0)) then gh := gh + 1; else ga := ga + 1; end if;
      end if;
      w := case when gh > ga then m.home else m.away end;
      -- 최종 배당: 전반 전 + 하프타임 배팅을 모두 누적해서 계산한다 (승패와는 무관)
      select * into o from pool_odds(p_room, m.stage, m.slot);
      select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
      into hc, ac from bets where room_id = p_room and stage = m.stage and slot = m.slot;
      update matches
      set ft_home = gh, ft_away = ga, late_goal = lg, winner = w, final_home_odds = o.home, final_away_odds = o.away,
          final_home_chips = hc, final_away_chips = ac,
          -- 이변: 명성(네임밸류)이 4 이상 낮은 팀이 이겼을 때
          upset = (select nv.name_value from country_power nv where nv.code = w)
                  <= (select nv.name_value from country_power nv where nv.code = case when w = m.home then m.away else m.home end) - 4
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
