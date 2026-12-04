-- 변수 추가: 하프타임 사건(퇴장·부상 교체, 공개) + 숨겨진 팀 소식(부상 이탈·복귀·불화, 카드로 확인)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (019 다음, 한 번만 실행)

alter table room_condition add column if not exists news text, add column if not exists news_delta int not null default 0;
alter table matches add column if not exists half_event text, add column if not exists half_event_team text;

-- 새 카드: B31~B36 '팀 소식', A21~A24 '부상·불화 소식'
insert into cards (id, grade, title, body)
select g || n, g, t, '' from (values ('B', 31, 36, '팀 소식'), ('A', 21, 24, '부상·불화 소식')) as v (g, a, b, t), generate_series(a, b) as n
on conflict (id) do nothing;

-- 실제 전력 = 기본 전력 + 컨디션 + 팀 소식
create or replace function room_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  select cp.code, cp.power + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0), coalesce(rc.condition, 0), cp.name_value,
         is_alive(p_room, cp.code),
         (row_number() over (order by cp.power + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) desc, cp.code))::int
  from country_power cp
  left join room_condition rc on rc.room_id = p_room and rc.code = cp.code;
$$;
revoke execute on function room_strength(uuid) from public, anon, authenticated;

-- 카드 내용: 019 그대로 + 팀 소식 카드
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

  elsif g = 'B' and n >= 31 then -- 팀 소식 (부상·복귀·불화). 소식 있는 팀이 더 자주 나온다
    select rc.code, rc.news into a from room_condition rc where rc.room_id = p_room
    order by (not is_alive(p_room, rc.code)), (rc.news is null and random() < 0.6), random() limit 1;
    return format('%s 팀 소식: %s', a.code, coalesce(a.news, '특별한 부상·불화 소식 없음'));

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

  elsif g = 'A' and n >= 21 then -- 부상·복귀·불화 소식 2팀
    select string_agg(format('%s (%s)', x.code, x.news), ' / ') into t
    from (select rc.code, rc.news from room_condition rc where rc.room_id = p_room and rc.news is not null
          order by (not is_alive(p_room, rc.code)), random() limit 2) x;
    return format('부상·불화 소식: %s', coalesce(t, '없음'));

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

-- 게임 시작: 015 그대로 + 팀 소식 정하기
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

  -- 숨겨진 팀 소식 8팀: 부상 이탈 -3, 부상 복귀 +3, 불화 -2 (카드로만 알 수 있다)
  update room_condition rc set news = n.news, news_delta = n.d
  from (select code, row_number() over (order by random()) as k from room_condition where room_id = p_room) t
  join (values (1, '에이스 스트라이커 부상 이탈', -3), (2, '핵심 미드필더 부상 이탈', -3), (3, '주전 골키퍼 부상 이탈', -3),
               (4, '에이스 스트라이커 부상 복귀', 3), (5, '핵심 미드필더 부상 복귀', 3), (6, '주장 부상 복귀', 3),
               (7, '팀 내 불화 (감독-선수 갈등)', -2), (8, '라커룸 불화설', -2)) as n (k, news, d) on n.k = t.k
  where rc.room_id = p_room and rc.code = t.code;

  perform create_round_matches(p_room, 1);

  for p in select user_id from room_players where room_id = p_room loop
    insert into room_cards (room_id, card_id, owner_id)
    select p_room, id, p.user_id from cards
    where grade = 'B' and id not in (select card_id from room_cards where room_id = p_room)
    order by random() limit 1;
  end loop;
  -- 시작 B카드 내용도 이번 게임 값으로 채운다
  update room_cards set body = card_text(p_room, card_id) where room_id = p_room and body is null;
end $$;

-- 경기 진행: 019 그대로 + 팀 소식 반영 + 하프타임 사건
create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
  o record;
  hc numeric; ac numeric; -- 지금까지 이 경기 홈팀·원정팀에 걸린 칩
  ev text; -- 하프타임 사건 (red = 퇴장, injury = 부상 교체)
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select cp.power + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) into ph
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.home;
    select cp.power + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) into pa
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.away;
    -- 후반: 하프타임 사건이 있으면 그 팀 전력이 떨어진다 (퇴장 -4, 부상 교체 -2)
    if p_half = 2 and m.half_event is not null then
      if m.half_event_team = m.home then ph := ph - case when m.half_event = 'red' then 4 else 2 end;
      else pa := pa - case when m.half_event = 'red' then 4 else 2 end; end if;
    end if;
    -- 한 하프 평균 0.6골, 전력 차이 5.7마다 기대 골 약 2.7배, 한 하프 최대 평균 1.5골
    -- (정보 56%: 시뮬레이션 4만 번에서 전력 1위 팀 우승 확률 약 56%)
    gh := poisson(least(1.5, 0.6 * exp((ph - pa) / 5.7)));
    ga := poisson(least(1.5, 0.6 * exp((pa - ph) / 5.7)));
    if p_half = 1 then
      ev := case when random() >= 0.3 then null when random() < 0.5 then 'red' else 'injury' end;
      -- 하프타임 배당 공개: 전반 전 배팅만 누적해서 계산하고, 하프타임 동안 고정한다
      select * into o from pool_odds(p_room, m.stage, m.slot);
      select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
      into hc, ac from bets where room_id = p_room and stage = m.stage and slot = m.slot;
      update matches set h1_home = gh, h1_away = ga, half_home_odds = o.home, half_away_odds = o.away,
                         half_home_chips = hc, half_away_chips = ac,
                         -- 하프타임 사건: 30% 확률로 한 팀에 퇴장 또는 부상 교체 (모두에게 공개)
                         half_event = ev, half_event_team = case when ev is null then null when random() < 0.5 then m.home else m.away end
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
