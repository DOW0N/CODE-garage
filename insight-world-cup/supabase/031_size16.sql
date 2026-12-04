-- 32강 / 16강 선택: 게임마스터가 킥오프할 때 고른다
--   16강 버전: 32개국 중 무작위 16팀, 5라운드(16강)부터 시작 → 6라운드 (16강 2 · 8강 · 4강 · 3위전 · 결승)
--   예측: 첫 라운드(16강 1~4경기) 동안 무료, 안 하면 두 번째 라운드 시작 때 −20칩. 변경은 똑같이 4강 전반 전
--   카드: 대회에 나오는 팀만 다루고, 순위 구간·상위 절반·블록도 팀 수에 맞춘다
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (029 다음, 한 번만 실행. 030은 상관없음)

-- 이번 대회 대진 순서 (2팀씩 첫 경기). 기본값은 32강 포스터 대진
alter table rooms add column if not exists teams text[] not null default '{BRA,KOR,JPN,NED,ARG,AUS,FRA,POL,ENG,SEN,POR,URU,CRO,USA,MAR,BEL,GER,DEN,ESP,SUI,MEX,IRN,ITA,SRB,COL,KSA,SWE,UKR,CAN,GHA,TUN,QAT}';

-- 실제 전력표: 이번 대회에 나오는 팀만 (023 그대로, left join → join)
create or replace function room_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  with losers as ( -- 이 방에서 이미 진 팀
    select case when winner = home then away else home end as code
    from matches where room_id = p_room and winner is not null
  )
  select cp.code,
         cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0),
         coalesce(rc.condition, 0), cp.name_value,
         cp.code not in (select l.code from losers l),
         (row_number() over (order by cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) desc, cp.code))::int
  from country_power cp
  join room_condition rc on rc.room_id = p_room and rc.code = cp.code;
$$;
revoke execute on function room_strength(uuid) from public, anon, authenticated;

-- 살아 있는 팀: 이번 대회에 나왔고 아직 지지 않은 팀
create or replace function is_alive(p_room uuid, p_code text) returns boolean
language sql stable security definer set search_path = public as $$
  select exists (select 1 from rooms where id = p_room and p_code = any (teams))
     and not exists (select 1 from matches where room_id = p_room and winner is not null
                     and (home = p_code or away = p_code) and winner <> p_code);
$$;
revoke execute on function is_alive(uuid, text) from public, anon, authenticated;

-- 라운드의 경기 만들기 (006 그대로 + 첫 경기는 rooms.teams 대진, 16강 버전은 16강이 첫 경기)
create or replace function create_round_matches(p_room uuid, p_round int) returns void
language plpgsql security definer set search_path = public as $$
declare
  st text; s1 int; s2 int; prev text; k int;
  a matches; b matches;
  tm text[];
begin
  select x.st, x.s1, x.s2 into st, s1, s2
  from (values (1, 'R32', 1, 4), (2, 'R32', 5, 8), (3, 'R32', 9, 12), (4, 'R32', 13, 16), (5, 'R16', 1, 4),
               (6, 'R16', 5, 8), (7, 'QF', 1, 4), (8, 'SF', 1, 2), (9, '3P', 1, 1), (10, 'F', 1, 1)) as x (r, st, s1, s2)
  where x.r = p_round;
  select teams into tm from rooms where id = p_room;

  if st = 'R32' or (st = 'R16' and array_length(tm, 1) = 16) then
    insert into matches (room_id, stage, slot, game_round, home, away)
    select p_room, st, g, p_round, tm[2 * g - 1], tm[2 * g] from generate_series(s1, s2) g;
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
revoke execute on function create_round_matches(uuid, int) from public, anon, authenticated;

-- 게임 시작: 022 그대로 + 32강/16강 선택 (앱이 p_size를 보내지 않으면 32강)
drop function if exists start_game(uuid);
create function start_game(p_room uuid, p_size int default 32) returns void
language plpgsql security definer set search_path = public as $$
declare
  p record;
begin
  if p_size not in (16, 32) then raise exception '32강 또는 16강만 고를 수 있습니다.'; end if;
  -- 16강 버전: 32개국 중 무작위 16팀으로 5라운드(16강)부터 시작한다
  update rooms set phase = 'playing', round = case when p_size = 16 then 5 else 1 end, stage = 'pre',
         deadline = now() + interval '5 minutes',
         teams = case when p_size = 16 then (select array_agg(code order by random()) from (select code from country_power order by random() limit 16) x)
                      else teams end
  where id = p_room and gm_id = auth.uid() and phase = 'lobby'
    and (select count(*) from room_players where room_id = p_room) >= 6;
  if not found then raise exception '게임을 시작할 수 없습니다. (게임마스터만, 플레이어 6명 이상)'; end if;

  -- 기본 전력 흔들기(-3~+3, 판마다 새로) + 컨디션(-5~+5)
  insert into room_condition (room_id, code, condition, base_shift)
  select p_room, code, floor(random() * 11)::int - 5, floor(random() * 7)::int - 3
  from country_power cp where exists (select 1 from rooms where id = p_room and cp.code = any (teams)); -- 이번 대회에 나오는 팀만

  -- 숨겨진 팀 소식 8팀: 부상 이탈 -3, 부상 복귀 +3, 불화 -2 (카드로만 알 수 있다)
  update room_condition rc set news = n.news, news_delta = n.d
  from (select code, row_number() over (order by random()) as k from room_condition where room_id = p_room) t
  join (values (1, '에이스 스트라이커 부상 이탈', -3), (2, '핵심 미드필더 부상 이탈', -3), (3, '주전 골키퍼 부상 이탈', -3),
               (4, '에이스 스트라이커 부상 복귀', 3), (5, '핵심 미드필더 부상 복귀', 3), (6, '주장 부상 복귀', 3),
               (7, '팀 내 불화 (감독-선수 갈등)', -2), (8, '라커룸 불화설', -2)) as n (k, news, d) on n.k = t.k
  where rc.room_id = p_room and rc.code = t.code;

  perform create_round_matches(p_room, case when p_size = 16 then 5 else 1 end);

  for p in select user_id from room_players where room_id = p_room loop
    insert into room_cards (room_id, card_id, owner_id)
    select p_room, id, p.user_id from cards
    where grade = 'B' and id not in (select card_id from room_cards where room_id = p_room)
    order by random() limit 1;
  end loop;
  -- 시작 B카드 내용도 이번 게임 값으로 채운다
  update room_cards set body = card_text(p_room, card_id) where room_id = p_room and body is null;
end $$;

-- 예측 안 한 사람 −20칩: 029 그대로 + 기록 라운드를 고정값 5 대신 다음 라운드로
create or replace function penalize_no_prediction(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
begin
  insert into penalties (room_id, user_id, game_round, reason, amount)
  select p_room, pc.user_id, (select round + 1 from rooms where id = p_room), '최종 예측 미제출', least(20, pc.chips)
  from player_chips pc
  where pc.room_id = p_room and pc.chips > 0
    and not exists (select 1 from predictions p where p.room_id = p_room and p.user_id = pc.user_id);
  update player_chips pc set chips = greatest(0, chips - 20)
  where pc.room_id = p_room
    and not exists (select 1 from predictions p where p.room_id = p_room and p.user_id = pc.user_id);
end $$;
revoke execute on function penalize_no_prediction(uuid) from public, anon, authenticated;

-- 경기 진행: 017 그대로 + 무료 예측 마감 라운드를 버전에 맞춘다
create or replace function advance_game(p_room uuid, p_round int, p_stage text, p_force boolean default false) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
begin
  -- 게임마스터가 바로 진행하면 일시정지도 풀린다
  -- for update: 여러 휴대폰이 동시에 불러도 한 번만 진행되도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found or r.stage not in ('pre', 'half', 'result') then return; end if;
  if not is_room_member(p_room) then raise exception '이 방의 참가자가 아닙니다.'; end if;
  if r.round <> p_round or r.stage <> p_stage then return; end if; -- 이미 다른 요청으로 진행됨
  if r.paused_left is not null and not p_force then return; end if; -- 일시정지 중에는 시간으로 넘어가지 않는다
  if p_force then
    if r.gm_id <> auth.uid() then raise exception '게임마스터만 바로 진행할 수 있습니다.'; end if;
  elsif now() < r.deadline then
    return;
  end if;

  -- 결과 확인 시간이 끝나면 다음 라운드 전반 전 배팅 시간
  if r.stage = 'result' then
    -- 무료 예측 기간이 끝나는 때: 32강 버전은 16강(5라운드) 시작, 16강 버전은 두 번째 라운드(6라운드) 시작
    if r.round + 1 = (case when array_length(r.teams, 1) = 16 then 6 else 5 end) then perform penalize_no_prediction(p_room); end if;
    perform create_round_matches(p_room, r.round + 1);
    update rooms set round = r.round + 1, stage = 'pre', deadline = now() + interval '5 minutes', rev = rev + 1, paused_left = null
    where id = p_room;
    return;
  end if;

  perform penalize_no_bets(p_room, r.round, r.stage);

  if r.stage = 'pre' then
    perform play_half(p_room, r.round, 1);
    if r.round < 10 then
      update rooms set stage = 'half', deadline = now() + interval '5 minutes 10 seconds', rev = rev + 1, paused_left = null where id = p_room;
      return;
    end if;
    -- 10라운드(결승)는 하프타임 배팅이 없으므로 바로 후반까지 진행한다
  end if;

  perform play_half(p_room, r.round, 2);
  if r.round = 10 then
    update rooms set stage = 'done', deadline = now() + interval '10 seconds', rev = rev + 1, paused_left = null where id = p_room;
  else
    update rooms set stage = 'result', deadline = now() + interval '1 minute 10 seconds', rev = rev + 1, paused_left = null where id = p_room;
  end if;
end $$;

-- 예측: 025 그대로 + 무료 예측 기간을 버전에 맞춘다
create or replace function set_prediction(p_room uuid, p_champion text, p_third text) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  old predictions;
  cost int := 0;
  my_chips numeric;
  free_last int;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  -- for update: 단계가 바뀌는 순간과 겹치지 않도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found then raise exception '방을 찾을 수 없습니다.'; end if;
  -- 무료 예측 기간: 32강 버전 1~4라운드(16강 전), 16강 버전 첫 라운드(5라운드)
  free_last := case when array_length(r.teams, 1) = 16 then 5 else 4 end;
  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 예측할 수 있습니다.'; end if;
  if p_champion is null or p_third is null or p_champion = p_third then
    raise exception '우승국과 3위 국가를 서로 다르게 골라 주세요.';
  end if;
  if not is_alive(p_room, p_champion) or not is_alive(p_room, p_third) then
    raise exception '이미 탈락한 나라는 고를 수 없습니다.';
  end if;

  select * into old from predictions where room_id = p_room and user_id = auth.uid();

  if r.phase = 'playing' and r.round <= free_last and r.stage in ('pre', 'half', 'result') then
    cost := 0;
  elsif r.round = 8 and r.stage = 'pre' then
    cost := (case when old.champion is distinct from p_champion then 3 else 0 end)
          + (case when old.third is distinct from p_third then 3 else 0 end);
    if my_chips < cost then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', cost, my_chips; end if;
    update player_chips set chips = chips - cost where room_id = p_room and user_id = auth.uid();
  else
    raise exception '지금은 예측할 수 없습니다. (처음 무료 예측 기간, 또는 4강 전반 전 배팅 시간에만)';
  end if;

  -- 일찍 맞힘 표시: 16강 전에 고른 항목은 true. 4강 전에 바꾸거나 처음 고른 항목은 false
  insert into predictions (room_id, user_id, champion, third, champion_early, third_early)
  values (
    p_room, auth.uid(), p_champion, p_third,
    case when cost = 0 and r.round <= free_last then true else coalesce(old.champion = p_champion and old.champion_early, false) end,
    case when cost = 0 and r.round <= free_last then true else coalesce(old.third = p_third and old.third_early, false) end
  )
  on conflict (room_id, user_id) do update
  set champion = excluded.champion, third = excluded.third,
      champion_early = excluded.champion_early, third_early = excluded.third_early, updated_at = now();
  if cost > 0 then
    insert into penalties (room_id, user_id, game_round, reason, amount)
    values (p_room, auth.uid(), r.round, '예측 변경 (항목당 3칩)', cost);
  end if;
end $$;

-- 카드 내용: 020 그대로 + 팀 수(32/16)에 맞춘 문구
create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  r rooms;
  a record; b record; c record; m record;
  t text; t2 text;
  cnt int;
begin
  select * into r from rooms where id = p_room;
  cnt := array_length(r.teams, 1); -- 32강 32팀 / 16강 16팀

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
    return format('%s는 실제 전력 상위 %s개국 안에 %s.', a.code, cnt / 2,
                  case when a.rnk <= cnt / 2 then '듭니다' else '들지 못합니다' end);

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

  elsif g = 'A' and n <= 8 then -- 순위 구간 (4구간: 32강 8칸, 16강 4칸)
    select * into a from room_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 실제 전력 순위: %s~%s위 (%s개국 중)', a.code, (a.rnk - 1) / (cnt / 4) * (cnt / 4) + 1,
                  (a.rnk - 1) / (cnt / 4) * (cnt / 4) + cnt / 4, cnt);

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

  elsif p_card = 'S03' then -- 블록별 최강팀 (왼쪽 = 대진표 앞쪽 절반, 오른쪽 = 뒤쪽 절반)
    select s.code into t from room_strength(p_room) s where s.code = any (r.teams[1:cnt / 2]) order by s.rnk limit 1;
    select s.code into t2 from room_strength(p_room) s where s.code = any (r.teams[cnt / 2 + 1:cnt]) order by s.rnk limit 1;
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
