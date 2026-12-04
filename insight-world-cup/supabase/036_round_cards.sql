-- 1) 카드값: S 12→15, A 6→5, B 3 그대로 (점수 계산은 그대로: 카드에 쓴 칩은 최종 점수에 다시 더한다)
-- 2) B·A 정보 카드는 이번 라운드 경기에 나오는 팀들의 정보만 준다 (S 카드는 그대로 대회 전체)
-- 3) "한 팀이 더 강합니다"처럼 뻔한 문구 대신 어느 팀이 우세한지 알려 준다
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (035 다음, 한 번만 실행)

-- 이번 라운드 경기에 나오는 팀들의 전력 (경기가 아직 없으면 대회 전체)
create or replace function round_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  with rt as (
    select unnest(array[m.home, m.away]) as code
    from matches m join rooms r on r.id = m.room_id
    where m.room_id = p_room and m.game_round = r.round
  )
  select s.* from room_strength(p_room) s
  where s.code in (select code from rt) or not exists (select 1 from rt);
$$;
revoke execute on function round_strength(uuid) from public, anon, authenticated;

-- 카드 내용: 031 그대로, B·A 는 round_strength(이번 라운드 팀)에서 고른다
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
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    select * into b from round_strength(p_room) where code <> a.code order by (not alive), random() limit 1;
    if a.strength = b.strength then return format('%s vs %s: 두 팀의 실제 전력이 같습니다.', a.code, b.code); end if;
    return format('%s vs %s: 실제 전력이 더 높은 팀은 %s입니다.', a.code, b.code,
                  case when a.strength > b.strength then a.code else b.code end);

  elsif g = 'B' and n <= 12 then -- 컨디션 상태
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 이번 대회 컨디션: %s', a.code,
                  case when a.cond >= 2 then '좋음' when a.cond <= -2 then '나쁨' else '보통' end);

  elsif g = 'B' and n <= 18 then -- 상위 16 여부
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    return format('%s는 실제 전력 상위 %s개국 안에 %s.', a.code, cnt / 2,
                  case when a.rnk <= cnt / 2 then '듭니다' else '들지 못합니다' end);

  elsif g = 'B' and n <= 24 then -- 이번 라운드 한 경기: 어느 팀이 얼마나 우세한지
    select mt.home, mt.away, h.strength - w.strength as d into m
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round order by random() limit 1;
    return format('이번 라운드 %s vs %s → %s', m.home, m.away,
                  case when m.d = 0 then '실제 전력 완전 동률'
                       else format('%s %s', case when m.d > 0 then m.home else m.away end,
                                   case when abs(m.d) <= 1 then '근소 우세' else diff_label(m.d) end) end);

  elsif g = 'B' and n >= 31 then -- 팀 소식 (부상·복귀·불화). 소식 있는 팀이 더 자주 나온다
    select rc.code, rc.news into a from room_condition rc where rc.room_id = p_room and rc.code in (select code from round_strength(p_room))
    order by (not is_alive(p_room, rc.code)), (rc.news is null and random() < 0.6), random() limit 1;
    return format('%s 팀 소식: %s', a.code, coalesce(a.news, '특별한 부상·불화 소식 없음'));

  elsif g = 'B' then -- 컨디션 비교
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    select * into b from round_strength(p_room) where code <> a.code order by (not alive), random() limit 1;
    if a.cond = b.cond then return format('%s와 %s의 컨디션은 같습니다.', a.code, b.code); end if;
    return format('%s와 %s 중 컨디션이 더 좋은 팀: %s', a.code, b.code,
                  case when a.cond > b.cond then a.code else b.code end);

  -- ===== A등급: 여러 팀 사이의 부분적인 비교 =====
  elsif g = 'A' and n <= 4 then -- 무작위 3팀 중 최강
    select string_agg(code, ', ' order by code), (array_agg(code order by rnk))[1] into t, t2
    from (select * from round_strength(p_room) order by (not alive), random() limit 3) x;
    return format('%s 중 실제 전력이 가장 높은 팀: %s', t, t2);

  elsif g = 'A' and n <= 8 then -- 순위 구간 (4구간: 32강 8칸, 16강 4칸)
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 실제 전력 순위: %s~%s위 (%s개국 중)', a.code, (a.rnk - 1) / (cnt / 4) * (cnt / 4) + 1,
                  (a.rnk - 1) / (cnt / 4) * (cnt / 4) + cnt / 4, cnt);

  elsif g = 'A' and n <= 12 then -- 컨디션 좋은 팀 1 · 나쁜 팀 1
    select code into t from round_strength(p_room) where cond >= 2 order by (not alive), random() limit 1;
    select code into t2 from round_strength(p_room) where cond <= -2 order by (not alive), random() limit 1;
    return format('컨디션 좋은 팀: %s / 컨디션 나쁜 팀: %s', coalesce(t, '없음'), coalesce(t2, '없음'));

  elsif g = 'A' and n <= 16 then -- 과소평가된 팀 1곳 (명성보다 실제 전력이 높음)
    select code into t from round_strength(p_room)
    order by (not alive), strength - name_value desc, random() limit 1; -- 몇 팀 안에서도 늘 참이 되게 "가장"
    return format('이번 라운드 팀 중 명성에 비해 실제 전력이 가장 높은 팀: %s', t);

  elsif g = 'A' and n >= 21 then -- 부상·복귀·불화 소식 2팀
    select string_agg(format('%s (%s)', x.code, x.news), ' / ') into t
    from (select rc.code, rc.news from room_condition rc where rc.room_id = p_room and rc.news is not null
            and rc.code in (select code from round_strength(p_room))
          order by (not is_alive(p_room, rc.code)), random() limit 2) x;
    return format('부상·불화 소식: %s', coalesce(t, '없음'));

  elsif g = 'A' then -- 이번 라운드 이변 후보 경기
    select mt.home, mt.away, h.strength - w.strength as d into m
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round order by abs(h.strength - w.strength), random() limit 1;
    return format('이번 라운드 가장 접전인 경기: %s vs %s → %s', m.home, m.away,
                  case when m.d = 0 then '실제 전력 완전 동률'
                       else format('%s %s', case when m.d > 0 then m.home else m.away end,
                                   case when abs(m.d) <= 1 then '근소 우세' else diff_label(m.d) end) end);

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
    select string_agg(case when h.strength = w.strength then format('%s vs %s → 동률', mt.home, mt.away)
                                  else format('%s vs %s → %s %s', mt.home, mt.away,
                                       case when h.strength > w.strength then mt.home else mt.away end,
                                       case when abs(h.strength - w.strength) <= 1 then '근소 우세' else diff_label(h.strength - w.strength) end) end,
                      ' / ' order by mt.slot) into t
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round;
    return format('이번 라운드 전력 우위: %s', t);
  end if;
end $$;


-- 카드 사기: 025 그대로, 값만 S 15 · A 5 · B 3
create or replace function buy_card(p_room uuid, p_grade text) returns void
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 15 when 'A' then 5 when 'B' then 3 end;
  my_chips numeric; -- 칩이 소수일 수 있으므로 (예: 2.7칩으로 3칩 카드를 사지 못하게)
  picked text;
  txt text;
  r_round int;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if price is null then raise exception '잘못된 카드 등급입니다.'; end if;
  -- for update: 여러 명이 동시에 사도 같은 카드가 두 번 팔리지 않도록 방을 잠근다
  select round into r_round from rooms where id = p_room and phase = 'playing' and stage in ('pre', 'half') for update;
  if not found then raise exception '배팅 시간에만 카드를 살 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid();
  if my_chips is null then raise exception '이 방의 플레이어만 카드를 살 수 있습니다.'; end if;
  if p_grade = 'S' and exists (select 1 from room_cards where room_id = p_room and owner_id = auth.uid() and card_id like 'S%') then
    raise exception 'S등급 카드는 한 사람당 1장까지 살 수 있습니다.';
  end if;
  if card_left(p_room, p_grade) <= 0 then
    raise exception '%등급 카드가 이번 입고분까지 모두 팔렸습니다.%', p_grade,
      case when r_round < 5 then ' (16강 시작 때 추가 입고)' when r_round < 7 and p_grade <> 'S' then ' (8강 시작 때 추가 입고)' else '' end;
  end if;
  if my_chips < price then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', price, my_chips; end if;

  -- 내가 아직 없는 종류의 카드를 먼저 고른다 (같은 종류 반복 방지)
  select id into picked from cards c
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
    and (r_round >= 5 or id not in ('S04', 'S05')) -- 후반에 가치가 큰 S카드 2장은 16강에 입고
  order by exists (select 1 from room_cards x where x.room_id = p_room and x.owner_id = auth.uid()
                   and card_kind(x.card_id) = card_kind(c.id)) , random()
  limit 1;
  if picked is null then raise exception '%등급 카드가 매진되었습니다.', p_grade; end if;

  -- 카드에 쓴 칩은 '정보 투자'로 따로 기록해서 최종 점수에 다시 더한다
  update player_chips set chips = chips - price, card_spent = card_spent + price where room_id = p_room and user_id = auth.uid();
  -- 이 방에서 누군가 이미 가진 내용과 똑같으면 최대 15번 다시 뽑는다
  -- (경우의 수가 적은 카드는 다 나오면 어쩔 수 없이 겹칠 수 있다)
  for i in 1..15 loop
    txt := card_text(p_room, picked);
    exit when not exists (select 1 from room_cards where room_id = p_room and body = txt);
  end loop;
  insert into room_cards (room_id, card_id, owner_id, body) values (p_room, picked, auth.uid(), txt);
  update rooms set rev = rev + 1 where id = p_room;
end $$;

-- 🤖 카드 사기: 033 그대로, 값만 바꿈
create or replace function bot_buy(p_room uuid, p_user uuid, p_grade text) returns boolean
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 15 when 'A' then 5 else 3 end;
  r_round int;
  picked text;
begin
  select round into r_round from rooms where id = p_room;
  if (select chips from player_chips where room_id = p_room and user_id = p_user) < price then return false; end if;
  if p_grade = 'S' and exists (select 1 from room_cards where room_id = p_room and owner_id = p_user and card_id like 'S%') then return false; end if;
  if card_left(p_room, p_grade) <= 0 then return false; end if;
  select id into picked from cards
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
    and (r_round >= 5 or id not in ('S04', 'S05'))
  order by random() limit 1;
  if picked is null then return false; end if;
  update player_chips set chips = chips - price, card_spent = card_spent + price where room_id = p_room and user_id = p_user;
  insert into room_cards (room_id, card_id, owner_id, body) values (p_room, picked, p_user, card_text(p_room, picked));
  return true;
end $$;
