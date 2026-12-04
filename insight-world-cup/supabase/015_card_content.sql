-- 8단계: 정보 카드 내용 55장 + 가격 조정(B 3 / A 6 / S 12) + S카드 1인 1장
-- 카드를 사는 순간 이번 게임의 숨겨진 값(실제 전력 = 기본 전력 + 컨디션)으로 내용을 만들어 산 사람의 카드에 저장한다.
-- 내용 속 국가 코드(예: BRA)는 앱이 한글 이름으로 바꿔 보여준다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (014 다음, 한 번만 실행)

alter table room_cards add column if not exists body text; -- 산 사람에게 보여줄 카드 내용

-- 카드 종류 이름
update cards set title = case
  when grade = 'B' and substr(id, 2)::int between 1 and 6 then '1:1 전력 비교'
  when grade = 'B' and substr(id, 2)::int between 7 and 12 then '컨디션 상태'
  when grade = 'B' and substr(id, 2)::int between 13 and 18 then '전력 상위 16 여부'
  when grade = 'B' and substr(id, 2)::int between 19 and 24 then '경기 전력 차이'
  when grade = 'B' then '컨디션 비교'
  when grade = 'A' and substr(id, 2)::int between 1 and 4 then '3팀 중 최강'
  when grade = 'A' and substr(id, 2)::int between 5 and 8 then '전력 순위 구간'
  when grade = 'A' and substr(id, 2)::int between 9 and 12 then '컨디션 좋은 팀 · 나쁜 팀'
  when grade = 'A' and substr(id, 2)::int between 13 and 16 then '과소평가된 팀'
  when grade = 'A' then '이변 후보 경기'
  when id = 'S01' then '실제 전력 1위'
  when id = 'S02' then '실제 전력 상위 4개국 순위'
  when id = 'S03' then '블록별 최강팀'
  when id = 'S04' then '남은 팀 중 상위 3팀'
  else '이번 라운드 전 경기 우위'
end;

-- 이번 게임의 국가별 실제 전력·컨디션·생존 여부·순위 (서버 안에서만 사용)
create or replace function room_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  select cp.code, cp.power + coalesce(rc.condition, 0), coalesce(rc.condition, 0), cp.name_value,
         is_alive(p_room, cp.code),
         (row_number() over (order by cp.power + coalesce(rc.condition, 0) desc, cp.code))::int
  from country_power cp
  left join room_condition rc on rc.room_id = p_room and rc.code = cp.code;
$$;
revoke execute on function room_strength(uuid) from public, anon, authenticated;

-- 전력 차이 크기
create or replace function diff_label(d int) returns text language sql immutable as $$
  select case when abs(d) <= 3 then '작음 (3 이하)' when abs(d) <= 8 then '보통 (4~8)' else '큼 (9 이상)' end;
$$;

-- 카드 내용 만들기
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
    return format('이번 라운드 %s vs %s: 두 팀의 실제 전력 차이는 %s입니다.', m.home, m.away, diff_label(m.d));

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
    select string_agg(format('%s vs %s → %s 우위 (차이 %s)', mt.home, mt.away,
                             case when h.strength >= w.strength then mt.home else mt.away end, diff_label(h.strength - w.strength)),
                      ' / ' order by mt.slot) into t
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round;
    return format('이번 라운드 전력 우위: %s', t);
  end if;
end $$;
revoke execute on function card_text(uuid, text) from public, anon, authenticated;

-- 카드 구매: 가격 B 3 / A 6 / S 12, S카드는 1인 1장, 산 순간 내용 생성
create or replace function buy_card(p_room uuid, p_grade text) returns void
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 12 when 'A' then 6 when 'B' then 3 end;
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
  if p_grade = 'S' and exists (select 1 from room_cards where room_id = p_room and owner_id = auth.uid() and card_id like 'S%') then
    raise exception 'S등급 카드는 한 사람당 1장까지 살 수 있습니다.';
  end if;
  if my_chips < price then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', price, my_chips; end if;

  select id into picked from cards
  where grade = p_grade and id not in (select card_id from room_cards where room_id = p_room)
  order by random() limit 1;
  if picked is null then raise exception '%등급 카드가 매진되었습니다.', p_grade; end if;

  update player_chips set chips = chips - price where room_id = p_room and user_id = auth.uid();
  insert into room_cards (room_id, card_id, owner_id, body) values (p_room, picked, auth.uid(), card_text(p_room, picked));
  update rooms set rev = rev + 1 where id = p_room;
end $$;


-- 게임 시작: 010 규칙 그대로 + 시작 B카드 내용 생성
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
  -- 시작 B카드 내용도 이번 게임 값으로 채운다
  update room_cards set body = card_text(p_room, card_id) where room_id = p_room and body is null;
end $$;

