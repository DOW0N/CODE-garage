-- 1) 카드값: S 12→15, A 6→5, B 3 그대로 (점수 계산은 그대로: 카드에 쓴 칩은 최종 점수에 다시 더한다)
-- 2) 정보 카드 새로 쓰기 (쉬운 말, 결론이 보이게)
--    B: 이번 라운드 팀 힌트 (실력 차이·컨디션·소식 등, 승자는 직접 말하지 않음)
--    A: 이번 라운드 여러 경기 승부 예측 (승률 %)  ·  S: 우승 후보 (대회 전체)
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

-- 승률 (전력 차이 d 인 경기에서 강한 팀이 이길 확률, %). 서버 경기 2,550개 실측: 차이 1 62%, 2 74%, 3 89%, 4 이상 96%+
create or replace function win_pct(d int) returns int language sql immutable as $$
  select case least(abs(d), 4) when 0 then 50 when 1 then 60 when 2 then 75 when 3 then 90 else 95 end;
$$;

-- 이번 라운드 경기와 전력 차이 (d > 0 이면 home 이 강함)
create or replace function round_matches(p_room uuid)
returns table (home text, away text, d int)
language sql stable security definer set search_path = public as $$
  select mt.home, mt.away, h.strength - w.strength
  from matches mt join rooms r on r.id = mt.room_id
  join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
  where mt.room_id = p_room and mt.game_round = r.round;
$$;
revoke execute on function round_matches(uuid) from public, anon, authenticated;

-- 한 경기 승부 예측 문장: "ESP vs COL → ESP 승리 예상 (승률 약 80%)"
create or replace function verdict(p_home text, p_away text, p_d int) returns text language sql immutable as $$
  select case when p_d = 0 then format('%s vs %s → 완전 박빙 (50:50)', p_home, p_away)
              else format('%s vs %s → %s 승리 예상 (승률 약 %s%%)', p_home, p_away,
                          case when p_d > 0 then p_home else p_away end, win_pct(p_d)) end;
$$;

-- 우승 가능성 말로 (전체 전력 순위 rnk, 팀 수 cnt)
create or replace function champ_label(p_rnk int, p_cnt int) returns text language sql immutable as $$
  select case when p_rnk <= 2 then '매우 높음 (우승 후보 TOP 2)' when p_rnk <= 4 then '높음 (우승 후보 TOP 4)'
              when p_rnk <= p_cnt / 2 then '보통 (중위권)' else '낮음 (하위권)' end;
$$;

-- 카드 내용: 축구를 몰라도 바로 쓸 수 있게 결론을 화살표(→)로 붙인다
--   B(3칩): 이번 라운드 팀 힌트 (승자는 직접 말하지 않음)  ·  A(5칩): 이번 라운드 여러 경기 승부 예측  ·  S(15칩): 우승 후보
create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  r rooms;
  a record; m record;
  t text; t2 text;
  cnt int;
  wp int;
begin
  select * into r from rooms where id = p_room;
  cnt := array_length(r.teams, 1);
  if g in ('B', 'A') and not exists (select 1 from round_matches(p_room)) then
    return '이번 라운드 경기가 아직 정해지지 않았습니다.';
  end if;

  -- ===== B등급: 이번 라운드 팀 힌트 1개 (누가 이기는지는 직접 말하지 않는다. 승부 예측은 A·S) =====
  if g = 'B' and n <= 6 then -- 실력 차이 (누가 센지는 비밀)
    select * into m from round_matches(p_room) order by random() limit 1;
    return format('%s vs %s → 두 팀 실력 차이가 %s (누가 더 센지는 비밀)', m.home, m.away,
                  case when abs(m.d) <= 1 then '거의 없습니다. 박빙!' when abs(m.d) <= 3 then '조금 있습니다' else '큽니다' end);

  elsif g = 'B' and n <= 12 then -- 컨디션
    select * into a from round_strength(p_room) order by random() limit 1;
    return format('%s 컨디션: %s', a.code,
                  case when a.cond >= 2 then '좋음 → 이번 경기 평소보다 강합니다' when a.cond <= -2 then '나쁨 → 이번 경기 평소보다 약합니다'
                       else '보통 → 평소 실력 그대로입니다' end);

  elsif g = 'B' and n <= 18 then -- 우승 후보일까?
    select * into a from round_strength(p_room) order by random() limit 1;
    return format('%s의 우승 가능성: %s', a.code, champ_label(a.rnk, cnt));

  elsif g = 'B' and n <= 24 then -- 유명세 vs 실제 실력
    select * into a from round_strength(p_room) order by random() limit 1;
    return format('%s는 %s', a.code,
                  case when a.strength - a.name_value >= 2 then '유명세보다 실제 실력이 높습니다 → 생각보다 강해요'
                       when a.strength - a.name_value <= -2 then '유명세보다 실제 실력이 낮습니다 → 생각보다 약해요'
                       else '유명세만큼의 실력입니다 → 알려진 그대로예요' end);

  elsif g = 'B' and n <= 30 then -- 실력 비교 (서로 맞붙지 않는 두 팀)
    select * into a from round_strength(p_room) order by random() limit 1;
    select s.* into m from round_strength(p_room) s where s.code <> a.code
    order by exists (select 1 from round_matches(p_room) x where (x.home, x.away) in ((a.code, s.code), (s.code, a.code))), random() limit 1;
    if m.code is null or a.strength = m.strength then return format('%s와 %s의 실력은 비슷합니다.', a.code, coalesce(m.code, a.code)); end if;
    if exists (select 1 from round_matches(p_room) x where (x.home, x.away) in ((a.code, m.code), (m.code, a.code))) then
      -- 결승처럼 맞붙는 두 팀밖에 없으면 승자를 알려 주게 되므로, 차이만 말한다
      return format('%s vs %s → 두 팀 실력 차이가 %s (누가 더 센지는 비밀)', a.code, m.code,
                    case when abs(a.strength - m.strength) <= 1 then '거의 없습니다. 박빙!' when abs(a.strength - m.strength) <= 3 then '조금 있습니다' else '큽니다' end);
    end if;
    return format('%s와 %s 중 실력이 더 높은 팀: %s', a.code, m.code, case when a.strength > m.strength then a.code else m.code end);

  elsif g = 'B' then -- 팀 소식 (소식 있는 팀이 더 자주 나온다)
    select rc.code, rc.news into a from room_condition rc
    where rc.room_id = p_room and rc.code in (select code from round_strength(p_room))
    order by (rc.news is null and random() < 0.6), random() limit 1;
    return format('%s 팀 소식: %s', a.code,
                  case when a.news is null then '특별한 소식 없음 → 평소 실력 그대로'
                       when a.news like '%복귀%' then a.news || ' → 전력이 올라갑니다'
                       else a.news || ' → 전력이 떨어집니다' end);

  -- ===== A등급: 이번 라운드 여러 경기 =====
  elsif g = 'A' and n <= 4 then -- 승부 예측 2경기
    select string_agg(verdict(home, away, d), ' / ') into t from (select * from round_matches(p_room) order by random() limit 2) x;
    return '승부 예측: ' || t;

  elsif g = 'A' and n <= 8 then -- 우승 후보 체크 2팀
    select string_agg(format('%s %s', code, champ_label(rnk, cnt)), ' / ') into t
    from (select * from round_strength(p_room) order by random() limit 2) x;
    return '우승 가능성: ' || t;

  elsif g = 'A' and n <= 12 then -- 이변 주의 (가장 박빙인 경기)
    select * into m from round_matches(p_room) order by abs(d), random() limit 1;
    return '이변 주의! 가장 박빙인 경기: ' || verdict(m.home, m.away, m.d);

  elsif g = 'A' and n <= 16 then -- 숨은 강자 (이름값보다 강한 팀) + 그 팀 경기
    select x.me, x.opp, x.dd into a
    from (select home as me, away as opp, d as dd from round_matches(p_room)
          union all select away, home, -d from round_matches(p_room)) x
    join room_strength(p_room) s on s.code = x.me order by s.strength - s.name_value desc, random() limit 1;
    return format('숨은 강자: %s (이름값보다 실제로 강함) → %s', a.me, verdict(a.me, a.opp, a.dd));

  elsif g = 'A' and n <= 20 then -- 승리 예상 팀 3곳 (확실한 순서)
    select string_agg(format('%s (약 %s%%)', case when d >= 0 then home else away end, win_pct(d)), ', ' order by abs(d) desc) into t
    from (select * from round_matches(p_room) order by abs(d) desc, random() limit 3) x;
    return '이번 라운드 승리 예상: ' || t;

  elsif g = 'A' then -- 부상·불화 소식 2팀 + 그래서 누가 이기나
    select string_agg(format('%s %s → %s', x.me, rc.news, verdict(x.me, x.opp, x.dd)), ' / ') into t
    from (select x.* from (select home as me, away as opp, d as dd from round_matches(p_room)
                           union all select away, home, -d from round_matches(p_room)) x
          join room_condition rc on rc.room_id = p_room and rc.code = x.me and rc.news is not null
          order by random() limit 2) x
    join room_condition rc on rc.room_id = p_room and rc.code = x.me;
    if t is null then
      select verdict(home, away, d) into t2 from round_matches(p_room) order by random() limit 1;
      return '이번 라운드 팀들은 부상·불화 소식이 없습니다. 대신 승부 예측: ' || t2;
    end if;
    return '팀 소식: ' || t;

  -- ===== S등급: 우승 후보 (대회 전체) =====
  elsif p_card = 'S01' then
    select * into a from room_strength(p_room) where rnk = 1;
    return format('우승 후보 1순위: %s%s', a.code, case when a.alive then '' else ' (이미 탈락)' end);

  elsif p_card = 'S02' then
    select string_agg(format('%s위 %s%s', rnk, code, case when alive then '' else '(탈락)' end), ', ' order by rnk) into t
    from room_strength(p_room) where rnk <= 4;
    return format('우승 후보 TOP 4: %s', t);

  elsif p_card = 'S03' then -- 대진표 왼쪽 절반·오른쪽 절반의 최강팀 = 결승 예상
    select s.code into t from room_strength(p_room) s where s.code = any (r.teams[1:cnt / 2]) order by s.rnk limit 1;
    select s.code into t2 from room_strength(p_room) s where s.code = any (r.teams[cnt / 2 + 1:cnt]) order by s.rnk limit 1;
    return format('결승 예상 대진: %s vs %s (대진표 왼쪽·오른쪽에서 가장 강한 팀)', t, t2);

  elsif p_card = 'S04' then
    select string_agg(format('%s위 %s', k, code), ', ' order by k) into t
    from (select code, row_number() over (order by rnk) as k from room_strength(p_room) where alive) x where k <= 3;
    return format('남은 팀 중 우승 후보 TOP 3: %s', t);

  else -- S05: 이번 라운드 전 경기 승부 예측
    select string_agg(verdict(home, away, d), ' / ') into t from round_matches(p_room);
    return format('이번 라운드 전 경기 승부 예측: %s', coalesce(t, '경기가 아직 정해지지 않았습니다'));
  end if;
end $$;

-- 카드 이름 (상점·내 카드에 보이는 제목)
update cards set title = case
  when id = 'S01' then '우승 후보 1순위'
  when id = 'S02' then '우승 후보 TOP 4'
  when id = 'S03' then '결승 예상 대진'
  when id = 'S04' then '남은 팀 우승 후보 TOP 3'
  when id = 'S05' then '이번 라운드 전 경기 승부 예측'
  when card_kind(id) = 'B0' then '두 팀 실력 차이'
  when card_kind(id) = 'B1' then '컨디션'
  when card_kind(id) = 'B2' then '우승 후보일까?'
  when card_kind(id) = 'B3' then '유명세 vs 실제 실력'
  when card_kind(id) = 'B4' then '실력 비교'
  when card_kind(id) in ('B5', 'B6') then '팀 소식'
  when card_kind(id) = 'A0' then '승부 예측 (2경기)'
  when card_kind(id) = 'A1' then '우승 가능성 (2팀)'
  when card_kind(id) = 'A2' then '이변 주의 경기'
  when card_kind(id) = 'A3' then '숨은 강자'
  when card_kind(id) = 'A4' then '승리 예상 팀 3곳'
  when card_kind(id) = 'A5' then '부상·불화 소식과 승부'
  else title end
where true;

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
