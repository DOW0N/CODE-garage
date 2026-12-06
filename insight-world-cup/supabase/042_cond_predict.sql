-- 1) 컨디션 5단계: 매우 좋음(+4~5) · 좋음(+2~3) · 보통 · 나쁨(-2~-3) · 매우 나쁨(-4~-5)
--    "불화설 · 컨디션: 매우 좋음 → 크게 상승"처럼 팀 소식 카드의 결론이 납득되게
-- 2) 16강 버전 예측: 8강 라운드(3라운드) 하프타임 배팅까지 무료, 안 하면 4강 시작 때 -20칩 (32강 버전은 그대로)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (041 다음, 한 번만 실행)

-- 카드 내용: 041 그대로 + 컨디션 5단계
create or replace function card_text_039(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  r rooms;
  a record; m record;
  t text; t2 text;
  cnt int;
  wp int;
  nk int; -- 4강(4) 또는 결승(2)
begin
  select * into r from rooms where id = p_room;
  cnt := array_length(r.teams, 1);
  if g in ('B', 'A') and not exists (select 1 from round_matches(p_room)) then
    return '이번 라운드 경기가 아직 정해지지 않았습니다.';
  end if;

  -- ===== B등급: 이번 라운드 팀 힌트 1개 (누가 이기는지는 직접 말하지 않는다. 승부 예측은 A·S) =====
  if g = 'B' and n <= 6 then -- 실력 차이 (누가 센지는 비밀)
    select * into m from round_matches(p_room) order by random() limit 1;
    return format('%s vs %s → 두 팀 실력 차이가 %s (누가 더 센지는 비밀)', fifa_tag(m.home), fifa_tag(m.away),
                  case when abs(m.d) <= 1 then '거의 없습니다. 박빙!' when abs(m.d) <= 3 then '조금 있습니다' else '큽니다' end);

  elsif g = 'B' and n <= 12 then -- 컨디션 (좋거나 나쁜 팀이 먼저 나온다)
    select * into a from round_strength(p_room) order by (cond between -1 and 1), random() limit 1;
    return format('%s 컨디션: %s', a.code,
                  case when a.cond >= 4 then '매우 좋음 → 이번 경기 평소보다 훨씬 강합니다' when a.cond >= 2 then '좋음 → 이번 경기 평소보다 강합니다'
                       when a.cond <= -4 then '매우 나쁨 → 이번 경기 평소보다 훨씬 약합니다' when a.cond <= -2 then '나쁨 → 이번 경기 평소보다 약합니다'
                       else '보통 → 평소 실력 그대로입니다' end);

  elsif g = 'B' and n <= 18 then -- 우승 후보일까?
    select * into a from round_strength(p_room) order by random() limit 1;
    return format('%s의 우승 가능성: %s', a.code, champ_label(a.rnk, cnt));

  elsif g = 'B' and n <= 24 then -- 유명세 vs 실제 실력 (차이 나는 팀이 먼저 나온다)
    select * into a from round_strength(p_room) order by (abs(strength - name_value) < 2), random() limit 1;
    return format('%s 팀은 %s', a.code,
                  case when a.strength - a.name_value >= 2 then '유명세보다 실제 실력이 높습니다 → 생각보다 강해요'
                       when a.strength - a.name_value <= -2 then '유명세보다 실제 실력이 낮습니다 → 생각보다 약해요'
                       else '유명세만큼의 실력입니다 → 알려진 그대로예요' end);

  elsif g = 'B' and n <= 30 then -- 실력 비교 (서로 맞붙지 않는 두 팀)
    select * into a from round_strength(p_room) order by random() limit 1;
    select s.* into m from round_strength(p_room) s where s.code <> a.code
    order by exists (select 1 from round_matches(p_room) x where (x.home, x.away) in ((a.code, s.code), (s.code, a.code))), random() limit 1;
    if m.code is null or a.strength = m.strength then return format('%s 팀과 %s 팀의 실력은 비슷합니다.', a.code, coalesce(m.code, a.code)); end if;
    if exists (select 1 from round_matches(p_room) x where (x.home, x.away) in ((a.code, m.code), (m.code, a.code))) then
      -- 결승처럼 맞붙는 두 팀밖에 없으면 승자를 알려 주게 되므로, 차이만 말한다
      return format('%s vs %s → 두 팀 실력 차이가 %s (누가 더 센지는 비밀)', a.code, m.code,
                    case when abs(a.strength - m.strength) <= 1 then '거의 없습니다. 박빙!' when abs(a.strength - m.strength) <= 3 then '조금 있습니다' else '큽니다' end);
    end if;
    return format('%s 팀과 %s 팀 중 실력이 더 높은 팀: %s', a.code, m.code, case when a.strength > m.strength then a.code else m.code end);

  elsif g = 'B' then -- 팀 소식: 부상·불화 + 컨디션을 합쳐 이번 경기 전력이 오르는지 내리는지 (변화 있는 팀이 먼저)
    select rc.code, rc.news, rc.condition as cond, rc.news_delta + rc.condition as net into a from room_condition rc
    where rc.room_id = p_room and rc.code in (select code from round_strength(p_room))
    order by (rc.news is null), (rc.news_delta + rc.condition = 0), random() limit 1;
    return format('%s 팀 소식 · 부상/불화: %s · 컨디션: %s → %s', a.code, coalesce(a.news, '없음'),
                  case when a.cond >= 4 then '매우 좋음' when a.cond >= 2 then '좋음' when a.cond <= -4 then '매우 나쁨' when a.cond <= -2 then '나쁨' else '보통' end,
                  case when a.net >= 3 then '이번 경기 전력 크게 상승 ⬆⬆' when a.net > 0 then '이번 경기 전력 조금 상승 ⬆'
                       when a.net <= -3 then '이번 경기 전력 크게 하락 ⬇⬇' when a.net < 0 then '이번 경기 전력 조금 하락 ⬇'
                       else '이번 경기 전력 변화 없음 (평소 실력 그대로)' end);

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
    return format('숨은 강자: %s (이름값보다 실제로 강함) → %s', a.me,
                  case when a.dd < 0 then '하지만 이번 상대가 더 강해요: ' else '' end || verdict(a.me, a.opp, a.dd));

  elsif g = 'A' and n <= 20 then -- 승리 예상 팀 3곳 (확실한 순서)
    select string_agg(format('%s (약 %s%%)', case when d >= 0 then home else away end, win_pct(d)), ', ' order by abs(d) desc) into t
    from (select * from round_matches(p_room) order by abs(d) desc, random() limit 3) x;
    return '이번 라운드 승리 예상: ' || t;

  elsif g = 'A' and n <= 24 then -- 부상·불화 소식 2팀 + 그래서 누가 이기나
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

  elsif g = 'A' and n <= 28 then -- 대륙: 실력대로라면 4강/결승에 오를 팀 중 ○○ 국가는 몇 팀
    nk := case when n % 2 = 0 then 2 else 4 end; -- 짝수 카드 결승, 홀수 카드 4강
    if nk = 4 and r.round >= 8 then nk := 2; end if; -- 4강이 이미 정해졌으면 결승으로
    select continent into t from country_info order by random() limit 1;
    select count(*) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x where ci.continent = t;
    return format('%s 진출 예상 %s팀 중 %s 국가는 %s', case nk when 2 then '결승' else '4강' end, nk, t,
                  case wp when 0 then '없습니다' else wp || '팀입니다' end);

  elsif g = 'A' and n <= 32 then -- 감독: 결승/4강 진출 예상 팀의 감독은 자국 출신인가
    nk := case when n % 2 = 0 then 2 else 4 end;
    if nk = 4 and r.round >= 8 then nk := 2; end if;
    select count(*) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x where ci.coach_local;
    return format('%s 진출 예상 %s팀의 감독: %s', case nk when 2 then '결승' else '4강' end, nk,
                  case when wp = nk then '모두 자국 출신' when wp = 0 then '모두 외국인' else format('자국 출신 %s팀 · 외국인 %s팀', wp, nk - wp) end);

  elsif g = 'A' then -- FIFA 랭킹 퀴즈: 16강·8강·4강·결승 진출 예상 팀의 FIFA 랭킹 합 / 랭킹 조건
    -- 아직 정해지지 않은 8강·4강·결승 중 하나 (16강 전체는 범위가 너무 넓어 뺐다)
    select case mt.stage when 'R32' then 32 when 'R16' then 16 when 'QF' then 8 when 'SF' then 4 else 2 end into wp
    from matches mt where mt.room_id = p_room and mt.game_round = r.round limit 1;
    select x into nk from unnest(array[8, 4, 2]) x where x < coalesce(wp, cnt) order by random() limit 1;
    if nk is null then -- 결승 라운드: 이미 공개된 두 팀이라 퀴즈 대신 승부 예측
      select verdict(home, away, d) into t from round_matches(p_room) order by abs(d) limit 1;
      return '승부 예측: ' || t;
    end if;
    t := case nk when 16 then '16강' when 8 then '8강' when 4 then '4강' else '결승' end;
    if n <= 36 then -- 랭킹 합: 실제 합을 감싸는 깔끔한 숫자로 "○ 미만" 또는 "○ 이상" (5 단위)
      select sum(ci.fifa_rank) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x;
      cnt := 5;
      -- "이상"이 너무 뻔하면(가장 작은 합 1+2+…보다 작거나 같음) "미만"으로
      if random() < 0.5 or wp / cnt * cnt <= nk * (nk + 1) / 2 then
        return format('%s 진출 예상 %s팀의 FIFA 랭킹 합은 %s 미만입니다', t, nk, (wp / cnt + 1) * cnt);
      end if;
      return format('%s 진출 예상 %s팀의 FIFA 랭킹 합은 %s 이상입니다', t, nk, wp / cnt * cnt);
    end if;
    -- 랭킹 조건: FIFA ○위보다 낮은 팀 수, 또는 ○위 이내 팀 수
    if random() < 0.5 then
      select x into cnt from unnest(array[10, 15, 20, 30]) x order by random() limit 1;
      select count(*) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x where ci.fifa_rank > cnt;
      return format('%s 진출 예상 %s팀 중 FIFA 랭킹 %s위보다 낮은 국가는 %s', t, nk, cnt, case wp when 0 then '없습니다' else wp || '팀입니다' end);
    end if;
    select x into cnt from unnest(array[3, 5, 10, 15]) x order by random() limit 1;
    select count(*) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x where ci.fifa_rank <= cnt;
    return format('%s 진출 예상 %s팀 중 FIFA 랭킹 %s위 이내 국가는 %s', t, nk, cnt, case wp when 0 then '없습니다' else wp || '팀입니다' end);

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
revoke execute on function card_text_039(uuid, text) from public, anon, authenticated;

-- 경기 진행: 031 그대로 + 16강 버전 예측 미제출 감점 시점을 4강 시작으로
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
    -- 무료 예측 기간이 끝나는 때: 32강 버전은 16강(5라운드) 시작, 16강 버전은 4강(8라운드) 시작
    if r.round + 1 = (case when array_length(r.teams, 1) = 16 then 8 else 5 end) then perform penalize_no_prediction(p_room); end if;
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

-- 예측: 031 그대로 + 16강 버전 무료 예측 기간을 8강 하프타임까지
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
  -- 무료 예측 기간: 32강 버전 1~4라운드(16강 전), 16강 버전 8강 라운드(7라운드) 하프타임 배팅까지
  free_last := case when array_length(r.teams, 1) = 16 then 7 else 4 end;
  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 예측할 수 있습니다.'; end if;
  if p_champion is null or p_third is null or p_champion = p_third then
    raise exception '우승국과 3위 국가를 서로 다르게 골라 주세요.';
  end if;
  if not is_alive(p_room, p_champion) or not is_alive(p_room, p_third) then
    raise exception '이미 탈락한 나라는 고를 수 없습니다.';
  end if;

  select * into old from predictions where room_id = p_room and user_id = auth.uid();

  if r.phase = 'playing' and r.round <= free_last and r.stage in ('pre', 'half', 'result')
     and not (free_last = 7 and r.round = 7 and r.stage = 'result') then -- 8강 결과(4강 팀)가 나온 뒤에는 안 된다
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
