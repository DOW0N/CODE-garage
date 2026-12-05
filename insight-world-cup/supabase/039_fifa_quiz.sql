-- 수준 높은 A카드 8장 추가: 8강·4강·결승 진출 예상 팀의 FIFA 랭킹으로 내는 퀴즈형 정보
--   A33~36 "8강 진출 예상 8팀의 FIFA 랭킹 합은 85 미만입니다" (미만/이상, 5 단위)
--   A37~40 "4강 진출 예상 4팀 중 FIFA 랭킹 15위보다 낮은 국가는 1팀입니다" / "결승 진출 예상 2팀 중 FIFA 랭킹 5위 이내 국가는 없습니다"
--   결승 라운드에서는 이미 공개된 두 팀이라 퀴즈 대신 승부 예측을 준다
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (038 다음, 한 번만 실행)

insert into cards (id, grade, title, body) values
  ('A33', 'A', 'FIFA 랭킹 합 퀴즈', ''), ('A34', 'A', 'FIFA 랭킹 합 퀴즈', ''), ('A35', 'A', 'FIFA 랭킹 합 퀴즈', ''), ('A36', 'A', 'FIFA 랭킹 합 퀴즈', ''),
  ('A37', 'A', 'FIFA 랭킹 조건 퀴즈', ''), ('A38', 'A', 'FIFA 랭킹 조건 퀴즈', ''), ('A39', 'A', 'FIFA 랭킹 조건 퀴즈', ''), ('A40', 'A', 'FIFA 랭킹 조건 퀴즈', '')
on conflict (id) do update set title = excluded.title;

-- 카드 내용: 038 그대로 + FIFA 랭킹 퀴즈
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
                  case when a.cond >= 2 then '좋음 → 이번 경기 평소보다 강합니다' when a.cond <= -2 then '나쁨 → 이번 경기 평소보다 약합니다'
                       else '보통 → 평소 실력 그대로입니다' end);

  elsif g = 'B' and n <= 18 then -- 우승 후보일까?
    select * into a from round_strength(p_room) order by random() limit 1;
    return format('%s의 우승 가능성: %s', a.code, champ_label(a.rnk, cnt));

  elsif g = 'B' and n <= 24 then -- 유명세 vs 실제 실력 (차이 나는 팀이 먼저 나온다)
    select * into a from round_strength(p_room) order by (abs(strength - name_value) < 2), random() limit 1;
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

  elsif g = 'B' then -- 팀 소식: 부상·불화 + 컨디션을 합쳐 이번 경기 전력이 오르는지 내리는지 (변화 있는 팀이 먼저)
    select rc.code, rc.news, rc.condition as cond, rc.news_delta + rc.condition as net into a from room_condition rc
    where rc.room_id = p_room and rc.code in (select code from round_strength(p_room))
    order by (rc.news is null), (rc.news_delta + rc.condition = 0), random() limit 1;
    return format('%s 팀 소식 · 부상/불화: %s · 컨디션: %s → %s', a.code, coalesce(a.news, '없음'),
                  case when a.cond >= 2 then '좋음' when a.cond <= -2 then '나쁨' else '보통' end,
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
    return format('숨은 강자: %s (이름값보다 실제로 강함) → %s', a.me, verdict(a.me, a.opp, a.dd));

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

