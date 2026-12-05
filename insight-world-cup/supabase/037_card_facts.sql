-- 정보 카드에 실제 정보 더하기
--   1) FIFA 랭킹(2026년 11월 발표)을 승부 예측·실력 차이 카드에 함께 보여 준다: "JPN vs FRA → FRA 승리 예상 (승률 약 95% · FIFA 랭킹 3위)"
--   2) 새 A카드: 4강/결승 진출 예상 팀 중 ○○ 국가는 몇 팀 · 그 팀들의 감독은 자국 출신/외국인
--   3) 나라별 감독(자국 출신/외국인)은 모든 플레이어에게 공개 (경기 화면)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (036 다음, 한 번만 실행)
--   랭킹·감독이 바뀌면 아래 country_info 값만 고쳐서 이 파일을 다시 실행하면 된다

create table if not exists country_info (
  code text primary key,
  fifa_rank int not null,
  continent text not null check (continent in ('유럽', '남미', '아시아', '아프리카', '북중미')),
  coach_local boolean not null -- 감독이 자국 출신이면 true (2026 월드컵 당시 감독 기준)
);
-- 감독 정보(자국 출신/외국인)는 모든 플레이어에게 공개: 경기 화면에 보인다
alter table country_info enable row level security;
revoke all on country_info from anon, authenticated;
grant select on country_info to authenticated;
drop policy if exists country_info_read on country_info;
create policy country_info_read on country_info for select to authenticated using (true);

insert into country_info (code, fifa_rank, continent, coach_local) values
  ('ESP', 1, '유럽', true),   ('ARG', 2, '남미', true),   ('FRA', 3, '유럽', true),   ('ENG', 4, '유럽', false),
  ('MAR', 5, '아프리카', true), ('POR', 6, '유럽', false),  ('BRA', 7, '남미', false),  ('BEL', 8, '유럽', false),
  ('NED', 9, '유럽', true),   ('COL', 10, '남미', false), ('GER', 11, '유럽', true),  ('SUI', 12, '유럽', true),
  ('MEX', 13, '북중미', true), ('ITA', 14, '유럽', true),  ('CRO', 15, '유럽', true),  ('USA', 16, '북중미', false),
  ('JPN', 17, '아시아', true), ('SEN', 18, '아프리카', true), ('URU', 20, '남미', false), ('DEN', 21, '유럽', true),
  ('IRN', 23, '아시아', true), ('CAN', 25, '북중미', false), ('AUS', 27, '아시아', true), ('KOR', 30, '아시아', true),
  ('SWE', 34, '유럽', false), ('UKR', 36, '유럽', true),  ('POL', 38, '유럽', true),  ('SRB', 46, '유럽', true),
  ('KSA', 54, '아시아', false), ('QAT', 61, '아시아', false), ('TUN', 64, '아프리카', true), ('GHA', 69, '아프리카', true)
on conflict (code) do update set fifa_rank = excluded.fifa_rank, continent = excluded.continent, coach_local = excluded.coach_local;

-- "FRA(FIFA 3위)"
create or replace function fifa_tag(p_code text) returns text
language sql stable security definer set search_path = public as $$
  select p_code || coalesce('(FIFA ' || (select fifa_rank from country_info where code = p_code) || '위)', '');
$$;

-- 승부 예측 문장에 FIFA 랭킹 붙이기 (036 의 verdict 대체)
create or replace function verdict(p_home text, p_away text, p_d int) returns text
language sql stable security definer set search_path = public as $$
  select case when p_d = 0 then format('%s vs %s → 완전 박빙 (50:50)', fifa_tag(p_home), fifa_tag(p_away))
              else format('%s vs %s → %s 승리 예상 (승률 약 %s%%%s)', p_home, p_away,
                          case when p_d > 0 then p_home else p_away end, win_pct(p_d),
                          coalesce(' · FIFA 랭킹 ' || (select fifa_rank from country_info where code = case when p_d > 0 then p_home else p_away end) || '위', '')) end;
$$;

-- 실력대로라면(이미 끝난 경기는 실제 결과대로) p_n 강에 오를 팀들. 대진은 rooms.teams 순서로 옆 팀끼리 붙는다
create or replace function projected(p_room uuid, p_n int) returns text[]
language plpgsql stable security definer set search_path = public as $$
declare
  cur text[];
  nxt text[];
  a text; b text; w text;
begin
  select teams into cur from rooms where id = p_room;
  while array_length(cur, 1) > p_n loop
    nxt := '{}';
    for k in 1..array_length(cur, 1) / 2 loop
      a := cur[2 * k - 1]; b := cur[2 * k];
      select winner into w from matches
      where room_id = p_room and stage <> '3P' and winner is not null and ((home = a and away = b) or (home = b and away = a));
      if w is null then
        select case when sa.strength >= sb.strength then a else b end into w
        from room_strength(p_room) sa, room_strength(p_room) sb where sa.code = a and sb.code = b;
      end if;
      nxt := nxt || w;
    end loop;
    cur := nxt;
  end loop;
  return cur;
end $$;
revoke execute on function projected(uuid, int) from public, anon, authenticated;

-- 새 A카드 8장 (대륙 4장 · 감독 4장). A 입고 수량은 그대로라 종류만 늘어난다
insert into cards (id, grade, title, body) values
  ('A25', 'A', '4강·결승 대륙 예측', ''), ('A26', 'A', '4강·결승 대륙 예측', ''), ('A27', 'A', '4강·결승 대륙 예측', ''), ('A28', 'A', '4강·결승 대륙 예측', ''),
  ('A29', 'A', '4강·결승 감독 예측', ''), ('A30', 'A', '4강·결승 감독 예측', ''), ('A31', 'A', '4강·결승 감독 예측', ''), ('A32', 'A', '4강·결승 감독 예측', '')
on conflict (id) do update set title = excluded.title;

-- 카드 내용: 036 그대로 + FIFA 랭킹, 대륙·감독 카드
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

  elsif g = 'A' then -- 감독: 실력대로라면 결승/4강 팀의 감독은 자국 출신인가
    nk := case when n % 2 = 0 then 2 else 4 end;
    if nk = 4 and r.round >= 8 then nk := 2; end if;
    select count(*) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x where ci.coach_local;
    return format('%s 진출 예상 %s팀의 감독: %s', case nk when 2 then '결승' else '4강' end, nk,
                  case when wp = nk then '모두 자국 출신' when wp = 0 then '모두 외국인' else format('자국 출신 %s팀 · 외국인 %s팀', wp, nk - wp) end);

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

