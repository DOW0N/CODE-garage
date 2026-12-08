-- 핸디캡 배팅 + 핸디캡 정보 카드 + 계산 카드(054) 다듬기
--   1) 핸디캡: 인기 차이가 커서 배당이 1.1배 / 10배로 나오던 경기는 "강팀이 N골 차 이상으로 이겨야" 강팀 배팅이 맞는다.
--        인기 차이 5~8 → 2골 차 · 9~12 → 3골 차 · 13 이상 → 4골 차 (게임 시작 뒤 새로 만드는 경기부터)
--      강팀이 이기더라도 골 차가 모자라면 약팀 배팅이 맞는다. 배당은 시뮬레이션 300만 경기로 맞춘 확률표로 정한다.
--        → 핸디캡 경기 전반 전 배당이 대략 강팀 1.3~1.9배 / 약팀 2.1~4배 (예전 1.1배 / 10배)
--      하프타임 배당은 전반 골 차를 빼고 "남은 골 차"로 다시 계산한다. 정산도 핸디캡 기준 (bets_half_payout 트리거).
--      봇은 자기가 아는 실력으로 핸디캡을 넘길지 따져서 강팀·약팀을 고른다.
--   2) 정보 카드 B55~60 (B등급):
--        골 수 퀴즈  : "[32강 2경기] SEN vs KSA: 골이 많이 나는 경기가 될 것 같습니다 (두 팀 합쳐 3골 이상 예상)"
--                      → 골이 많이 나면 실력 차이가 크다는 뜻. 어느 쪽이 강한지는 말하지 않는다
--        핸디캡 퀴즈 : "이번 라운드 핸디캡 경기 3개 중 강팀이 핸디캡 골 차 이상으로 이길 것 같은 경기는 2개입니다"
--                      → 어느 경기인지는 다른 정보로 추리. 핸디캡 경기가 1개뿐이면 골 수 퀴즈를 준다
--   3) 계산 카드(054) 다듬기: 경기가 적은 라운드에서 답이 그대로 보이는 문제
--        예) 3위전 튀니지(64위) vs 네덜란드(9위)에서 "유럽 국가들의 랭킹 합은 9" → 계산 없이 네덜란드 승리가 보인다.
--      랭킹 합(A)·홀짝·대륙별 합은 경기가 3개 이상일 때만. 2개뿐이면 "두 경기 승리 예상 팀의 랭킹 합" 퀴즈로 바꾼다.
--      3위전 라운드는 결승 대진(4강 승자끼리)도 함께 묶는다. 결승 라운드는 경기가 1개뿐이라 지금처럼 승부 예측.
--      대륙별 합은 그 대륙 팀이 2경기 이상에 나올 때만 고른다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.
begin;

-- 1) 핸디캡 ---------------------------------------------------------------
alter table matches add column if not exists hcap int not null default 0; -- 강팀이 이겨야 하는 골 차 (0 = 핸디캡 없음)
alter table matches add column if not exists hcap_team text;              -- 핸디캡을 진 강팀(인기 팀)

-- 강팀이 p_k골 차 이상으로 이길 확률 (p_x = 두 팀 인기 차이)
create or replace function hcap_pre(p_k int, p_x int) returns float8 language sql immutable as $$
  select (case p_k when 2 then array[0.332,0.386,0.443,0.499,0.559,0.613,0.662,0.708,0.749,0.783,0.813,0.837,0.857,0.870,0.881,0.891,0.897,0.899,0.902,0.903,0.904] when 3 then array[0.234,0.278,0.323,0.372,0.423,0.471,0.515,0.558,0.595,0.629,0.661,0.682,0.704,0.716,0.730,0.740,0.747,0.752,0.754,0.756,0.756] else array[0.152,0.184,0.216,0.252,0.291,0.328,0.362,0.394,0.423,0.453,0.478,0.495,0.515,0.524,0.538,0.545,0.551,0.557,0.558,0.562,0.560] end)[least(20, greatest(0, p_x)) + 1]::float8;
$$;
-- 하프타임: 강팀이 후반에 p_need골 차 이상을 더 벌릴 확률 (p_x = 인기 차이 + 1.5 × 하프타임 사건)
create or replace function hcap_half(p_need int, p_x int) returns float8 language sql immutable as $$
  select (case greatest(-3, least(6, p_need)) when -3 then array[0.928,0.940,0.946,0.950,0.961,0.969,0.965,0.974,0.979,0.984,0.988,0.992,0.994,0.996,0.998,0.998,0.999,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000] when -2 then array[0.832,0.854,0.868,0.878,0.901,0.920,0.913,0.931,0.945,0.957,0.968,0.977,0.982,0.988,0.992,0.994,0.997,0.998,0.999,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000] when -1 then array[0.653,0.701,0.729,0.747,0.790,0.820,0.812,0.842,0.874,0.899,0.922,0.940,0.953,0.967,0.978,0.984,0.990,0.993,0.996,0.998,0.999,0.999,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000] when 0 then array[0.421,0.478,0.515,0.545,0.607,0.655,0.643,0.690,0.737,0.780,0.819,0.856,0.880,0.908,0.931,0.947,0.962,0.973,0.980,0.986,0.990,0.993,0.995,0.997,0.997,0.998,0.998,0.998,0.999,0.999,0.999] when 1 then array[0.183,0.227,0.270,0.291,0.353,0.397,0.388,0.438,0.492,0.538,0.586,0.633,0.666,0.705,0.740,0.766,0.791,0.808,0.823,0.835,0.842,0.849,0.854,0.857,0.861,0.862,0.862,0.859,0.861,0.862,0.860] when 2 then array[0.079,0.106,0.129,0.144,0.182,0.212,0.208,0.242,0.279,0.312,0.351,0.387,0.414,0.448,0.476,0.500,0.521,0.538,0.553,0.563,0.572,0.579,0.584,0.587,0.588,0.591,0.589,0.584,0.590,0.595,0.588] when 3 then array[0.035,0.045,0.055,0.063,0.083,0.099,0.096,0.116,0.135,0.154,0.175,0.196,0.212,0.231,0.248,0.263,0.277,0.286,0.296,0.303,0.309,0.313,0.315,0.319,0.318,0.319,0.321,0.320,0.323,0.325,0.324] when 4 then array[0.011,0.017,0.020,0.024,0.034,0.040,0.038,0.046,0.055,0.063,0.074,0.083,0.090,0.098,0.107,0.114,0.120,0.124,0.129,0.133,0.136,0.137,0.139,0.140,0.141,0.142,0.142,0.143,0.145,0.144,0.143] when 5 then array[0.003,0.006,0.006,0.008,0.011,0.014,0.013,0.016,0.019,0.023,0.026,0.029,0.032,0.036,0.039,0.041,0.044,0.046,0.048,0.049,0.050,0.051,0.051,0.051,0.052,0.052,0.052,0.054,0.055,0.052,0.052] when 6 then array[0.001,0.002,0.002,0.002,0.003,0.004,0.004,0.005,0.006,0.007,0.008,0.009,0.010,0.011,0.012,0.012,0.013,0.015,0.014,0.015,0.015,0.016,0.016,0.016,0.017,0.016,0.016,0.019,0.017,0.016,0.016] end)[least(24, greatest(-6, p_x)) + 7]::float8;
$$;

create or replace function matches_hcap() returns trigger
language plpgsql security definer set search_path = public as $$
declare dn int;
begin
  dn := (select name_value from country_power where code = new.home) - (select name_value from country_power where code = new.away);
  new.hcap := case when abs(dn) < 5 then 0 when abs(dn) < 9 then 2 when abs(dn) < 13 then 3 else 4 end;
  new.hcap_team := case when new.hcap > 0 then (case when dn > 0 then new.home else new.away end) end;
  return new;
end $$;
revoke execute on function matches_hcap() from public, anon, authenticated;
drop trigger if exists matches_hcap on matches;
create trigger matches_hcap before insert on matches for each row execute function matches_hcap();

-- 홈 팀 배팅이 맞을 확률 (핸디캡 없으면 052 공식 그대로)
create or replace function match_p(p_home text, p_away text, p_hcap int, p_hteam text, p_half boolean, p_lead int, p_adj numeric)
returns float8 language plpgsql stable set search_path = public as $$
declare
  dn numeric := (select name_value from country_power where code = p_home) - (select name_value from country_power where code = p_away);
  s int;
  p float8;
begin
  if p_hcap = 0 then
    return case when p_half then 1 / (1 + power(10, -(dn + 10 * p_lead + 1.5 * p_adj) / 11.0))
                else 1 / (1 + power(10, -dn / 8.0)) end;
  end if;
  s := case when p_hteam = p_home then 1 else -1 end; -- 강팀 쪽에서 본다
  p := case when p_half then hcap_half(p_hcap - s * p_lead, round(abs(dn) + 1.5 * s * p_adj)::int)
            else hcap_pre(p_hcap, abs(dn)::int) end;
  return case when s = 1 then p else 1 - p end;
end $$;

-- 확률 → 배당 (전반 전 배팅 쏠림 반영, 1.1~10배)
create or replace function odds_p(p float8, ch numeric, ca numeric, out home numeric, out away numeric)
language plpgsql immutable as $$
begin
  p := (p * 15 + ch) / (15 + ch + ca);
  p := least(0.99, greatest(0.01, p));
  home := least(10.0, greatest(1.1, round((1 / p)::numeric, 1)));
  away := least(10.0, greatest(1.1, round((1 / (1 - p))::numeric, 1)));
end $$;

create or replace function pool_odds(p_room uuid, p_stage text, p_slot int, out home numeric, out away numeric)
language plpgsql stable security definer set search_path = public as $$
declare
  m matches;
  ch numeric; ca numeric;
begin
  select * into m from matches where room_id = p_room and stage = p_stage and slot = p_slot;
  select coalesce(sum(chips) filter (where pick = m.home), 0), coalesce(sum(chips) filter (where pick = m.away), 0)
  into ch, ca from bets where room_id = p_room and stage = p_stage and slot = p_slot and bet_window = 'pre';
  select o.home, o.away into home, away from odds_p(match_p(m.home, m.away, m.hcap, m.hcap_team, false, 0, 0), ch, ca) o;
end $$;
revoke execute on function pool_odds(uuid, text, int) from public, anon, authenticated;

create or replace function matches_half_odds() returns trigger
language plpgsql security definer set search_path = public as $$
declare
  ch numeric; ca numeric;
  adj numeric := 0;
  o record;
begin
  if new.h1_home is not null and old.h1_home is null then
    select coalesce(sum(chips) filter (where pick = new.home), 0), coalesce(sum(chips) filter (where pick = new.away), 0)
    into ch, ca from bets where room_id = new.room_id and stage = new.stage and slot = new.slot and bet_window = 'pre';
    if new.half_event is not null then
      adj := case when new.half_event = 'red' then 4 else 2 end * case when new.half_event_team = new.home then -1 else 1 end;
    end if;
    select * into o from odds_p(match_p(new.home, new.away, new.hcap, new.hcap_team, true, new.h1_home - new.h1_away, adj), ch, ca);
    new.half_home_odds := o.home;
    new.half_away_odds := o.away;
  end if;
  return new;
end $$;

-- 정산: 핸디캡 경기는 골 차로 적중을 다시 정하고, 하프타임 배팅은 하프타임 배당으로 (052 트리거를 넓힌다)
create or replace function bets_half_payout() returns trigger
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ok boolean;
  fm int;
begin
  if old.payout is null and new.payout is not null then
    select * into m from matches where room_id = new.room_id and stage = new.stage and slot = new.slot;
    if m.winner is null or m.ft_home is null then return new; end if;
    if m.hcap > 0 then
      fm := case when m.hcap_team = m.home then m.ft_home - m.ft_away else m.ft_away - m.ft_home end;
      ok := (new.pick = m.hcap_team) = (fm >= m.hcap);
    else
      ok := new.pick = m.winner;
    end if;
    new.payout := case
      when not ok then 0
      when new.bet_window = 'half' and m.half_home_odds is not null
        then new.chips * case when new.pick = m.home then m.half_home_odds else m.half_away_odds end
      else new.chips * case when new.pick = m.home then m.final_home_odds else m.final_away_odds end end;
  end if;
  return new;
end $$;

-- 봇 배팅: 핸디캡 경기는 자기가 아는 실력(bot_est)으로 핸디캡을 넘길지 따져서 강팀·약팀을 고른다
create or replace function bets_bot_hcap() returns trigger
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  dog text;
  d numeric;
  lead int;
  adj int := 0;
  p float8;
begin
  if to_regclass('pg_temp.bot_est') is null
     or not exists (select 1 from room_bots where room_id = new.room_id and user_id = new.user_id) then
    return new;
  end if;
  select * into m from matches where room_id = new.room_id and stage = new.stage and slot = new.slot;
  if m.hcap = 0 or m.hcap_team is null then return new; end if;
  dog := case when m.hcap_team = m.home then m.away else m.home end;
  d := (select est from pg_temp.bot_est where code = m.hcap_team) - (select est from pg_temp.bot_est where code = dog);
  if d is null then return new; end if;
  if new.bet_window = 'half' and m.h1_home is not null then
    lead := case when m.hcap_team = m.home then m.h1_home - m.h1_away else m.h1_away - m.h1_home end;
    if m.half_event is not null then
      adj := case when m.half_event = 'red' then 4 else 2 end * case when m.half_event_team = m.hcap_team then -1 else 1 end;
    end if;
    p := hcap_half(m.hcap - lead, round(d + 1.5 * adj)::int);
  else
    p := hcap_pre(m.hcap, round(d)::int);
  end if;
  new.pick := case when p >= 0.5 then m.hcap_team else dog end;
  return new;
end $$;
revoke execute on function bets_bot_hcap() from public, anon, authenticated;
drop trigger if exists bets_bot_hcap on bets;
create trigger bets_bot_hcap before insert on bets for each row execute function bets_bot_hcap();

-- 2) 핸디캡 정보 카드 ------------------------------------------------------
insert into cards (id, grade, title, body)
select format('B%s', i), 'B', case when i <= 57 then '골 수 퀴즈' else '핸디캡 퀴즈' end, '' from generate_series(55, 60) i
on conflict (id) do update set title = excluded.title;

-- 3) 카드 문장 ------------------------------------------------------------
create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  rnd int;
  sname text;
  t text;
  k int;
  v_cont text;
  nm int;
  nx int;
begin
  if not ((g = 'A' and n >= 57) or (g = 'B' and n >= 37)) then return card_text_053(p_room, p_card); end if;

  if g = 'B' and n >= 55 then -- 골 수·핸디캡 퀴즈: 이번 라운드 경기의 실제 실력 차이로 예상 골 수·골 차를 계산한다
    create temp table if not exists hc_m (lbl text, home text, away text, hcap int, eg numeric, em numeric) on commit drop;
    delete from hc_m where true;
    insert into hc_m
    select case mt.stage when '3P' then '3위전' when 'F' then '결승'
                else (case mt.stage when 'R32' then '32강' when 'R16' then '16강' when 'QF' then '8강' else '4강' end) || ' ' || mt.slot || '경기' end,
           mt.home, mt.away, mt.hcap,
           -- 예상 골 수 (두 팀 합) · 예상 골 차 (핸디캡 경기는 강팀 쪽에서 본 값)
           2 * (least(2, 0.6 * exp(x.dt / 4.0)) + least(2, 0.6 * exp(-x.dt / 4.0))),
           2 * (least(2, 0.6 * exp(x.dt / 4.0)) - least(2, 0.6 * exp(-x.dt / 4.0)))
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    cross join lateral (select case when mt.hcap_team = mt.away then w.strength - h.strength else h.strength - w.strength end as dt) x
    where mt.room_id = p_room and mt.game_round = (select round from rooms where id = p_room);
    select count(*) filter (where hcap > 0), count(*) into k, nm from hc_m;
    if nm = 0 then return '이번 라운드 경기가 아직 정해지지 않았습니다.'; end if;
    if n >= 58 and k >= 2 then
      select count(*) filter (where em >= hcap - 0.5) into nx from hc_m where hcap > 0;
      return format('이번 라운드 핸디캡 경기 %s개 중 강팀이 핸디캡 골 차 이상으로 이길 것 같은 경기는 %s', k,
                    case nx when 0 then '없습니다' else nx || '개입니다' end);
    end if;
    if n >= 58 and k = 0 and nm >= 2 then
      select count(*) filter (where abs(em) >= 1.5) into nx from hc_m;
      return format('이번 라운드에는 핸디캡 경기가 없습니다. 대신: %s경기 중 한 팀이 2골 차 이상으로 이길 것 같은 경기는 %s', nm,
                    case nx when 0 then '없습니다' else nx || '개입니다' end);
    end if;
    -- 골 수 (핸디캡 퀴즈인데 핸디캡 경기가 1개뿐이면 답이 그대로 보이므로 이것으로). 핸디캡 경기를 먼저 고른다
    select format('[%s] %s vs %s: %s', lbl, home, away,
                  case when eg >= 3.2 then '골이 많이 나는 경기가 될 것 같습니다 (두 팀 합쳐 3골 이상 예상)'
                       when eg <= 2.6 then '골이 적은 팽팽한 경기가 될 것 같습니다 (두 팀 합쳐 2골 안팎 예상)'
                       else '골이 보통으로 나는 경기가 될 것 같습니다 (두 팀 합쳐 2~3골 예상)' end)
    into t from hc_m order by (hcap > 0) desc, random() limit 1;
    return t;
  end if;

  -- 이번 라운드 경기 (+ 3위전 라운드면 결승 대진). 승리 예상 팀(실력이 높은 쪽)과 FIFA 랭킹·대륙. 완전 박빙은 뺀다
  create temp table if not exists calc_m (slot int, stage text, lbl text, home text, away text, win text, rk int, cont text) on commit drop;
  delete from calc_m where true;
  select round into rnd from rooms where id = p_room;
  with m as (
    select mt.slot, mt.stage, mt.home, mt.away from matches mt where mt.room_id = p_room and mt.game_round = rnd
    union all
    select 1, 'F', a.winner, b.winner from matches a join matches b on b.room_id = a.room_id and b.stage = 'SF' and b.slot = 2
    where a.room_id = p_room and a.stage = 'SF' and a.slot = 1 and rnd = 9 and a.winner is not null and b.winner is not null
  )
  insert into calc_m
  select m.slot, m.stage, null, m.home, m.away, case when h.strength > w.strength then m.home else m.away end, ci.fifa_rank, ci.continent
  from m join room_strength(p_room) h on h.code = m.home join room_strength(p_room) w on w.code = m.away
  join country_info ci on ci.code = case when h.strength > w.strength then m.home else m.away end
  where h.strength <> w.strength and ci.fifa_rank is not null;

  select count(*) into k from calc_m;
  if k < 2 then
    -- 경기가 1개뿐이면 (결승, 박빙) 계산할 거리가 없으므로 승부 예측
    select verdict(home, away, d) into t from round_matches(p_room) order by abs(d) desc limit 1;
    return coalesce('승부 예측: ' || t, '이번 라운드 경기가 아직 정해지지 않았습니다.');
  end if;
  select case min(stage) filter (where stage not in ('3P', 'F')) when 'R32' then '32강' when 'R16' then '16강' when 'QF' then '8강'
                         when 'SF' then '4강' end into sname from calc_m;
  update calc_m set lbl = case stage when '3P' then '3위전' when 'F' then '결승' else sname || ' ' || slot || '경기' end where true;

  -- 대륙별 합: 그 대륙 팀이 2경기 이상에 나오는 대륙만
  select c into v_cont from (
    select ci.continent as c from calc_m join country_info ci on ci.code in (calc_m.home, calc_m.away)
    group by ci.continent having count(distinct calc_m.stage || calc_m.slot) >= 2
  ) x order by random() limit 1;

  if k >= 3 and g = 'A' then -- 세 경기 승리 팀 랭킹 합
    select format('%s %s경기 승리 예상 팀의 FIFA 랭킹 합은 %s입니다', sname, string_agg(slot::text, '·' order by slot), sum(rk))
    into t from (select * from calc_m order by random() limit 3) x;
    return t;
  end if;

  if g = 'B' and n <= 42 then -- 두 경기 랭킹 차이 (5 단위 범위)
    select format('%s 승리 예상 팀과 %s 승리 예상 팀의 FIFA 랭킹 차이는 %s 이상 %s 미만입니다',
                  (array_agg(lbl order by stage, slot))[1], (array_agg(lbl order by stage, slot))[2], (max(rk) - min(rk)) / 5 * 5, (max(rk) - min(rk)) / 5 * 5 + 5)
    into t from (select * from calc_m order by random() limit 2) x;
    return t;
  end if;

  if k >= 3 and g = 'B' and n <= 48 then -- 홀짝
    select count(*) filter (where rk % 2 = 0) into n from calc_m;
    return format('이번 라운드 승리 예상 팀(완전 박빙 경기 제외 %s팀) 중 FIFA 랭킹이 짝수인 팀은 %s', k,
                  case n when 0 then '없습니다' else n || '팀입니다' end);
  end if;

  if k >= 3 and g = 'B' and v_cont is not null then -- 대륙별 랭킹 합
    select coalesce(sum(rk), 0), count(*) into n, k from calc_m where calc_m.cont = v_cont;
    return case when k = 0 then format('이번 라운드 승리 예상 팀 중 %s 국가는 없습니다', v_cont)
                else format('이번 라운드 승리 예상 팀 중 %s 국가들의 FIFA 랭킹 합은 %s입니다', v_cont, n) end;
  end if;

  -- 경기가 2개뿐이거나 고를 대륙이 없으면: 두 경기 승리 예상 팀의 랭킹 합
  select format('%s 승리 예상 팀과 %s 승리 예상 팀의 FIFA 랭킹 합은 %s입니다', (array_agg(lbl order by stage, slot))[1], (array_agg(lbl order by stage, slot))[2], sum(rk))
  into t from (select * from calc_m order by random() limit 2) x;
  return t;
end $$;
revoke execute on function card_text(uuid, text) from public, anon, authenticated;

commit;
