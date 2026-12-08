-- 골 수 상한: 한 팀이 한 하프에 최대 3골 (한 경기 최대 6골)
--   예전에는 실력 차이가 크면 10:0, 7:1 같은 점수가 나왔다 (시뮬레이션: 한 팀 7골 이상 경기 9%).
--   승패 확률은 그대로(강팀 승률 87.3% → 87.3%), 7골 이상 경기 0%, 경기당 평균 골 3.8 → 3.5.
--   핸디캡 확률표(056)도 상한을 넣어 다시 계산한다 (4골 핸디캡을 넘길 확률 55% → 51%).
--   play_half 는 033 과 같고 골 두 줄만 바뀐다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.
begin;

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
    select cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) into ph
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.home;
    select cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) into pa
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.away;
    -- 후반: 하프타임 사건이 있으면 그 팀 전력이 떨어진다 (퇴장 -4, 부상 교체 -2)
    if p_half = 2 and m.half_event is not null then
      if m.half_event_team = m.home then ph := ph - case when m.half_event = 'red' then 4 else 2 end;
      else pa := pa - case when m.half_event = 'red' then 4 else 2 end; end if;
    end if;
    -- 한 하프 평균 0.6골, 전력 차이 4마다 기대 골 약 2.7배, 한 하프 최대 평균 2골 (033: 정보가 더 잘 맞게)
    -- (정보 56%: 시뮬레이션 4만 번에서 전력 1위 팀 우승 확률 약 56%)
    -- 한 팀이 한 하프에 넣는 골은 최대 3골 (057: 10:0 같은 비현실적인 점수 방지)
    gh := least(3, poisson(least(2.0, 0.6 * exp((ph - pa) / 4.0))));
    ga := least(3, poisson(least(2.0, 0.6 * exp((pa - ph) / 4.0))));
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
        if random() < 1 / (1 + power(10, (pa - ph) / 5.0)) then gh := gh + 1; else ga := ga + 1; end if;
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

create or replace function hcap_pre(p_k int, p_x int) returns float8 language sql immutable as $$
  select (case p_k when 2 then array[0.331,0.385,0.442,0.498,0.557,0.612,0.661,0.707,0.748,0.782,0.812,0.836,0.856,0.869,0.881,0.891,0.896,0.899,0.902,0.903,0.904] when 3 then array[0.228,0.273,0.318,0.365,0.416,0.464,0.509,0.551,0.588,0.624,0.656,0.678,0.699,0.713,0.727,0.737,0.745,0.750,0.752,0.755,0.756] else array[0.135,0.163,0.193,0.226,0.260,0.295,0.327,0.358,0.385,0.413,0.437,0.454,0.474,0.483,0.496,0.504,0.511,0.517,0.518,0.522,0.520] end)[least(20, greatest(0, p_x)) + 1]::float8;
$$;
create or replace function hcap_half(p_need int, p_x int) returns float8 language sql immutable as $$
  select (case greatest(-3, least(6, p_need)) when -3 then array[1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000] when -2 then array[0.838,0.861,0.875,0.885,0.906,0.924,0.918,0.935,0.948,0.960,0.970,0.978,0.984,0.989,0.993,0.995,0.997,0.998,0.999,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000] when -1 then array[0.654,0.702,0.729,0.748,0.791,0.821,0.813,0.843,0.875,0.899,0.922,0.941,0.954,0.967,0.978,0.984,0.990,0.994,0.996,0.998,0.999,0.999,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000,1.000] when 0 then array[0.421,0.478,0.515,0.545,0.607,0.655,0.643,0.690,0.737,0.780,0.819,0.856,0.880,0.908,0.931,0.947,0.962,0.973,0.980,0.986,0.990,0.993,0.995,0.997,0.997,0.998,0.998,0.998,0.999,0.999,0.999] when 1 then array[0.183,0.226,0.270,0.291,0.353,0.397,0.388,0.438,0.492,0.538,0.586,0.633,0.666,0.705,0.740,0.766,0.791,0.808,0.823,0.835,0.842,0.849,0.854,0.857,0.861,0.862,0.862,0.859,0.861,0.862,0.860] when 2 then array[0.079,0.106,0.129,0.143,0.181,0.211,0.207,0.241,0.279,0.311,0.350,0.387,0.413,0.447,0.475,0.500,0.521,0.538,0.553,0.562,0.572,0.579,0.584,0.587,0.588,0.591,0.589,0.584,0.590,0.595,0.588] when 3 then array[0.032,0.041,0.052,0.061,0.079,0.093,0.091,0.110,0.128,0.147,0.168,0.188,0.205,0.223,0.240,0.256,0.270,0.279,0.290,0.298,0.304,0.309,0.312,0.316,0.316,0.318,0.319,0.318,0.322,0.324,0.324] when 4 then array[0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000] when 5 then array[0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000] when 6 then array[0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000,0.000] end)[least(24, greatest(-6, p_x)) + 7]::float8;
$$;

commit;
