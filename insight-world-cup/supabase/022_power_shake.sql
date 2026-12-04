-- 판마다 기본 전력도 -3~+3 흔들기 (명성만 믿으면 틀릴 수 있게). 정보대로 될 확률은 약 57% 유지 (시뮬레이션 1.5만 번)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (021 다음, 한 번만 실행)

alter table room_condition add column if not exists base_shift int not null default 0;

-- 실제 전력 = 기본 전력 + 흔들기 + 컨디션 + 팀 소식
create or replace function room_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  select cp.code, cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0), coalesce(rc.condition, 0), cp.name_value,
         is_alive(p_room, cp.code),
         (row_number() over (order by cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) desc, cp.code))::int
  from country_power cp
  left join room_condition rc on rc.room_id = p_room and rc.code = cp.code;
$$;
revoke execute on function room_strength(uuid) from public, anon, authenticated;

-- 게임 시작: 020 그대로 + 흔들기 값 정하기
create or replace function start_game(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  p record;
begin
  update rooms set phase = 'playing', round = 1, stage = 'pre', deadline = now() + interval '5 minutes'
  where id = p_room and gm_id = auth.uid() and phase = 'lobby'
    and (select count(*) from room_players where room_id = p_room) >= 6;
  if not found then raise exception '게임을 시작할 수 없습니다. (게임마스터만, 플레이어 6명 이상)'; end if;

  -- 기본 전력 흔들기(-3~+3, 판마다 새로) + 컨디션(-5~+5)
  insert into room_condition (room_id, code, condition, base_shift)
  select p_room, code, floor(random() * 11)::int - 5, floor(random() * 7)::int - 3 from country_power;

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

-- 경기 진행: 020 그대로 + 흔들기 반영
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

-- 게임마스터 순위표: 021 그대로 + 흔들린 기본 전력 표시
create or replace function gm_strength(p_room uuid)
returns table (rnk int, code text, power int, cond int, news text, strength int, alive boolean)
language plpgsql security definer set search_path = public as $$
begin
  if not exists (select 1 from rooms where id = p_room and gm_id = auth.uid()) then
    raise exception '게임마스터만 볼 수 있습니다.';
  end if;
  return query
  select s.rnk, s.code, cp.power + coalesce(rc.base_shift, 0), s.cond, rc.news, s.strength, s.alive
  from room_strength(p_room) s
  join country_power cp on cp.code = s.code
  left join room_condition rc on rc.room_id = p_room and rc.code = s.code
  order by s.rnk;
end $$;
