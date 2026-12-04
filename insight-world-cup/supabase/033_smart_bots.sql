-- 똑똑한 가상 플레이어(🤖) + 정보가 더 잘 맞게
--   1) 게임마스터 누구나 대기실에서 "🤖 부족한 인원 채우기": 게임마스터도 플레이어('게임마스터')로 들어가고,
--      6명이 될 때까지만 🤖 가상 플레이어를 넣는다. 🤖는 배팅 시간이 시작될 때마다 서버에서 스스로
--      카드를 사고(전반 전, A·B 라운드당 최대 1장), 배팅하고, 우승·3위를 예측한다 (4강 전에 탈락한 예측은 바꾼다)
--   2) 경기 결과가 실제 전력을 더 따르게: "조금 우세" 팀 승률 약 75% → 85%, 전력 1위 우승 32강 56% → 66%, 16강 64% → 72%
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (032 다음, 한 번만 실행)

-- 이 방의 🤖 가상 플레이어와 성향
create table if not exists room_bots (
  room_id uuid not null references rooms (id) on delete cascade,
  user_id uuid not null,
  style text not null check (style in ('정보파', '균형파', '배팅파', '소극파')),
  primary key (room_id, user_id)
);
alter table room_bots enable row level security; -- 정책 없음: 앱에서 직접 못 읽는다
revoke all on room_bots from anon, authenticated;

-- 인원 채우기 (게임마스터 누구나, 대기실에서)
drop function if exists dev_fill(uuid);
create or replace function gm_fill(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  k int := 0;
  u uuid;
  styles text[] := array['정보파', '균형파', '배팅파', '소극파'];
begin
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '대기실에서만 채울 수 있습니다.'; end if;
  insert into room_players (room_id, user_id, nickname) values (p_room, auth.uid(), '게임마스터') on conflict do nothing;
  while (select count(*) from room_players where room_id = p_room) < 6 loop
    k := k + 1;
    u := gen_random_uuid();
    insert into room_players (room_id, user_id, nickname)
    values (p_room, u, '🤖봇' || k || '·' || styles[(k - 1) % 4 + 1]) on conflict do nothing;
    if found then insert into room_bots (room_id, user_id, style) values (p_room, u, styles[(k - 1) % 4 + 1]); end if;
    if k > 20 then exit; end if;
  end loop;
end $$;
revoke execute on function gm_fill(uuid) from public, anon;
grant execute on function gm_fill(uuid) to authenticated;

-- 🤖 카드 사기 (buy_card 규칙 그대로, 사람 대신 p_user)
create or replace function bot_buy(p_room uuid, p_user uuid, p_grade text) returns boolean
language plpgsql security definer set search_path = public as $$
declare
  price int := case p_grade when 'S' then 12 when 'A' then 6 else 3 end;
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
revoke execute on function bot_buy(uuid, uuid, text) from public, anon, authenticated;

-- 🤖가 보는 팀 실력: 명성 + (실제 전력 - 명성) × 정보량(카드 1장당 25%, 최대 80%) ± 2
create or replace function bot_view(p_room uuid, p_user uuid)
returns table (code text, est numeric, alive boolean)
language sql volatile security definer set search_path = public as $$
  select s.code,
         s.name_value + (s.strength - s.name_value)
           * least(0.8, 0.25 * (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = p_user))
           + random() * 4 - 2,
         s.alive
  from room_strength(p_room) s;
$$;
revoke execute on function bot_view(uuid, uuid) from public, anon, authenticated;

-- 🤖 한 번 움직이기: 배팅 시간이 시작될 때 (rooms 트리거가 부른다)
create or replace function bots_act(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  b record;
  ch numeric;
  want int; got int; g text;
  reserve int; bet int; amt int; n int; k int;
  picks text[]; stages text[]; slots int[]; cnt int[];
  free_last int;
  pr predictions;
  nc text; nt text; cost int;
begin
  select * into r from rooms where id = p_room;
  if r.phase <> 'playing' or r.stage not in ('pre', 'half') then return; end if;
  free_last := case when array_length(r.teams, 1) = 16 then 5 else 4 end;
  create temp table if not exists bot_est (code text primary key, est numeric, alive boolean) on commit drop;

  -- 대기실에서 내보낸 🤖는 빠지도록 명단에 있는 🤖만
  for b in select rb.user_id, rb.style from room_bots rb
           join room_players rp on rp.room_id = rb.room_id and rp.user_id = rb.user_id where rb.room_id = p_room loop
    -- 이번 배팅 시간에 이미 움직였으면 건너뛴다
    continue when exists (select 1 from bets where room_id = p_room and user_id = b.user_id
                          and game_round = r.round and bet_window = r.stage);
    delete from bot_est where true; -- Supabase는 조건 없는 delete를 막는다

    -- 1) 카드: 전반 전에만, A·B만 (S와 넉넉한 재고는 사람 몫). 정보파 라운드마다 1장(15칩 남김), 균형파 홀수 라운드에 1장(25칩 남김)
    want := case when b.style = '정보파' or (b.style = '균형파' and r.round % 2 = 1) then 1 else 0 end;
    reserve := case b.style when '정보파' then 15 else 25 end;
    got := 0;
    if r.stage = 'pre' then
      foreach g in array array['A', 'B'] loop
        exit when got >= want;
        select chips into ch from player_chips where room_id = p_room and user_id = b.user_id;
        if ch - (case g when 'A' then 6 else 3 end) >= reserve and bot_buy(p_room, b.user_id, g) then
          got := got + 1;
        end if;
      end loop;
    end if;
    insert into bot_est select * from bot_view(p_room, b.user_id);

    -- 2) 배팅: 가장 확신하는 경기부터 1칩씩 (정보파·배팅파 3칩, 균형파 2칩, 소극파 1칩)
    select chips into ch from player_chips where room_id = p_room and user_id = b.user_id;
    bet := case b.style when '균형파' then 2 when '소극파' then 1 else 3 end;
    amt := least(bet, floor(ch)::int);
    select array_agg(x.pick order by abs(x.d) desc), array_agg(x.stage order by abs(x.d) desc), array_agg(x.slot order by abs(x.d) desc)
    into picks, stages, slots
    from (
      select mt.stage, mt.slot,
             case when d0.d >= 0 then mt.home else mt.away end as pick, d0.d
      from matches mt
      cross join lateral (
        select (select est from bot_est where code = mt.home) - (select est from bot_est where code = mt.away)
               + case when r.stage = 'half' then 2.5 * coalesce(mt.h1_home - mt.h1_away, 0)
                      + case when mt.half_event is null then 0 when mt.half_event_team = mt.home then -3 else 3 end
                 else 0 end as d
      ) d0
      where mt.room_id = p_room and mt.game_round = r.round
    ) x;
    n := coalesce(array_length(picks, 1), 0);
    if n > 0 and amt > 0 then
      cnt := array_fill(0, array[n]);
      for k in 0..amt - 1 loop cnt[k % n + 1] := cnt[k % n + 1] + 1; end loop;
      for k in 1..n loop
        continue when cnt[k] = 0;
        insert into bets (room_id, user_id, stage, slot, game_round, bet_window, pick, chips)
        values (p_room, b.user_id, stages[k], slots[k], r.round, r.stage, picks[k], cnt[k]);
      end loop;
      update player_chips set chips = chips - amt where room_id = p_room and user_id = b.user_id;
    end if;

    -- 3) 예측: 처음 무료 기간에 한 번 (소극파는 70%만). 4강 전반 전에 탈락한 항목만 바꾼다 (항목당 3칩)
    select * into pr from predictions where room_id = p_room and user_id = b.user_id;
    if r.stage = 'pre' and r.round <= free_last and pr.user_id is null and (b.style <> '소극파' or random() < 0.7) then
      select code into nc from bot_est where alive order by est desc limit 1;
      select code into nt from bot_est where alive and code <> nc order by est desc limit 1;
      insert into predictions (room_id, user_id, champion, third, champion_early, third_early)
      values (p_room, b.user_id, nc, nt, true, true);
    elsif r.stage = 'pre' and r.round = 8 and pr.user_id is not null
          and (not is_alive(p_room, pr.champion) or not is_alive(p_room, pr.third)) then
      nc := pr.champion; nt := pr.third;
      if not is_alive(p_room, nc) then
        select code into nc from bot_est where alive and code <> nt order by est desc limit 1;
      end if;
      if not is_alive(p_room, nt) then -- 3위는 4강에서 지는 팀: 내 우승 후보의 4강 상대
        select case when mt.home = nc then mt.away else mt.home end into nt
        from matches mt where mt.room_id = p_room and mt.game_round = 8 and nc in (mt.home, mt.away);
      end if;
      cost := (case when nc <> pr.champion then 3 else 0 end) + (case when nt <> pr.third then 3 else 0 end);
      select chips into ch from player_chips where room_id = p_room and user_id = b.user_id;
      if nt is not null and nc <> nt and ch >= cost then
        update predictions set champion = nc, third = nt,
               champion_early = champion_early and nc = pr.champion, third_early = third_early and nt = pr.third, updated_at = now()
        where room_id = p_room and user_id = b.user_id;
        update player_chips set chips = chips - cost where room_id = p_room and user_id = b.user_id;
        insert into penalties (room_id, user_id, game_round, reason, amount)
        values (p_room, b.user_id, r.round, '예측 변경 (항목당 3칩)', cost);
      end if;
    end if;
  end loop;
end $$;
revoke execute on function bots_act(uuid) from public, anon, authenticated;

-- 배팅 시간(전반 전·하프타임)이 시작되면 🤖가 움직인다.
--   지연 트리거: 경기 만들기·하프 진행이 모두 끝난 뒤(같은 작업의 마지막)에 실행된다
create or replace function rooms_bots_trigger() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if new.stage in ('pre', 'half') and (old.stage is distinct from new.stage or old.round is distinct from new.round)
     and exists (select 1 from room_bots where room_id = new.id) then
    perform bots_act(new.id);
  end if;
  return null;
end $$;
revoke execute on function rooms_bots_trigger() from public, anon, authenticated;
drop trigger if exists rooms_bots on rooms;
create constraint trigger rooms_bots after update on rooms
  deferrable initially deferred for each row execute function rooms_bots_trigger();

-- 경기 진행: 022 그대로 + 전력이 결과에 더 크게 반영 (전력 차이 5.7 → 4, 최대 1.5골 → 2골, 결승골 8 → 5)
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
    gh := poisson(least(2.0, 0.6 * exp((ph - pa) / 4.0)));
    ga := poisson(least(2.0, 0.6 * exp((pa - ph) / 4.0)));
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
