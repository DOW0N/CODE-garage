-- 추가 기능: 게임마스터 도구(공지·일시정지·내보내기) · 같은 멤버로 다시 하기 · 이변(UPSET) · 엔딩 칭호
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (016 다음, 한 번만 실행)

alter table rooms
  add column if not exists notice text, -- 게임마스터 전체 공지
  add column if not exists paused_left interval, -- 일시정지 중이면 남은 시간
  add column if not exists next_room uuid; -- 같은 멤버로 다시 할 때 새 방
alter table matches add column if not exists upset boolean not null default false;

-- 게임마스터 확인
create or replace function assert_gm(p_room uuid) returns rooms
language plpgsql security definer set search_path = public as $$
declare r rooms;
begin
  select * into r from rooms where id = p_room for update;
  if not found or r.gm_id is distinct from auth.uid() then raise exception '게임마스터만 할 수 있습니다.'; end if;
  return r;
end $$;
revoke execute on function assert_gm(uuid) from public, anon, authenticated;

-- 전체 공지 (빈 글이면 공지 내리기)
create or replace function gm_notice(p_room uuid, p_text text) returns void
language plpgsql security definer set search_path = public as $$
begin
  perform assert_gm(p_room);
  if char_length(coalesce(p_text, '')) > 100 then raise exception '공지는 100자 이하로 입력해 주세요.'; end if;
  update rooms set notice = nullif(btrim(p_text), ''), rev = rev + 1 where id = p_room;
end $$;

-- 일시정지 / 다시 시작 (남은 시간을 보관했다가 되돌린다)
create or replace function gm_pause(p_room uuid, p_pause boolean) returns void
language plpgsql security definer set search_path = public as $$
declare r rooms;
begin
  r := assert_gm(p_room);
  if r.stage not in ('pre', 'half', 'result') then raise exception '경기 중에만 일시정지할 수 있습니다.'; end if;
  if p_pause and r.paused_left is null then
    update rooms set paused_left = greatest(r.deadline - now(), interval '0'), deadline = now() + interval '1 day', rev = rev + 1
    where id = p_room;
  elsif not p_pause and r.paused_left is not null then
    update rooms set deadline = now() + r.paused_left, paused_left = null, rev = rev + 1 where id = p_room;
  end if;
end $$;

-- 대기실에서 플레이어 내보내기
create or replace function gm_kick(p_room uuid, p_user uuid) returns void
language plpgsql security definer set search_path = public as $$
declare r rooms;
begin
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '게임 시작 전 대기실에서만 내보낼 수 있습니다.'; end if;
  delete from room_players where room_id = p_room and user_id = p_user;
end $$;

-- 같은 멤버로 다시 하기: 새 방을 만들고 같은 닉네임으로 모두 참가시킨다 (칩 30개로 새로 시작)
create or replace function gm_rematch(p_room uuid) returns uuid
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  c text;
  new_id uuid;
begin
  r := assert_gm(p_room);
  if r.stage <> 'done' then raise exception '대회가 끝난 뒤에만 다시 할 수 있습니다.'; end if;
  if r.next_room is not null then return r.next_room; end if;
  loop
    c := lpad(floor(random() * 1000000)::int::text, 6, '0');
    exit when not exists (select 1 from rooms where code = c);
  end loop;
  insert into rooms (code, gm_id) values (c, r.gm_id) returning id into new_id;
  insert into room_players (room_id, user_id, nickname)
  select new_id, user_id, nickname from room_players where room_id = p_room order by joined_at;
  update rooms set next_room = new_id, rev = rev + 1 where id = p_room;
  return new_id;
end $$;

-- 경기 진행: 016 규칙 그대로 + 일시정지 중에는 시간으로 넘어가지 않음 (바로 진행하면 일시정지 해제)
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
    if r.round + 1 = 5 then perform penalize_no_prediction(p_room); end if;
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


-- 경기 진행 + 정산: 012 규칙 그대로 + 이변 표시
create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
  o record;
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select cp.power + coalesce(rc.condition, 0) into ph
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.home;
    select cp.power + coalesce(rc.condition, 0) into pa
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.away;
    -- 한 하프 평균 0.6골, 전력 차이 17마다 기대 골이 약 2.7배 차이 (테스트용 수치)
    gh := poisson(0.6 * exp((ph - pa) / 17.0));
    ga := poisson(0.6 * exp((pa - ph) / 17.0));
    if p_half = 1 then
      -- 하프타임 배당 공개: 전반 전 배팅만 누적해서 계산하고, 하프타임 동안 고정한다
      select * into o from pool_odds(p_room, m.stage, m.slot);
      update matches set h1_home = gh, h1_away = ga, half_home_odds = o.home, half_away_odds = o.away
      where room_id = p_room and stage = m.stage and slot = m.slot;
    else
      gh := gh + m.h1_home;
      ga := ga + m.h1_away;
      lg := gh = ga;
      if lg then
        -- 결승골을 넣을 팀: 전력 차이 10이면 강팀이 약 76%
        if random() < 1 / (1 + power(10, (pa - ph) / 20.0)) then gh := gh + 1; else ga := ga + 1; end if;
      end if;
      w := case when gh > ga then m.home else m.away end;
      -- 최종 배당: 전반 전 + 하프타임 배팅을 모두 누적해서 계산한다 (승패와는 무관)
      select * into o from pool_odds(p_room, m.stage, m.slot);
      update matches
      set ft_home = gh, ft_away = ga, late_goal = lg, winner = w, final_home_odds = o.home, final_away_odds = o.away,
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


-- 엔딩 칭호 (대회가 끝난 뒤, 같은 방 사람에게 공개)
--   정보왕: 카드를 가장 많이 가진 사람 / 역배의 신: 가장 높은 최종 배당으로 적중한 사람
--   정보상인: 카드를 가장 많이 공유한 사람 / 승부사: 배팅에 칩을 가장 많이 건 사람
create or replace function final_titles(p_room uuid)
returns table (title text, nickname text, detail text)
language sql stable security definer set search_path = public as $$
  with ok as (select is_room_member(p_room) and (select stage from rooms where id = p_room) = 'done' as v),
  names as (select user_id, nickname from room_players where room_id = p_room),
  cards as (select owner_id as u, count(*) as n from room_cards where room_id = p_room group by owner_id),
  upsets as (
    select b.user_id as u, max(case when b.pick = m.home then m.final_home_odds else m.final_away_odds end) as best
    from bets b join matches m on m.room_id = b.room_id and m.stage = b.stage and m.slot = b.slot
    where b.room_id = p_room and b.pick = m.winner group by b.user_id),
  shares as (select sender_id as u, count(*) as n from messages where room_id = p_room and card_grade is not null group by sender_id),
  stakes as (select user_id as u, sum(chips) as n from bets where room_id = p_room group by user_id)
  select * from (
    (select '🕵️ 정보왕', n2.nickname, c.n || '장 수집' from cards c join names n2 on n2.user_id = c.u order by c.n desc limit 1)
    union all
    (select '🔄 역배의 신', n2.nickname, u2.best || '배 적중' from upsets u2 join names n2 on n2.user_id = u2.u where u2.best is not null order by u2.best desc limit 1)
    union all
    (select '🤝 정보상인', n2.nickname, s.n || '번 공유' from shares s join names n2 on n2.user_id = s.u order by s.n desc limit 1)
    union all
    (select '🎰 승부사', n2.nickname, st.n || '칩 배팅' from stakes st join names n2 on n2.user_id = st.u order by st.n desc limit 1)
  ) t
  where (select v from ok);
$$;
