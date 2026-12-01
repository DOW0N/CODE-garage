-- 5단계: 배팅 (승리팀에 걸기, 배팅 기회마다 최대 3칩, 맞히면 임시로 2배)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (008 다음, 한 번만 실행)

create table bets (
  id bigint generated always as identity primary key,
  room_id uuid not null references rooms (id) on delete cascade,
  user_id uuid not null,
  stage text not null, -- 경기 (matches 의 stage + slot)
  slot int not null,
  game_round int not null,
  bet_window text not null check (bet_window in ('pre', 'half')), -- 전반 전 / 하프타임
  pick text not null, -- 이길 것 같은 국가 코드
  chips int not null check (chips between 1 and 3),
  payout int, -- 경기가 끝나면 받은 칩 (틀리면 0). 끝나기 전에는 null
  created_at timestamptz not null default now(),
  foreign key (room_id, stage, slot) references matches (room_id, stage, slot) on delete cascade
);
create index bets_match on bets (room_id, stage, slot);

-- 보안: 내 배팅만 읽기. 누가 어디에 걸었는지는 다른 사람에게 보이지 않는다. 직접 쓰기는 막는다.
alter table bets enable row level security;
create policy "내 배팅만 읽기" on bets for select using (user_id = auth.uid());
grant select on bets to authenticated;

-- 배팅하기: 지금 배팅 시간인 경기에, 이번 배팅 기회의 합계 3칩까지
create function place_bet(p_room uuid, p_stage text, p_slot int, p_pick text, p_chips int) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  m matches;
  my_chips int;
  used int;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  -- for update: 배팅 시간이 끝나는 순간과 겹쳐도 경기가 시작된 뒤에는 걸리지 않도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found or r.stage not in ('pre', 'half') then raise exception '배팅 시간에만 걸 수 있습니다.'; end if;

  select * into m from matches where room_id = p_room and stage = p_stage and slot = p_slot;
  if not found or m.game_round <> r.round then raise exception '이번 라운드 경기에만 걸 수 있습니다.'; end if;
  if p_pick is distinct from m.home and p_pick is distinct from m.away then raise exception '이 경기의 팀을 골라 주세요.'; end if;
  if p_chips is null or p_chips < 1 or p_chips > 3 then raise exception '한 번에 1~3칩까지 걸 수 있습니다.'; end if;

  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 배팅할 수 있습니다.'; end if;
  if my_chips < p_chips then raise exception '칩이 부족합니다. (보유 %칩)', my_chips; end if;

  select coalesce(sum(chips), 0) into used from bets
  where room_id = p_room and user_id = auth.uid() and game_round = r.round and bet_window = r.stage;
  if used + p_chips > 3 then raise exception '이번 배팅 기회에는 3칩까지 걸 수 있습니다. (남은 %칩)', 3 - used; end if;

  update player_chips set chips = chips - p_chips where room_id = p_room and user_id = auth.uid();
  insert into bets (room_id, user_id, stage, slot, game_round, bet_window, pick, chips)
  values (p_room, auth.uid(), p_stage, p_slot, r.round, r.stage, p_pick, p_chips);
end $$;

-- 경기 진행 + 정산: 후반이 끝나 승자가 정해지면 맞힌 배팅에 2배를 돌려준다 (006 의 play_half 에 정산을 더함)
create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select power into ph from country_power where code = m.home;
    select power into pa from country_power where code = m.away;
    -- 한 하프 평균 0.6골, 전력 차이 17마다 기대 골이 약 2.7배 차이 (테스트용 수치)
    gh := poisson(0.6 * exp((ph - pa) / 17.0));
    ga := poisson(0.6 * exp((pa - ph) / 17.0));
    if p_half = 1 then
      update matches set h1_home = gh, h1_away = ga where room_id = p_room and stage = m.stage and slot = m.slot;
    else
      gh := gh + m.h1_home;
      ga := ga + m.h1_away;
      lg := gh = ga;
      if lg then
        -- 결승골을 넣을 팀: 전력 차이 10이면 강팀이 약 76%
        if random() < 1 / (1 + power(10, (pa - ph) / 20.0)) then gh := gh + 1; else ga := ga + 1; end if;
      end if;
      w := case when gh > ga then m.home else m.away end;
      update matches set ft_home = gh, ft_away = ga, late_goal = lg, winner = w
      where room_id = p_room and stage = m.stage and slot = m.slot;

      -- 정산: 맞히면 건 칩의 2배 (임시, 6단계에서 배당률로 바꾼다), 틀리면 0
      update bets set payout = case when pick = w then chips * 2 else 0 end
      where room_id = p_room and stage = m.stage and slot = m.slot;
      update player_chips pc set chips = pc.chips + s.total
      from (select user_id, sum(payout) as total from bets
            where room_id = p_room and stage = m.stage and slot = m.slot group by user_id) s
      where pc.room_id = p_room and pc.user_id = s.user_id;
    end if;
  end loop;
end $$;
revoke execute on function play_half(uuid, int, int) from public, anon, authenticated;
