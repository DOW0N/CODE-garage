-- 7단계: 최종 예측(우승국 + 3위) · 패널티 · 최종 순위
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (012 다음, 한 번만 실행)

-- 내 최종 예측 (대회가 끝나기 전까지는 본인만 볼 수 있다)
create table predictions (
  room_id uuid not null,
  user_id uuid not null,
  champion text not null,
  third text not null,
  updated_at timestamptz not null default now(),
  primary key (room_id, user_id),
  foreign key (room_id, user_id) references room_players (room_id, user_id) on delete cascade
);
alter table predictions enable row level security;
create policy "내 예측만 읽기" on predictions for select using (user_id = auth.uid());
grant select on predictions to authenticated;

-- 패널티 기록 (본인만 볼 수 있다)
create table penalties (
  id bigint generated always as identity primary key,
  room_id uuid not null references rooms (id) on delete cascade,
  user_id uuid not null,
  game_round int not null,
  reason text not null,
  amount numeric(5, 1) not null -- 실제로 빠진 칩
);
alter table penalties enable row level security;
create policy "내 패널티만 읽기" on penalties for select using (user_id = auth.uid());
grant select on penalties to authenticated;

-- 아직 탈락하지 않은 나라인지
create function is_alive(p_room uuid, p_code text) returns boolean
language sql stable security definer set search_path = public as $$
  select exists (select 1 from country_power where code = p_code)
     and not exists (select 1 from matches where room_id = p_room and winner is not null
                     and (home = p_code or away = p_code) and winner <> p_code);
$$;
revoke execute on function is_alive(uuid, text) from public, anon, authenticated;

-- 예측하기 / 바꾸기
--   1~4라운드(16강 시작 전): 무료, 몇 번이든 바꿀 수 있다
--   8라운드 전반 전(4강 시작 전): 바꾸는 항목당 5칩 (처음 예측하는 경우도 항목당 5칩). 4강에 남은 팀만 고를 수 있다
create function set_prediction(p_room uuid, p_champion text, p_third text) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  old predictions;
  cost int := 0;
  my_chips numeric;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  -- for update: 단계가 바뀌는 순간과 겹치지 않도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found then raise exception '방을 찾을 수 없습니다.'; end if;
  select chips into my_chips from player_chips where room_id = p_room and user_id = auth.uid() for update;
  if my_chips is null then raise exception '이 방의 플레이어만 예측할 수 있습니다.'; end if;
  if p_champion is null or p_third is null or p_champion = p_third then
    raise exception '우승국과 3위 국가를 서로 다르게 골라 주세요.';
  end if;
  if not is_alive(p_room, p_champion) or not is_alive(p_room, p_third) then
    raise exception '이미 탈락한 나라는 고를 수 없습니다.';
  end if;

  select * into old from predictions where room_id = p_room and user_id = auth.uid();

  if r.phase = 'playing' and r.round between 1 and 4 and r.stage in ('pre', 'half', 'result') then
    cost := 0;
  elsif r.round = 8 and r.stage = 'pre' then
    cost := (case when old.champion is distinct from p_champion then 5 else 0 end)
          + (case when old.third is distinct from p_third then 5 else 0 end);
    if my_chips < cost then raise exception '칩이 부족합니다. (필요 %칩, 보유 %칩)', cost, my_chips; end if;
    update player_chips set chips = chips - cost where room_id = p_room and user_id = auth.uid();
  else
    raise exception '지금은 예측할 수 없습니다. (16강 시작 전, 또는 4강 전반 전 배팅 시간에만)';
  end if;

  insert into predictions (room_id, user_id, champion, third) values (p_room, auth.uid(), p_champion, p_third)
  on conflict (room_id, user_id) do update set champion = excluded.champion, third = excluded.third, updated_at = now();
  if cost > 0 then
    insert into penalties (room_id, user_id, game_round, reason, amount)
    values (p_room, auth.uid(), r.round, '예측 변경 (항목당 5칩)', cost);
  end if;
end $$;

-- 배팅 시간이 끝날 때: 한 칩도 걸지 않은 플레이어 −1칩 (칩이 1 미만이면 패널티 없음)
create function penalize_no_bets(p_room uuid, p_round int, p_window text) returns void
language plpgsql security definer set search_path = public as $$
begin
  insert into penalties (room_id, user_id, game_round, reason, amount)
  select p_room, pc.user_id, p_round, case p_window when 'pre' then '배팅 불참 (전반 전)' else '배팅 불참 (하프타임)' end, 1
  from player_chips pc
  where pc.room_id = p_room and pc.chips >= 1
    and not exists (select 1 from bets b where b.room_id = p_room and b.user_id = pc.user_id
                    and b.game_round = p_round and b.bet_window = p_window);
  update player_chips pc set chips = chips - 1
  from penalties pe
  where pe.room_id = p_room and pe.user_id = pc.user_id and pc.room_id = p_room
    and pe.game_round = p_round and pe.reason = case p_window when 'pre' then '배팅 불참 (전반 전)' else '배팅 불참 (하프타임)' end;
end $$;
revoke execute on function penalize_no_bets(uuid, int, text) from public, anon, authenticated;

-- 16강(5라운드)이 시작될 때: 예측하지 않은 플레이어 −10칩 (칩이 10 미만이면 0칩까지만)
create function penalize_no_prediction(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
begin
  insert into penalties (room_id, user_id, game_round, reason, amount)
  select p_room, pc.user_id, 5, '최종 예측 미제출', least(10, pc.chips)
  from player_chips pc
  where pc.room_id = p_room and pc.chips > 0
    and not exists (select 1 from predictions p where p.room_id = p_room and p.user_id = pc.user_id);
  update player_chips pc set chips = greatest(0, chips - 10)
  where pc.room_id = p_room
    and not exists (select 1 from predictions p where p.room_id = p_room and p.user_id = pc.user_id);
end $$;
revoke execute on function penalize_no_prediction(uuid) from public, anon, authenticated;

-- 진행: 008 규칙 그대로 + 배팅 시간이 끝날 때 불참 패널티 + 16강 시작할 때 예측 미제출 패널티
create or replace function advance_game(p_room uuid, p_round int, p_stage text, p_force boolean default false) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
begin
  -- for update: 여러 휴대폰이 동시에 불러도 한 번만 진행되도록 방을 잠근다
  select * into r from rooms where id = p_room for update;
  if not found or r.stage not in ('pre', 'half', 'result') then return; end if;
  if not is_room_member(p_room) then raise exception '이 방의 참가자가 아닙니다.'; end if;
  if r.round <> p_round or r.stage <> p_stage then return; end if; -- 이미 다른 요청으로 진행됨
  if p_force then
    if r.gm_id <> auth.uid() then raise exception '게임마스터만 바로 진행할 수 있습니다.'; end if;
  elsif now() < r.deadline then
    return;
  end if;

  -- 결과 확인 시간이 끝나면 다음 라운드 전반 전 배팅 시간
  if r.stage = 'result' then
    if r.round + 1 = 5 then perform penalize_no_prediction(p_room); end if;
    perform create_round_matches(p_room, r.round + 1);
    update rooms set round = r.round + 1, stage = 'pre', deadline = now() + interval '5 minutes', rev = rev + 1
    where id = p_room;
    return;
  end if;

  perform penalize_no_bets(p_room, r.round, r.stage);

  if r.stage = 'pre' then
    perform play_half(p_room, r.round, 1);
    if r.round < 10 then
      update rooms set stage = 'half', deadline = now() + interval '5 minutes', rev = rev + 1 where id = p_room;
      return;
    end if;
    -- 10라운드(결승)는 하프타임 배팅이 없으므로 바로 후반까지 진행한다
  end if;

  perform play_half(p_room, r.round, 2);
  if r.round = 10 then
    update rooms set stage = 'done', deadline = null, rev = rev + 1 where id = p_room;
  else
    update rooms set stage = 'result', deadline = now() + interval '1 minute', rev = rev + 1 where id = p_room;
  end if;
end $$;

-- 최종 순위 (대회가 끝난 뒤에만, 같은 방 사람에게 모두 공개)
--   등급: 1 둘 다 맞힘 / 2 우승국만 / 3 3위만 / 4 둘 다 틀림·예측 없음. 같은 등급은 칩 순, 칩까지 같으면 같은 순위
create function final_ranking(p_room uuid)
returns table (nickname text, champion text, third text, tier int, chips numeric, rank bigint)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), t as (
    select rp.nickname, p.champion, p.third, pc.chips,
           case when p.champion = res.champ and p.third = res.thr then 1
                when p.champion = res.champ then 2
                when p.third = res.thr then 3
                else 4 end as tier
    from room_players rp
    join player_chips pc on pc.room_id = rp.room_id and pc.user_id = rp.user_id
    left join predictions p on p.room_id = rp.room_id and p.user_id = rp.user_id
    cross join res
    where rp.room_id = p_room
  )
  select nickname, champion, third, tier, chips, rank() over (order by tier, chips desc)
  from t
  where is_room_member(p_room) and (select stage from rooms where id = p_room) = 'done'
  order by 6, 1;
$$;
