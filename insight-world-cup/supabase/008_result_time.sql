-- 4단계 보완: 후반이 끝나면 "결과 확인 시간"(1분)을 두고 다음 라운드로 넘어간다
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (007 다음, 한 번만 실행)

-- 방의 단계에 result(결과 확인 시간)를 추가한다
alter table rooms drop constraint rooms_stage_check;
alter table rooms add constraint rooms_stage_check check (stage in ('lobby', 'pre', 'half', 'result', 'done'));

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
    perform create_round_matches(p_room, r.round + 1);
    update rooms set round = r.round + 1, stage = 'pre', deadline = now() + interval '5 minutes', rev = rev + 1
    where id = p_room;
    return;
  end if;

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
