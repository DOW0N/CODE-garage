-- 디자인 단계 기능 추가
--   1) 경기 종료 연출 10초: 전반·후반이 끝나면 앱이 10초 동안 골 연출을 보여주고 스코어를 공개한다.
--      연출 시간만큼 다음 마감을 10초 늘려서, 배팅 시간(5분)과 결과 확인 시간(1분)은 그대로 보장한다.
--   2) 카드 공유: 내 카드 내용을 다른 사람의 귓속말로 "🔏 인증된 카드"로 보낸다 (서버가 진짜임을 보증)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (015 다음, 한 번만 실행)

-- 진행: 013 규칙 그대로 + 하프타임·결과 확인 마감에 연출 10초를 더하고, 대회 종료 때도 10초 연출 시간을 둔다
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
      update rooms set stage = 'half', deadline = now() + interval '5 minutes 10 seconds', rev = rev + 1 where id = p_room;
      return;
    end if;
    -- 10라운드(결승)는 하프타임 배팅이 없으므로 바로 후반까지 진행한다
  end if;

  perform play_half(p_room, r.round, 2);
  if r.round = 10 then
    update rooms set stage = 'done', deadline = now() + interval '10 seconds', rev = rev + 1 where id = p_room;
  else
    update rooms set stage = 'result', deadline = now() + interval '1 minute 10 seconds', rev = rev + 1 where id = p_room;
  end if;
end $$;


-- 채팅 메시지에 공유된 카드 정보 (일반 메시지는 비어 있음)
alter table messages add column if not exists card_grade text, add column if not exists card_title text;

-- 카드 공유: 내가 가진 카드만, 같은 방 사람에게 귓속말로
create or replace function share_card(p_room uuid, p_card text, p_to uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  rc room_cards;
  c cards;
  name text;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  select * into rc from room_cards where room_id = p_room and card_id = p_card and owner_id = auth.uid();
  if not found then raise exception '내가 가진 카드만 공유할 수 있습니다.'; end if;
  if p_to is null or p_to = auth.uid() then raise exception '공유할 상대를 골라 주세요.'; end if;
  if p_to <> (select gm_id from rooms where id = p_room)
     and not exists (select 1 from room_players where room_id = p_room and user_id = p_to) then
    raise exception '공유할 상대가 이 방에 없습니다.';
  end if;
  select * into c from cards where id = p_card;
  select nickname into name from room_players where room_id = p_room and user_id = auth.uid();
  insert into messages (room_id, sender_id, sender_name, to_id, body, card_grade, card_title)
  values (p_room, auth.uid(), name, p_to, rc.body, c.grade, c.title);
end $$;
