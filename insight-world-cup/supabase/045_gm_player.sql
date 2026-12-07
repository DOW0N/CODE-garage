-- 게임마스터도 선수로 · 닉네임 바꾸기 · 🤖 최대 10명까지
--   gm_join: 대기실에서 게임마스터가 인원과 상관없이 선수로 들어간다. 이미 선수면 닉네임만 바꾼다.
--   gm_fill: 원하는 총인원(6~10명)이 될 때까지 🤖를 채운다 (게임마스터도 선수로 함께, 전과 같음).
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

create or replace function gm_join(p_room uuid, p_nickname text) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  n text := btrim(coalesce(p_nickname, ''));
begin
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '대기실에서만 할 수 있습니다.'; end if;
  if n = '' or char_length(n) > 12 then raise exception '닉네임은 1~12자로 입력해 주세요.'; end if;
  if n like '🤖%' then raise exception '🤖 로 시작하는 닉네임은 쓸 수 없습니다.'; end if;
  if exists (select 1 from room_players where room_id = p_room and lower(nickname) = lower(n) and user_id <> auth.uid()) then
    raise exception '이미 사용 중인 닉네임입니다.';
  end if;
  if exists (select 1 from room_players where room_id = p_room and user_id = auth.uid()) then
    update room_players set nickname = n where room_id = p_room and user_id = auth.uid();
  else
    if (select count(*) from room_players where room_id = p_room) >= 10 then
      raise exception '방이 가득 찼습니다. (최대 10명)';
    end if;
    insert into room_players (room_id, user_id, nickname) values (p_room, auth.uid(), n);
  end if;
end $$;
revoke execute on function gm_join(uuid, text) from public, anon;
grant execute on function gm_join(uuid, text) to authenticated;

-- 인자가 늘어서 예전 것을 지우고 다시 만든다 (예전 앱의 3개 인자 호출도 그대로 동작)
drop function if exists gm_fill(uuid, text[], int);
create or replace function gm_fill(p_room uuid, p_names text[] default null, p_level int default 2, p_total int default 6) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  k int := 0;
  u uuid;
  n text;
  style text;
  styles text[] := array['정보파', '균형파', '배팅파', '소극파'];
  total int := least(greatest(coalesce(p_total, 6), 6), 10);
begin
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '대기실에서만 채울 수 있습니다.'; end if;
  if p_level not between 1 and 3 then raise exception '난이도는 쉬움·보통·어려움 중에서 골라 주세요.'; end if;
  if not exists (select 1 from room_players where room_id = p_room and user_id = auth.uid()) then
    if (select count(*) from room_players where room_id = p_room) >= 10 then raise exception '방이 가득 찼습니다. (최대 10명)'; end if;
    insert into room_players (room_id, user_id, nickname)
    values (p_room, auth.uid(),
            case when exists (select 1 from room_players where room_id = p_room and lower(nickname) = '게임마스터')
                 then '게임마스터2' else '게임마스터' end);
  end if;
  while (select count(*) from room_players where room_id = p_room) < total loop
    k := k + 1;
    if k > 30 then exit; end if;
    u := gen_random_uuid();
    style := styles[(k - 1) % 4 + 1];
    n := btrim(coalesce(p_names[k], ''));
    if n = '' then
      n := '🤖봇' || k || '·' || style;
      continue when exists (select 1 from room_players where room_id = p_room and lower(nickname) = lower(n));
    else
      if char_length(n) > 10 then raise exception '봇 이름은 10자 이하로 적어 주세요. (%)', n; end if;
      n := '🤖' || n;
      if exists (select 1 from room_players where room_id = p_room and lower(nickname) = lower(n)) then
        raise exception '봇 이름이 겹칩니다: %', n;
      end if;
    end if;
    insert into room_players (room_id, user_id, nickname) values (p_room, u, n) on conflict do nothing;
    if found then insert into room_bots (room_id, user_id, style, level) values (p_room, u, style, p_level); end if;
  end loop;
end $$;
revoke execute on function gm_fill(uuid, text[], int, int) from public, anon;
grant execute on function gm_fill(uuid, text[], int, int) to authenticated;
