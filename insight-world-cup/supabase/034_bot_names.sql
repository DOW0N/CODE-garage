-- 🤖 가상 플레이어 이름 정하기: 게임마스터가 "🤖 부족한 인원 채우기"에서 봇마다 이름을 적을 수 있다
--   적은 이름 앞에는 🤖가 붙는다 (누가 봇인지 모두 알 수 있게). 비워 두면 예전처럼 '🤖봇1·정보파'
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (033 다음, 한 번만 실행)

drop function if exists gm_fill(uuid);
create or replace function gm_fill(p_room uuid, p_names text[] default null) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  k int := 0;
  u uuid;
  n text;
  style text;
  styles text[] := array['정보파', '균형파', '배팅파', '소극파'];
begin
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '대기실에서만 채울 수 있습니다.'; end if;
  insert into room_players (room_id, user_id, nickname) values (p_room, auth.uid(), '게임마스터') on conflict do nothing;
  while (select count(*) from room_players where room_id = p_room) < 6 loop
    k := k + 1;
    if k > 20 then exit; end if;
    u := gen_random_uuid();
    style := styles[(k - 1) % 4 + 1];
    n := btrim(coalesce(p_names[k], ''));
    if n = '' then
      n := '🤖봇' || k || '·' || style;
    else
      if char_length(n) > 10 then raise exception '봇 이름은 10자 이하로 적어 주세요. (%)', n; end if;
      n := '🤖' || n;
      if exists (select 1 from room_players where room_id = p_room and lower(nickname) = lower(n)) then
        raise exception '봇 이름이 겹칩니다: %', n;
      end if;
    end if;
    insert into room_players (room_id, user_id, nickname) values (p_room, u, n) on conflict do nothing;
    if found then insert into room_bots (room_id, user_id, style) values (p_room, u, style); end if;
  end loop;
end $$;
revoke execute on function gm_fill(uuid, text[]) from public, anon;
grant execute on function gm_fill(uuid, text[]) to authenticated;
