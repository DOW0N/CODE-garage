-- 🤖 난이도: 게임마스터가 "🤖 부족한 인원 채우기"에서 쉬움 / 보통 / 어려움을 고른다 (어려움 = 034까지의 🤖)
--   그리고 "같은 멤버로 다시 하기"에서 🤖가 다음 판에도 움직이게 고친다
--   쉬움(1): 카드 1장당 진짜 전력의 7%만 알고(최대 20%), 판단이 ±10 흔들린다 → 우승 예측도 이름값 상위 여러 팀 중에서
--   보통(2): 1장당 12%(최대 40%), ±6
--   어려움(3): 1장당 25%(최대 80%), ±2
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (034 다음, 한 번만 실행)

alter table room_bots add column if not exists level int not null default 3 check (level between 1 and 3);

create or replace function bot_view(p_room uuid, p_user uuid)
returns table (code text, est numeric, alive boolean)
language sql volatile security definer set search_path = public as $$
  with b as (
    select coalesce((select level from room_bots where room_id = p_room and user_id = p_user), 3) as lv,
           (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = p_user) as cards
  )
  select s.code,
         s.name_value + (s.strength - s.name_value)
           * least((array[0.2, 0.4, 0.8])[b.lv], (array[0.07, 0.12, 0.25])[b.lv] * b.cards)
           + (random() * 2 - 1) * (array[10, 6, 2])[b.lv],
         s.alive
  from room_strength(p_room) s, b;
$$;
revoke execute on function bot_view(uuid, uuid) from public, anon, authenticated;

drop function if exists gm_fill(uuid, text[]);
create or replace function gm_fill(p_room uuid, p_names text[] default null, p_level int default 2) returns void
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
  if p_level not between 1 and 3 then raise exception '난이도는 쉬움·보통·어려움 중에서 골라 주세요.'; end if;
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
    if found then insert into room_bots (room_id, user_id, style, level) values (p_room, u, style, p_level); end if;
  end loop;
end $$;
revoke execute on function gm_fill(uuid, text[], int) from public, anon;
grant execute on function gm_fill(uuid, text[], int) to authenticated;

-- "같은 멤버로 다시 하기": 017 그대로 + 🤖도 성향·난이도 그대로 데려간다 (전에는 🤖가 다음 판에서 아무것도 안 했다)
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
  insert into room_bots (room_id, user_id, style, level)
  select new_id, user_id, style, level from room_bots where room_id = p_room;
  update rooms set next_room = new_id, rev = rev + 1 where id = p_room;
  return new_id;
end $$;
