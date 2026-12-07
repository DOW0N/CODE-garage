-- 게임마스터도 선수로 · 닉네임 바꾸기 · 🤖 최대 10명까지
--   gm_join: 대기실에서 게임마스터가 인원과 상관없이 선수로 들어간다. 이미 선수면 닉네임만 바꾼다.
--   상황실: 선수로 뛰는 게임마스터는 숨은 전력·선수 정보를 볼 수 없다 (진행 도구는 그대로).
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


-- 게임마스터가 선수로 뛰면 상황실(숨은 전력·다른 선수의 칩·카드·배팅·예측)을 볼 수 없다 (공정성, 랭킹 보호)
create or replace function assert_gm_not_playing(p_room uuid) returns void
language plpgsql stable security definer set search_path = public as $$
begin
  if exists (select 1 from room_players where room_id = p_room and user_id = auth.uid()) then
    raise exception '선수로 참가한 게임마스터는 상황실을 볼 수 없습니다.';
  end if;
end $$;
revoke execute on function assert_gm_not_playing(uuid) from public, anon, authenticated;

create or replace function gm_strength(p_room uuid)
returns table (rnk int, code text, power int, cond int, news text, strength int, alive boolean)
language plpgsql security definer set search_path = public as $$
begin
  if not exists (select 1 from rooms where id = p_room and gm_id = auth.uid()) then
    raise exception '게임마스터만 볼 수 있습니다.';
  end if;
  perform assert_gm_not_playing(p_room);
  return query
  select s.rnk, s.code, cp.power + coalesce(rc.base_shift, 0), s.cond, rc.news, s.strength, s.alive
  from room_strength(p_room) s
  join country_power cp on cp.code = s.code
  left join room_condition rc on rc.room_id = p_room and rc.code = s.code
  order by s.rnk;
end $$;

create or replace function gm_players(p_room uuid)
returns table (nickname text, chips numeric, invested numeric, champion text, third text,
               score numeric, champ_left numeric, third_left numeric,
               s_cards int, a_cards int, b_cards int, cards text[], round_bets text)
language plpgsql security definer set search_path = public as $$
declare
  r_round int;
begin
  select round into r_round from rooms where id = p_room and gm_id = auth.uid();
  if not found then raise exception '게임마스터만 볼 수 있습니다.'; end if;
  perform assert_gm_not_playing(p_room);
  return query
  select s.nickname, s.chips, s.invested, s.champion, s.third, s.score, s.champ_left, s.third_left,
         (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id and rc.card_id like 'S%')::int,
         (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id and rc.card_id like 'A%')::int,
         (select count(*) from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id and rc.card_id like 'B%')::int,
         coalesce((select array_agg(left(rc.card_id, 1) || ' · ' || rc.body order by rc.card_id)
                   from room_cards rc where rc.room_id = p_room and rc.owner_id = s.user_id), '{}'),
         (select string_agg(b.pick || ' ' || b.chips || '칩(' || case b.bet_window when 'pre' then '전반 전' else '하프' end || ')', ' · ' order by b.id)
          from bets b where b.room_id = p_room and b.user_id = s.user_id and b.game_round = r_round)
  from room_scores(p_room) s
  order by s.score desc, s.nickname;
end $$;
