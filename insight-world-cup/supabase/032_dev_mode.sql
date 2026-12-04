-- 개발자 모드 (엔지니어링 모드): 마스터 코드를 아는 기기만 테스트 방·라운드 점프·칩 충전을 쓸 수 있다
--   코드는 앱에 넣지 않고 서버에 암호화(bcrypt)해서만 보관한다. 틀린 시도는 기기당 10분에 5번, 전체 1시간에 30번까지
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고,
--   맨 아래 '여기에-내-코드'를 내가 정한 코드(6자 이상)로 바꾼 뒤 Run 한다. (031 다음)
--   코드를 바꾸고 싶으면 맨 아래 블록만 다시 실행하면 된다. 이 파일(저장소)에는 코드를 적지 않는다.

create table if not exists dev_secret (id int primary key default 1 check (id = 1), hash text not null);
create table if not exists developers (user_id uuid primary key, since timestamptz not null default now());
create table if not exists dev_attempts (user_id uuid not null, at timestamptz not null default now());
-- 정책이 없으므로 앱에서는 아무도 직접 읽거나 쓸 수 없다 (아래 함수만 쓴다)
alter table dev_secret enable row level security;
alter table developers enable row level security;
alter table dev_attempts enable row level security;
revoke all on dev_secret, developers, dev_attempts from anon, authenticated;

-- 마스터 코드 확인 → 맞으면 이 기기(로그인)를 개발자로 등록
create or replace function dev_unlock(p_code text) returns boolean
language plpgsql security definer set search_path = public as $$
declare ok boolean;
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if (select count(*) from dev_attempts where user_id = auth.uid() and at > now() - interval '10 minutes') >= 5
     or (select count(*) from dev_attempts where at > now() - interval '1 hour') >= 30 then
    raise exception '시도가 너무 많습니다. 잠시 후 다시 해 주세요.';
  end if;
  select hash = extensions.crypt(coalesce(p_code, ''), hash) into ok from dev_secret where id = 1;
  if coalesce(ok, false) then
    insert into developers (user_id) values (auth.uid()) on conflict do nothing;
    return true;
  end if;
  insert into dev_attempts (user_id) values (auth.uid());
  return false;
end $$;
revoke execute on function dev_unlock(text) from public, anon;
grant execute on function dev_unlock(text) to authenticated;

create or replace function is_dev() returns boolean
language sql stable security definer set search_path = public as $$
  select exists (select 1 from developers where user_id = auth.uid());
$$;
revoke execute on function is_dev() from public, anon;
grant execute on function is_dev() to authenticated;

-- 개발자 모드 끄기 (이 기기만)
create or replace function dev_lock() returns void
language sql security definer set search_path = public as $$
  delete from developers where user_id = auth.uid();
$$;
revoke execute on function dev_lock() from public, anon;
grant execute on function dev_lock() to authenticated;

-- 테스트 방 채우기: 내가 게임마스터인 대기실에 나(개발자)를 플레이어로 넣고, 가상 플레이어로 6명을 채운다
--   가상 플레이어는 아무것도 하지 않는다 (배팅·예측 안 함 → 벌칙만 받음)
create or replace function dev_fill(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
declare
  r rooms;
  k int := 0;
begin
  if not is_dev() then raise exception '개발자만 할 수 있습니다.'; end if;
  r := assert_gm(p_room);
  if r.phase <> 'lobby' then raise exception '대기실에서만 채울 수 있습니다.'; end if;
  insert into room_players (room_id, user_id, nickname) values (p_room, auth.uid(), '개발자') on conflict do nothing;
  while (select count(*) from room_players where room_id = p_room) < 6 loop
    k := k + 1;
    insert into room_players (room_id, user_id, nickname) values (p_room, gen_random_uuid(), '가상' || k) on conflict do nothing;
  end loop;
end $$;
revoke execute on function dev_fill(uuid) from public, anon;
grant execute on function dev_fill(uuid) to authenticated;

-- 칩 충전 (내 칩만)
create or replace function dev_chips(p_room uuid, p_amount numeric) returns void
language plpgsql security definer set search_path = public as $$
begin
  if not is_dev() then raise exception '개발자만 할 수 있습니다.'; end if;
  if p_amount not between 1 and 500 then raise exception '1~500칩만 충전할 수 있습니다.'; end if;
  update player_chips set chips = chips + p_amount where room_id = p_room and user_id = auth.uid();
  if not found then raise exception '이 방의 플레이어가 아닙니다.'; end if;
end $$;
revoke execute on function dev_chips(uuid, numeric) from public, anon;
grant execute on function dev_chips(uuid, numeric) to authenticated;

-- ===== 마스터 코드 저장: 아래 '여기에-내-코드'를 바꿔서 실행 =====
do $$
declare my_code text := '여기에-내-코드';
begin
  if my_code = '여기에-내-코드' or char_length(my_code) < 6 then
    raise exception '맨 아래 my_code를 내가 정한 코드(6자 이상)로 바꾼 뒤 다시 실행해 주세요.';
  end if;
  insert into dev_secret (id, hash) values (1, extensions.crypt(my_code, extensions.gen_salt('bf')))
  on conflict (id) do update set hash = excluded.hash;
end $$;
