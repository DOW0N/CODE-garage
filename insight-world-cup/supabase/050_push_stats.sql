-- 1) 배팅 시간 알림 (휴대폰 푸시)
--    선수가 "🔔 배팅 시간 알림 켜기"를 누르면 그 기기의 알림 주소를 저장한다(push_subs).
--    방의 단계가 전반 전·하프타임 배팅 시간으로 바뀌면 이 DB가 Edge Function "push" 를 부르고(pg_net),
--    함수가 그 방 선수들의 기기에 알림을 보낸다. 앱을 안 보고 있어도 알림이 뜬다.
--    알림용 열쇠(VAPID)는 함수가 처음 실행될 때 스스로 만들어 push_config 에 저장한다 (밖으로 나가지 않는다).
--    DB → 함수 호출에는 여기서 만든 무작위 비밀값(hook_secret)을 같이 보내서, 다른 사람은 알림을 보낼 수 없다.
-- 2) 운영자 통계: 마스터 코드(개발자 모드)로만 볼 수 있는 가입자·게임·방 숫자 (dev_stats)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

-- 1) 알림 -------------------------------------------------------------
create extension if not exists pg_net with schema extensions;

create table if not exists push_config (
  id int primary key default 1 check (id = 1),
  hook_secret text not null default encode(extensions.gen_random_bytes(24), 'hex'),
  public_key text, -- 함수가 처음 실행될 때 채운다
  private_key text
);
insert into push_config (id) values (1) on conflict do nothing;
alter table push_config enable row level security; -- 앱에서는 못 읽는다 (함수만 secret 키로 읽는다)

create table if not exists push_subs (
  endpoint text primary key,
  user_id uuid not null references auth.users (id) on delete cascade, -- 탈퇴하면 같이 지워진다
  p256dh text not null,
  auth text not null,
  created_at timestamptz not null default now()
);
alter table push_subs enable row level security;

-- 이 기기 알림 켜기 (같은 기기에서 계정을 바꾸면 지금 계정으로 옮긴다)
create or replace function save_push_sub(p_endpoint text, p_p256dh text, p_auth text) returns void
language plpgsql security definer set search_path = public as $$
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if p_endpoint !~ '^https://' or char_length(p_endpoint) > 1000 or coalesce(p_p256dh, '') = '' or coalesce(p_auth, '') = '' then
    raise exception '알림 주소가 올바르지 않습니다.';
  end if;
  insert into push_subs (endpoint, user_id, p256dh, auth) values (p_endpoint, auth.uid(), p_p256dh, p_auth)
  on conflict (endpoint) do update set user_id = excluded.user_id, p256dh = excluded.p256dh, auth = excluded.auth, created_at = now();
end $$;

create or replace function delete_push_sub(p_endpoint text) returns void
language sql security definer set search_path = public as $$
  delete from push_subs where endpoint = p_endpoint and user_id = auth.uid();
$$;
revoke execute on function save_push_sub(text, text, text), delete_push_sub(text) from public, anon;
grant execute on function save_push_sub(text, text, text), delete_push_sub(text) to authenticated;

-- 함수가 부른다: 이 방에서 알림 받을 기기들과 알림 문구 재료 (🤖 제외). 앱에서는 못 부른다
create or replace function push_targets(p_room uuid)
returns table (endpoint text, p256dh text, auth text, shown_round int, stage text, deadline timestamptz)
language sql stable security definer set search_path = public as $$
  select s.endpoint, s.p256dh, s.auth,
         r.round - case when array_length(r.teams, 1) = 16 then 4 else 0 end, r.stage, r.deadline
  from rooms r
  join room_players p on p.room_id = r.id
  join push_subs s on s.user_id = p.user_id
  where r.id = p_room and r.stage in ('pre', 'half')
    and not exists (select 1 from room_bots b where b.room_id = r.id and b.user_id = p.user_id);
$$;
revoke execute on function push_targets(uuid) from public, anon, authenticated;
grant select, update on table push_config to service_role; -- 알림 서버만 (051 과 같음)
grant select, delete on table push_subs to service_role;
grant execute on function push_targets(uuid) to service_role; -- Edge Function(secret 키)만

-- 배팅 시간이 시작되면 함수 호출. 실패해도 게임 진행은 절대 막지 않는다
create or replace function notify_betting() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if new.stage in ('pre', 'half') and new.stage is distinct from old.stage
     and exists (select 1 from room_players p join push_subs s on s.user_id = p.user_id where p.room_id = new.id) then
    perform net.http_post(
      url := 'https://jxwrxmmsnzhpxixqjbkv.supabase.co/functions/v1/push',
      headers := jsonb_build_object('Content-Type', 'application/json'),
      body := jsonb_build_object('room', new.id, 'secret', (select hook_secret from push_config where id = 1))
    );
  end if;
  return new;
exception when others then
  raise warning 'notify_betting 실패 (게임은 계속): %', sqlerrm;
  return new;
end $$;
revoke execute on function notify_betting() from public, anon, authenticated;
drop trigger if exists rooms_notify_betting on rooms;
create trigger rooms_notify_betting after update of stage on rooms
  for each row execute function notify_betting();

-- 2) 운영자 통계 -------------------------------------------------------
create or replace function dev_stats() returns jsonb
language plpgsql stable security definer set search_path = public as $$
declare
  today timestamptz := date_trunc('day', now() at time zone 'Asia/Seoul') at time zone 'Asia/Seoul'; -- 한국 시간 오늘 0시
begin
  if not is_dev() then raise exception '마스터 코드가 필요합니다.'; end if;
  return jsonb_build_object(
    'members_total', (select count(*) from auth.users where not coalesce(is_anonymous, false)),
    'members_today', (select count(*) from auth.users where not coalesce(is_anonymous, false) and created_at >= today),
    'guests_today', (select count(*) from auth.users where coalesce(is_anonymous, false) and created_at >= today),
    'rooms_today', (select count(*) from rooms where created_at >= today),
    'lobby_now', (select count(*) from rooms where phase = 'lobby' and created_at > now() - interval '3 hours'),
    'public_now', (select count(*) from public_rooms()),
    'playing_now', (select count(*) from rooms where phase = 'playing' and stage <> 'done' and created_at > now() - interval '4 hours'),
    'players_now', (select count(*) from room_players p join rooms r on r.id = p.room_id
                    where r.phase = 'playing' and r.stage <> 'done' and r.created_at > now() - interval '4 hours'
                      and not exists (select 1 from room_bots b where b.room_id = p.room_id and b.user_id = p.user_id)),
    'finished_today', (select count(*) from rooms where stage = 'done' and created_at >= today),
    'ranked_today', (select count(distinct room_id) from game_results where finished_at >= today),
    'ranked_total', (select count(distinct room_id) from game_results),
    'push_devices', (select count(*) from push_subs),
    -- 최근 7일 (한국 시간 하루씩): 새 회원 수, 랭킹 게임 수
    'week', (select jsonb_agg(jsonb_build_object('day', w.day, 'members', w.m, 'rooms', w.g) order by w.day)
             from (select x.day,
                          (select count(*) from auth.users where not coalesce(is_anonymous, false)
                             and created_at >= x.t0 and created_at < x.t0 + interval '1 day') as m,
                          (select count(distinct room_id) from game_results
                             where finished_at >= x.t0 and finished_at < x.t0 + interval '1 day') as g
                   from (select ((now() at time zone 'Asia/Seoul')::date - i) as day,
                                ((now() at time zone 'Asia/Seoul')::date - i)::timestamp at time zone 'Asia/Seoul' as t0
                         from generate_series(0, 6) i) x) w)
  );
end $$;
revoke execute on function dev_stats() from public, anon;
grant execute on function dev_stats() to authenticated;
