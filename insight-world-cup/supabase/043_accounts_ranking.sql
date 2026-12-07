-- 회원 계정 + 전체 랭킹
--   계정: 지금처럼 익명으로 바로 게임하고, 원하면 아이디·비밀번호(또는 구글) 계정으로 바꾼다.
--         계정으로 바꿔도 사용자 ID가 그대로라 그동안의 기록이 이어진다. 모으는 정보는 닉네임뿐.
--   기록: 대회가 끝나는 순간(stage → done) 사람 플레이어마다 순위·점수·레이팅 변화를 남긴다.
--         🤖 봇은 기록하지 않고, 사람이 4명 이상인 게임만 랭킹에 반영한다 (혼자 봇과 점수 쌓기 방지).
--   랭킹: 누적 총점 · 평균 순위 · 레이팅 세 기준의 순위를 더한 값이 작을수록 위 (같으면 레이팅).
-- 기록은 방과 따로 저장해서, 테스트 방을 지워도(030) 랭킹 기록은 남는다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

-- 프로필: 계정으로 바꾼 사람만 (랭킹에 보이는 이름)
create table if not exists profiles (
  user_id uuid primary key,
  display_name text not null check (char_length(display_name) between 1 and 12),
  created_at timestamptz not null default now()
);
create unique index if not exists profiles_name on profiles (lower(display_name));
alter table profiles enable row level security; -- 직접 읽기·쓰기는 막고 아래 함수로만

-- 게임별 기록 (사람만)
create table if not exists game_results (
  room_id uuid not null,
  user_id uuid not null,
  rank int not null, -- 그 방 최종 순위 (봇 포함 화면 순위 그대로)
  score numeric not null,
  humans int not null, -- 그 게임의 사람 수
  rating_delta numeric not null default 0,
  finished_at timestamptz not null default now(),
  primary key (room_id, user_id)
);
alter table game_results enable row level security;

-- 누적 통계 (게임이 끝날 때마다 더한다)
create table if not exists player_stats (
  user_id uuid primary key,
  rating numeric not null default 1000,
  games int not null default 0,
  wins int not null default 0,
  total_score numeric not null default 0,
  rank_sum int not null default 0
);
alter table player_stats enable row level security;

-- 랭킹 반영 최소 인원 (사람)
create or replace function ranked_min_humans() returns int language sql immutable as $$ select 4 $$;

-- 대회가 끝나면 기록한다. 기록하다 오류가 나도 게임 진행은 절대 막지 않는다.
create or replace function record_game_results() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if new.stage is distinct from 'done' or old.stage = 'done' then return new; end if;
  begin
    if exists (select 1 from game_results where room_id = new.id) then return new; end if;
    with r as (
      select s.user_id, s.score, rank() over (order by s.score desc) as rk from room_scores(new.id) s
    ), h as ( -- 사람만 (봇 제외), 지금 레이팅
      select r.*, coalesce(ps.rating, 1000) as rating from r
      left join player_stats ps on ps.user_id = r.user_id
      where not exists (select 1 from room_bots b where b.room_id = new.id and b.user_id = r.user_id)
    ), n as (select count(*)::int as c from h),
    d as ( -- 레이팅(Elo): 사람끼리 1:1로 비교해서 이겼으면 +, 졌으면 −. 강한 상대를 이길수록 많이 오른다
      select a.user_id,
             32.0 / greatest(1, (select c from n) - 1) * sum(
               (case when a.score > b.score then 1 when a.score = b.score then 0.5 else 0 end)
               - 1 / (1 + power(10, (b.rating - a.rating) / 400.0))) as delta
      from h a join h b on a.user_id <> b.user_id
      group by a.user_id
    )
    insert into game_results (room_id, user_id, rank, score, humans, rating_delta)
    select new.id, h.user_id, h.rk, h.score, n.c, round(coalesce(d.delta, 0), 1)
    from h cross join n left join d on d.user_id = h.user_id
    where n.c >= ranked_min_humans();

    insert into player_stats as ps (user_id, rating, games, wins, total_score, rank_sum)
    select user_id, 1000 + rating_delta, 1, (rank = 1)::int, score, rank from game_results where room_id = new.id
    on conflict (user_id) do update set
      rating = ps.rating + excluded.rating - 1000,
      games = ps.games + 1,
      wins = ps.wins + excluded.wins,
      total_score = ps.total_score + excluded.total_score,
      rank_sum = ps.rank_sum + excluded.rank_sum;
  exception when others then
    raise warning 'record_game_results 실패 (게임은 계속): %', sqlerrm;
  end;
  return new;
end $$;
revoke execute on function record_game_results() from public, anon, authenticated;

drop trigger if exists rooms_record_results on rooms;
create trigger rooms_record_results after update of stage on rooms
  for each row execute function record_game_results();

-- 내 계정: 익명이면 null 들. 계정이면 닉네임과 통계
create or replace function my_account()
returns table (is_member boolean, display_name text, rating numeric, games int, wins int)
language sql stable security definer set search_path = public as $$
  select not coalesce(u.is_anonymous, true), p.display_name, round(coalesce(s.rating, 1000), 1), coalesce(s.games, 0), coalesce(s.wins, 0)
  from auth.users u
  left join profiles p on p.user_id = u.id
  left join player_stats s on s.user_id = u.id
  where u.id = auth.uid();
$$;

-- 랭킹 닉네임 정하기·바꾸기 (계정으로 바꾼 사람만)
create or replace function set_display_name(p_name text) returns void
language plpgsql security definer set search_path = public as $$
declare n text := btrim(p_name);
begin
  if auth.uid() is null then raise exception '로그인이 필요합니다.'; end if;
  if coalesce((select is_anonymous from auth.users where id = auth.uid()), true) then
    raise exception '회원 계정만 랭킹 닉네임을 정할 수 있습니다.';
  end if;
  if n is null or char_length(n) not between 1 and 12 then raise exception '닉네임은 1~12자로 정해 주세요.'; end if;
  if exists (select 1 from profiles where lower(display_name) = lower(n) and user_id <> auth.uid()) then
    raise exception '이미 쓰고 있는 닉네임입니다.';
  end if;
  insert into profiles (user_id, display_name) values (auth.uid(), n)
  on conflict (user_id) do update set display_name = excluded.display_name;
end $$;

-- 가입 전에 닉네임이 비었는지 확인
create or replace function display_name_free(p_name text) returns boolean
language sql stable security definer set search_path = public as $$
  select not exists (select 1 from profiles where lower(display_name) = lower(btrim(p_name)) and user_id is distinct from auth.uid());
$$;

-- 전체 랭킹: 세 기준의 순위 합 (작을수록 위). 계정이 있고 랭킹 게임을 1판 이상 한 사람만
create or replace function leaderboard(p_limit int default 100)
returns table (place bigint, display_name text, rating numeric, avg_rank numeric, total_score numeric,
               games int, wins int, is_me boolean)
language sql stable security definer set search_path = public as $$
  with b as (
    select p.user_id, p.display_name, s.rating, s.rank_sum::numeric / s.games as avg_rank, s.total_score, s.games, s.wins
    from profiles p join player_stats s on s.user_id = p.user_id
    join auth.users u on u.id = p.user_id and not coalesce(u.is_anonymous, false)
    where s.games > 0
  ), r as (
    select *, rank() over (order by total_score desc) + rank() over (order by avg_rank) + rank() over (order by rating desc) as pts
    from b
  )
  select rank() over (order by pts, rating desc), display_name, round(rating, 1), round(avg_rank, 2), round(total_score, 1),
         games, wins, user_id = auth.uid()
  from r order by 1, 2 limit least(greatest(p_limit, 1), 200);
$$;

-- 이 방 결과가 랭킹에 반영됐는지 (끝난 화면에 보여 준다)
create or replace function my_game_result(p_room uuid)
returns table (rank int, rating_delta numeric, humans int)
language sql stable security definer set search_path = public as $$
  select rank, rating_delta, humans from game_results where room_id = p_room and user_id = auth.uid();
$$;

revoke execute on function my_account(), set_display_name(text), display_name_free(text), leaderboard(int), my_game_result(uuid) from public, anon;
grant execute on function my_account(), set_display_name(text), display_name_free(text), leaderboard(int), my_game_result(uuid) to authenticated;
