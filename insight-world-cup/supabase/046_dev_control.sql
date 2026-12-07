-- 마스터 코드로 상황실 열기 + 칩 지급
--   선수로 뛰는 게임마스터도 마스터 코드(개발자 모드, 032)를 넣으면 게임 도중에도 상황실을 볼 수 있다.
--   개발자 모드인 게임마스터는 상황실에서 아무 선수(나 포함)에게 칩을 줄 수 있다.
--   공정성: 이렇게 한 방은 rooms.unranked = true 가 되어 전체 랭킹에 반영하지 않는다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (045 다음, 다시 실행해도 된다)

alter table rooms add column if not exists unranked boolean not null default false;

-- 선수로 뛰는 게임마스터: 개발자 모드면 통과(방은 랭킹 제외), 아니면 거절
create or replace function assert_gm_not_playing(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
begin
  if not exists (select 1 from room_players where room_id = p_room and user_id = auth.uid()) then return; end if;
  if is_dev() then
    update rooms set unranked = true where id = p_room and not unranked;
    return;
  end if;
  raise exception '선수로 참가한 게임마스터는 상황실을 볼 수 없습니다.';
end $$;
revoke execute on function assert_gm_not_playing(uuid) from public, anon, authenticated;

-- 칩 지급 (개발자 모드인 게임마스터만, 게임 중에도)
create or replace function dev_give_chips(p_room uuid, p_user uuid, p_amount numeric) returns void
language plpgsql security definer set search_path = public as $$
begin
  if not is_dev() then raise exception '마스터 코드로 상황실을 열어야 합니다.'; end if;
  perform assert_gm(p_room);
  if p_amount is null or p_amount not between 1 and 500 then raise exception '1~500칩만 줄 수 있습니다.'; end if;
  update player_chips set chips = chips + round(p_amount, 1) where room_id = p_room and user_id = p_user;
  if not found then raise exception '이 방의 선수가 아닙니다.'; end if;
  update rooms set unranked = true where id = p_room and not unranked;
end $$;
revoke execute on function dev_give_chips(uuid, uuid, numeric) from public, anon;
grant execute on function dev_give_chips(uuid, uuid, numeric) to authenticated;

create or replace function record_game_results() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if new.stage is distinct from 'done' or old.stage = 'done' then return new; end if;
  if new.unranked then return new; end if; -- 마스터 코드로 상황실을 열었거나 칩을 준 방은 랭킹 제외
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
