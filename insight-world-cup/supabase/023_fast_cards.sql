-- 카드 구매 속도 개선: 실제 전력표를 만들 때 32개국 탈락 여부를 한 나라씩 따로 묻지 않고 한 번에 계산한다
-- (카드 내용을 다시 뽑을 때마다 이 표를 여러 번 만들어서, 구매 한 번에 최대 3초가 걸렸다)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (022 다음, 한 번만 실행)

create or replace function room_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  with losers as ( -- 이 방에서 이미 진 팀
    select case when winner = home then away else home end as code
    from matches where room_id = p_room and winner is not null
  )
  select cp.code,
         cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0),
         coalesce(rc.condition, 0), cp.name_value,
         cp.code not in (select l.code from losers l),
         (row_number() over (order by cp.power + coalesce(rc.base_shift, 0) + coalesce(rc.condition, 0) + coalesce(rc.news_delta, 0) desc, cp.code))::int
  from country_power cp
  left join room_condition rc on rc.room_id = p_room and rc.code = cp.code;
$$;
revoke execute on function room_strength(uuid) from public, anon, authenticated;
