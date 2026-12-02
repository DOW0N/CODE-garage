-- 6단계 보완: 받는 칩은 경기별로 합친 뒤 반올림한다
-- (1칩씩 나눠 걸면 1칩×1.3배=1.3 → 1칩처럼 배팅마다 반올림돼 이득이 사라지던 문제를 막는다)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (010 다음, 한 번만 실행)

-- 배팅별 받을 칩은 소수까지 그대로 저장한다 (예: 1칩×1.3배 = 1.3)
alter table bets alter column payout type numeric(5, 1);

create or replace function play_half(p_room uuid, p_round int, p_half int) returns void
language plpgsql security definer set search_path = public as $$
declare
  m matches;
  ph int; pa int; gh int; ga int;
  lg boolean;
  w text;
begin
  for m in select * from matches where room_id = p_room and game_round = p_round loop
    select cp.power + coalesce(rc.condition, 0) into ph
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.home;
    select cp.power + coalesce(rc.condition, 0) into pa
    from country_power cp left join room_condition rc on rc.room_id = p_room and rc.code = cp.code where cp.code = m.away;
    -- 한 하프 평균 0.6골, 전력 차이 17마다 기대 골이 약 2.7배 차이 (테스트용 수치)
    gh := poisson(0.6 * exp((ph - pa) / 17.0));
    ga := poisson(0.6 * exp((pa - ph) / 17.0));
    if p_half = 1 then
      update matches set h1_home = gh, h1_away = ga where room_id = p_room and stage = m.stage and slot = m.slot;
    else
      gh := gh + m.h1_home;
      ga := ga + m.h1_away;
      lg := gh = ga;
      if lg then
        -- 결승골을 넣을 팀: 전력 차이 10이면 강팀이 약 76%
        if random() < 1 / (1 + power(10, (pa - ph) / 20.0)) then gh := gh + 1; else ga := ga + 1; end if;
      end if;
      w := case when gh > ga then m.home else m.away end;
      update matches set ft_home = gh, ft_away = ga, late_goal = lg, winner = w
      where room_id = p_room and stage = m.stage and slot = m.slot;

      -- 정산: 맞힌 배팅은 건 칩 × 배당, 틀리면 0. 플레이어별로 이 경기에서 받을 칩을 합친 뒤 반올림해서 지급
      update bets set payout = case when pick = w then chips * odds else 0 end
      where room_id = p_room and stage = m.stage and slot = m.slot;
      update player_chips pc set chips = pc.chips + s.total
      from (select user_id, round(sum(payout))::int as total from bets
            where room_id = p_room and stage = m.stage and slot = m.slot group by user_id) s
      where pc.room_id = p_room and pc.user_id = s.user_id;
    end if;
  end loop;
end $$;
revoke execute on function play_half(uuid, int, int) from public, anon, authenticated;
