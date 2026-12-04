-- 16강(5라운드)이 시작될 때 예측하지 않은 플레이어: −10칩 → −20칩 (칩이 20 미만이면 0칩까지만)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (028 다음, 한 번만 실행)
create or replace function penalize_no_prediction(p_room uuid) returns void
language plpgsql security definer set search_path = public as $$
begin
  insert into penalties (room_id, user_id, game_round, reason, amount)
  select p_room, pc.user_id, 5, '최종 예측 미제출', least(20, pc.chips)
  from player_chips pc
  where pc.room_id = p_room and pc.chips > 0
    and not exists (select 1 from predictions p where p.room_id = p_room and p.user_id = pc.user_id);
  update player_chips pc set chips = greatest(0, chips - 20)
  where pc.room_id = p_room
    and not exists (select 1 from predictions p where p.room_id = p_room and p.user_id = pc.user_id);
end $$;
revoke execute on function penalize_no_prediction(uuid) from public, anon, authenticated;
