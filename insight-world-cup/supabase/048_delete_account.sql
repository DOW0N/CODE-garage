-- 앱 안에서 회원 탈퇴 (앱스토어 심사 필수: 가입이 있는 앱은 앱 안에서 계정을 지울 수 있어야 한다)
--   "👤 내 계정 → 회원 탈퇴"를 누르면 내 랭킹 닉네임·랭킹 기록·전적과 로그인 계정(아이디·비밀번호·구글 연결)을 바로 지운다.
--   되돌릴 수 없다. 지금 들어가 있는 게임 방 기록(채팅 등)은 방과 함께 하루 안에 자동 정리된다(047).
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.

create or replace function delete_my_account() returns void
language plpgsql security definer set search_path = public as $$
declare me uuid := auth.uid();
begin
  if me is null then raise exception '로그인이 필요합니다.'; end if;
  if coalesce((select is_anonymous from auth.users where id = me), true) then
    raise exception '회원 계정만 탈퇴할 수 있습니다.';
  end if;
  delete from game_results where user_id = me;
  delete from player_stats where user_id = me;
  delete from profiles where user_id = me;
  delete from developers where user_id = me;
  delete from auth.users where id = me; -- 로그인 정보(아이디·비밀번호·구글 연결)까지 삭제
end $$;
revoke execute on function delete_my_account() from public, anon;
grant execute on function delete_my_account() to authenticated;
