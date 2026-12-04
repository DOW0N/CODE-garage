-- (선택) 테스트로 만든 오래된 방 지우기: 만든 지 하루가 지난 방과 그 방의 모든 기록(플레이어·칩·카드·경기·배팅·채팅)을 지운다.
-- 되돌릴 수 없다. 진행 중인 실제 게임이 있으면 실행하지 않는다. 필요할 때마다 다시 실행해도 된다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다.
delete from rooms where created_at < now() - interval '1 day';
