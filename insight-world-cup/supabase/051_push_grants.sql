-- 알림 서버(Edge Function push)가 050 의 표를 읽고 쓸 수 있게 권한을 준다.
--   이 프로젝트는 새 표에 서버용(service_role) 권한이 자동으로 붙지 않아서 "permission denied for table push_config" 가 났다.
--   앱(anon·authenticated)에는 여전히 권한이 없다 (RLS 도 켜져 있음).
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.
grant usage on schema public to service_role;
grant select, update on table push_config to service_role;
grant select, delete on table push_subs to service_role;
grant execute on function push_targets(uuid) to service_role;
