-- 계산·추리 카드 4종류 추가 (이번 라운드 경기의 "승리 예상" 팀을 FIFA 랭킹으로 풀어내는 퀴즈)
--   A57~60 승리 팀 랭킹 합 : "32강 1·3·4경기 승리 예상 팀의 FIFA 랭킹 합은 41입니다" (경우의 수 8가지 중 찾기)
--   B37~42 두 경기 랭킹 차이: "32강 2경기 승리 예상 팀과 5경기 승리 예상 팀의 FIFA 랭킹 차이는 10 이상 15 미만입니다"
--   B43~48 홀짝          : "이번 라운드 승리 예상 팀 중 FIFA 랭킹이 짝수인 팀은 3팀입니다"
--   B49~54 대륙별 랭킹 합 : "이번 라운드 승리 예상 팀 중 유럽 국가들의 FIFA 랭킹 합은 20입니다"
--   FIFA 랭킹·대륙은 경기 카드 "상세 ▼"에 보이는 공개 정보. "승리 예상"은 다른 카드처럼 숨겨진 실제 실력 기준(빗나갈 수 있음).
--   완전 박빙(실력 같음) 경기는 고르지 않고, 경기가 모자라는 라운드(3위전·결승)에서는 승부 예측을 준다.
--   카드는 등급별로 무작위로 나오므로, 종류가 늘어도 1인당 살 수 있는 수량은 그대로다.
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. 다시 실행해도 된다.
-- 전체를 한 번에 적용한다 (중간에 실패하면 아무것도 바뀌지 않는다: card_text 이름만 바뀌고 새 함수가 없는 상태를 막는다)
begin;

insert into cards (id, grade, title, body)
select format('A%s', i), 'A', '승리 팀 랭킹 합 퀴즈', '' from generate_series(57, 60) i
on conflict (id) do update set title = excluded.title;
insert into cards (id, grade, title, body)
select format('B%s', i), 'B', case (i - 37) / 6 when 0 then '두 경기 랭킹 차이 퀴즈' when 1 then '랭킹 홀짝 퀴즈' else '대륙별 랭킹 합 퀴즈' end, ''
from generate_series(37, 54) i
on conflict (id) do update set title = excluded.title;

-- 지금 card_text(040)는 card_text_053 으로 이름만 바꿔 그대로 쓰고, 새 카드만 여기서 만든다
do $$ begin
  if to_regprocedure('card_text_053(uuid, text)') is null then
    alter function card_text(uuid, text) rename to card_text_053;
  end if;
end $$;
revoke execute on function card_text_053(uuid, text) from public, anon, authenticated;

create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  sname text;
  t text;
  k int;
  v_cont text;
begin
  if not ((g = 'A' and n >= 57) or (g = 'B' and n >= 37)) then return card_text_053(p_room, p_card); end if;

  -- 이번 라운드 경기: 승리 예상 팀(실력이 높은 쪽)과 그 팀의 FIFA 랭킹·대륙. 완전 박빙은 뺀다
  create temp table if not exists calc_m (slot int, stage text, win text, rk int, cont text) on commit drop;
  delete from calc_m where true;
  insert into calc_m
  select mt.slot, mt.stage, case when h.strength > w.strength then mt.home else mt.away end, ci.fifa_rank, ci.continent
  from matches mt join rooms r on r.id = mt.room_id
  join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
  join country_info ci on ci.code = case when h.strength > w.strength then mt.home else mt.away end
  where mt.room_id = p_room and mt.game_round = r.round and h.strength <> w.strength and ci.fifa_rank is not null;

  select count(*) into k from calc_m;
  if k < (case when g = 'A' then 3 when n <= 42 then 2 else 1 end) then
    -- 경기가 모자라면 (3위전·결승, 모두 박빙) 승부 예측
    select verdict(home, away, d) into t from round_matches(p_room) order by abs(d) desc limit 1;
    return coalesce('승부 예측: ' || t, '이번 라운드 경기가 아직 정해지지 않았습니다.');
  end if;
  select case min(stage) when 'R32' then '32강' when 'R16' then '16강' when 'QF' then '8강' when 'SF' then '4강'
                         when '3P' then '3위전' else '결승' end into sname from calc_m;

  if g = 'A' then -- 세 경기 승리 팀 랭킹 합
    select format('%s %s경기 승리 예상 팀의 FIFA 랭킹 합은 %s입니다', sname, string_agg(slot::text, '·' order by slot), sum(rk))
    into t from (select * from calc_m order by random() limit 3) x;
    return t;
  end if;

  if n <= 42 then -- 두 경기 랭킹 차이
    -- 정확한 차이 대신 5 단위 범위 (정확하면 B 한 장으로 두 경기가 96% 풀려서 너무 강함 → 범위면 68%)
    select format('%s %s경기 승리 예상 팀과 %s경기 승리 예상 팀의 FIFA 랭킹 차이는 %s 이상 %s 미만입니다', sname,
                  min(slot), max(slot), (max(rk) - min(rk)) / 5 * 5, (max(rk) - min(rk)) / 5 * 5 + 5)
    into t from (select * from calc_m order by random() limit 2) x;
    return t;
  end if;

  if n <= 48 then -- 홀짝
    select count(*) filter (where rk % 2 = 0) into k from calc_m;
    return format('이번 라운드 승리 예상 팀(완전 박빙 경기 제외 %s팀) 중 FIFA 랭킹이 짝수인 팀은 %s', (select count(*) from calc_m),
                  case k when 0 then '없습니다' else k || '팀입니다' end);
  end if;

  -- 대륙별 랭킹 합: 이번 라운드 경기에 나오는 대륙 하나를 골라서
  select ci.continent into v_cont
  from matches mt join rooms r on r.id = mt.room_id join country_info ci on ci.code in (mt.home, mt.away)
  where mt.room_id = p_room and mt.game_round = r.round order by random() limit 1;
  select coalesce(sum(rk), 0), count(*) into n, k from calc_m where calc_m.cont = v_cont;
  return case when k = 0 then format('이번 라운드 승리 예상 팀 중 %s 국가는 없습니다', v_cont)
              else format('이번 라운드 승리 예상 팀 중 %s 국가들의 FIFA 랭킹 합은 %s입니다', v_cont, n) end;
end $$;
revoke execute on function card_text(uuid, text) from public, anon, authenticated;

commit;
