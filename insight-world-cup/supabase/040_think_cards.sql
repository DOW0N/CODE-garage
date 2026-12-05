-- 생각·계산이 필요한 A카드 16장 추가 (A41~A56)
--   A41~44 이변 개수: "이번 라운드 4경기 중 FIFA 랭킹이 낮은 팀이 이길 것 같은 경기는 1경기입니다" (어느 경기인지는 직접 찾기)
--   A45~48 랭킹 차이: "4강 진출 예상 팀 중 FIFA 랭킹 최고·최저 팀의 차이는 20 이상입니다" (4강 라운드부터는 결승 두 팀 차이)
--   A49~52 대륙 조합: "4강 진출 예상 4팀은 모두 다른 대륙입니다" / "결승 진출 예상 두 팀은 같은 대륙입니다"
--   A53~56 왼쪽 vs 오른쪽: "대진표 왼쪽에서 올라오는 결승 팀이 오른쪽 팀보다 FIFA 랭킹이 높습니다"
--   3·4위전·결승 라운드(결승 두 팀이 이미 공개)에서 A45~56 은 승부 예측을 준다
-- 기존 card_text 는 card_text_039 로 이름만 바꿔 그대로 쓰고, 새 card_text 가 A41 이상만 따로 만든다
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (039 다음, 한 번만 실행)

insert into cards (id, grade, title, body)
select format('A%s', i), 'A', case (i - 41) / 4 when 0 then '이변 개수 퀴즈' when 1 then 'FIFA 랭킹 차이 퀴즈'
                                               when 2 then '대륙 조합 퀴즈' else '왼쪽 vs 오른쪽 퀴즈' end, ''
from generate_series(41, 56) i
on conflict (id) do update set title = excluded.title;

do $$ begin
  if to_regprocedure('card_text_039(uuid, text)') is null then
    alter function card_text(uuid, text) rename to card_text_039;
  end if;
end $$;
revoke execute on function card_text_039(uuid, text) from public, anon, authenticated;

create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  n int := substr(p_card, 2)::int;
  st text; -- 이번 라운드 단계 (R32 R16 QF SF F)
  nk int;
  ps text[];
  t text;
  wp int; cnt int;
begin
  if left(p_card, 1) <> 'A' or n < 41 then return card_text_039(p_room, p_card); end if;
  if not exists (select 1 from round_matches(p_room)) then return '이번 라운드 경기가 아직 정해지지 않았습니다.'; end if;
  select mt.stage into st from matches mt join rooms r on r.id = mt.room_id
  where mt.room_id = p_room and mt.game_round = r.round and mt.stage <> '3P' limit 1;

  if n <= 44 then -- 이변 개수: 실력상 이길 팀이 FIFA 랭킹은 더 낮은(숫자가 큰) 경기 수
    select count(*) filter (where d <> 0), count(*) filter (where d = 0),
           count(*) filter (where (case when d > 0 then hi.fifa_rank > ai.fifa_rank else ai.fifa_rank > hi.fifa_rank end) and d <> 0)
      into cnt, nk, wp
    from round_matches(p_room) m join country_info hi on hi.code = m.home join country_info ai on ai.code = m.away;
    return format('이번 라운드 %s경기 중 FIFA 랭킹이 낮은 팀이 이길 것 같은 경기는 %s', cnt + nk,
                  case wp when 0 then '없습니다' else wp || '경기입니다' end)
           || case when nk > 0 then format(' (완전 박빙 %s경기 제외)', nk) else '' end;
  end if;

  if st is null or st = 'F' then -- 3·4위전·결승 라운드: 결승 두 팀이 이미 공개돼 퀴즈 대신 승부 예측
    select verdict(home, away, d) into t from round_matches(p_room) limit 1;
    return '승부 예측: ' || t;
  end if;

  if n <= 48 then -- 랭킹 차이 (5 단위로 이상/미만)
    nk := case when st = 'SF' then 2 else 4 end;
    select max(ci.fifa_rank) - min(ci.fifa_rank) into wp from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x;
    t := case nk when 2 then '결승 진출 예상 두 팀의 FIFA 랭킹 차이는' else '4강 진출 예상 팀 중 FIFA 랭킹 가장 높은 팀과 가장 낮은 팀의 차이는' end;
    if random() < 0.5 or wp < 5 then
      return format('%s %s 미만입니다', t, (wp / 5 + 1) * 5);
    end if;
    return format('%s %s 이상입니다', t, wp / 5 * 5);
  end if;

  if n <= 52 then -- 대륙 조합
    nk := case when st = 'SF' or random() < 0.5 then 2 else 4 end;
    select count(distinct ci.continent), min(ci.continent) into wp, t from unnest(projected(p_room, nk)) x join country_info ci on ci.code = x;
    if nk = 2 then
      return case wp when 1 then '결승 진출 예상 두 팀은 같은 대륙 국가입니다' else '결승 진출 예상 두 팀은 서로 다른 대륙 국가입니다' end;
    end if;
    return case wp when 1 then '4강 진출 예상 4팀은 모두 같은 대륙 국가입니다'
                   when 4 then '4강 진출 예상 4팀은 모두 다른 대륙 국가입니다'
                   else format('4강 진출 예상 4팀은 %s개 대륙 국가로 이루어집니다', wp) end;
  end if;

  -- 왼쪽 vs 오른쪽: projected(2) 는 [왼쪽 절반 승자, 오른쪽 절반 승자]
  ps := projected(p_room, 2);
  select (select fifa_rank from country_info where code = ps[1]) < (select fifa_rank from country_info where code = ps[2]) into strict t;
  return format('대진표 왼쪽에서 올라오는 결승 팀이 오른쪽 팀보다 FIFA 랭킹이 %s', case when t::boolean then '높습니다 (순위 숫자가 더 작음)' else '낮습니다 (순위 숫자가 더 큼)' end);
end $$;
revoke execute on function card_text(uuid, text) from public, anon, authenticated;
