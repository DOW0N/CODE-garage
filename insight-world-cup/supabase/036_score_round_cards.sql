-- 1) 최종 점수에서 정보 카드값을 뺀다: 점수 = 우승 적중 + 3위 적중 + 남은 칩 (카드는 진짜 비용)
-- 2) B·A 정보 카드는 이번 라운드 경기에 나오는 팀들의 정보만 준다 (S 카드는 그대로 대회 전체)
-- Supabase 대시보드 → SQL Editor → 새 쿼리(+)에 전체를 붙여 넣고 Run 한다. (035 다음, 한 번만 실행)

-- 이번 라운드 경기에 나오는 팀들의 전력 (경기가 아직 없으면 대회 전체)
create or replace function round_strength(p_room uuid)
returns table (code text, strength int, cond int, name_value int, alive boolean, rnk int)
language sql stable security definer set search_path = public as $$
  with rt as (
    select unnest(array[m.home, m.away]) as code
    from matches m join rooms r on r.id = m.room_id
    where m.room_id = p_room and m.game_round = r.round
  )
  select s.* from room_strength(p_room) s
  where s.code in (select code from rt) or not exists (select 1 from rt);
$$;
revoke execute on function round_strength(uuid) from public, anon, authenticated;

-- 점수: 028 그대로, 합계에서 card_spent 만 뺀다 (invested 칸은 '카드에 쓴 칩' 표시용으로 남긴다)
create or replace function room_scores(p_room uuid)
returns table (user_id uuid, nickname text, champion text, third text,
               champ_pts numeric, third_pts numeric, chips numeric, invested numeric, score numeric,
               champ_left numeric, third_left numeric)
language sql stable security definer set search_path = public as $$
  with res as (
    select (select winner from matches where room_id = p_room and stage = 'F') as champ,
           (select winner from matches where room_id = p_room and stage = '3P') as thr
  ), t as (
    select rp.user_id, rp.nickname, p.champion, p.third, pc.chips, pc.card_spent, res.champ, res.thr,
           coalesce(p.champion_early, false) as c_early,
           coalesce(p.third_early, false) as t_early,
           exists (select 1 from matches m where m.room_id = p_room and m.stage = 'SF' and p.third in (m.home, m.away)) as t_sf,
           exists (select 1 from matches m where m.room_id = p_room and m.stage = 'F' and p.third in (m.home, m.away)) as t_final,
           exists (select 1 from matches m where m.room_id = p_room and m.stage = 'SF' and m.winner is not null
                   and m.winner <> p.third and p.third in (m.home, m.away)) as t_sf_lost
    from room_players rp
    join player_chips pc on pc.room_id = rp.room_id and pc.user_id = rp.user_id
    left join predictions p on p.room_id = rp.room_id and p.user_id = rp.user_id
    cross join res
    where rp.room_id = p_room
  ), s as (
    select *,
           case when champion = champ then (case when c_early then 50 else 25 end) else 0 end::numeric as champ_pts,
           case when third = thr then (case when t_early then 25 else 12.5 end)
                when t_early and t_sf then 10 else 0 end::numeric as third_pts,
           case when champ is null and champion is not null and is_alive(p_room, champion)
                then (case when c_early then 50 else 25 end) else 0 end::numeric as champ_left,
           -- 3위가 될 수 있는 팀: 아직 살아 있고 결승에 안 갔거나, 4강에서 져서 3위전을 기다리는 팀
           case when thr is null and third is not null
                     and ((is_alive(p_room, third) and not t_final) or t_sf_lost)
                then (case when t_early then 25 - (case when t_sf then 10 else 0 end) else 12.5 end) else 0 end::numeric as third_left
    from t
  )
  select user_id, nickname, champion, third, champ_pts, third_pts, chips, card_spent,
         champ_pts + third_pts + chips, champ_left, third_left
  from s;
$$;

-- 카드 내용: 031 그대로, B·A 는 round_strength(이번 라운드 팀)에서 고른다
create or replace function card_text(p_room uuid, p_card text) returns text
language plpgsql volatile security definer set search_path = public as $$
declare
  g text := left(p_card, 1);
  n int := substr(p_card, 2)::int;
  r rooms;
  a record; b record; c record; m record;
  t text; t2 text;
  cnt int;
begin
  select * into r from rooms where id = p_room;
  cnt := array_length(r.teams, 1); -- 32강 32팀 / 16강 16팀

  -- ===== B등급: 1~2팀의 작은 사실 하나 =====
  if g = 'B' and n <= 6 then -- 1:1 전력 비교
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    select * into b from round_strength(p_room) where code <> a.code order by (not alive), random() limit 1;
    if a.strength = b.strength then return format('%s vs %s: 두 팀의 실제 전력이 같습니다.', a.code, b.code); end if;
    return format('%s vs %s: 실제 전력이 더 높은 팀은 %s입니다.', a.code, b.code,
                  case when a.strength > b.strength then a.code else b.code end);

  elsif g = 'B' and n <= 12 then -- 컨디션 상태
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 이번 대회 컨디션: %s', a.code,
                  case when a.cond >= 2 then '좋음' when a.cond <= -2 then '나쁨' else '보통' end);

  elsif g = 'B' and n <= 18 then -- 상위 16 여부
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    return format('%s는 실제 전력 상위 %s개국 안에 %s.', a.code, cnt / 2,
                  case when a.rnk <= cnt / 2 then '듭니다' else '들지 못합니다' end);

  elsif g = 'B' and n <= 24 then -- 이번 라운드 한 경기의 전력 차이 (누가 센지는 알려주지 않음)
    select mt.home, mt.away, h.strength - w.strength as d into m
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round order by random() limit 1;
    return format('이번 라운드 %s vs %s: %s', m.home, m.away,
                  case when abs(m.d) <= 1 then '두 팀 실제 전력이 거의 같습니다' when abs(m.d) <= 3 then '한 팀이 조금 더 강합니다' else '한 팀이 확실히 더 강합니다' end);

  elsif g = 'B' and n >= 31 then -- 팀 소식 (부상·복귀·불화). 소식 있는 팀이 더 자주 나온다
    select rc.code, rc.news into a from room_condition rc where rc.room_id = p_room and rc.code in (select code from round_strength(p_room))
    order by (not is_alive(p_room, rc.code)), (rc.news is null and random() < 0.6), random() limit 1;
    return format('%s 팀 소식: %s', a.code, coalesce(a.news, '특별한 부상·불화 소식 없음'));

  elsif g = 'B' then -- 컨디션 비교
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    select * into b from round_strength(p_room) where code <> a.code order by (not alive), random() limit 1;
    if a.cond = b.cond then return format('%s와 %s의 컨디션은 같습니다.', a.code, b.code); end if;
    return format('%s와 %s 중 컨디션이 더 좋은 팀: %s', a.code, b.code,
                  case when a.cond > b.cond then a.code else b.code end);

  -- ===== A등급: 여러 팀 사이의 부분적인 비교 =====
  elsif g = 'A' and n <= 4 then -- 무작위 3팀 중 최강
    select string_agg(code, ', ' order by code), (array_agg(code order by rnk))[1] into t, t2
    from (select * from round_strength(p_room) order by (not alive), random() limit 3) x;
    return format('%s 중 실제 전력이 가장 높은 팀: %s', t, t2);

  elsif g = 'A' and n <= 8 then -- 순위 구간 (4구간: 32강 8칸, 16강 4칸)
    select * into a from round_strength(p_room) order by (not alive), random() limit 1;
    return format('%s의 실제 전력 순위: %s~%s위 (%s개국 중)', a.code, (a.rnk - 1) / (cnt / 4) * (cnt / 4) + 1,
                  (a.rnk - 1) / (cnt / 4) * (cnt / 4) + cnt / 4, cnt);

  elsif g = 'A' and n <= 12 then -- 컨디션 좋은 팀 1 · 나쁜 팀 1
    select code into t from round_strength(p_room) where cond >= 2 order by (not alive), random() limit 1;
    select code into t2 from round_strength(p_room) where cond <= -2 order by (not alive), random() limit 1;
    return format('컨디션 좋은 팀: %s / 컨디션 나쁜 팀: %s', coalesce(t, '없음'), coalesce(t2, '없음'));

  elsif g = 'A' and n <= 16 then -- 과소평가된 팀 1곳 (명성보다 실제 전력이 높음)
    select code into t from round_strength(p_room)
    order by (not alive), strength - name_value desc, random() limit 1; -- 몇 팀 안에서도 늘 참이 되게 "가장"
    return format('이번 라운드 팀 중 명성에 비해 실제 전력이 가장 높은 팀: %s', t);

  elsif g = 'A' and n >= 21 then -- 부상·복귀·불화 소식 2팀
    select string_agg(format('%s (%s)', x.code, x.news), ' / ') into t
    from (select rc.code, rc.news from room_condition rc where rc.room_id = p_room and rc.news is not null
            and rc.code in (select code from round_strength(p_room))
          order by (not is_alive(p_room, rc.code)), random() limit 2) x;
    return format('부상·불화 소식: %s', coalesce(t, '없음'));

  elsif g = 'A' then -- 이번 라운드 이변 후보 경기
    select mt.home, mt.away into m
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round order by abs(h.strength - w.strength), random() limit 1;
    return format('이번 라운드 실제 전력 차이가 가장 작은 경기: %s vs %s', m.home, m.away);

  -- ===== S등급: 대회 전체의 순위·우승 후보 =====
  elsif p_card = 'S01' then
    select * into a from room_strength(p_room) where rnk = 1;
    return format('이번 대회 실제 전력 1위: %s%s', a.code, case when a.alive then '' else ' (이미 탈락)' end);

  elsif p_card = 'S02' then
    select string_agg(format('%s위 %s%s', rnk, code, case when alive then '' else '(탈락)' end), ', ' order by rnk) into t
    from room_strength(p_room) where rnk <= 4;
    return format('실제 전력 상위 4개국: %s', t);

  elsif p_card = 'S03' then -- 블록별 최강팀 (왼쪽 = 대진표 앞쪽 절반, 오른쪽 = 뒤쪽 절반)
    select s.code into t from room_strength(p_room) s where s.code = any (r.teams[1:cnt / 2]) order by s.rnk limit 1;
    select s.code into t2 from room_strength(p_room) s where s.code = any (r.teams[cnt / 2 + 1:cnt]) order by s.rnk limit 1;
    return format('왼쪽 블록 실제 전력 1위: %s / 오른쪽 블록 실제 전력 1위: %s', t, t2);

  elsif p_card = 'S04' then
    select string_agg(format('%s위 %s', k, code), ', ' order by k) into t
    from (select code, row_number() over (order by rnk) as k from room_strength(p_room) where alive) x where k <= 3;
    return format('지금 남은 팀 중 실제 전력 상위 3팀: %s', t);

  else -- S05: 이번 라운드 모든 경기의 전력 우위 팀과 차이
    select string_agg(case when abs(h.strength - w.strength) <= 1 then format('%s vs %s → 거의 같음', mt.home, mt.away)
                                  else format('%s vs %s → %s %s', mt.home, mt.away,
                                       case when h.strength > w.strength then mt.home else mt.away end, diff_label(h.strength - w.strength)) end,
                      ' / ' order by mt.slot) into t
    from matches mt join room_strength(p_room) h on h.code = mt.home join room_strength(p_room) w on w.code = mt.away
    where mt.room_id = p_room and mt.game_round = r.round;
    return format('이번 라운드 전력 우위: %s', t);
  end if;
end $$;

