FROM node:24-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
WORKDIR /app/server
ENV PYTHONUNBUFFERED=1
COPY server/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# 모델은 거의 바뀌지 않으므로 코드보다 먼저 받아 다음 빌드에서 다시 쓴다
COPY server/config.py ./
COPY server/tools/__init__.py server/tools/get_model.py tools/
RUN python -m tools.get_model
COPY server/ ./
COPY --from=web /web/dist /app/web/dist
# 기록은 /app/server/data에 쌓인다. 저장 공간(볼륨)을 여기에 붙인다.
# 호스팅 서비스의 프록시를 거쳐서만 접속되므로 프록시가 알려주는 접속 주소를 믿는다
CMD ["sh", "-c", "exec uvicorn app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
