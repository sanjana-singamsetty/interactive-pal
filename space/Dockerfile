# Hugging Face Space (Docker, free CPU): llama.cpp server with the fine-tuned GGUF, plus the Streamlit app.
# The model is downloaded from the Hub when the Space starts, so the image stays small.
FROM ghcr.io/ggml-org/llama.cpp:server

USER root
# Python 3.12 from uv, whatever Python the base image has.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV HOME=/home/pal UV_PYTHON_INSTALL_DIR=/opt/python
WORKDIR /home/pal/app
COPY requirements.txt .
RUN uv venv -p 3.12 /opt/venv && VIRTUAL_ENV=/opt/venv uv pip install --no-cache -r requirements.txt "psycopg[binary]>=3.2"
COPY . .
RUN chmod +x start.sh && mkdir -p /home/pal/data /home/pal/.cache && chown -R 1000:1000 /home/pal

# Spaces run as user 1000.
USER 1000
ENV PATH=/opt/venv/bin:$PATH \
    LLM_BASE_URL=http://127.0.0.1:8080/v1 LLM_MODEL=pal-story LLM_BACKEND=llamacpp THINKING=none \
    METERS=off DATABASE_URL=sqlite:////home/pal/data/pal.db
EXPOSE 7860
ENTRYPOINT []
CMD ["./start.sh"]
