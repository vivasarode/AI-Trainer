FROM python:3.10

# Hugging Face Rule 1: Non-root user (ID 1000)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Requirements install karo
COPY --chown=user ./requirements.txt requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Tumhara saara code (app.py, inference.py) copy karo
COPY --chown=user . /app

# Hugging Face Rule 2: Run Uvicorn on Port 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]