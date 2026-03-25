FROM python:3.11-slim

WORKDIR /app

# Install build tools for some packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Default command — override in docker-compose.yml
CMD ["python", "auto_train_loop.py"]
