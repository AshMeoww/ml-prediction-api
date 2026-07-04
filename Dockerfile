# 1. Use a lightweight, official Python image
FROM python:3.10-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy only the requirements first (optimizes Docker caching)
COPY requirements.txt .

# 4. Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy your application code and trained models
COPY . .

# 6. Expose the port FastAPI runs on
EXPOSE 8000

# 7. Start the server dynamically binding to the port assigned by the cloud host
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]