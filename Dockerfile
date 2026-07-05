FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/

RUN pip install --no-cache-dir .

COPY benchmarks/ benchmarks/

ENTRYPOINT ["python", "-m", "ia02.cli"]
CMD ["play", "--n", "5", "--k", "4", "--opponent", "mcts", "--time-budget", "2.0"]
