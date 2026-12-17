# The container this project's tests run in, on whichever machine runs a plan. board-plan builds it from the plan's
# base commit when the machine does not have it. It has no network while tests run, so install everything here.
# Change the tag in board-plan.json ("<project>-test:N") whenever this file or requirements.txt changes.
FROM python:3.12-slim
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
# CPU-only PyTorch for unit tests of the learned method (no GPU in tests).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
WORKDIR /work
