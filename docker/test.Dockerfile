# The container this project's tests run in, on whichever machine runs a plan. board-plan builds it from the plan's
# base commit when the machine does not have it. It has no network while tests run, so install everything here.
# Change the tag in board-plan.json ("<project>-test:2") whenever this file changes, or machines keep the old image.
FROM python:3.12-slim
RUN pip install --no-cache-dir pytest
# RUN pip install --no-cache-dir -r requirements.txt   (after a COPY of the file)
WORKDIR /work
