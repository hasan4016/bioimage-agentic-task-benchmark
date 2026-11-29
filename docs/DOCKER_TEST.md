# Offline container test

Date: 2026-11-29

The packaged task (`release/`, built by `scripts/package_task.py`) was built into a Docker image and the expert solution was run inside it with networking disabled.

| Item | Value |
|---|---|
| Base image | python:3.14-slim |
| Pinned packages | numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-image 0.26.0, tifffile 2026.11.16 |
| Image contents | agent-visible files only (`release/task`); the answer key and the solution are mounted read-only at run time |
| Network check | `docker run --network none` : a request to https://example.com fails with "Temporary failure in name resolution" |
| Result | the expert solution wrote all four deliverables and scored 99.8 with the v1 grader, the same as the local run |

Commands:

    python scripts/package_task.py
    docker build -t cell-task release/
    docker run --rm --network none --user "$(id -u):$(id -g)" \
      -v "$PWD/release/hidden:/hidden:ro" \
      -v "$PWD/release/task_out_docker:/workspace/output" \
      cell-task python /hidden/solution.py
    python release/hidden/grader.py release/task_out_docker

Limits: this tests the task and the expert solution only, not an AI agent running in a container. The base image tag is not pinned to a digest.
