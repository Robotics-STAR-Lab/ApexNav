ARG ROS_IMAGE=public.ecr.aws/docker/library/ros:jazzy-ros-base
FROM ${ROS_IMAGE}
ARG DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

# The normal build uses the image's signed repositories. A prepared offline
# build context can instead supply the matching debs and pinned git checkouts.
RUN --mount=type=bind,source=.,target=/inputs \
    if [[ -d /inputs/pkgcache ]]; then \
        apt-get install -y --no-install-recommends /inputs/pkgcache/*.deb; \
    else \
        apt-get update && apt-get install -y --no-install-recommends \
          build-essential git cmake libeigen3-dev libarmadillo-dev libompl-dev libpcl-dev \
          ros-jazzy-cv-bridge ros-jazzy-pcl-conversions ros-jazzy-message-filters \
          ros-jazzy-sensor-msgs-py ros-jazzy-tf-transformations \
          python3-opencv python3-scipy python3-pytest python3-venv; \
    fi && rm -rf /var/lib/apt/lists/*

RUN --mount=type=bind,source=.,target=/inputs \
    for spec in "osqp/osqp 0dd00a578cf1c2691c5c379965d504c75bf6cfad" \
                "robotology/osqp-eigen 85c37623774c682db396505f0d4ea677040c2557"; do \
        read -r repo commit <<< "$spec"; \
        project="${repo##*/}"; \
        src="/tmp/$project"; \
        if [[ -d "/inputs/$project" ]]; then \
            cp -a "/inputs/$project" "$src"; \
        else \
            git init -q "$src"; \
            git -C "$src" remote add origin "https://github.com/$repo.git"; \
            git -C "$src" fetch --depth 1 origin "$commit"; \
            git -C "$src" checkout --detach FETCH_HEAD; \
            git -C "$src" submodule update --init --recursive --depth 1; \
        fi; \
        test "$(git -C "$src" rev-parse HEAD)" = "$commit"; \
        cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release \
          -DUNITTESTS=OFF -DBUILD_TESTING=OFF -DPRINTING=ON; \
        cmake --build "$src/build" --parallel 3; \
        cmake --install "$src/build"; \
        rm -rf "$src"; \
    done; ldconfig

ENV ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=64
WORKDIR /ws
