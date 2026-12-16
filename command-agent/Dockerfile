FROM rust:bookworm AS builder

# System SQLite avoids compiling sqlite3.c from source (GCC ICE at -O3)
RUN apt-get update && apt-get install -y libsqlite3-dev && rm -rf /var/lib/apt/lists/*

# Build command-agent
WORKDIR /build/command-agent
COPY Cargo.toml Cargo.toml
COPY src src
RUN cargo build --release

# Build continuity CLI (source copied into context by Makefile)
WORKDIR /build/continuity
COPY .continuity-src/ .
RUN RUST_MIN_STACK=33554432 CARGO_BUILD_JOBS=2 cargo build --release -p continuity

FROM debian:bookworm-slim

# Toolchains for the Pando implementations (Rust, Go, Kotlin). Debian's own go
# (1.19) and gradle (4.4) are far too old, so both come from upstream tarballs;
# the JDK is fine from apt. Bump these two when the upstream moves.
ARG GO_VERSION=1.27.1
ARG GRADLE_VERSION=9.7.1
ARG TEA_VERSION=0.16.0
ARG TEA_SHA256=92e0c966c98be0c6ca4c80b1912d08ff7887c7cb55e123542fa541842d875149

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    openjdk-17-jdk-headless \
    unzip \
    python3 \
    python3-pip \
    python3-pytest \
    python3-venv \
    ca-certificates \
    libssl-dev \
    libsqlite3-0 \
    libsqlite3-dev \
    iputils-ping \
    net-tools \
    pkg-config \
    jq \
    ripgrep \
    bash \
    coreutils \
    neovim \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3 /usr/bin/python

# Go: official linux-amd64 tarball. GOTOOLCHAIN=local stops `go mod init` from
# fetching a newer toolchain at run time; the agent uses what the image has.
RUN curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz" | tar -C /usr/local -xz
ENV PATH="/usr/local/go/bin:${PATH}" \
    GOTOOLCHAIN=local

# Gradle: official binary zip. Kotlin itself is not installed system-wide; the
# Kotlin Gradle plugin brings the compiler, and it is pre-fetched below.
RUN curl -fsSL -o /tmp/gradle.zip "https://services.gradle.org/distributions/gradle-${GRADLE_VERSION}-bin.zip" \
    && unzip -q /tmp/gradle.zip -d /opt \
    && ln -s "/opt/gradle-${GRADLE_VERSION}/bin/gradle" /usr/local/bin/gradle \
    && rm /tmp/gradle.zip

# A minimal Kotlin/JVM project the agent can copy instead of running the
# interactive `gradle init`. Also used below to warm the Gradle cache.
COPY kotlin-template /opt/kotlin-template

RUN useradd -m -s /bin/bash agent
RUN mkdir -p /workspace /scratch && chown agent:agent /workspace /scratch

# Off the agent's PATH, deliberately. `/usr/local/bin` is searched by every
# bare word the agent runs, and on 2026-09-26 a pasted `ls` of the alex repo
# was executed line by line: every line failed with "not found" except
# `command-agent`, which is both a directory in that repo and this binary. A
# second daemon started inside the container, logged its banner into the
# conversation and panicked on AddrInUse against the first one.
#
# The agent never has a reason to call it -- it talks to it over HTTP on port
# 3000 -- so the name simply should not resolve.
COPY --from=builder /build/command-agent/target/release/command-agent /opt/alex/command-agent
COPY --from=builder /build/continuity/target/release/continuity /usr/local/bin/continuity

# Install Rust toolchain for agent user
USER agent
RUN git config --global user.name "Agent" && git config --global user.email "agent@alex.local"
ENV RUSTUP_HOME=/home/agent/.rustup
ENV CARGO_HOME=/home/agent/.cargo
# Both components are named rather than left to the profile. `minimal` does
# not promise rustfmt, and the image has been carrying one anyway -- which
# means a rebuild against a rustup that drops it would take `cargo fmt` away
# with no error at build time and a puzzled agent at run time. Naming them
# costs a few seconds and makes the image say what it contains.
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable --profile minimal \
    && . "$CARGO_HOME/env" && rustup component add clippy rustfmt
ENV GOPATH=/home/agent/go
ENV PATH="/home/agent/.cargo/bin:/home/agent/go/bin:${PATH}"

# Warm the Gradle cache as the agent user: Kotlin plugin, compiler, stdlib,
# kotlin-test and JUnit land in /home/agent/.gradle, so the first build in a
# fresh container does not spend minutes downloading them.
RUN cp -r /opt/kotlin-template /tmp/warm \
    && gradle -p /tmp/warm build --no-daemon -q \
    && rm -rf /tmp/warm

USER root
RUN apt-get update && apt-get install -y python3-yaml xz-utils && rm -rf /var/lib/apt/lists/*

# Pinned amd64 release, like the Go toolchain above.
RUN curl -fsSL -o /tmp/tea.xz "https://gitea.com/gitea/tea/releases/download/v${TEA_VERSION}/tea-${TEA_VERSION}-linux-amd64.xz" \
    && echo "${TEA_SHA256}  /tmp/tea.xz" | sha256sum -c - \
    && xz -d /tmp/tea.xz \
    && install -m 755 /tmp/tea /usr/local/bin/tea \
    && rm /tmp/tea

COPY --chmod=755 scripts/alex-skills /usr/local/bin/alex-skills
COPY --chmod=755 scripts/agent-entrypoint /usr/local/bin/agent-entrypoint
COPY skills /opt/alex/skills

USER agent
# Refresh this layer on rebuild: BuildKit secret contents are not cache keys.
ARG TEA_CONFIG_REVISION=manual
ARG GITEA_URL
ARG GITEA_SSH_HOST
RUN --mount=type=secret,id=gitea_token,required=true,uid=1000 \
    agent-entrypoint --configure-from /run/secrets/gitea_token
WORKDIR /workspace

EXPOSE 3000

ENTRYPOINT ["agent-entrypoint"]
CMD ["/opt/alex/command-agent"]
