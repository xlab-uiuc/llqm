FROM ubuntu:24.04

# Install necessary packages

RUN apt-get update && apt-get install -y \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    libssl-dev \
    libffi-dev \
    libxml2-dev \
    libxslt1-dev \
    zlib1g-dev \
    linux-tools-generic \
    pcm

# Copy the codebase into the container

WORKDIR /app
COPY . .

# Install the profiler package

RUN pip3 install --break-system-packages -e .

# Define the entry point

ENTRYPOINT ["docker/entry.sh"]
