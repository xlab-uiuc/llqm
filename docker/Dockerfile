FROM ubuntu:24.04

# Copy the codebase into the container

WORKDIR /app
COPY qem_profiler .

# Install necessary packages

RUN docker/install_apt.sh

# Install the necessary python libraries

RUN docker/install_python.sh

# Define the entry point

ENTRYPOINT ["docker/entry.sh"]
