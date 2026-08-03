#!/bin/bash

# Installs all the necessary APT packages

apt-get update

apt-get install -y \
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
