#!/usr/bin/env bash

docker build -t pmldemo .
docker run --rm -it pmldemo
