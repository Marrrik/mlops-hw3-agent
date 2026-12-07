#!/usr/bin/env bash
# Create .env from .env.example with random secrets. Existing .env is never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .env ]; then
  echo ".env already exists, keeping it"
  exit 0
fi
rand() { head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'; }
while IFS= read -r line; do
  if [[ "$line" == *=CHANGE_ME ]]; then
    echo "${line%CHANGE_ME}$(rand)"
  elif [[ "$line" == HOST_UID=* ]]; then
    echo "HOST_UID=$(id -u)"
  elif [[ "$line" == HOST_GID=* ]]; then
    echo "HOST_GID=$(id -g)"
  else
    echo "$line"
  fi
done < .env.example > .env
chmod 600 .env
echo "created .env (random secrets; set LLM_BASE_URL/LLM_API_KEY for your model endpoint)"
