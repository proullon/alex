#!/bin/sh
mkdir -p /logs/verifier
printf 'hello from alex\n' > /tmp/expected-result
if cmp -s /app/result.txt /tmp/expected-result; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
