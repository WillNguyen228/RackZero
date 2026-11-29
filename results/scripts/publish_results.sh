#!/usr/bin/env bash
# Waits for the engine rerun (pid 3457080
3457090) to finish, commits its results, and pushes (retrying until the push is accepted).
cd ~/RackZero
while kill -0 3457080
3457090 2>/dev/null; do sleep 60; done
cp runs/*.txt results/ && cp runs/*.sh results/scripts/
cp runs/macondo-sim.jsonl runs/magpie.jsonl results/studies/ 2>/dev/null
git add results
git commit -q -m "Results: Macondo simming bot and MAGPIE matches

$(grep -E 'MACONDO-SIM|MAGPIE' runs/vs-sim.txt | tail -2)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
for i in $(seq 1 300); do
  timeout 60 git push origin tdx && { echo PUSHED; exit 0; }
  sleep 600
done
