#!/bin/bash
# One check on Rysy, run there (autopilot.sbatch calls it every 30 minutes). Our QOS allows 2 nodes
# per user, and Slurm otherwise keeps choosing a third node for pending jobs, which then wait
# forever. So while we run on 2 nodes, pending GPU jobs exclude every other node (either of ours
# can take them, whichever frees a GPU and CPUs first); with fewer, the exclusion is cleared.
# Also warns when the file count nears the quota. Prints one line per action.
cd ~/alphagen
ours=$(squeue -u $USER -h -t R -o %N | tr ',' '\n' | grep . | sort -u)
if [ "$(echo "$ours" | grep -c .)" -ge 2 ]; then
  exc=$(sinfo -p gpu -h -N -o %N | sort -u | grep -vxF "$ours" | paste -sd,)
else
  exc=""
fi
squeue -u $USER -h -r -t PD -o "%i|%b|%r" | while IFS='|' read -r job gres reason; do
  case "$gres" in *gpu*) ;; *) continue ;; esac
  [ "$reason" = JobHeldUser ] && continue
  cur=$(scontrol show job "$job" | sed -n 's/.*ExcNodeList=\([^ ]*\).*/\1/p')
  [ "$cur" = "(null)" ] && cur=""
  want=$exc
  if [ "$([ -n "$cur" ] && scontrol show hostnames "$cur" | sort | paste -sd,)" != "$want" ]; then
    scontrol update job "$job" ExcNodeList="$want" && echo "job $job excludes nodes: ${want:-none}"
  fi
done
files=$(lfs quota -u $USER /lu/tetyda/home | tail -1 | awk '{gsub(/\*/,"",$6); print $6}')
[ "${files:-0}" -gt 274000 ] && echo "WARNING file count $files (soft limit 275771)"
true
