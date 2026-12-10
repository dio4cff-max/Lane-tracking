#!/usr/bin/env bash
# Nav2 vs hdm_node (LiDAR only, current code) on the same 5 seeded hospital worlds, one after the other.
cd "$(dirname "$0")/.." || exit 1
source /opt/ros/jazzy/setup.bash
for k in 1 2 3 4 5; do
  o=runs/nav2_rep/seed_$k; [[ -f $o/run.csv ]] && grep -q "NAV2 RESULT" $o/route.log 2>/dev/null && continue
  mkdir -p runs/nav2_rep; rm -rf $o
  (cd nav2 && nice -n 5 ./run_nav2.sh --out ../$o --seconds 1500 --seed $k > ../$o.out 2>&1)
  for i in $(seq 1 60); do pgrep -f "[g]z sim -s -r .*nav2_rep" > /dev/null || break; sleep 2; done
  echo "nav2 seed $k: $(tail -1 $o/route.log)"
done
ROS_DOMAIN_ID=45 ./batch_runs.sh hdm_lidar 5 1 -- --world hospital
python3 nav2/eval_run.py runs/nav2_rep/seed_? runs/batch/hdm_lidar/seed_?
echo ALL DONE
