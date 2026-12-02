# Shared helpers for bench/trainer/*.sh (sourced by cold_start.sh, warm_start.sh, first_epoch.sh, slow_write.sh).
ROW10_TRAIN=(train --data D:/folo-bench/data --model folo-n --batch 16 --imgsz 640 --workers 8 --close-mosaic 0 --device gpu:0)

parse_compile_log() { # log_file [metrics_jsonl] -> sets trace, first, dur
  trace=$(grep '^folo-gpu: compiled' "$1" | tail -1 | sed 's/^folo-gpu: //')
  first=$(grep '^folo-gpu: .* first uses' "$1" | tail -1 | sed 's/^folo-gpu: //')
  dur=""
  [ -n "${2:-}" ] && dur=$(grep -s '"event":"epoch"' "$2" | grep -o '"duration_s":[0-9.]*' | cut -d: -f2 | head -1)
}

run_failure_reason() { # exit_code need_dur dur -> prints failure reason (empty if ok)
  local why=""
  [ "$2" = 1 ] && [ -z "$3" ] && why="no epoch record"
  [ "$1" -eq 124 ] && why="timed out${why:+, $why}"
  [ "$1" -ne 0 ] && [ "$1" -ne 124 ] && why="exit $1${why:+, $why}"
  printf '%s' "$why"
}

wall_diff() { awk "BEGIN{print $2 - $1}"; }
