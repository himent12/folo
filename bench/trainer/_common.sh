# Shared helpers for bench/trainer/*.sh (sourced by cold_start.sh, warm_start.sh, first_epoch.sh, slow_write.sh).
ROW10_TRAIN=(train --data D:/folo-bench/data --model folo-n --batch 16 --imgsz 640 --workers 8 --close-mosaic 0 --device gpu:0)

parse_epoch_dur() { # [metrics_jsonl] -> sets dur
  dur=""
  if [ -n "${1:-}" ]; then
    dur=$(grep -s '"event":"epoch"' "$1" | grep -o '"duration_s":[0-9.]*' | cut -d: -f2 | head -1)
  fi
}

parse_compile_log() { # log_file [metrics_jsonl] -> sets trace, first, dur
  trace=$(grep '^folo-gpu: compiled' "$1" | tail -1 | sed 's/^folo-gpu: //')
  first=$(grep '^folo-gpu: .* first uses' "$1" | tail -1 | sed 's/^folo-gpu: //')
  parse_epoch_dur "${2:-}"
}

parse_compile_text() { # text [metrics_jsonl] -> sets trace, first, dur
  trace=$(printf '%s\n' "$1" | grep '^folo-gpu: compiled' | tail -1 | sed 's/^folo-gpu: //')
  first=$(printf '%s\n' "$1" | grep '^folo-gpu: .* first uses' | tail -1 | sed 's/^folo-gpu: //')
  parse_epoch_dur "${2:-}"
}

run_failure_reason() { # exit_code need_dur dur -> prints failure reason (empty if ok)
  local why=""
  [ "$2" = 1 ] && [ -z "$3" ] && why="no epoch record"
  [ "$1" -eq 124 ] && why="timed out${why:+, $why}"
  [ "$1" -ne 0 ] && [ "$1" -ne 124 ] && why="exit $1${why:+, $why}"
  printf '%s' "$why"
}

wall_diff() { awk "BEGIN{print $2 - $1}"; }
