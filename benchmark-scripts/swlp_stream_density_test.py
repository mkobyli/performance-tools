# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import swlp_stream_density as sad


class SADWindowTest(unittest.TestCase):
    def test_only_complete_unambiguous_scene_pairs_in_window(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        end = start + timedelta(seconds=40)

        def request(scene, second):
            return {"event": "Published BA request", "scene_id": scene,
                    "last_frame_ts": (start + timedelta(seconds=second)).isoformat()}

        def reply(second, **fields):
            return {"event": "BA queue: status update",
                    "timestamp": (start + timedelta(seconds=second)).isoformat(), **fields}

        events = [request("A", -1), reply(1), request("A", 2), request("B", 3),
                  reply(4), reply(5), request("A", 6), reply(7),
                  request("B", 8), reply(10, scene_id="B"), request("B", 39), reply(40)]
        with patch.object(sad.subprocess, "run") as run:
            run.return_value.stdout = "\n".join(
                json.dumps(dict(e, person_id=1, region_id="r")) for e in events)
            stats, counts = sad._collect_latency_from_docker_logs(start, end)
        self.assertEqual(counts, {"A": 1, "B": 1})
        self.assertEqual(stats["e2e_latency_avg_ms"], 1500)

    def test_file_latency_excludes_warmup_and_late_completions(self):
        with tempfile.TemporaryDirectory() as root:
            log = Path(root, "vlm_application_metrics_test.txt")
            log.write_text("".join(
                f"application=Scene-Understanding-Service id=suspcious-activity event={event} timestamp_ms={ts}\n"
                for a, b in [(100, 1100), (1200, 1500), (1550, 2000)]
                for event, ts in [("start", a), ("end", b)]))
            stats = sad._collect_latency_from_files(
                root, datetime.fromtimestamp(1, timezone.utc), datetime.fromtimestamp(2, timezone.utc))
        self.assertEqual(sad._extract_latency_value(stats, "max"), 300)

    def test_queue_latency_cannot_replace_missing_vlm(self):
        for metric in ("max", "avg"):
            stats = {"e2e_latency_max_ms": 2336, "e2e_latency_avg_ms": 1867}
            self.assertEqual(sad._extract_latency_value(stats, metric), 0)

    def test_short_baseline_and_silent_scene_retry_before_scaling(self):
        with tempfile.TemporaryDirectory() as root:
            bench = sad.SADStreamDensity(root, 10000, "max", 1, 60, 40, root, 5)
            counts = [{"A": 5}, {"A": 1}, {"A": 10}, {"A": 25}, {"A": 4, "B": 4}]
            windows = [({"e2e_latency_count": sum(c.values()), "e2e_latency_max_ms": 500}, c)
                       for c in counts]
            start = datetime(2026, 1, 1, tzinfo=timezone.utc)
            with patch.object(sad, "_docker_compose"), patch.object(sad, "_clean_metrics"), \
                    patch.object(sad, "_wait_for_ovms_ready", return_value=True), \
                    patch.object(sad, "_scale_pipeline_services") as scale, \
                    patch.object(sad, "_wait_for_scenes", side_effect=[
                        {"A"}, {"A"}, {"A"}, {"A", "B"}, {"A", "B"}]), \
                    patch.object(sad, "_collect_latency_from_docker_logs", side_effect=windows), \
                    patch.object(sad, "_collect_latency_from_files",
                                 side_effect=[{}] + [{"vlm_SAD_avg_ms": 5408}] * 4), \
                    patch.object(bench, "_memory_safe", return_value=True), \
                    patch.object(sad.time, "sleep"), patch.object(sad.psutil, "cpu_percent", return_value=0), \
                    patch.object(sad, "datetime", wraps=datetime) as clock:
                clock.now.side_effect = [t for seconds in (40, 40, 40, 40, 50)
                                         for t in (start, start + timedelta(seconds=seconds), start)] + [start]
                result = bench.run()
            self.assertEqual([call.args[1] for call in scale.call_args_list], [1, 1, 1, 2, 2])
            self.assertEqual(result.max_scenes, 1)
            self.assertEqual(result.iterations[-1].expected_samples, 25)
            self.assertAlmostEqual(result.iterations[-1].throughput_ratio, 8 / 25)
