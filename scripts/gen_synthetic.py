#!/usr/bin/env python3
"""Generate small synthetic log datasets for HDFS v1, BGL, OpenStack formats.
Used for testing the LogPulse pipeline end-to-end.
"""

import os
import random
from pathlib import Path

random.seed(42)

BASE = Path(__file__).resolve().parent / "datasets"

# ---------------------------------------------------------------- HDFS v1
hdfs_dir = BASE / "hdfs_v1"
hdfs_dir.mkdir(parents=True, exist_ok=True)

lines = []
normal_templates = [
    "INFO BlockStateChange: BLOCK* blk_-{num} StateChange from {ip}",
    "INFO DataNode: Successfully sent block blk_-{num} to {ip}",
    "INFO NameNode: Received block report blk_-{num} from {ip}",
    "WARN DataNode: Slow block read blk_-{num} from {ip}",
]
anomaly_templates = [
    "ERROR BlockStateChange: BLOCK* blk_-{num} corrupt replica from {ip}",
    "ERROR DataNode: Failed to send block blk_-{num} to {ip} (timeout)",
    "ERROR NameNode: Missing block blk_-{num} in namespace",
]

for i in range(200):
    tpl = random.choice(normal_templates)
    line = f"2024-01-{(i % 28) + 1:02d} 10:{(i % 60):02d}:{i%60:02d},{random.randint(100,999)} " + tpl.format(
        num=random.randint(10**14, 10**15 - 1),
        ip=f"10.0.{random.randint(0,255)}.{random.randint(1,254)}",
    )
    lines.append(line)

# inject anomalies
for i in range(15):
    tpl = random.choice(anomaly_templates)
    line = f"2024-01-{(i % 28) + 1:02d} 23:{(i % 60):02d}:{i%60:02d},{random.randint(100,999)} " + tpl.format(
        num=random.randint(10**14, 10**15 - 1),
        ip=f"10.0.{random.randint(0,255)}.{random.randint(1,254)}",
    )
    lines.append(line)

random.shuffle(lines)
(hdfs_dir / "hdfs_v1.log").write_text("\n".join(lines) + "\n")
print(f"Wrote {hdfs_dir / 'hdfs_v1.log'} ({len(lines)} lines)")

# ---------------------------------------------------------------- BGL
bgl_dir = BASE / "bgl"
bgl_dir.mkdir(parents=True, exist_ok=True)

lines = []
normal_templates = [
    "INFO Node {node} CPU usage normal",
    "INFO Node {node} Memory OK",
    "INFO Node {node} Disk healthy",
]
anomaly_templates = [
    "ERROR Node {node} CPU overload detected",
    "ERROR Node {node} Memory failure",
    "ERROR Node {node} Disk I/O error",
]

for i in range(200):
    node = random.randint(1, 50)
    tpl = random.choice(normal_templates)
    line = f"2024-02-{(i % 28) + 1:02d} 08:{(i % 60):02d}:{i%60:02d} INFO NodeComponent {tpl.format(node=node)}"
    lines.append(line)

for i in range(15):
    node = random.randint(1, 50)
    tpl = random.choice(anomaly_templates)
    line = f"2024-02-{(i % 28) + 1:02d} 02:{(i % 60):02d}:{i%60:02d} ERROR NodeComponent {tpl.format(node=node)}"
    lines.append(line)

random.shuffle(lines)
(bgl_dir / "bgl.log").write_text("\n".join(lines) + "\n")
print(f"Wrote {bgl_dir / 'bgl.log'} ({len(lines)} lines)")

# ---------------------------------------------------------------- OpenStack
openstack_dir = BASE / "openstack"
openstack_dir.mkdir(parents=True, exist_ok=True)

lines = []
normal_templates = [
    "INFO nova.compute [pid] Instance {inst} running normally",
    "INFO nova.network [pid] Network for {inst} allocated",
    "INFO nova.api [pid] API request for {inst} completed",
]
anomaly_templates = [
    "ERROR nova.compute [pid] Instance {inst} crashed",
    "ERROR nova.network [pid] Network failure for {inst}",
    "ERROR nova.api [pid] API timeout for {inst}",
]

for i in range(200):
    inst = f"inst-{random.randint(1000,9999)}"
    tpl = random.choice(normal_templates)
    line = f"2024-03-{(i % 28) + 1:02d}T12:{(i % 60):02d}:{i%60:02d}.{random.randint(100,999)} " + tpl.format(inst=inst, pid=random.randint(1000,9999))
    lines.append(line)

for i in range(15):
    inst = f"inst-{random.randint(1000,9999)}"
    tpl = random.choice(anomaly_templates)
    line = f"2024-03-{(i % 28) + 1:02d}T04:{(i % 60):02d}:{i%60:02d}.{random.randint(100,999)} " + tpl.format(inst=inst, pid=random.randint(1000,9999))
    lines.append(line)

random.shuffle(lines)
(openstack_dir / "openstack.log").write_text("\n".join(lines) + "\n")
print(f"Wrote {openstack_dir / 'openstack.log'} ({len(lines)} lines)")

print("\nDone. Synthetic datasets ready for testing.")
