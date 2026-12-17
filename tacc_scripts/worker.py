"""Each lane claims whole tasks and stages at most four episodes concurrently."""
import fcntl, json, os, shutil, subprocess, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from scripts import export_hf_task as hf
from abc_minimal.export_mcap import export_episode

root = Path(os.environ["ROOT"])
rev, tasks, validation = json.loads((root/"catalog.json").read_text())
tasks = tasks[int(sys.argv[1])::16]
token = os.getenv("HF_TOKEN") or (Path(os.environ["HF_HOME"])/"token").read_text().strip()

def episode(args):
    cfg, split, item, annotation = args
    stage = hf.split_root(cfg, split)
    raw = hf.local_path(stage, item)
    output = cfg.cache / (split+"_real")
    ledger = stage / (raw.parent.name+".done")
    if ledger.exists():
        return ledger.read_text()
    for obj in (item, annotation):
        if obj:
            hf.download(cfg, token, obj, stage)
    dest = raw.parent/"converted"
    result = export_episode((str(raw), cfg.task, str(dest)))
    if result:
        ep = dest/result
        meta = json.loads((ep/"episode_metadata.json").read_text())
        if ((ep/"states_actions.bin").stat().st_size != meta["num_steps"]*28*8
                or not (ep/"combined_camera-images-rgb.mp4").stat().st_size):
            raise ValueError(ep)
        output.mkdir(exist_ok=True)
        if not (output/result).exists():
            ep.rename(output/result)
        link = root/output.name/result
        if not link.is_symlink():
            link.symlink_to(output/result)
        if link.resolve() != output/result:
            raise ValueError(f"duplicate episode {result}")
    tmp = ledger.with_suffix(".tmp")
    tmp.write_text(result or "")
    tmp.replace(ledger)
    shutil.rmtree(raw.parent)
    return result

def run(task, cache):
    cfg = hf.Config(task=task, cache=cache, revision=rev)
    counts = {}
    for split in (["val","train"] if task in validation else ["train"]):
        stage = hf.split_root(cfg,split)
        manifest = stage/"manifest.json"
        if not manifest.exists():
            items = hf.list_mcaps(cfg,split,token)
            annotations = hf.list_files(cfg,split,token,"/annotation.mcap")
            hf.write_manifest(cfg,split,items,annotations,stage)
        data = json.loads(manifest.read_text())
        assert data["revision"] == rev and data["files"]
        by_dir = {Path(a["path"]).parent:a for a in data["annotations"]}
        jobs = [(cfg,split,i,by_dir.get(Path(i["path"]).parent)) for i in data["files"]]
        with ProcessPoolExecutor(4) as pool:
            counts[split] = sum(bool(v) for v in pool.map(episode,jobs))
        if not counts[split]:
            raise ValueError(f"no usable episodes for {task}/{split}")
    (cache/"READY").write_text(json.dumps(counts))
    print("READY", task, counts)

failed = set()
for attempt in range(3):
    for task in tasks:
        cache = root/"tasks"/task
        cache.mkdir(parents=True,exist_ok=True)
        with (cache/"lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            try:
                if not (cache/"READY").exists():
                    print("Starting", task)
                    if not (cache/"norm_stats.json").exists():
                        (cache/"norm_stats.json").symlink_to(root/"norm_stats.json")
                    run(task,cache)
                if task in validation and not (root/".abc_task_ready_notified").exists():
                    subprocess.run(["tacc_scripts/notify.sh",cache,root],check=True)
                failed.discard(task)
            except Exception:
                traceback.print_exc()
                failed.add(task)
    if not failed:
        break
    time.sleep(30)
if failed:
    sys.exit(f"Check tasks {failed}")
